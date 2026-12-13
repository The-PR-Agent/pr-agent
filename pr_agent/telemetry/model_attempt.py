"""Export one span per model attempt of the programmatic agent path."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite

from opentelemetry.trace import Status, StatusCode

from pr_agent.algo.ai_handlers.completion_results import CompletionResult
from pr_agent.algo.setting_utils import normalize_setting_list
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.log import get_logger
from pr_agent.telemetry.message_logging import message_logging_disabled
from pr_agent.telemetry.meter import get_meter
from pr_agent.telemetry.tracer import get_tracer

# The names LiteLLM's "otel" callback exported, kept so existing dashboards keep matching.
SPAN_NAME = "litellm_request"
CALL_TYPE = "acompletion"
# Its metrics keep their names, units and framework label too.
METRICS_ENV = "LITELLM_OTEL_INTEGRATION_ENABLE_METRICS"
FRAMEWORK = "litellm"
_OPERATION = ("gen_ai.client.operation.duration", "s", "GenAI operation duration")
_TOKENS = ("gen_ai.client.token.usage", "{token}", "GenAI token usage")
_COST = ("gen_ai.usage.cost", "USD", "GenAI request cost")
_RESPONSE = ("gen_ai.client.response.duration", "s", "Total LLM API generation time (excludes LiteLLM overhead)")
_FIRST_TOKEN = ("gen_ai.server.time_to_first_token", "s", "Time to first token for streaming requests")
_TOKEN_TIME = (
    "gen_ai.server.time_per_output_token", "s", "Average time per output token (generation time / completion tokens)",
)
_monotonic = time.perf_counter


class ModelAttempt:
    """The response a model attempt produced, set by the caller before the attempt ends."""

    response = None
    seconds = None  # elapsed time until the provider answered, measured when the attempt ends
    metrics = False  # the host selected the metrics for this attempt
    timer = None  # times the model call inside the graph run, present while the metrics or a stream's start are timed
    call_seconds = None  # what the timer measured: absent when the call was never timed
    first_chunk = None  # when a verified stream processed its first chunk inside the timed model call
    first_chunk_ns = None  # that moment on the wall clock, which a Langfuse generation reports as its completion start
    stream_seconds = None  # a stream's (time to its first chunk, time from it to the end), as that call measured

    @property
    def run_options(self) -> dict:
        """Supply the model timer when metrics or the stream's first chunk are being recorded."""
        return {} if self.timer is None else {"middleware": [self.timer]}


def _content_exportable() -> bool:
    try:
        return not message_logging_disabled(get_settings(), host_settings=global_settings)
    except Exception:
        return False  # fail closed: an unreadable policy never exports content


def _message(role, content) -> dict:
    if isinstance(content, str):
        return {"role": role, "parts": [{"type": "text", "content": content}]}
    parts = content if isinstance(content, list) else []
    return {"role": role, "parts": [p if isinstance(p, dict) else {"type": "text", "content": str(p)} for p in parts]}


def _export(provider, chat_model, messages, started_ns, ended_ns, response, error) -> None:
    span = get_tracer().start_span(SPAN_NAME, start_time=started_ns)
    try:
        if not span.is_recording():
            return
        attributes = {
            "gen_ai.request.model": getattr(chat_model, "model_name", None),
            "gen_ai.system": provider,
            "gen_ai.request.temperature": getattr(chat_model, "temperature", None) or None,
            "llm.is_streaming": str(bool(getattr(chat_model, "streaming", False))),
            "llm.request.type": CALL_TYPE,
        }
        if response is not None:
            usage = response.usage_metadata or {}
            attributes |= {
                "gen_ai.response.id": response.response_metadata.get("id"),
                "gen_ai.response.model": response.response_metadata.get("model_name"),
                "gen_ai.usage.total_tokens": usage.get("total_tokens"),
                "gen_ai.usage.output_tokens": usage.get("output_tokens"),
                "gen_ai.usage.input_tokens": usage.get("input_tokens"),
            }
        if error is not None:
            # Provider exception strings and tracebacks can contain reflected credentials.
            attributes["error.type"] = type(error).__name__
            if isinstance(status_code := getattr(error, "status_code", None), int):
                attributes |= {"error.code": str(status_code), "http.response.status_code": status_code}
        # Everything below carries request or response content, as in LiteLLM's callback.
        content = _content_exportable()
        if content:
            attributes["gen_ai.operation.name"] = CALL_TYPE
            attributes["gen_ai.input.messages"] = json.dumps(
                [_message(message.get("role", "user"), message.get("content", "")) for message in messages]
            )
            if response is not None:
                reason = CompletionResult.from_message(response).finish_reason
                output = _message("assistant", str(response.text)) | ({"finish_reason": reason} if reason else {})
                attributes["gen_ai.output.messages"] = json.dumps([output])
                if reason:
                    attributes["gen_ai.response.finish_reasons"] = json.dumps([reason])
        span.set_attributes({name: value for name, value in attributes.items() if value is not None})
        span.set_status(Status(StatusCode.OK if error is None else StatusCode.ERROR))
    finally:
        span.end(end_time=ended_ns)


def metrics_selected() -> bool:
    """The host chose the "otel" callback and its metrics; repository settings cannot."""
    try:
        return (
            "otel" in normalize_setting_list(global_settings.get("LITELLM.SUCCESS_CALLBACK"))
            and os.environ.get(METRICS_ENV, "false").lower() == "true"
        )
    except Exception:
        return False


_timed = ContextVar("timed_model_attempt", default=None)


def mark_first_chunk() -> None:
    """Note a stream's first processed chunk for the timed model call it runs in; anywhere else, do nothing."""
    if (attempt := _timed.get()) is not None and attempt.first_chunk is None:
        attempt.first_chunk, attempt.first_chunk_ns = _monotonic(), time.time_ns()


def _start_timer(attempt):
    try:
        from langchain.agents.middleware import wrap_model_call
    except Exception:
        return None  # an unavailable timer leaves the model-call slice unmeasured, never invented

    @wrap_model_call
    async def time_model_call(request, handler):
        attempt.first_chunk = attempt.first_chunk_ns = attempt.stream_seconds = None
        started = _monotonic()
        token = _timed.set(attempt)
        try:
            response = await handler(request)
        finally:
            _timed.reset(token)
        ended = _monotonic()
        attempt.call_seconds = (attempt.call_seconds or 0.0) + ended - started
        if attempt.first_chunk is not None:
            attempt.stream_seconds = attempt.first_chunk - started, ended - attempt.first_chunk
        return response

    return time_model_call


def _histogram(meter, spec):
    name, unit, description = spec
    return meter.create_histogram(name, unit=unit, description=description)


def record_attempt_metrics(provider, chat_model, attempt, cost) -> None:
    """Record an answered attempt's metrics; a failure never changes its outcome. ``cost`` resolves once, lazily."""
    if not attempt.metrics or attempt.timer is None or attempt.response is None:
        return
    try:
        meter = get_meter()
        # Only bounded labels: never content, credentials, headers, provider metadata or repository names.
        labels = {
            "gen_ai.operation.name": "chat", "gen_ai.system": provider,
            "gen_ai.request.model": getattr(chat_model, "model_name", None), "gen_ai.framework": FRAMEWORK,
        }
        labels = {name: value for name, value in labels.items() if isinstance(value, str)}
        if attempt.seconds is not None:
            _histogram(meter, _OPERATION).record(attempt.seconds, labels)
        usage = getattr(attempt.response, "usage_metadata", None) or {}
        for kind, field in (("input", "input_tokens"), ("output", "output_tokens")):
            count = usage.get(field)
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                _histogram(meter, _TOKENS).record(count, labels | {"gen_ai.token.type": kind})
        if (amount := cost()) is not None and isfinite(amount := float(amount)) and amount > 0:
            _histogram(meter, _COST).record(amount, labels)
        if attempt.call_seconds is not None and attempt.call_seconds > 0:
            _histogram(meter, _RESPONSE).record(attempt.call_seconds, labels)
        if attempt.stream_seconds is not None:
            first, generation = attempt.stream_seconds
            if first >= 0:
                _histogram(meter, _FIRST_TOKEN).record(first, labels)
            output = usage.get("output_tokens")
            if isinstance(output, int) and not isinstance(output, bool) and output > 0 and generation > 0:
                _histogram(meter, _TOKEN_TIME).record(generation / output, labels)
    except Exception as exc:
        get_logger().warning(f"Failed to record the model attempt metrics: {type(exc).__name__}")


def _report(provider, chat_model, messages, started_ns, attempt, error) -> None:
    if provider is None:
        return
    try:
        key = "LITELLM.FAILURE_CALLBACK" if error is not None else "LITELLM.SUCCESS_CALLBACK"
        if "otel" in normalize_setting_list(global_settings.get(key)):
            _export(provider, chat_model, messages, started_ns, time.time_ns(), attempt.response, error)
    except Exception as exc:
        get_logger().warning(f"Failed to export the model attempt: {type(exc).__name__}")


@contextmanager
def model_attempt(provider, chat_model, messages, *, metrics=False, time_stream=False):
    """Export one span for the model call in the block and time it; telemetry never changes the outcome.

    ``time_stream`` times a verified stream's first chunk even when the metrics are not selected."""
    attempt, started_ns, started = ModelAttempt(), time.time_ns(), _monotonic()
    attempt.metrics = metrics and provider is not None and metrics_selected()
    if attempt.metrics or time_stream:
        attempt.timer = _start_timer(attempt)
    try:
        yield attempt
    except Exception as error:
        _report(provider, chat_model, messages, started_ns, attempt, error)
        raise
    else:
        attempt.seconds = _monotonic() - started
        _report(provider, chat_model, messages, started_ns, attempt, None)
