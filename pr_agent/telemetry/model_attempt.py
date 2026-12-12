"""Export one span per model attempt of the programmatic agent path."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager

from opentelemetry.trace import Status, StatusCode

from pr_agent.algo.ai_handlers.completion_results import CompletionResult
from pr_agent.algo.setting_utils import normalize_setting_list
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.log import get_logger
from pr_agent.telemetry.message_logging import message_logging_disabled
from pr_agent.telemetry.tracer import get_tracer

# The names LiteLLM's "otel" callback exported, kept so existing dashboards keep matching.
SPAN_NAME = "litellm_request"
CALL_TYPE = "acompletion"


class ModelAttempt:
    """The response a model attempt produced, set by the caller before the attempt ends."""

    response = None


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
def model_attempt(provider, chat_model, messages):
    """Export one span for the model call in the block; a telemetry failure never changes its outcome."""
    attempt, started_ns = ModelAttempt(), time.time_ns()
    try:
        yield attempt
    except Exception as error:
        _report(provider, chat_model, messages, started_ns, attempt, error)
        raise
    else:
        _report(provider, chat_model, messages, started_ns, attempt, None)
