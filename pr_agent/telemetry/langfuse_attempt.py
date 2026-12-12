"""Record a standalone Langfuse generation for one text chat attempt."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime
from math import isfinite
from typing import TYPE_CHECKING

from opentelemetry.context import Context
from opentelemetry.trace import Status, StatusCode, get_current_span

from pr_agent.algo.run_details import _as_decimal_cost
from pr_agent.log import get_logger
from pr_agent.telemetry.model_attempt import CALL_TYPE, SPAN_NAME, ModelAttempt

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from decimal import Decimal

    from opentelemetry.trace import Tracer

_REDACTED = "redacted-by-litellm"


class LangfuseAttempt(ModelAttempt):
    """The host can supply the finalized cost when it is already available."""

    cost_usd: Decimal | None = None


@contextmanager
def langfuse_model_attempt(
    tracer: Tracer,
    provider: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    *,
    record_success: bool,
    record_failure: bool,
    include_content: bool,
    parent_context: Context | None = None,
    parent_attributes: Mapping[str, str] | None = None,
    temperature: float | None = None,
    environment: str | None = None,
) -> Iterator[LangfuseAttempt]:
    """Record a non-streaming attempt with the caller's private tracer and policy."""
    attempt = LangfuseAttempt()
    if not (record_success or record_failure):
        yield attempt
        return

    started_ns = time.time_ns()
    context = Context() if parent_context is None else parent_context
    is_root = not get_current_span(context).get_span_context().is_valid

    def export(error: Exception | None) -> None:
        ended_ns = time.time_ns()
        try:
            attributes = _generation_attributes(
                attempt, provider, model, messages, temperature, environment, include_content, is_root, ended_ns, error
            )
            if not is_root and parent_attributes is not None:
                for key in ("session.id", "langfuse.trace.name"):
                    value = parent_attributes.get(key)
                    if isinstance(value, str) and len(value) <= 200:
                        attributes[key] = value
            span = tracer.start_span(SPAN_NAME, context=context, start_time=started_ns, attributes=attributes)
            try:
                span.set_status(Status(StatusCode.OK if error is None else StatusCode.ERROR))
            finally:
                span.end(end_time=ended_ns)
        except Exception as exc:
            get_logger().warning(f"Failed to export the Langfuse model attempt: {type(exc).__name__}")

    try:
        yield attempt
    except Exception as error:
        if record_failure:
            export(error)
        raise
    else:
        if record_success:
            export(None)


def _generation_attributes(
    attempt, provider, model, messages, temperature, environment, include_content, is_root, ended_ns, error
) -> dict:
    attributes = {
        "langfuse.observation.type": "generation",
        "openinference.span.kind": "LLM",
        "llm.model_name": model,
        "llm.provider": provider,
        "llm.request.type": CALL_TYPE,
        "llm.is_streaming": "False",
        "llm.invocation_parameters": json.dumps({} if temperature is None else {"temperature": temperature}),
        "llm.request.temperature": temperature,
        "langfuse.environment": environment,
    }
    if messages:
        messages = (
            [{"role": message["role"], "content": message["content"]} for message in messages
             if isinstance(message.get("role"), str) and isinstance(message.get("content"), str)]
            if include_content else [{"role": "user", "content": _REDACTED}]
        )
        attributes["langfuse.observation.input"] = json.dumps(messages)

    cost = _as_decimal_cost(attempt.cost_usd)
    if error is not None:
        cost = 0
        attributes |= {"error.type": type(error).__name__, "error.llm_provider": provider}
        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            attributes |= {"error.code": str(status_code), "http.response.status_code": status_code}
    elif (response := attempt.response) is not None:
        usage = response.usage_metadata or {}
        metadata = response.response_metadata or {}
        output = str(response.text) if include_content else _REDACTED
        # The legacy non-stream callback uses the end of the call for this field.
        completion_start = datetime.fromtimestamp(ended_ns / 1_000_000_000).astimezone()
        attributes |= {
            "langfuse.observation.completion_start_time": json.dumps(completion_start.isoformat()),
            "langfuse.observation.output": json.dumps({"role": "assistant", "content": output}),
            "llm.response.id": metadata.get("id"),
            "llm.response.model": metadata.get("model_name"),
            "llm.token_count.prompt": usage.get("input_tokens"),
            "llm.token_count.completion": usage.get("output_tokens"),
            "llm.token_count.total": usage.get("total_tokens"),
            "llm.token_count.prompt_details.cache_read": (usage.get("input_token_details") or {}).get("cache_read"),
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": output,
            "output.value": output,
        }

    if cost is not None and isfinite(cost):
        attributes |= {"llm.cost.total": float(cost), "llm.response.cost": float(cost)}
    if is_root:
        attributes |= {
            "langfuse.trace.name": f"litellm-{CALL_TYPE}",
            "langfuse.trace.input": attributes.get("langfuse.observation.input"),
            "langfuse.trace.output": attributes.get("langfuse.observation.output"),
        }
    return {name: value for name, value in attributes.items() if value is not None}
