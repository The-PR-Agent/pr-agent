"""Record a LangSmith run for one text chat attempt, replacing LiteLLM's ``langsmith`` callback."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING

from opentelemetry.context import Context

from pr_agent.algo.run_details import _as_decimal_cost
from pr_agent.algo.setting_utils import normalize_setting_list
from pr_agent.log import get_logger
from pr_agent.telemetry.langfuse_attempt import _REDACTED, LangfuseAttempt
from pr_agent.telemetry.langfuse_lifecycle import LangfuseTracerOwner
from pr_agent.telemetry.langsmith_exporter import DEFAULT_BASE_URL, RUN_ATTRIBUTE, SIZE_ATTRIBUTE, LangSmithRunExporter
from pr_agent.telemetry.model_attempt import _content_exportable

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from opentelemetry.trace import Tracer

DEFAULT_PROJECT, DEFAULT_RUN_NAME, CALLBACK = "litellm-completion", "LLMRun", "langsmith"
_SPAN_NAME = "langsmith_run"
_MAX_TEXT, _MAX_TAGS = 200, 10


def _bounded(value, limit: int = _MAX_TEXT) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= limit else None


def _count(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


@dataclass(frozen=True, kw_only=True, eq=False)
class LangSmithBinding:
    """The host-owned project, run name, tags and event selections for one handler's model attempts.

    It reads no ambient LangSmith, OpenTelemetry or environment state; a run carries only fixed, bounded fields.
    """

    tracer: Tracer
    project: str
    record_success: bool
    record_failure: bool
    run_name: str = DEFAULT_RUN_NAME
    tags: Sequence[str] = ()
    time_stream = False  # the run reports no first-chunk time, so a stream's first chunk is never timed for it

    def __post_init__(self):
        if not callable(getattr(self.tracer, "start_span", None)):
            raise ValueError("A LangSmith binding requires a tracer")
        if not all(isinstance(flag, bool) for flag in (self.record_success, self.record_failure)):
            raise ValueError("A LangSmith binding requires explicit success and failure selections")
        if _bounded(self.project) is None or _bounded(self.run_name) is None:
            raise ValueError("A LangSmith binding requires a project and a run name of at most 200 characters")
        tags = () if isinstance(self.tags, str) else (tag for tag in self.tags if _bounded(tag, 100))
        object.__setattr__(self, "tags", tuple(tags)[:_MAX_TAGS])

    @contextmanager
    def model_attempt(
        self, provider: str, model: str, messages: Sequence[Mapping[str, str]], *, temperature: float | None = None,
        streaming: bool = False,
    ) -> Iterator[LangfuseAttempt]:
        """Record one run for the attempt in the block, capturing the request privacy before the model runs."""
        attempt = LangfuseAttempt()
        if not (self.record_success or self.record_failure):
            yield attempt
            return

        started_ns = time.time_ns()
        captured = _content_exportable()  # after the repo settings are applied; an opt-out is never loosened

        def export(error: Exception | None) -> None:
            ended_ns = time.time_ns()
            try:
                run = self._run(
                    attempt, provider, model, messages, temperature, streaming, captured and _content_exportable(),
                    started_ns, ended_ns, error,
                )
                payload = json.dumps(run, default=str, allow_nan=False)
                span = self.tracer.start_span(
                    _SPAN_NAME, context=Context(), start_time=started_ns,
                    attributes={RUN_ATTRIBUTE: payload, SIZE_ATTRIBUTE: len(payload)},
                )
                span.end(end_time=ended_ns)
            except Exception as exc:
                get_logger().warning(f"Failed to export the LangSmith model attempt: {type(exc).__name__}")

        try:
            yield attempt
        except Exception as error:
            if self.record_failure:
                export(error)
            raise
        else:
            if self.record_success:
                export(None)

    def _run(self, attempt, provider, model, messages, temperature, streaming, include_content, started_ns, ended_ns,
             error) -> dict:
        run_id, start = str(uuid.uuid4()), datetime.fromtimestamp(started_ns / 1_000_000_000, UTC)
        metadata = {"ls_provider": provider, "ls_model_name": model, "ls_model_type": "chat", "stream": streaming}
        if temperature is not None:
            metadata["ls_temperature"] = temperature
        sent = [{"role": message["role"], "content": message["content"]} for message in messages
                if isinstance(message.get("role"), str) and isinstance(message.get("content"), str)]
        run = {
            "id": run_id, "trace_id": run_id, "dotted_order": f"{start:%Y%m%dT%H%M%S%fZ}{run_id}",
            "name": self.run_name, "run_type": "llm", "session_name": self.project, "tags": list(self.tags),
            "start_time": start.isoformat(),
            "end_time": datetime.fromtimestamp(ended_ns / 1_000_000_000, UTC).isoformat(),
            "inputs": {"messages": sent if include_content or not sent else [{"role": "user", "content": _REDACTED}]},
            "extra": {"metadata": metadata},
        }
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "total_cost": 0.0}
        if error is not None:
            status = getattr(error, "status_code", None)
            run["error"] = type(error).__name__[:_MAX_TEXT] + (
                f" (HTTP {status})" if isinstance(status, int) and not isinstance(status, bool) else ""
            )
            run["outputs"] = {"usage_metadata": usage}
        elif (response := attempt.response) is not None:
            reported, response_metadata = response.usage_metadata or {}, response.response_metadata or {}
            usage = {name: _count(reported.get(name)) for name in ("input_tokens", "output_tokens", "total_tokens")}
            if cache_read := _count((reported.get("input_token_details") or {}).get("cache_read")):
                usage["input_token_details"] = {"cache_read": cache_read}
            if (cost := _as_decimal_cost(attempt.cost_usd)) is not None:
                usage["total_cost"] = float(cost)
            choice = {"index": 0, "message": {
                "role": "assistant", "content": str(response.text) if include_content else _REDACTED,
            }}
            if reason := _bounded(response_metadata.get("finish_reason")):
                choice["finish_reason"] = reason
            run["outputs"] = {"choices": [choice], "usage_metadata": usage}
            for key, source in (("id", "id"), ("model", "model_name")):
                if value := _bounded(response_metadata.get(source)):
                    run["outputs"][key] = value
        return run


def _never_sampled(environment: Mapping[str, str]) -> bool:
    """LiteLLM read only an all-digits sampling rate: zero recorded nothing, anything else every attempt."""
    rate = (environment.get("LANGSMITH_SAMPLING_RATE") or "").strip()
    try:
        return rate.isdigit() and float(rate) == 0
    except ValueError:
        return True  # LiteLLM could not build its logger for such a value, so it recorded nothing


def open_langsmith_tracing(
    environment: Mapping[str, str], host_settings, *, timeout: float, run_name: str | None = None,
    tags: Sequence[str] = (),
) -> tuple[LangfuseTracerOwner, LangSmithBinding] | None:
    """Capture the host's LangSmith destination and legacy ``langsmith`` callback selection from its own settings.

    Return the tracer owner, which the host closes with a deadline, and the binding, or ``None`` when not selected.
    """
    success, failure = (
        CALLBACK in normalize_setting_list(host_settings.get(key))
        for key in ("LITELLM.SUCCESS_CALLBACK", "LITELLM.FAILURE_CALLBACK")
    )
    if not (success or failure) or not environment.get("LANGSMITH_API_KEY") or _never_sampled(environment):
        return None
    owner = LangfuseTracerOwner(LangSmithRunExporter(
        environment.get("LANGSMITH_BASE_URL") or DEFAULT_BASE_URL, environment["LANGSMITH_API_KEY"],
        environment.get("LANGSMITH_TENANT_ID") or None, timeout=timeout,
    ))
    try:
        return owner, LangSmithBinding(
            tracer=owner.tracer, project=environment.get("LANGSMITH_PROJECT") or DEFAULT_PROJECT,
            record_success=success, record_failure=failure,
            run_name=run_name or environment.get("LANGSMITH_DEFAULT_RUN_NAME") or DEFAULT_RUN_NAME, tags=tags,
        )
    except Exception:
        owner.close(monotonic())
        raise
