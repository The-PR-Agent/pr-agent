"""Share one model attempt among every tracing destination the host selected."""

from __future__ import annotations

from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import replace
from math import isfinite
from time import monotonic
from typing import TYPE_CHECKING

from pr_agent.algo.setting_utils import normalize_setting_list
from pr_agent.log import get_logger
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from pr_agent.telemetry.langfuse_exporter import LangfuseSpanExporter
from pr_agent.telemetry.langfuse_lifecycle import LangfuseTracerOwner, drain_owners
from pr_agent.telemetry.langsmith_attempt import LangSmithBinding, open_langsmith_tracing

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence

    from opentelemetry.context import Context


class _SharedAttempt:
    """Hand the response, first chunk and cost the handler sets to the attempt of each destination."""

    def __init__(self, attempts):
        object.__setattr__(self, "_attempts", attempts)

    def __setattr__(self, name, value):
        for attempt in self._attempts:
            setattr(attempt, name, value)


class TracingGroup:
    """Record each attempt with every binding, sharing its response, first chunk and finalized cost."""

    def __init__(self, *bindings: LangfuseBinding | LangSmithBinding):
        if not bindings:
            raise ValueError("A tracing group requires a binding")
        self._bindings = tuple(bindings)

    def labelled(self, run_name: str, tags: Sequence[str]) -> TracingGroup:
        """Share this group's destinations and owners, with the LangSmith run name and tags set for one command."""
        return TracingGroup(*(
            replace(binding, run_name=run_name, tags=tags) if isinstance(binding, LangSmithBinding) else binding
            for binding in self._bindings
        ))

    def with_deferred_labels(self) -> tuple[TracingGroup, Callable[[str, Sequence[str]], None]]:
        """Fork task-local bindings that can receive labels after handler construction."""
        task = TracingGroup(*self._bindings)

        def set_labels(name: str, tags: Sequence[str]) -> None:
            task._bindings = task.labelled(name, tags)._bindings

        return task, set_labels

    @property
    def langfuse(self) -> LangfuseBinding | None:
        """The group's Langfuse binding, whose private tracer starts the parent of a task."""
        return next((binding for binding in self._bindings if isinstance(binding, LangfuseBinding)), None)

    @property
    def langsmith(self) -> LangSmithBinding | None:
        """The group's LangSmith binding, if selected by the host."""
        return next((binding for binding in self._bindings if isinstance(binding, LangSmithBinding)), None)

    def with_langfuse_parent(self, context: Context, attributes: Mapping[str, str]) -> TracingGroup:
        """Share this group's destinations and owners, with the Langfuse generations of one task under ``context``."""
        return TracingGroup(*(
            replace(binding, parent_context=context, parent_attributes=attributes)
            if isinstance(binding, LangfuseBinding) else binding
            for binding in self._bindings
        ))

    @property
    def record_success(self) -> bool:
        return any(binding.record_success for binding in self._bindings)

    @property
    def record_failure(self) -> bool:
        return any(binding.record_failure for binding in self._bindings)

    @property
    def time_stream(self) -> bool:
        return any(binding.time_stream for binding in self._bindings)

    @contextmanager
    def model_attempt(
        self, provider: str, model: str, messages: Sequence[Mapping[str, str]], **options
    ) -> Iterator[_SharedAttempt]:
        with ExitStack() as stack:
            yield _SharedAttempt([
                stack.enter_context(binding.model_attempt(provider, model, messages, **options))
                for binding in self._bindings
            ])


AttemptTracing = LangfuseBinding | LangSmithBinding | TracingGroup


def _open_langfuse(environment: Mapping[str, str], host_settings, *, timeout: float):
    """Capture the host's Langfuse destination and ``langfuse_otel`` selection as the tracer owner and binding."""
    success, failure = (
        "langfuse_otel" in normalize_setting_list(host_settings.get(key))
        for key in ("LITELLM.SUCCESS_CALLBACK", "LITELLM.FAILURE_CALLBACK")
    )
    exporter = LangfuseSpanExporter.from_host_environment(environment, timeout=timeout) if success or failure else None
    if exporter is None:
        return None
    owner = LangfuseTracerOwner(exporter)
    try:
        return owner, LangfuseBinding(
            tracer=owner.tracer, environment=environment.get("LANGFUSE_TRACING_ENVIRONMENT") or None,
            record_success=success, record_failure=failure,
        )
    except Exception:
        owner.close(monotonic())
        raise


async def callback_control_settings(host_settings):
    """Capture callback controls from the deployment and explicit fields in its pinned extra settings."""
    from starlette_context import context

    from pr_agent.config_loader import get_settings
    from pr_agent.servers.utils import apply_pinned_host_settings, pin_host_settings_source_for_webhook

    controls = {key: host_settings.get(key) for key in ("LITELLM.ENABLE_CALLBACKS", "LITELLM.CALLBACK_TIMEOUT_SECONDS")}
    if not pin_host_settings_source_for_webhook():
        return controls
    context["native_callback_host_settings"] = True
    trusted = await apply_pinned_host_settings()
    scoped = get_settings()
    for section, values in (trusted or {}).items():
        if section.lower() == "litellm" and isinstance(values, dict):
            for name in values:
                key = f"LITELLM.{name.upper()}"
                if key in controls:
                    controls[key] = scoped.get(key)
    return controls


@asynccontextmanager
async def host_attempt_tracing(
    environment: Mapping[str, str], host_settings, *, run_name: str | None = None, tags: Sequence[str] = (),
    quiesce: Callable[[float], Awaitable[None]] | None = None,
    callback_timeout_seconds: float | str | None = None,
) -> AsyncIterator[TracingGroup | None]:
    """Open the LangSmith and Langfuse destinations the host selected and close each on every exit of the block.

    Only the host's environment and settings choose a destination. Each owner drains in its own daemon thread against
    one absolute deadline, so neither the event loop nor the other destination waits on a slow one. A destination that
    cannot be opened is logged by error type and skipped, so the command result is unchanged. Nothing selected yields
    ``None``. A host with work still recording passes ``quiesce``, awaited with that same deadline before the owners
    close, so the work and the drain share one budget. A trusted request host layer can supply the callback timeout
    separately from the deployment settings that select destinations.
    """
    try:
        if callback_timeout_seconds is None:
            callback_timeout_seconds = host_settings.get("LITELLM.CALLBACK_TIMEOUT_SECONDS", 30)
        seconds = float(callback_timeout_seconds)
    except (TypeError, ValueError, OverflowError):
        seconds = 30.0
    seconds = max(0.0, seconds) if isfinite(seconds) else 30.0
    # A zero drain budget skips waiting for export, while request-time sends still need a socket timeout.
    export_timeout = seconds or 30.0
    owners, bindings = [], []
    try:
        for name, open_destination in (
            ("LangSmith", lambda: open_langsmith_tracing(
                environment, host_settings, timeout=export_timeout, run_name=run_name, tags=tags)),
            ("Langfuse", lambda: _open_langfuse(environment, host_settings, timeout=export_timeout)),
        ):
            try:
                if opened := open_destination():
                    owners.append(opened[0])
                    bindings.append(opened[1])
            except Exception as exc:
                get_logger().warning(f"Failed to open the {name} tracing: {type(exc).__name__}")
        yield TracingGroup(*bindings) if bindings else None
    finally:
        deadline = monotonic() + seconds
        try:
            if quiesce is not None:
                await quiesce(deadline)
        finally:
            try:
                await drain_owners(owners, deadline)
            finally:
                if seconds and not all(owner.finished_in_time for owner in owners):
                    get_logger().warning("Tracing did not finish draining before its deadline")
