"""Share one model attempt among every tracing destination the host selected."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from pr_agent.telemetry.langsmith_attempt import LangSmithBinding

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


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
