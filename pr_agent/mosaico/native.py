"""The staged native route one MOSAICO app owns: its handler factory and the Langfuse tracing its tasks record with.

The destination opens for the app's lifespan and a task reaches it only through a private parent. The process-wide
client that server.py creates at import is not part of this route and keeps its own lifecycle."""
import contextlib
import os

from pr_agent.config_loader import global_settings
from pr_agent.mosaico.observability import langfuse_parent
from pr_agent.telemetry.attempt_tracing import host_attempt_tracing


class NativeRoute:
    """``handler(tracing)`` returns the handler factory a command constructs its handler from, and None is untraced."""

    def __init__(self, handler):
        if not callable(handler):
            raise ValueError("A MOSAICO native route requires a handler factory")
        self._handler = handler
        self._tracing = None  # open only while this app's lifespan runs

    def health_handler(self):
        """The probe is not a task, so it records nothing and needs no destination."""
        return self._handler(None)()

    @contextlib.asynccontextmanager
    async def lifespan(self, _app):
        async with host_attempt_tracing(os.environ, global_settings) as tracing:
            self._tracing = tracing
            try:
                yield
            finally:
                if self._tracing is tracing:
                    self._tracing = None

    @contextlib.contextmanager
    def task(self, meta, context_id):
        """Yield the handler factory for one task, its generations under a parent private to the task."""
        tracing = self._tracing
        binding = None if tracing is None else tracing.langfuse
        if binding is None:
            yield self._handler(tracing)
            return
        with langfuse_parent(binding.tracer, meta, context_id, environment=binding.environment) as parent:
            if parent is not None:
                tracing = tracing.with_langfuse_parent(parent.context, parent.attributes)
            yield self._handler(tracing)
