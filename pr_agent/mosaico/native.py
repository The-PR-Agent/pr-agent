"""The staged native route one MOSAICO app owns: its handler factory and the Langfuse tracing its tasks record with.

The destination opens for the app's lifespan and a task reaches it only through a private parent. The lifespan ends
after the tasks still running, within the host's callback budget, so they record before the destination drains. The
process-wide client created when building the legacy app has its own lifecycle."""
import asyncio
import contextlib
import os
from functools import partial
from time import monotonic

from pr_agent.algo.run_output import get_version
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.mosaico.observability import langfuse_parent
from pr_agent.telemetry.attempt_tracing import host_attempt_tracing
from pr_agent.telemetry.langfuse_lifecycle import wait_pending


class LabelledTaskHandler:
    """Bind the shared task tracing after MOSAICO resolves the command and provider."""

    def __init__(self, handler, set_labels):
        self._handler = handler
        self._set_labels = set_labels

    def for_command(self, command: str):
        tags = (get_settings().config.git_provider, command, f"version:{get_version()}")
        self._set_labels(command, tags)
        return self._handler


class NativeRoute:
    """``handler(tracing)`` returns the handler factory a command constructs its handler from, and None is untraced."""

    def __init__(self, handler):
        if not callable(handler):
            raise ValueError("A MOSAICO native route requires a handler factory")
        self._handler = handler
        self._tracing = None  # open only while this app's lifespan runs
        self._running = None  # the unfinished loop futures of the tasks that began under the open tracing

    def health_handler(self):
        """The probe is not a task, so it records nothing and needs no destination."""
        return self._handler(None)()

    @contextlib.asynccontextmanager
    async def lifespan(self, _app):
        running = set()
        async with host_attempt_tracing(
            os.environ, global_settings, quiesce=partial(self._quiesce, running),
        ) as tracing:
            self._tracing, self._running = tracing, None if tracing is None else running
            yield

    async def _quiesce(self, running, deadline):
        """Hold the close until the tasks running under this lifespan end or the drain's deadline passes."""
        loop = asyncio.get_running_loop()
        cancelled = None
        try:
            while deadline > monotonic():
                pending = {done: deadline for done in running.copy() if done.get_loop() is loop and not done.done()}
                if not pending:
                    break
                try:
                    await wait_pending(pending)
                except asyncio.CancelledError as exc:
                    cancelled = exc
            if cancelled is not None:
                raise cancelled
        finally:
            if self._running is running:
                self._tracing = self._running = None

    @contextlib.contextmanager
    def running(self):
        """Mark one task as running under the open tracing, so the app's shutdown waits for it within its budget."""
        running = self._running
        if running is None:
            yield
            return
        done = asyncio.get_running_loop().create_future()
        running.add(done)
        try:
            yield
        finally:
            running.discard(done)
            done.set_result(None)

    def _task_handler(self, tracing):
        if tracing is not None and tracing.langsmith is not None and _as_bool_setting(
            global_settings.get("LITELLM.ENABLE_CALLBACKS", False), setting_name="LITELLM.ENABLE_CALLBACKS"
        ):
            task, set_labels = tracing.with_deferred_labels()
            handler = self._handler(task)
            return None if handler is None else LabelledTaskHandler(handler, set_labels)
        return self._handler(tracing)

    @contextlib.contextmanager
    def task(self, meta, context_id):
        """Yield the handler factory for one task, its generations under a parent private to the task."""
        tracing = self._tracing
        binding = None if tracing is None else tracing.langfuse
        if binding is None:
            yield self._task_handler(tracing)
            return
        with langfuse_parent(binding.tracer, meta, context_id, environment=binding.environment) as parent:
            if parent is not None:
                tracing = tracing.with_langfuse_parent(parent.context, parent.attributes)
            yield self._task_handler(tracing)
