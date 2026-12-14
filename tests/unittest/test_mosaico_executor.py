"""Tests for PRAgentExecutor.execute (A2A 1.0).

Drives execute() with a fake RequestContext + a recording EventQueue, and a spy
TaskUpdater that captures add_artifact()/complete()/failed() calls. asyncio_mode=strict.

Non-vacuity (Fix C): test_non_vacuity_ok_false_must_not_complete verifies that if
ok=False causes complete() instead of failed(), the assertion fails — proving the
test can detect a Fix C regression."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from a2a.types import Message, Part, Role
from starlette_context import request_cycle_context

import pr_agent.mosaico.executor as executor_mod
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.mosaico.dispatch import RouteResult
from pr_agent.mosaico.executor import PRAgentExecutor
from pr_agent.mosaico.native import LabelledTaskHandler, NativeRoute


def _make_message(text: str) -> Message:
    return Message(
        message_id="m1",
        role=Role.ROLE_USER,
        parts=[Part(text=text)],
    )


class _RecordingEventQueue:
    def __init__(self):
        self.events = []

    async def enqueue_event(self, event):
        self.events.append(event)


class _FakeRequestContext:
    """Faithful stand-in for a2a RequestContext: top-level metadata, get_user_input,
    task_id, context_id, message."""

    def __init__(self, text, metadata=None):
        self._text = text
        self.metadata = metadata or {}
        self.message = _make_message(text)
        # A2A 1.0: task_id/context_id are set by DefaultRequestHandler before execute.
        self.task_id = "task-001"
        self.context_id = "ctx-001"
        self.current_task = None

    def get_user_input(self, delimiter: str = "\n") -> str:
        return self._text


class _SpyTaskUpdater:
    """Spy replacing TaskUpdater; captures add_artifact/complete/failed calls."""

    last = None

    def __init__(self, event_queue, task_id, context_id):
        self.event_queue = event_queue
        self.task_id = task_id
        self.context_id = context_id
        self.artifacts = []       # list of Part lists passed to add_artifact
        self.completed = False
        self.failed_with = None   # message text passed to failed()
        type(self).last = self

    async def add_artifact(self, parts, **kwargs):
        self.artifacts.append(parts)

    async def complete(self, message=None):
        self.completed = True

    async def failed(self, message=None):
        self.failed_with = _message_text(message)

    def new_agent_message(self, parts, metadata=None):
        return _FakeMessage(parts)


class _FakeMessage:
    def __init__(self, parts):
        self._parts = parts

    @property
    def parts(self):
        return self._parts


def _message_text(message):
    """Extract plain text from a message (real protobuf Part or FakeMessage)."""
    if message is None:
        return None
    try:
        parts = message.parts
        if parts:
            p = parts[0]
            if hasattr(p, "text"):
                return p.text
        return str(message)
    except Exception:
        return str(message)


def _artifact_text(spy):
    """Return the first text from the first artifact list, or None."""
    if not spy.artifacts:
        return None
    parts = spy.artifacts[0]
    if parts:
        p = parts[0]
        if hasattr(p, "text"):
            return p.text
    return None


@pytest.fixture
def spy_updater(monkeypatch):
    _SpyTaskUpdater.last = None
    monkeypatch.setattr(executor_mod, "TaskUpdater", _SpyTaskUpdater)
    return _SpyTaskUpdater


class TestExecute:
    @pytest.mark.asyncio
    async def test_context_index_is_scoped_to_task_owner(self, monkeypatch, spy_updater):
        """Keep another owner's task IDs out of a reused context ID."""
        class ForeignTaskStore:
            async def get(self, task_id, call_context):
                pytest.fail("Context lookup fetched another owner's task")

        async def fake_route_and_run_result(text, **kwargs):
            assert not kwargs
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", fake_route_and_run_result)
        executor = PRAgentExecutor(task_store=ForeignTaskStore())
        first = _FakeRequestContext("diff --git a/foo.py b/foo.py")
        first.call_context = SimpleNamespace(user=SimpleNamespace(user_name="alice"))
        second = _FakeRequestContext("What changed?")
        second.task_id = "task-002"
        second.call_context = SimpleNamespace(user=SimpleNamespace(user_name="bob"))

        with request_cycle_context({}):
            await executor.execute(first, _RecordingEventQueue())
        with request_cycle_context({}):
            await executor.execute(second, _RecordingEventQueue())

        assert _artifact_text(spy_updater.last) == "ROUTED"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["shipping", "native", "unlabelled", "labelled"])
    async def test_completes_with_artifact(self, monkeypatch, spy_updater, mode):
        """Publish the artifact and select command labels only for the opted-in native handler."""
        route, span = AsyncMock(return_value=RouteResult("RENDERED", True)), MagicMock(wraps=executor_mod.langfuse_span)
        monkeypatch.setattr(executor_mod, "route_and_run_result", route)
        monkeypatch.setattr(executor_mod, "langfuse_span", span)
        native = None if mode == "shipping" else NativeRoute(lambda tracing: "factory")
        enabled = mode == "labelled"
        if mode in ("labelled", "unlabelled"):
            native._tracing = MagicMock(langfuse=None, with_deferred_labels=MagicMock(return_value=(None, None)))
            monkeypatch.setattr("pr_agent.mosaico.native.global_settings", {"LITELLM.ENABLE_CALLBACKS": enabled})
        with request_cycle_context({}):
            await PRAgentExecutor(native=native).execute(_FakeRequestContext("review this"), _RecordingEventQueue())
        handler = route.await_args.kwargs.get("ai_handler")
        assert route.await_args_list == [call("review this", **({"ai_handler": handler} if native else {}))]
        assert span.called is (native is None)
        assert isinstance(handler, LabelledTaskHandler) if enabled else handler == ("factory" if native else None)
        spy = spy_updater.last
        assert _artifact_text(spy) == "RENDERED"
        assert (spy.completed, spy.failed_with) == (True, None)

    @pytest.mark.asyncio
    async def test_empty_render_artifact_has_placeholder(self, monkeypatch, spy_updater):
        async def fake_route_and_run_result(text):
            return RouteResult("", True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", fake_route_and_run_result)
        with request_cycle_context({}):
            await PRAgentExecutor().execute(_FakeRequestContext("x"), _RecordingEventQueue())

        spy = spy_updater.last
        assert _artifact_text(spy) == "(no output produced)"
        assert spy.completed is True

    @pytest.mark.parametrize("mode", ["shipping", "factory-error", "missing-factory"])
    async def test_task_failure_marks_failed_and_redacts_native_factory_errors(self, monkeypatch, spy_updater, mode):
        error = RuntimeError("kaboom")
        factory = MagicMock(side_effect=error if mode == "factory-error" else None, return_value=None)
        route = AsyncMock(side_effect=error)
        monkeypatch.setattr(executor_mod, "route_and_run_result", route)
        with request_cycle_context({}):
            native = None if mode == "shipping" else NativeRoute(factory)
            await PRAgentExecutor(native=native).execute(_FakeRequestContext("y"), _RecordingEventQueue())

        spy = spy_updater.last
        assert spy.completed is False and route.await_count == int(mode == "shipping")
        assert _artifact_text(spy) == spy.failed_with == ("Error: MOSAICO task failed" if native else "Error: kaboom")

    @pytest.mark.asyncio
    async def test_failed_result_marks_failed_not_completed(self, monkeypatch, spy_updater):
        """ok=False path (Fix C): artifact is added, then failed() — never complete()."""
        async def fake_route_and_run_result(text):
            return RouteResult("boom", ok=False)

        monkeypatch.setattr(executor_mod, "route_and_run_result", fake_route_and_run_result)

        with request_cycle_context({}):
            await PRAgentExecutor().execute(_FakeRequestContext("z"), _RecordingEventQueue())

        spy = spy_updater.last
        assert spy.artifacts, "artifact must be added before failed()"
        assert spy.failed_with is not None
        assert spy.completed is False

    @pytest.mark.asyncio
    async def test_non_vacuity_ok_false_must_not_complete(self, monkeypatch, spy_updater):
        """Non-vacuity guard (Fix C): if ok=False route calls complete() instead of
        failed(), this assertion fails — proving the test catches a Fix C regression."""
        async def bad_url_result(text):
            return RouteResult("SSRF blocked", ok=False)

        monkeypatch.setattr(executor_mod, "route_and_run_result", bad_url_result)

        with request_cycle_context({}):
            await PRAgentExecutor().execute(_FakeRequestContext("z"), _RecordingEventQueue())

        spy = spy_updater.last
        # If Fix C is reverted (complete() called on ok=False), this assertion fails.
        assert spy.completed is False, (
            "ok=False path must call failed(), not complete() — Fix C guard"
        )
        assert spy.failed_with is not None

    @pytest.mark.parametrize("missing", ["task_id", "context_id"])
    @pytest.mark.asyncio
    async def test_missing_a2a_fields_raise_controlled_error(self, monkeypatch, spy_updater, missing):
        """Defense in depth: a RequestContext lacking the A2A 1.0 task_id/context_id
        fields raises a controlled error (logged) before any TaskUpdater is built —
        not an uncaught crash, and never a silent complete()."""
        async def fake_route_and_run_result(text):
            return RouteResult("RENDERED", True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", fake_route_and_run_result)

        ctx = _FakeRequestContext("review this")
        setattr(ctx, missing, None)
        with request_cycle_context({}):
            with pytest.raises(ValueError):
                await PRAgentExecutor().execute(ctx, _RecordingEventQueue())

        # TaskUpdater was never constructed (validation fires first), so no task
        # lifecycle events were emitted.
        assert spy_updater.last is None

    @pytest.mark.asyncio
    async def test_settings_writes_are_request_scoped_under_concurrency(self, monkeypatch, spy_updater):
        """Each execute() gets its own settings deepcopy: two in-flight requests must not
        observe each other's propagate_command_errors, and global_settings stays untouched."""
        seen = {}

        async def fake_route_and_run_result(text):
            settings = get_settings()
            settings.set("CONFIG.PROPAGATE_COMMAND_ERRORS", text == "a")
            await asyncio.sleep(0)  # yield so the two runs interleave between write and read
            seen[text] = (id(settings), settings.config.get("propagate_command_errors"))
            return RouteResult(f"done-{text}", ok=True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", fake_route_and_run_result)
        global_before = global_settings.config.get("propagate_command_errors", None)

        async def run(text):
            with request_cycle_context({}):
                await PRAgentExecutor().execute(_FakeRequestContext(text), _RecordingEventQueue())

        await asyncio.gather(run("a"), run("b"))

        assert seen["a"][1] is True
        assert seen["b"][1] is False, "one request observed another's settings write"
        assert seen["a"][0] != seen["b"][0], "both requests shared one settings object"
        assert global_settings.config.get("propagate_command_errors", None) == global_before
