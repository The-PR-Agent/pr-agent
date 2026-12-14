import asyncio
import contextlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry import trace
from opentelemetry.baggage import set_baggage
from opentelemetry.context import attach, detach
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.trace import StatusCode

from pr_agent.mosaico import native
from pr_agent.mosaico.observability import AGENT_NAME, langfuse_parent, langfuse_span, parse_observability_metadata
from pr_agent.telemetry import langfuse_exporter, model_attempt
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from tests.unittest._telemetry_helpers import build_in_memory_tracer, capture_loguru

ROOT, SUPER, MARKER = "123e4567-e89b-12d3-a456-426614174000", "00112233-4455-6677-8899-aabbccddeeff", "private-marker"
TRACE, PARENT = int(ROOT.replace("-", ""), 16), 0x8899AABBCCDDEEFF
IDS = {"mosaico-root-task-id": ROOT, "mosaico-super-task-id": SUPER, "mosaico-root-task-name": "root-task"}
SPAN = {"langfuse.observation.type": "span", "langfuse.internal.is_app_root": True, "session.id": "ctx"}
NAME, AS_ROOT = "langfuse.trace.name", "langfuse.internal.as_root"


def _install_fake_langfuse(monkeypatch, *, teardown_failure=False):
    captured = {}

    @contextlib.contextmanager
    def fake_propagate_attributes(*, session_id, trace_name):
        captured.update(session_id=session_id, trace_name=trace_name)
        yield

    @contextlib.contextmanager
    def fake_observation(**kwargs):
        captured.update(kwargs)
        try:
            yield
        finally:
            if teardown_failure:
                raise RuntimeError("span flush failed")

    fake_langfuse = types.ModuleType("langfuse")
    fake_langfuse.get_client = lambda: types.SimpleNamespace(start_as_current_observation=fake_observation)
    fake_langfuse.propagate_attributes = fake_propagate_attributes
    monkeypatch.setitem(sys.modules, "langfuse", fake_langfuse)
    return captured


def _attempt(tracer, parent, environment=None):
    binding = LangfuseBinding(tracer=tracer, environment=environment, record_success=True, record_failure=True,
                              parent_context=parent.context, parent_attributes=parent.attributes)
    with patch("pr_agent.telemetry.langfuse_attempt._content_exportable", return_value=False):
        return binding.model_attempt("openai", "gpt-4o", [{"role": "user", "content": MARKER}])


def _assert_outcome_preserved(context_manager, outcome):
    expected = pytest.raises(type(outcome)) if outcome is not None else contextlib.nullcontext()
    with expected as caught, context_manager:
        if outcome is not None:
            raise outcome
    assert caught is None if outcome is None else caught.value is outcome


@pytest.mark.parametrize(("teardown_failure", "outcome"), [
    (False, ValueError("route failed")), (True, ValueError("route failed")), (False, asyncio.CancelledError()),
    (True, None),
], ids=["body-exception", "body-exception-teardown-fails", "cancellation", "success-teardown-fails"])
def test_langfuse_span_preserves_body_outcome(monkeypatch, teardown_failure, outcome):
    _install_fake_langfuse(monkeypatch, teardown_failure=teardown_failure)
    _assert_outcome_preserved(langfuse_span({"mosaico-root-task-id": "root"}, "ctx"), outcome)


def test_w3c_transform_locked(monkeypatch):
    """Lock the W3C transform (spec §observability lines 47-51) with a fake ``langfuse`` module: de-hyphenated
    root-task-id -> 32-hex trace-id, last 16 hex of super-task-id -> parent-id, A2A context id -> session id."""
    captured = _install_fake_langfuse(monkeypatch)
    ran = {"v": False}
    with langfuse_span(parse_observability_metadata(IDS), "ctx-id-42"):
        ran["v"] = True

    assert ran["v"] is True
    assert captured["trace_context"] == {
        "trace_id": "123e4567e89b12d3a456426614174000", "parent_span_id": "8899aabbccddeeff",
    }
    assert captured["session_id"] == "ctx-id-42"
    assert captured["trace_name"] == "root-task"


@pytest.fixture
def foreign_baggage():
    token = attach(set_baggage("foreign", "state"))
    yield
    detach(token)


@pytest.mark.usefixtures("foreign_baggage")
@pytest.mark.parametrize("ambient", [False, True], ids=["isolated", "ambient"])
@pytest.mark.parametrize(("meta", "parent_id", "attributes"), [
    (IDS, PARENT, SPAN | {AS_ROOT: True, NAME: "root-task"}),
    ({"mosaico-root-task-id": ROOT.upper()}, "synthetic", SPAN | {AS_ROOT: True}),
    ({"mosaico-super-task-id": SUPER}, None, SPAN),
    ({"mosaico-root-task-name": "task"}, None, SPAN | {NAME: "task"}),
    ({"mosaico-root-task-id": "broken", "mosaico-root-task-name": ""}, None, SPAN | {NAME: ""}),
    ({"mosaico-root-task-name": "é" * 201}, None, SPAN),
    ({"mosaico-root-task-name": "é" * 200}, None, SPAN | {NAME: "é" * 200}),
    ({}, None, None),
], ids=["full", "trace-only", "parent-only", "name-only", "invalid-and-name", "long-name", "short-non-ascii", "empty"])
def test_parent_matches_root_context_matrix(meta, parent_id, attributes, ambient):
    tracer, exporter = build_in_memory_tracer()
    with (tracer.start_as_current_span("ambient") if ambient else contextlib.nullcontext()) as prior:
        with langfuse_parent(tracer, meta, "ctx", environment="staging") as parent:
            assert trace.get_current_span() is (prior or trace.INVALID_SPAN)
            if parent:
                with _attempt(tracer, parent, environment="staging"):
                    pass
    spans = {span.name: span for span in exporter.get_finished_spans()}
    ambient_span = spans.pop("ambient", None)
    assert not (ambient_span and ambient_span.attributes)
    if attributes is None:
        assert parent is None and not spans
        return
    root, child = spans[AGENT_NAME], spans["litellm_request"]
    assert dict(root.attributes) == attributes | {"langfuse.environment": "staging"}
    assert child.attributes["langfuse.environment"] == "staging"
    keys = (NAME, "session.id")
    assert dict(parent.attributes) == {key: attributes[key] for key in keys if key in attributes}
    assert {key: child.attributes[key] for key in keys if key in child.attributes} == dict(parent.attributes)
    assert child.parent == root.context and child.context.trace_id == root.context.trace_id and len(parent.context) == 1
    assert (root.context.trace_id == TRACE) == (AS_ROOT in attributes)
    assert ambient_span is None or root.context.trace_id != ambient_span.context.trace_id
    if parent_id is None:
        assert root.parent is None
    else:
        assert root.parent.span_id and root.parent.trace_flags.sampled and not root.parent.is_remote
        assert parent_id == "synthetic" or root.parent.span_id == parent_id


@pytest.mark.parametrize("outcome", [None, ValueError(MARKER), asyncio.CancelledError(MARKER)],
                         ids=["result", "failure", "cancel"])
def test_parent_preserves_outcome_without_private_detail(outcome):
    tracer, exporter = build_in_memory_tracer()
    _assert_outcome_preserved(langfuse_parent(tracer, IDS, "ctx"), outcome)
    (root,) = exporter.get_finished_spans()
    assert MARKER not in root.to_json() and not root.events and root.status.description is None
    assert root.status.status_code is (StatusCode.ERROR if isinstance(outcome, Exception) else StatusCode.UNSET)


@pytest.mark.parametrize("failing", ["start_span", "end"])
def test_parent_infrastructure_failure_logs_type_only(failing):
    tracer = MagicMock()
    broken = tracer.start_span if failing == "start_span" else tracer.start_span.return_value.end
    broken.side_effect = RuntimeError(MARKER)
    with capture_loguru() as logs, langfuse_parent(tracer, IDS, "ctx") as parent:
        pass
    assert (parent is None) == (failing == "start_span")
    assert "RuntimeError" in "".join(logs) and MARKER not in "".join(logs)


async def test_native_route_drains_parent_and_child_through_the_private_app_owner(monkeypatch):
    global_provider = trace.get_tracer_provider()
    connection = MagicMock()
    connection.getresponse.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(langfuse_exporter, "HTTPSConnection", MagicMock(return_value=connection))
    exporter = langfuse_exporter.LangfuseSpanExporter("sink.invalid", "pk-test", "sk-test", timeout=1)
    monkeypatch.setattr(langfuse_exporter.LangfuseSpanExporter, "from_host_environment", lambda *_a, **_kw: exporter)
    monkeypatch.setattr(native, "global_settings", {"LITELLM.SUCCESS_CALLBACK": ["langfuse_otel"]})
    monkeypatch.setattr(model_attempt, "message_logging_disabled", lambda: True)
    route = native.NativeRoute(lambda tracing: tracing)
    with capture_loguru() as logs:
        async with route.lifespan(None):
            messages = [{"role": "user", "content": MARKER}]
            with route.task(IDS, "ctx") as binding, binding.model_attempt("openai", "gpt-4o", messages):
                pass
            connection.request.assert_not_called()
    with route.task(IDS, "ctx") as tracing:
        assert tracing is None
    payload = ExportTraceServiceRequest.FromString(connection.request.call_args.kwargs["body"])
    spans = {span.name: span for scope in payload.resource_spans for s in scope.scope_spans for span in s.spans}
    assert len(spans) == 2 and spans["litellm_request"].parent_span_id == spans[AGENT_NAME].span_id
    assert spans[AGENT_NAME].trace_id == TRACE.to_bytes(16, "big") and MARKER not in str(payload)
    assert connection.request.call_count == 1 and trace.get_tracer_provider() is global_provider
    assert "did not finish draining" not in "".join(logs)
