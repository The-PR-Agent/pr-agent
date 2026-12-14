"""Verify request flush and shutdown for generic and private telemetry providers."""

import asyncio
import gc
import json
import weakref
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from pr_agent.telemetry import langfuse_exporter, langsmith_attempt
from pr_agent.telemetry import shutdown as shutdown_module
from pr_agent.telemetry.attempt_tracing import TracingGroup
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from pr_agent.telemetry.langfuse_lifecycle import LangfuseTracerOwner, drain_owners
from pr_agent.telemetry.langsmith_exporter import LangSmithRunExporter
from pr_agent.telemetry.registry import provider_registry
from pr_agent.telemetry.shutdown import (
    flush_telemetry,
    register_shutdown_handler,
    shutdown_telemetry,
)
from tests.unittest._telemetry_helpers import capture_loguru, clear_telemetry_caches, make_config


@pytest.fixture(autouse=True)
def _reset_telemetry():
    clear_telemetry_caches()
    yield
    clear_telemetry_caches()


def _batched_provider():
    exporter = Mock(wraps=InMemorySpanExporter())
    provider = TracerProvider(sampler=ALWAYS_ON, shutdown_on_exit=False)
    # Keep spans queued until a flush or shutdown.
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=600_000))
    return provider, exporter


def test_shutdown_flushes_pending_spans_then_shuts_down_exporter():
    provider, exporter = _batched_provider()

    provider.get_tracer("test").start_span("pending-span").end()
    assert exporter.get_finished_spans() == (), "span should still be queued, not exported"

    provider_registry.register(provider)
    shutdown_telemetry()

    assert [s.name for s in exporter.get_finished_spans()] == ["pending-span"]
    calls = [call[0] for call in exporter.method_calls]
    assert calls.index("export") < calls.index("shutdown"), "export must precede shutdown"


def test_shutdown_frees_provider_object_graph_memory():
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    processor = SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)

    provider.get_tracer("test").start_span("span-before-shutdown").end()
    refs = [weakref.ref(obj) for obj in (provider, processor, exporter)]

    provider_registry.register(provider)
    shutdown_telemetry()
    assert len(provider_registry) == 0, "shutdown must drop its provider references"
    del provider, processor, exporter
    gc.collect()
    assert [ref() for ref in refs] == [None, None, None], "provider, processor and exporter must be deallocated"


def test_shutdown_and_flush_are_noops_with_empty_registry():
    assert len(provider_registry) == 0
    shutdown_telemetry()  # must not raise
    flush_telemetry()  # must not raise


def test_shutdown_never_touches_process_global_provider(monkeypatch):
    def _forbidden():
        raise AssertionError("telemetry lifecycle must not access the global TracerProvider")

    monkeypatch.setattr(trace, "get_tracer_provider", _forbidden)

    provider = TracerProvider(shutdown_on_exit=False)
    provider_registry.register(provider)

    flush_telemetry()  # must not raise (would raise AssertionError if it peeked)
    shutdown_telemetry()


def test_shutdown_swallows_exception_and_still_shuts_down_other_provider():
    meter_provider = MeterProvider()
    provider_registry.register(Mock(shutdown=Mock(side_effect=RuntimeError("exporter connection reset"))))
    provider_registry.register(meter_provider)

    with capture_loguru(level="WARNING") as captured:
        shutdown_telemetry()
    assert all(text in "\n".join(captured) for text in ("Error shutting down telemetry", "exporter connection reset"))
    assert meter_provider._shutdown is True


def test_flush_exports_queued_spans_without_shutting_down(monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    provider, exporter = _batched_provider()
    provider_registry.register(provider)

    provider.get_tracer("test").start_span("first-request").end()
    flush_telemetry()

    assert [s.name for s in exporter.get_finished_spans()] == ["first-request"]
    exporter.shutdown.assert_not_called()
    assert len(provider_registry) == 1, "flush must keep the provider registered"

    # The provider must still work for the next (warm) invocation.
    provider.get_tracer("test").start_span("second-request").end()
    flush_telemetry()
    assert [s.name for s in exporter.get_finished_spans()] == ["first-request", "second-request"]


def test_flush_swallows_errors_and_flushes_remaining_provider():
    provider_registry.register(Mock(force_flush=Mock(side_effect=RuntimeError("collector unreachable"))))
    provider = Mock()
    provider_registry.register(provider)
    with capture_loguru(level="WARNING") as captured:
        flush_telemetry()
    assert "Error flushing telemetry" in "\n".join(captured)
    provider.force_flush.assert_called_once()


@pytest.mark.parametrize("invalid_config", [False, True])
def test_flush_deadline_follows_otel_configuration(monkeypatch, invalid_config):
    config = Mock(return_value=make_config(otlp_timeout=10),
                  side_effect=ValueError("Invalid OTEL.EXPORTER_TYPE 'bogus'") if invalid_config else None)
    monkeypatch.setattr(shutdown_module, "get_otel_config", config)
    provider = Mock()
    provider_registry.register(provider)

    flush_telemetry()
    provider.force_flush.assert_called_once_with(3000 if invalid_config else 10_000)
    if not invalid_config:
        flush_telemetry(timeout_millis=500)
        assert provider.force_flush.call_args.args == (500,)


def test_register_shutdown_handler_registers_atexit_exactly_once(monkeypatch):
    atexit = Mock()
    monkeypatch.setattr(shutdown_module, "atexit", atexit)
    register_shutdown_handler.cache_clear()
    for _ in range(3):
        register_shutdown_handler()
    atexit.register.assert_called_once_with(shutdown_telemetry)


@pytest.mark.parametrize("shutdown_fails", [False, True])
@pytest.mark.parametrize("smith", [False, True])
async def test_private_tracer_owner_closes_once_and_drains_in_isolation(monkeypatch, shutdown_fails, smith):
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "host.secret=private-resource")
    global_provider = trace.get_tracer_provider()
    connection = MagicMock()
    connection.getresponse.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(langfuse_exporter, "HTTPSConnection", Mock(return_value=connection))
    if smith:
        host = {"LANGSMITH_BASE_URL": "https://sink.invalid/relay", "LANGSMITH_API_KEY": "fixture-key",
                "LANGSMITH_TENANT_ID": "fixture-tenant", "LANGSMITH_PROJECT": "fixture-project"}
        selection = {"LITELLM.SUCCESS_CALLBACK": ["langsmith"]}
        assert not hasattr(LangSmithRunExporter, "from_host_environment")
        open_tracing = langsmith_attempt.open_langsmith_tracing
        assert open_tracing(host, {}, timeout=1) is None
        assert open_tracing(host | {"LANGSMITH_SAMPLING_RATE": "0"}, selection, timeout=1) is None
        monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT", "100")
        monkeypatch.setattr(langsmith_attempt, "_content_exportable", Mock(side_effect=[True, False]))
        owner, binding = langsmith_attempt.open_langsmith_tracing(host, selection, timeout=1)
    else:
        exporter = langfuse_exporter.LangfuseSpanExporter("sink.invalid", "pk-test", "sk-test", timeout=1)
        owner = LangfuseTracerOwner(exporter)
    real_shutdown = owner._provider.shutdown

    def shutdown():
        real_shutdown()
        if shutdown_fails:
            raise OSError("private shutdown detail")

    close_provider = Mock(side_effect=shutdown)
    monkeypatch.setattr(owner._provider, "shutdown", close_provider)
    if smith:
        tracer = Mock()
        group = TracingGroup(binding, LangfuseBinding(tracer=tracer, environment=None, record_success=True,
                                                     record_failure=False)).labelled("review", ["github"])
        with group.model_attempt("openai", "gpt-6.1-sol", [{"role": "user", "content": "private-content"}]) as attempt:
            attempt.response = SimpleNamespace(text="private-answer", usage_metadata={}, response_metadata={})
            attempt.cost_usd = 0.01
        tracer.start_span.assert_called_once()
        assert tracer.start_span.call_args.kwargs["attributes"]["llm.cost.total"] == 0.01
    else:
        owner.tracer.start_span("pending").end()
    flush_telemetry()
    assert not connection.request.called
    with capture_loguru(level="WARNING") as logs:
        assert owner.close(monotonic() + 1) is not shutdown_fails
        await drain_owners([owner], monotonic() + 1)
        assert owner.finished_in_time is not shutdown_fails
    assert "private shutdown detail" not in "".join(logs)
    assert bool(logs) is shutdown_fails
    owner.tracer.start_span("after-close").end()
    close_provider.assert_called_once_with()
    connection.request.assert_called_once()
    args, kwargs = connection.request.call_args
    if smith:
        assert args == ("POST", "/relay/api/v1/runs/batch")
        assert kwargs["headers"] == {"x-api-key": "fixture-key", "x-tenant-id": "fixture-tenant",
                                     "Content-Type": "application/json"}
        (run,) = json.loads(kwargs["body"])["post"]
        assert (run["session_name"], run["name"], run["tags"]) == ("fixture-project", "review", ["github"])
        assert b"private-" not in kwargs["body"]
        assert run["outputs"]["usage_metadata"]["total_cost"] == 0.01
    else:
        payload = ExportTraceServiceRequest.FromString(kwargs["body"])
        assert [span.name for span in payload.resource_spans[0].scope_spans[0].spans] == ["pending"]
        assert "private-resource" not in str(payload)
    assert trace.get_tracer_provider() is global_provider and len(provider_registry) == 0


async def test_private_langfuse_owner_handles_daemon_start_failure(monkeypatch):
    exporter = langfuse_exporter.LangfuseSpanExporter("sink.invalid", "pk-test", "sk-test", timeout=1)
    owner = LangfuseTracerOwner(exporter)
    closer = Mock()
    closer.start.side_effect = RuntimeError("private thread detail")
    monkeypatch.setattr("pr_agent.telemetry.langfuse_lifecycle.Thread", Mock(return_value=closer))
    try:
        with capture_loguru(level="WARNING") as logs:
            assert not owner.close(monotonic() + 1)
            await drain_owners([owner], monotonic() + 1)
        closer.start.assert_called_once()
        assert exporter.export([]) is SpanExportResult.FAILURE
        assert len(logs) == 1 and "private thread detail" not in logs[0]
    finally:
        owner._provider.shutdown()


async def test_owner_drain_stays_within_the_first_deadline_and_defers_repeated_cancellation(monkeypatch):
    owners = []
    for seconds in (0.1, 1.5):
        owners.append(LangfuseTracerOwner(langfuse_exporter.LangfuseSpanExporter("s.invalid", "pk", "sk", timeout=1)))
        provider = owners[-1]._provider
        provider.shutdown = lambda real=provider.shutdown, delay=seconds: (sleep(delay), real())
    executor = Mock(side_effect=AssertionError("The drain must not use the default executor"))
    monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", executor)
    started = monotonic()
    finishing = owners[-1].begin_close(started + 0.5)
    drain = asyncio.create_task(drain_owners(owners, started + 2))
    for _ in range(3):
        await asyncio.sleep(0.02)
        drain.cancel()
    with pytest.raises(asyncio.CancelledError):
        await drain
    assert 0.4 < monotonic() - started < 1 and [owner.finished_in_time for owner in owners] == [True, False]
    executor.assert_not_called()
    await asyncio.wrap_future(finishing)
