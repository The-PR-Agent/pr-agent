"""Verify request flush and shutdown for generic and private telemetry providers."""

import gc
import weakref
from time import monotonic
from unittest.mock import MagicMock, Mock

import pytest
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from pr_agent.telemetry import langfuse_exporter
from pr_agent.telemetry import shutdown as shutdown_module
from pr_agent.telemetry.langfuse_lifecycle import LangfuseTracerOwner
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


class RecordingExporter(InMemorySpanExporter):
    """In-memory exporter that records the shutdown/flush cascade order."""

    def __init__(self, events):
        super().__init__()
        self.events = events

    def export(self, spans):
        self.events.append("export")
        return super().export(spans)

    def shutdown(self):
        self.events.append("exporter_shutdown")
        return super().shutdown()

    def force_flush(self, timeout_millis=30000):
        self.events.append("exporter_flush")
        return super().force_flush(timeout_millis)


def _batched_provider(events):
    """TracerProvider whose batch processor never exports on its own."""
    exporter = RecordingExporter(events)
    provider = TracerProvider(sampler=ALWAYS_ON, shutdown_on_exit=False)
    # Huge schedule delay so nothing exports until a flush/shutdown forces it.
    provider.add_span_processor(BatchSpanProcessor(exporter, schedule_delay_millis=600_000))
    return provider, exporter


def test_shutdown_flushes_pending_spans_then_shuts_down_exporter():
    events = []
    provider, exporter = _batched_provider(events)

    with provider.get_tracer("test").start_as_current_span("pending-span"):
        pass
    assert exporter.get_finished_spans() == (), "span should still be queued, not exported"

    provider_registry.register(provider)
    shutdown_telemetry()

    exported_names = [s.name for s in exporter.get_finished_spans()]
    assert exported_names == ["pending-span"], "queued span must be flushed during shutdown"
    assert "exporter_shutdown" in events, "shutdown must cascade down to the exporter"
    assert events.index("export") < events.index("exporter_shutdown"), \
        "pending spans must be exported before the exporter is torn down"


def test_shutdown_frees_provider_object_graph_memory():
    """After shutdown, dropping our references must actually deallocate the
    provider, processor, and exporter — the registry must not keep shut-down
    providers alive."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    processor = SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)

    with provider.get_tracer("test").start_as_current_span("span-before-shutdown"):
        pass

    provider_ref = weakref.ref(provider)
    processor_ref = weakref.ref(processor)
    exporter_ref = weakref.ref(exporter)

    provider_registry.register(provider)
    shutdown_telemetry()
    assert len(provider_registry) == 0, "shutdown must drop its provider references"

    del provider, processor, exporter
    gc.collect()

    assert provider_ref() is None, "TracerProvider must be deallocated after shutdown"
    assert processor_ref() is None, "span processor must be deallocated after shutdown"
    assert exporter_ref() is None, "exporter (and its buffered spans) must be deallocated"


def test_shutdown_and_flush_are_noops_with_empty_registry():
    """With telemetry disabled nothing was registered, so both lifecycle calls
    must be silent no-ops."""
    assert len(provider_registry) == 0
    shutdown_telemetry()  # must not raise
    flush_telemetry()  # must not raise


def test_shutdown_never_touches_process_global_provider(monkeypatch):
    """The process-global provider may belong to a host application embedding
    pr-agent — the lifecycle calls must not even look at it."""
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
        shutdown_telemetry()  # must not raise

    combined = "\n".join(captured)
    assert "Error shutting down telemetry" in combined
    assert "exporter connection reset" in combined
    assert meter_provider._shutdown is True, \
        "meter must still be shut down when the tracer shutdown fails"


def test_flush_exports_queued_spans_without_shutting_down(monkeypatch):
    """flush_telemetry is the per-request export used by serverless deployments:
    it must push queued spans out but leave the provider fully usable."""
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    events = []
    provider, exporter = _batched_provider(events)
    provider_registry.register(provider)

    with provider.get_tracer("test").start_as_current_span("first-request"):
        pass
    flush_telemetry()

    assert [s.name for s in exporter.get_finished_spans()] == ["first-request"]
    assert "exporter_shutdown" not in events, "flush must not tear anything down"
    assert len(provider_registry) == 1, "flush must keep the provider registered"

    # The provider must still work for the next (warm) invocation.
    with provider.get_tracer("test").start_as_current_span("second-request"):
        pass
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
    """register_shutdown_handler is lru_cache'd: repeated calls must produce a
    single atexit registration, not one per call."""
    registered = []

    class FakeAtexit:
        @staticmethod
        def register(func):
            registered.append(func)
            return func

    monkeypatch.setattr(shutdown_module, "atexit", FakeAtexit)
    register_shutdown_handler.cache_clear()

    register_shutdown_handler()
    register_shutdown_handler()
    register_shutdown_handler()

    assert registered == [shutdown_telemetry], \
        "atexit must receive shutdown_telemetry exactly once despite repeated calls"


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_private_langfuse_owner_closes_once_and_drains_in_isolation(monkeypatch, shutdown_fails):
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "host.secret=private-resource")
    global_provider = trace.get_tracer_provider()
    connection = MagicMock()
    connection.getresponse.return_value.__enter__.return_value.status = 200
    monkeypatch.setattr(langfuse_exporter, "HTTPSConnection", Mock(return_value=connection))
    exporter = langfuse_exporter.LangfuseSpanExporter("sink.invalid", "pk-test", "sk-test", timeout=1)
    owner = LangfuseTracerOwner(exporter)
    real_shutdown = owner._provider.shutdown

    def shutdown():
        real_shutdown()
        if shutdown_fails:
            raise OSError("private shutdown detail")

    close_provider = Mock(side_effect=shutdown)
    monkeypatch.setattr(owner._provider, "shutdown", close_provider)
    with owner.tracer.start_as_current_span("pending"):
        pass
    flush_telemetry()
    assert not connection.request.called
    with capture_loguru(level="WARNING") as logs:
        assert owner.close(monotonic() + 1) is not shutdown_fails
        assert owner.close(monotonic() + 1) is not shutdown_fails
    assert "private shutdown detail" not in "".join(logs)
    assert bool(logs) is shutdown_fails
    with owner.tracer.start_as_current_span("after-close"):
        pass
    close_provider.assert_called_once_with()
    connection.request.assert_called_once()
    payload = ExportTraceServiceRequest.FromString(connection.request.call_args.kwargs["body"])
    assert [span.name for span in payload.resource_spans[0].scope_spans[0].spans] == ["pending"]
    assert "private-resource" not in str(payload)
    assert trace.get_tracer_provider() is global_provider and len(provider_registry) == 0


def test_private_langfuse_owner_handles_daemon_start_failure(monkeypatch):
    exporter = langfuse_exporter.LangfuseSpanExporter("sink.invalid", "pk-test", "sk-test", timeout=1)
    owner = LangfuseTracerOwner(exporter)
    closer = Mock()
    closer.start.side_effect = RuntimeError("private thread detail")
    monkeypatch.setattr("pr_agent.telemetry.langfuse_lifecycle.Thread", Mock(return_value=closer))
    try:
        with capture_loguru(level="WARNING") as logs:
            assert not owner.close(monotonic() + 1)
            assert not owner.close(monotonic() + 1)
        closer.start.assert_called_once()
        assert exporter.export([]) is SpanExportResult.FAILURE
        assert len(logs) == 1 and "private thread detail" not in logs[0]
    finally:
        owner._provider.shutdown()
