"""Tests for the standardized ExporterType constants and exporter creation.

Exporter type strings are defined once in pr_agent.telemetry.types.ExporterType
and referenced by config.py (validation), tracer.py (span exporter selection),
and meter.py (metric exporter selection). Tracer and meter must agree: an
unknown exporter type creates NO exporter for either (previously the meter
silently fell back to the console exporter).
"""

import sys
from unittest import mock

import pytest
from opentelemetry.metrics import NoOpMeter
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SpanExportResult
from opentelemetry.trace import NoOpTracer

from pr_agent.telemetry import langfuse_exporter
from pr_agent.telemetry import meter as meter_module
from pr_agent.telemetry import tracer as tracer_module
from pr_agent.telemetry.config import VALID_EXPORTER_TYPES
from pr_agent.telemetry.meter import _create_metric_exporter
from pr_agent.telemetry.registry import provider_registry
from pr_agent.telemetry.tracer import _create_exporter
from pr_agent.telemetry.types import ExporterType
from tests.unittest._telemetry_helpers import (
    build_in_memory_tracer,
    capture_loguru,
    clear_telemetry_caches,
    make_config,
)


@pytest.fixture(autouse=True)
def _reset_telemetry():
    clear_telemetry_caches()
    yield
    clear_telemetry_caches()


def test_exporter_type_constants_match_the_configured_values():
    values = (ExporterType.CONSOLE, ExporterType.OTLP, ExporterType.PROMETHEUS, ExporterType.NONE)
    assert values == ("console", "otlp", "prometheus", "none")
    assert VALID_EXPORTER_TYPES == set(values)


@pytest.mark.parametrize(("module", "getter", "expected_type"), [
    (tracer_module, tracer_module.get_tracer, NoOpTracer),
    (meter_module, meter_module.get_meter, NoOpMeter),
])
def test_disabled_telemetry_uses_noop_and_leaves_registry_empty(monkeypatch, module, getter, expected_type):
    monkeypatch.setattr(module, "get_otel_config", lambda: make_config(is_enabled=False))
    assert isinstance(getter(), expected_type)
    assert len(provider_registry) == 0


@pytest.mark.parametrize(("create", "console_class"), [
    (_create_exporter, ConsoleSpanExporter), (_create_metric_exporter, ConsoleMetricExporter),
])
def test_console_exporter(create, console_class):
    assert isinstance(create(make_config(exporter_type=ExporterType.CONSOLE)), console_class)


@pytest.mark.parametrize("create", [_create_exporter, _create_metric_exporter])
@pytest.mark.parametrize("exporter_type", [ExporterType.NONE, "bogus"])
def test_disabled_or_unknown_exporter_returns_none(create, exporter_type):
    assert create(make_config(exporter_type=exporter_type)) is None


def test_span_exporter_prometheus_is_none():
    """The prometheus exporter is metrics-only: spans are silently dropped."""
    with capture_loguru(level="WARNING") as captured:
        exporter = _create_exporter(make_config(exporter_type=ExporterType.PROMETHEUS))

    assert exporter is None
    assert "metrics only" in "\n".join(captured)


def test_metric_exporter_prometheus():
    from pr_agent.telemetry.prometheus import PrometheusMetricExporter

    exporter = _create_metric_exporter(make_config(exporter_type=ExporterType.PROMETHEUS))
    assert isinstance(exporter, PrometheusMetricExporter)


@pytest.mark.parametrize(("create", "signal", "cls"), [
    (_create_exporter, "traces", "trace_exporter.OTLPSpanExporter"),
    (_create_metric_exporter, "metrics", "metric_exporter.OTLPMetricExporter"),
])
@pytest.mark.parametrize(("base", "headers", "scoped"), [
    ("http://collector:4318", {"x-team": "k"}, False),
    ("http://collector:4318/", None, False),
    ("http://collector:4318", None, True),
    (None, None, False),
])
def test_otlp_http_exporter_kwargs(create, signal, cls, base, headers, scoped):
    endpoint = f"{base}/v1/{signal}" if scoped else base
    config = make_config(exporter_type=ExporterType.OTLP, otlp_endpoint=endpoint, otlp_headers=headers)
    with mock.patch(f"opentelemetry.exporter.otlp.proto.http.{cls}") as otlp_cls:
        exporter = create(config)
    expected = {"timeout": 3}
    if base is not None:
        expected["endpoint"] = f"{base.rstrip('/')}/v1/{signal}"
    if headers:
        expected["headers"] = headers
    otlp_cls.assert_called_once_with(**expected)
    assert exporter is otlp_cls.return_value


@pytest.mark.parametrize("create,module,cls", [
    (_create_exporter, "opentelemetry.exporter.otlp.proto.grpc.trace_exporter", "OTLPSpanExporter"),
    (_create_metric_exporter, "opentelemetry.exporter.otlp.proto.grpc.metric_exporter", "OTLPMetricExporter"),
])
def test_otlp_grpc_protocol_uses_grpc_exporter_with_verbatim_endpoint(monkeypatch, create, module, cls):
    """gRPC takes the base endpoint as-is — no /v1/<signal> path is appended.

    The gRPC exporter is an optional extra and may genuinely be absent from the
    test environment, so a fake module is injected rather than patching the
    real one."""
    otlp_cls = mock.Mock()
    monkeypatch.setitem(sys.modules, module, mock.Mock(**{cls: otlp_cls}))

    exporter = create(make_config(
        exporter_type=ExporterType.OTLP, otlp_endpoint="http://collector:4317", otlp_protocol="grpc"))

    otlp_cls.assert_called_once_with(timeout=3, endpoint="http://collector:4317")
    assert exporter is otlp_cls.return_value


@pytest.mark.parametrize("create,module,package,protocol", [
    # The default http exporter and the optional grpc one must both degrade the
    # same way: a warning naming the missing package, never a broken import.
    (_create_exporter, "opentelemetry.exporter.otlp.proto.http.trace_exporter",
     "opentelemetry-exporter-otlp-proto-http", "http"),
    (_create_metric_exporter, "opentelemetry.exporter.otlp.proto.http.metric_exporter",
     "opentelemetry-exporter-otlp-proto-http", "http"),
    (_create_exporter, "opentelemetry.exporter.otlp.proto.grpc.trace_exporter",
     "pr-agent[otel-grpc]", "grpc"),
    (_create_metric_exporter, "opentelemetry.exporter.otlp.proto.grpc.metric_exporter",
     "pr-agent[otel-grpc]", "grpc"),
])
def test_otlp_missing_exporter_package_degrades_with_warning(monkeypatch, create, module, package, protocol):
    """An environment without the configured exporter package must lose OTLP
    export (with a warning naming what to install), never the ability to import
    or run pr-agent. A None sys.modules entry makes the lazy import raise
    ImportError."""
    monkeypatch.setitem(sys.modules, module, None)

    with capture_loguru(level="WARNING") as captured:
        exporter = create(make_config(
            exporter_type=ExporterType.OTLP, otlp_endpoint="http://collector:4318",
            otlp_protocol=protocol))

    assert exporter is None
    assert package in "\n".join(captured)


def test_get_tracer_lru_cache_identity(monkeypatch):
    """The tracer object is cached; repeated calls must not build new providers."""
    monkeypatch.setattr(tracer_module, "get_otel_config", lambda: make_config(is_enabled=False))
    tracer_module.get_tracer.cache_clear()

    assert tracer_module.get_tracer() is tracer_module.get_tracer()


@pytest.mark.parametrize(("base", "override", "expected_host", "prefix"), [
    ("", "callback.invalid/prefix/", "callback.invalid", "/prefix"), ("root.invalid", "", "root.invalid", ""),
    ("root.invalid", "callback.invalid", "callback.invalid", ""), ("", "", "us.cloud.langfuse.com", ""),
])
def test_private_langfuse_exporter_targets_only_its_host(monkeypatch, base, override, expected_host, prefix):
    host = {"LANGFUSE_HOST": base, "LANGFUSE_BASE_URL": "https://sdk.invalid", "LANGFUSE_OTEL_HOST": override,
            "LANGFUSE_PUBLIC_KEY": "pk-fixture", "LANGFUSE_SECRET_KEY": "sk-fixture"}
    create = langfuse_exporter.LangfuseSpanExporter.from_host_environment
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        assert create(host | {key: ""}, timeout=3) is None
    transport = mock.MagicMock()
    tls = mock.Mock(return_value=transport)
    monkeypatch.setattr(langfuse_exporter, "HTTPSConnection", tls)
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.invalid")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-generic=unrelated")
    exporter = create(host, timeout=3)
    assert exporter.force_flush()
    host["LANGFUSE_OTEL_HOST"] = "late-change.invalid"
    tracer, buffer = build_in_memory_tracer()
    with tracer.start_as_current_span("example"):
        pass
    response = transport.getresponse.return_value.__enter__.return_value
    response.status = 200
    assert exporter.export(buffer.get_finished_spans()) is SpanExportResult.SUCCESS
    assert tls.call_args.args == (expected_host, 443) and tls.call_args.kwargs["timeout"] == 3
    args, kwargs = transport.request.call_args
    assert args == ("POST", f"{prefix}/api/public/otel/v1/traces")
    assert kwargs["headers"] == {"Authorization": "Basic cGstZml4dHVyZTpzay1maXh0dXJl",
                                 "Content-Type": "application/x-protobuf", "x-langfuse-ingestion-version": "4"}
    payload = ExportTraceServiceRequest.FromString(kwargs["body"])
    assert payload.resource_spans[0].scope_spans[0].spans[0].name == "example"
    with capture_loguru(level="WARNING") as logs:
        response.status, response.reason = 307, "sk-fixture"
        assert exporter.export(buffer.get_finished_spans()) is SpanExportResult.FAILURE
        transport.getresponse.side_effect = OSError("sk-fixture")
        assert exporter.export(buffer.get_finished_spans()) is SpanExportResult.FAILURE
    exporter.shutdown()
    assert exporter.export(buffer.get_finished_spans()) is SpanExportResult.FAILURE
    assert tls.call_count == transport.request.call_count == transport.close.call_count == 3
    assert "sk-fixture" not in "".join(logs) + repr(exporter)
