"""Export OTLP spans to a host-configured Langfuse destination."""

import base64
import math
import ssl
from collections.abc import Mapping, Sequence
from functools import partial
from http.client import HTTP_PORT, HTTPS_PORT, HTTPConnection, HTTPSConnection
from time import monotonic
from typing import Self
from urllib.parse import urlsplit

import certifi
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from pr_agent.log import get_logger


class _HTTPSpanExporter(SpanExporter):
    """Send each prepared batch directly to its configured destination."""

    def _encode(self, spans: Sequence[ReadableSpan]) -> bytes:
        raise NotImplementedError

    def _open(self, host: str, timeout: float) -> str:
        """Validate the destination, bind its connection and return the path it is mounted at."""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"{self.label} requires a positive finite timeout")
        try:
            url = urlsplit(host if "://" in host else f"https://{host}")
            port = url.port
        except ValueError:
            raise ValueError(f"Invalid {self.label} host") from None
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or any(character.isspace() for character in host)
        ):
            raise ValueError(f"Invalid {self.label} host")

        # Use the bundled trust store and keep the destination independent of proxy or auth environment.
        if url.scheme == "https":
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            context.load_verify_locations(cafile=certifi.where())
            self._connect = partial(
                HTTPSConnection, url.hostname, HTTPS_PORT if port is None else port, timeout=timeout, context=context
            )
        else:
            self._connect = partial(HTTPConnection, url.hostname, HTTP_PORT if port is None else port, timeout=timeout)
        self._closed = False
        self._shutdown_deadline = math.inf
        return url.path.rstrip("/")

    def stop_after(self, deadline: float) -> None:
        """Stop new sends when the host's monotonic drain deadline elapses."""
        self._shutdown_deadline = min(self._shutdown_deadline, deadline)

    def _can_export(self) -> bool:
        return not self._closed and monotonic() < self._shutdown_deadline

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not self._can_export():
            return SpanExportResult.FAILURE
        if not spans:
            return SpanExportResult.SUCCESS

        try:
            payload = self._encode(spans)
            if not payload:
                return SpanExportResult.SUCCESS
            if not self._can_export():
                return SpanExportResult.FAILURE
            connection = self._connect()
            try:
                connection.set_debuglevel(0)
                connection.connect()
                # DNS or TLS may have completed after the host's drain deadline.
                if not self._can_export():
                    return SpanExportResult.FAILURE
                connection.request("POST", self._path, body=payload, headers=self._headers)
                with connection.getresponse() as response:
                    status = response.status
            finally:
                connection.close()
        except Exception as error:
            get_logger().warning(f"{self.label} export failed ({type(error).__name__})")
            return SpanExportResult.FAILURE

        if 200 <= status < 300:
            return SpanExportResult.SUCCESS
        get_logger().warning(f"{self.label} export failed (HTTP {status})")
        return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # The span processor owns the queue.
        return True

    def shutdown(self) -> None:
        self._closed = True


class LangfuseSpanExporter(_HTTPSpanExporter):
    """Export OTLP spans using the host's Langfuse project credentials."""

    service, label = "Langfuse", "Langfuse OTLP"

    @classmethod
    def from_host_environment(cls, environment: Mapping[str, str], *, timeout: float) -> Self | None:
        """Capture the trusted MOSAICO Langfuse configuration supplied by the host."""
        public_key, secret_key = environment.get("LANGFUSE_PUBLIC_KEY"), environment.get("LANGFUSE_SECRET_KEY")
        if not (public_key and secret_key):
            return None
        host = environment.get("LANGFUSE_OTEL_HOST") or environment.get("LANGFUSE_HOST")
        host = host or "https://us.cloud.langfuse.com"
        return cls(host, public_key, secret_key, timeout=timeout)

    def __init__(self, host: str, public_key: str, secret_key: str, *, timeout: float):
        if not (public_key and secret_key):
            raise ValueError("Langfuse OTLP requires both project keys")
        self._path = f"{self._open(host, timeout)}/api/public/otel/v1/traces"
        auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
        self._headers = {
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-protobuf",
            "x-langfuse-ingestion-version": "4",
        }

    def _encode(self, spans: Sequence[ReadableSpan]) -> bytes:
        return encode_spans(spans).SerializeToString()
