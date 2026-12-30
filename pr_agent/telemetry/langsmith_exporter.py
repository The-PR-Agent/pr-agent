"""Deliver LangSmith runs as LiteLLM's LangSmith callback did: JSON batches posted to ``{base}/api/v1/runs/batch``."""

from collections.abc import Sequence

from opentelemetry.sdk.trace import ReadableSpan, SpanLimits

from pr_agent.log import get_logger
from pr_agent.telemetry.langfuse_exporter import _HTTPSpanExporter

DEFAULT_BASE_URL = "https://api.smith.langchain.com"
RUN_ATTRIBUTE, SIZE_ATTRIBUTE = "langsmith.run", "langsmith.run.size"
_API = "/api/v1"


class LangSmithRunExporter(_HTTPSpanExporter):
    """Post the runs carried by finished spans to ``{base}/api/v1/runs/batch`` with LiteLLM's ``x-api-key`` headers.

    The tracer owner supplies the queue and the drain; a failed batch is logged by status or type and never retried.
    """

    service = label = "LangSmith"

    def __init__(self, base_url: str, api_key: str, tenant_id: str | None = None, *, timeout: float):
        if not api_key:
            raise ValueError("LangSmith requires an API key")
        for value in (api_key, tenant_id or "-"):
            if not (value.isascii() and value.isprintable()) or any(character.isspace() for character in value):
                raise ValueError("Invalid LangSmith credential")
        self.span_limits = SpanLimits(
            max_attributes=SpanLimits.UNSET, max_span_attributes=SpanLimits.UNSET,
            max_attribute_length=SpanLimits.UNSET, max_span_attribute_length=SpanLimits.UNSET,
        )
        base = self._open(base_url, timeout)
        self._path = f"{base if _API in base else base + _API}/runs/batch"
        self._headers = {"x-api-key": api_key, "Content-Type": "application/json"}
        if tenant_id:
            self._headers["x-tenant-id"] = tenant_id

    def _encode(self, spans: Sequence[ReadableSpan]) -> bytes:
        runs = []
        for span in spans:
            attributes = span.attributes or {}
            run = attributes.get(RUN_ATTRIBUTE)
            # An incomplete carried run, such as one cut by an attribute length limit, is never sent.
            if isinstance(run, str) and len(run) == attributes.get(SIZE_ATTRIBUTE):
                runs.append(run)
            else:
                get_logger().warning("Skipped an incomplete LangSmith run")
        return b'{"post":[' + ",".join(runs).encode() + b"]}" if runs else b""
