"""Own the private tracer and terminal drain for one Langfuse or LangSmith exporter."""

from threading import Lock, Thread
from time import monotonic

from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from pr_agent.log import get_logger
from pr_agent.telemetry.langfuse_exporter import _HTTPSpanExporter


class LangfuseTracerOwner:
    """Give the host a private tracer and a single bounded close."""

    def __init__(self, exporter: _HTTPSpanExporter):
        self._exporter, self._service = exporter, exporter.service
        meter_provider = NoOpMeterProvider()
        self._provider = TracerProvider(
            resource=Resource({"service.name": "pr_agent"}), sampler=ALWAYS_ON,
            shutdown_on_exit=False, meter_provider=meter_provider, span_limits=getattr(exporter, "span_limits", None),
        )
        self._provider.add_span_processor(BatchSpanProcessor(
            exporter, max_queue_size=2048, schedule_delay_millis=5000, max_export_batch_size=512,
            export_timeout_millis=30000, meter_provider=meter_provider,
        ))
        self.tracer = self._provider.get_tracer("pr_agent.langfuse")
        self._lock = Lock()
        self._deadline: float | None = None
        self._closer: Thread | None = None
        self._completed_at: float | None = None

    def close(self, deadline: float) -> bool:
        """Return whether SDK shutdown finished by the first close's deadline."""
        with self._lock:
            if self._deadline is None:
                self._deadline = deadline
                self._exporter.stop_after(deadline)
                closer = Thread(target=self._shutdown, name=f"pr-agent-{self._service.lower()}-close", daemon=True)
                try:
                    closer.start()
                except RuntimeError as exc:
                    self._exporter.shutdown()
                    get_logger().warning(f"Failed to start {self._service} tracer shutdown: {type(exc).__name__}")
                else:
                    self._closer = closer
            deadline, closer = self._deadline, self._closer
        if closer is None:
            return False
        closer.join(max(0.0, deadline - monotonic()))
        return self._completed_at is not None and self._completed_at <= deadline

    def _shutdown(self) -> None:
        try:
            self._provider.shutdown()
        except Exception as exc:
            self._exporter.shutdown()
            get_logger().warning(f"Failed to shut down the {self._service} tracer: {type(exc).__name__}")
        else:
            self._completed_at = monotonic()
