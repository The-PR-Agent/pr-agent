"""Own the private tracer and terminal drain for one Langfuse or LangSmith exporter."""

import asyncio
from collections.abc import Sequence
from concurrent.futures import Future, wait
from contextlib import suppress
from functools import partial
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
        self._completed_at: float | None = None
        self._finished: Future[None] = Future()

    def begin_close(self, deadline: float) -> Future[None]:
        """Start the one close on its daemon thread without waiting; the future resolves when it ends."""
        with self._lock:
            if self._deadline is None:
                self._deadline = deadline
                self._exporter.stop_after(deadline)
                try:
                    Thread(target=self._shutdown, name=f"pr-agent-{self._service.lower()}-close", daemon=True).start()
                except RuntimeError as exc:
                    self._exporter.shutdown()
                    get_logger().warning(f"Failed to start {self._service} tracer shutdown: {type(exc).__name__}")
                    self._finished.set_result(None)
        return self._finished

    def close(self, deadline: float) -> bool:
        """Return whether SDK shutdown finished by the first close's deadline."""
        wait([self.begin_close(deadline)], max(0.0, self._deadline - monotonic()))
        return self.finished_in_time

    @property
    def finished_in_time(self) -> bool:
        return self._completed_at is not None and self._completed_at <= self._deadline

    def _shutdown(self) -> None:
        try:
            self._provider.shutdown()
        except Exception as exc:
            self._exporter.shutdown()
            get_logger().warning(f"Failed to shut down the {self._service} tracer: {type(exc).__name__}")
        else:
            self._completed_at = monotonic()
        finally:
            self._finished.set_result(None)


def _resolve(loop: asyncio.AbstractEventLoop, waiter: asyncio.Future, _finished: Future) -> None:
    with suppress(RuntimeError):  # the loop may have closed once the deadline passed
        loop.call_soon_threadsafe(waiter.set_result, None)


async def wait_pending(pending: dict[asyncio.Future, float]) -> None:
    """Wait on the loop until each future is done or its own time passes. A cancellation arriving meanwhile is
    deferred to that point, then raised. A spent budget returns at once."""
    cancelled = None
    while pending:
        now = monotonic()
        pending = {waiter: until for waiter, until in pending.items() if not waiter.done() and until > now}
        if not pending:
            break
        try:
            await asyncio.wait(pending, timeout=min(pending.values()) - now)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled


async def drain_owners(owners: Sequence[LangfuseTracerOwner], deadline: float) -> None:
    """Close every owner on its own thread and wait on the loop until all end or the deadline passes.

    A cancellation arriving meanwhile is deferred to that point, then raised. A spent budget returns at once.
    """
    loop, pending = asyncio.get_running_loop(), {}
    for owner in owners:
        finished = owner.begin_close(deadline)
        until = min(deadline, owner._deadline)  # begin_close preserves the first caller's deadline.
        if not finished.done() and until > monotonic():
            waiter = loop.create_future()
            finished.add_done_callback(partial(_resolve, loop, waiter))
            pending[waiter] = until
    await wait_pending(pending)
