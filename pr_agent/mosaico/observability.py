"""MOSAICO observability helpers: parse the observability-extension metadata,
bind correlation IDs into loguru, and open a Langfuse trace span.

Mirrors docstring-agent / mosaico-base-agents conventions, with one deliberate
choice: parse_observability_metadata is TOLERANT (returns a partial dict, never
raises) so partial/absent metadata degrades gracefully rather than failing the
A2A request."""
import contextlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from uuid import UUID

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

from pr_agent.log import get_logger

AGENT_NAME = "PR-Agent Solution Agent"

_KEYS = ("mosaico-root-task-id", "mosaico-super-task-id", "mosaico-root-task-name")


def parse_observability_metadata(raw) -> dict:
    """Tolerant partial-dict parse (mirrors docstring-agent/mosaico_utils.py).

    Keep string task names and canonical UUID task IDs; omit invalid fields independently.
    A non-Mapping ``raw`` yields ``{}`` (with a logged warning). Never raises."""
    if not isinstance(raw, Mapping):
        if raw is not None:
            get_logger().warning(
                f"MOSAICO: observability metadata is not a mapping (got {type(raw).__name__}); ignoring.")
        return {}
    parsed = {}
    for key in _KEYS:
        value = raw.get(key)
        if not isinstance(value, str):
            continue
        if key != "mosaico-root-task-name":
            if len(value) != 36:
                continue
            try:
                identifier = UUID(value)
            except ValueError:
                continue
            if str(identifier) != value.lower() or not identifier.int:
                continue
            # W3C parent span IDs must also be nonzero after the 64-bit transform.
            if key == "mosaico-super-task-id" and identifier.int & ((1 << 64) - 1) == 0:
                continue
            value = str(identifier)
        parsed[key] = value
    return parsed


@contextlib.contextmanager
def mosaico_log_context(meta, context_id):
    """Bind the MOSAICO correlation IDs into loguru for the duration of the block.

    Log correlation only - does not feed the litellm Langfuse callback (which traces
    independently from env). ``meta={}`` is a clean pass-through."""
    bindings = {}
    if meta:
        for k in _KEYS:
            if meta.get(k):
                bindings[k] = meta[k]
    if context_id:
        bindings["context_id"] = context_id
    if not bindings:
        yield
        return
    with get_logger().contextualize(**bindings):
        yield


@contextlib.contextmanager
def langfuse_span(meta, context_id):
    """Open a Langfuse span linking this run into the MOSAICO trace.

    Applies the W3C Trace Context transform (spec §observability lines 47-51):
    mosaico-root-task-id with the four UUIDv4 hyphens removed -> trace_id (32 hex),
    last 16 hex digits of the de-hyphenated mosaico-super-task-id -> parent observation
    (parent_span_id, 16 hex), context_id -> session, mosaico-root-task-name -> trace_name.
    Setup and teardown failures are logged and degrade to untraced without changing
    the wrapped request result. No-op when meta is empty."""
    if not meta:
        yield
        return

    stack = contextlib.ExitStack()
    try:
        from langfuse import get_client, propagate_attributes
        lf = get_client()
        trace_ctx = {}
        if meta.get("mosaico-root-task-id"):
            # W3C trace-id: 32 lowercase hex digits, no hyphens (spec §observability lines 47-48).
            trace_ctx["trace_id"] = meta["mosaico-root-task-id"].replace("-", "")
        if meta.get("mosaico-super-task-id"):
            # W3C parent-id: last 16 hex digits (spec §observability lines 49-51).
            trace_ctx["parent_span_id"] = meta["mosaico-super-task-id"].replace("-", "")[-16:]
        stack.enter_context(
            propagate_attributes(session_id=context_id, trace_name=meta.get("mosaico-root-task-name"))
        )
        stack.enter_context(
            lf.start_as_current_observation(
                as_type="span",
                name=AGENT_NAME,
                **({"trace_context": trace_ctx} if trace_ctx else {}),
            )
        )
    except Exception as e:
        try:
            stack.close()
        except Exception as close_error:
            get_logger().warning(f"MOSAICO: Langfuse span cleanup failed: {close_error}")
        get_logger().warning(f"MOSAICO: Langfuse span setup failed: {e}")
        yield
        return

    try:
        yield
    except BaseException as error:
        try:
            suppressed = stack.__exit__(type(error), error, error.__traceback__)
        except Exception as cleanup_error:
            get_logger().warning(f"MOSAICO: Langfuse span cleanup failed: {cleanup_error}")
            suppressed = False
        if not suppressed:
            raise
    else:
        try:
            stack.close()
        except Exception as e:
            get_logger().warning(f"MOSAICO: Langfuse span cleanup failed: {e}")


@dataclass(frozen=True)
class LangfuseParent:
    """Explicit parent for model children, never bound to the ambient context.

    Pass ``context`` as the child's ``parent_context`` and put ``attributes`` (session and trace name) on the child."""

    context: Context
    attributes: Mapping[str, str] = field(repr=False)


@contextlib.contextmanager
def langfuse_parent(tracer, meta, context_id, *, environment: str | None = None):
    """Yield a private MOSAICO parent, or None for empty metadata.

    Use the parsed task IDs for correlation and keep the span outside the ambient context."""
    meta = parse_observability_metadata(meta)
    span = parent = None
    if meta:
        try:
            span, parent = _start_parent(tracer, meta, context_id, environment)
        except Exception as error:
            get_logger().warning(f"MOSAICO: Langfuse parent setup failed: {type(error).__name__}")
    failed = False
    try:
        yield parent
    except Exception:
        failed = True
        raise
    finally:
        if span is not None:
            try:
                try:
                    if failed:
                        span.set_status(trace.Status(trace.StatusCode.ERROR))
                finally:
                    span.end()
            except Exception as error:
                get_logger().warning(f"MOSAICO: Langfuse parent cleanup failed: {type(error).__name__}")


def _start_parent(tracer, meta, context_id, environment):
    # Langfuse drops propagated values that are not strings or exceed 200 characters.
    attributes = {
        key: value
        for key, value in (("session.id", context_id), ("langfuse.trace.name", meta.get("mosaico-root-task-name")))
        if isinstance(value, str) and len(value) <= 200
    }
    # The private tracer exports this application boundary and its model children only.
    root_attributes = {"langfuse.observation.type": "span", "langfuse.internal.is_app_root": True, **attributes}
    if environment is not None:
        root_attributes["langfuse.environment"] = environment
    context = Context()
    if root_id := meta.get("mosaico-root-task-id"):
        super_id = meta.get("mosaico-super-task-id")
        span_id = int(super_id.replace("-", "")[-16:], 16) if super_id else RandomIdGenerator().generate_span_id()
        remote = trace.NonRecordingSpan(trace.SpanContext(
            int(root_id.replace("-", ""), 16), span_id, is_remote=False,
            trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
        ))
        context = trace.set_span_in_context(remote, context)
        root_attributes["langfuse.internal.as_root"] = True
    span = tracer.start_span(AGENT_NAME, context=context, attributes=root_attributes)
    return span, LangfuseParent(trace.set_span_in_context(span, Context()), MappingProxyType(attributes))
