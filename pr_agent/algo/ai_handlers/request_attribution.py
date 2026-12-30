"""Request attribution shared by the LiteLLM and native Chat Completions routes."""

import hashlib
import json
import re
import uuid
from collections.abc import Callable, Mapping
from urllib.parse import urlparse

from pr_agent.log import get_logger

# Session id for requests without PR context; random so no repository data is sent.
PROCESS_SESSION_ID = f"pr-agent-{uuid.uuid4().hex}"
SESSION_HEADER = "x-litellm-session-id"


def capture_log_context(probe_key: str, message: str, *, get_log: Callable = get_logger) -> dict:
    """Read the command and PR URL of the current request out of the logging context.

    The probe record is matched by identity, so concurrent requests never share a capture.
    """
    probe = object()
    captured_extra = []

    def capture_logs(logged_message):
        # Parsing the log message and context
        extra = logged_message.record.get("extra") or {}
        if extra.get(probe_key) is not probe:
            return
        log_entry = {}
        for key in ("command", "pr_url"):
            if extra.get(key) is not None:
                log_entry[key] = extra[key]

        # Append the captured request context.
        captured_extra.append(log_entry)

    # Adding the custom sink to Loguru
    handler_id = get_log().add(capture_logs)
    try:
        get_log().debug(message, **{probe_key: probe})
    finally:
        get_log().remove(handler_id)

    return captured_extra[0] if captured_extra else {}


def request_user_field(
    capture: Callable = capture_log_context, *, redact_url: Callable[[str], str] | None = None,
) -> str:
    """Build the OpenAI "user" value, a compact JSON of the command and PR URL, or "" without context."""
    context = capture(
        "user_field_probe", "Capturing the request context for the user field",
    )
    if not context:
        return ""
    if redact_url is not None and isinstance(context.get("pr_url"), str):
        context["pr_url"] = redact_url(context["pr_url"])
    # Cap the values before serialization: slicing the JSON could cut through its closing quotes.
    for key, max_len in (("command", 30), ("pr_url", 200)):
        value = context.get(key)
        if isinstance(value, str) and len(value) > max_len:
            context[key] = value[:max_len]
    return json.dumps(context, separators=(",", ":"))


def request_session_id(capture: Callable = capture_log_context, *, fallback_id: str = PROCESS_SESSION_ID) -> str:
    """Build a stable session id per PR in the header alphabet, or a per-process id without PR context."""
    context = capture(
        "session_id_probe", "Capturing the request context for the session id",
    )
    pr_url = context.get("pr_url")
    if not isinstance(pr_url, str) or not pr_url:
        return fallback_id
    parsed = urlparse(pr_url)
    raw = f"{parsed.netloc.rpartition('@')[2]}{parsed.path}" if parsed.netloc else pr_url
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", raw)
    slug = re.sub(r"-{2,}", "-", slug).strip("-_").lower()
    if not slug:
        return fallback_id
    # A digest of the raw URL keeps unrelated PRs apart; the "pr-agent-" prefix clears LiteLLM's 8-character minimum.
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    prefix = "pr-agent-"
    slug_budget = 128 - len(prefix) - len(digest) - 1
    slug = slug[:slug_budget].rstrip("-_")
    return f"{prefix}{slug}-{digest}"


def attach_session_header(
    headers: Mapping | None, *, make_session_id: Callable[[], str] = request_session_id,
) -> tuple[str, Mapping]:
    """Return the session id and headers; an explicitly configured session header wins and is returned as is."""
    session_id = next((value for name, value in (headers or {}).items() if name.lower() == SESSION_HEADER), None)
    if session_id is not None:
        return session_id, headers
    session_id = make_session_id()
    return session_id, {**(headers or {}), SESSION_HEADER: session_id}
