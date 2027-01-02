"""Persist review finding state across runs."""

from __future__ import annotations

import base64
import copy
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pr_agent.algo.comment_identity import PRReviewIdentity, hidden_marker_forms
from pr_agent.algo.findings import Finding
from pr_agent.algo.i18n import t
from pr_agent.algo.inline_comment_dedup import key_issue_fingerprint
from pr_agent.algo.markdown_span import _markdown_code_span
from pr_agent.algo.utils import _as_line

STATE_SCHEMA_VERSION = 1
DEFAULT_MAX_RESOLVED_FINDINGS = 20
_MAX_UNCONFIRMED_FINDINGS = 20
_LINK_NAMESPACE = "[pr-agent-review-state]:"
_LINK_PREFIX = _LINK_NAMESPACE + " #v1-"
_STATE_MARKER_RE = re.compile(
    r"<!-- pr-agent-review-state:v(?P<version>\d+)\n(?P<payload>.*?)\n-->",
    re.DOTALL,
)
_STATE_MARKER_NAMESPACE = "<!-- pr-agent-review-state"
_WHITESPACE_RE = re.compile(r"\s+")
_VALID_STATES = {"ACTIVE", "RESOLVED"}
_FINDING_HEADER_RE = re.compile(r"\*\*(?P<header>[^*\n]+)\*\*\n\n(?P<content>.*)", re.DOTALL)
# The reviewer stores this header in English so a finding id does not depend on the response language.
_STORED_POSSIBLE_ISSUE_HEADER = "**Possible Issue**\n\n"


@dataclass(frozen=True)
class ParsedReviewState:
    state: dict[str, Any] | None
    present: bool
    valid: bool


@dataclass(frozen=True)
class ReconciliationResult:
    state: dict[str, Any]
    changed: bool
    resolved_ids: tuple[str, ...]
    reopened_ids: tuple[str, ...]


def _timestamp(value: str | None) -> str:
    if value:
        return value
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def normalize_finding(finding: Finding | Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the stable, display-oriented fields needed for reconciliation."""
    if isinstance(finding, Finding):
        path = finding.path
        body = finding.rendered_body.strip()
        start = finding.line_start
        end = finding.line_end
    elif isinstance(finding, Mapping):
        path = str(finding.get("path") or "").strip()
        body = str(finding.get("body") or "").strip()
        start = _as_line(finding.get("line_start"))
        end = _as_line(finding.get("line_end"))
    else:
        return None
    path = path.strip().strip(chr(96)).lstrip("/")
    if not path or not body:
        return None

    # The fingerprint ignores whitespace so re-wrapped prose stays the same finding, but the
    # body is what the resolved section renders, so it keeps the line breaks the reviewer used.
    finding_id = key_issue_fingerprint(path, _WHITESPACE_RE.sub(" ", body).lower())
    if start is not None and end is None:
        end = start
    if start is not None and end is not None and end < start:
        end = start

    normalized = {
        "finding_id": finding_id,
        "state": "ACTIVE",
        "body": body,
        "path": path,
    }
    if start is not None:
        normalized["line_start"] = start
    if end is not None:
        normalized["line_end"] = end
    return normalized


def normalize_findings(findings: Iterable[Finding | Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize and de-duplicate current structured findings deterministically."""
    by_id: dict[str, dict[str, Any]] = {}
    for finding in findings or []:
        normalized = normalize_finding(finding)
        if normalized is not None:
            by_id.setdefault(normalized["finding_id"], normalized)
    return [by_id[finding_id] for finding_id in sorted(by_id)]


def _is_valid_state(state: Any) -> bool:
    if not isinstance(state, dict):
        return False
    if state.get("schema_version") != STATE_SCHEMA_VERSION:
        return False
    if not isinstance(state.get("findings"), list) or not isinstance(state.get("last_run"), dict):
        return False
    finding_ids = set()
    for finding in state["findings"]:
        if not isinstance(finding, dict):
            return False
        if finding.get("state") not in _VALID_STATES:
            return False
        finding_id = finding.get("finding_id")
        if not isinstance(finding_id, str) or not finding_id or finding_id in finding_ids:
            return False
        finding_ids.add(finding_id)
        reopened_count = finding.get("reopened_count", 0)
        if type(reopened_count) is not int or reopened_count < 0:
            return False
        for key in ("path", "body"):
            if not isinstance(finding.get(key), str) or not finding[key]:
                return False
    return True


def parse_review_state(comment_body: str, *, link_marker: bool = False) -> ParsedReviewState:
    """Parse the versioned state marker, treating malformed state as unsafe."""
    body = comment_body or ""
    if link_marker and _LINK_NAMESPACE in body:
        if body.count(_LINK_NAMESPACE) != 1 or _STATE_MARKER_NAMESPACE in body:
            return ParsedReviewState(None, present=True, valid=False)
        lines = body.rstrip().splitlines()
        marker = lines[-1]
        # A state-only review can have its full-review identity appended by the
        # persistent publisher. Accept exactly that form, not arbitrary trailing prose.
        if (len(lines) == 3 and lines[1] == ""
                and marker in hidden_marker_forms(PRReviewIdentity.REGULAR.value)):
            marker = lines[0]
        if not marker.startswith(_LINK_PREFIX):
            return ParsedReviewState(None, present=True, valid=False)
        try:
            encoded = marker.removeprefix(_LINK_PREFIX)
            body = base64.b64decode(encoded, altchars=b"-_", validate=True).decode()
        except (ValueError, UnicodeError):
            return ParsedReviewState(None, present=True, valid=False)
        if not body.startswith(_STATE_MARKER_NAMESPACE):
            return ParsedReviewState(None, present=True, valid=False)
    namespace_count = body.count(_STATE_MARKER_NAMESPACE)
    if namespace_count == 0:
        return ParsedReviewState(None, present=False, valid=True)
    if namespace_count != 1:
        return ParsedReviewState(None, present=True, valid=False)
    matches = list(_STATE_MARKER_RE.finditer(body))
    if len(matches) != 1:
        return ParsedReviewState(None, present=True, valid=False)
    match = matches[0]
    try:
        version = int(match.group("version"))
        state = json.loads(match.group("payload"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return ParsedReviewState(None, present=True, valid=False)
    if version != STATE_SCHEMA_VERSION or not _is_valid_state(state):
        return ParsedReviewState(None, present=True, valid=False)
    return ParsedReviewState(state, present=True, valid=True)


def split_review_state_marker(comment_body: str) -> tuple[str, str]:
    raw = comment_body or ""
    body = raw.rstrip()
    start = body.rfind(_STATE_MARKER_NAMESPACE)
    match = _STATE_MARKER_RE.fullmatch(body, start) if start >= 0 else None
    # a payload holding "-->" would end the hidden comment early and show the rest
    if (match is None or "-->" in match.group("payload") or "--!>" in match.group("payload")
            or not parse_review_state(match.group()).valid):
        return raw, ""
    return body[:start].rstrip(), match.group()


def serialize_review_state(state: Mapping[str, Any]) -> str:
    """Serialize state deterministically so repeated updates are diffable."""
    if not _is_valid_state(state):
        raise ValueError("Invalid review finding state")
    payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    # An HTML comment ends at the first "-->" or "--!>", and a finding quotes whatever the
    # diff contains. Escaping the ">" keeps the marker one comment; json.loads decodes the
    # escape, so the finding round-trips unchanged.
    payload = payload.replace("-->", "--\\u003e").replace("--!>", "--!\\u003e")
    # Keep marker-like JSON text from being counted as another state block.
    payload = payload.replace("<!--", "\\u003c!--")
    return f"<!-- pr-agent-review-state:v{STATE_SCHEMA_VERSION}\n{payload}\n-->"


def _retained_findings(
    findings: Iterable[dict[str, Any]],
    max_resolved_findings: int,
) -> list[dict[str, Any]]:
    active = [finding for finding in findings if finding["state"] == "ACTIVE"]
    resolved = [finding for finding in findings if finding["state"] == "RESOLVED"]
    resolved.sort(
        key=lambda finding: (
            str(finding.get("resolved_at") or ""),
            str(finding["finding_id"]),
        ),
        reverse=True,
    )
    return sorted(
        active + resolved[:max(0, max_resolved_findings)],
        key=lambda finding: finding["finding_id"],
    )


def reconcile_review_findings(
    previous_state: Mapping[str, Any] | None,
    current_findings: Iterable[Finding | Mapping[str, Any]],
    *,
    allow_resolution: bool,
    excluded_files: Iterable[str] | None = None,
    head_sha: str = "",
    run_id: str = "",
    timestamp: str | None = None,
    max_resolved_findings: int = DEFAULT_MAX_RESOLVED_FINDINGS,
    confirmed_ids: set[str] | None = None,
    link_budget: int | None = None,
) -> ReconciliationResult:
    """Reconcile current structured findings against the previous state.

    Resolution is deliberately conservative. The caller must only pass
    allow_resolution=True for a successful, complete full review, and the
    baseline and current HEADs must both be known and different. For a
    confirmed thread, the baseline is the last revision with that finding.
    """
    now = _timestamp(timestamp)
    current = normalize_findings(current_findings)
    previous_findings = list((previous_state or {}).get("findings", []))
    previous_last_run = (previous_state or {}).get("last_run", {})
    previous_head_sha = (
        previous_last_run.get("head_sha", "")
        if isinstance(previous_last_run, Mapping)
        else ""
    )
    resolution_allowed = (
        allow_resolution
        and isinstance(previous_head_sha, str)
        and bool(previous_head_sha.strip())
        and isinstance(head_sha, str)
        and bool(head_sha.strip())
    )
    previous_by_id = {finding["finding_id"]: finding for finding in previous_findings}
    current_by_id = {finding["finding_id"]: finding for finding in current}
    reconciled: dict[str, dict[str, Any]] = {}
    resolved_ids: list[str] = []
    reopened_ids: list[str] = []
    changed = previous_state is None and bool(current)

    for finding_id, current_finding in current_by_id.items():
        previous = previous_by_id.get(finding_id)
        if previous is None:
            record = dict(current_finding)
            record.update(first_seen=now, last_seen=now)
            changed = True
        else:
            record = copy.deepcopy(previous)
            old_state = record.get("state")
            record.update(current_finding)
            record["state"] = "ACTIVE"
            record["last_seen"] = now
            if old_state == "RESOLVED":
                record.pop("bitbucket_fix", None)
                record["reopened_at"] = now
                record["reopened_count"] = int(record.get("reopened_count", 0)) + 1
                reopened_ids.append(finding_id)
            if record != previous:
                changed = True
        if head_sha:
            record["last_seen_head_sha"] = head_sha
        reconciled[finding_id] = record

    for finding_id, previous in previous_by_id.items():
        if finding_id in current_by_id:
            continue
        record = copy.deepcopy(previous)
        confirmed = confirmed_ids is None or finding_id in confirmed_ids
        # The review summary is written before native resolution. A later read
        # can confirm that write on the same HEAD as the preceding summary.
        baseline = previous_head_sha if confirmed_ids is None else record.get("last_seen_head_sha")
        different_head = isinstance(baseline, str) and bool(baseline.strip()) and baseline != head_sha
        if record.get("state") == "ACTIVE" and resolution_allowed and confirmed and different_head:
            record["state"] = "RESOLVED"
            record["resolved_at"] = now
            if head_sha:
                record["resolved_head_sha"] = head_sha
            if run_id:
                record["resolution_run_id"] = run_id
            resolved_ids.append(finding_id)
            changed = True
        reconciled[finding_id] = record

    stale = []
    if confirmed_ids is not None and allow_resolution:
        # Retire old, unconfirmed observations without marking their threads resolved.
        stale = [item for key, item in reconciled.items() if key not in current_by_id and item["state"] == "ACTIVE"]
        stale.sort(key=lambda item: str(item.get("last_seen", "")), reverse=True)
        for item in stale[_MAX_UNCONFIRMED_FINDINGS:]:
            del reconciled[item["finding_id"]]

    excluded = sorted({str(path) for path in (excluded_files or []) if path})
    state = {
        "schema_version": STATE_SCHEMA_VERSION,
        "findings": _retained_findings(reconciled.values(), max_resolved_findings),
        "last_run": {
            "complete": bool(allow_resolution),
            "excluded_files": excluded,
            "head_sha": head_sha,
            "kind": "full" if allow_resolution else "partial",
            "run_id": run_id,
        },
    }
    if stale and link_budget is not None:
        trim_review_state_link(state, reversed(stale[:_MAX_UNCONFIRMED_FINDINGS]), link_budget)
    if previous_state is not None and state["findings"] != previous_state.get("findings", []):
        changed = True
    return ReconciliationResult(
        state=state,
        changed=changed,
        resolved_ids=tuple(sorted(resolved_ids)),
        reopened_ids=tuple(sorted(reopened_ids)),
    )


def _previous_finding_entry(finding: Mapping[str, Any]) -> dict[str, Any]:
    match = _FINDING_HEADER_RE.fullmatch(finding["body"])
    entry = {
        "state": finding["state"].lower(),
        "relevant_file": finding["path"],
        "start_line": finding.get("line_start"),
        "end_line": finding.get("line_end"),
        "issue_header": match.group("header") if match else "",
        "issue_content": match.group("content") if match else finding["body"],
    }
    if finding.get("reply"):
        entry["reply"] = finding["reply"]
    return entry


def render_previous_findings(
    state: Mapping[str, Any] | None,
    max_chars: int,
    dismissed: Iterable[Finding | Mapping[str, Any]] = (),
) -> str:
    """Return the stored findings as a JSON block for the /review prompt, empty when none fit.

    Active findings come first, then dismissed ones (inline threads a human resolved without a fix, given as
    findings with an optional `reply`), then resolved ones, each newest first. A dismissed finding replaces
    the stored finding with the same id, and neither is rendered when the dismissed entry does not fit.
    Each finding is split back into the `issue_header` and `issue_content` the model emitted, so it can
    repeat a still-valid finding verbatim and keep its identity across runs. The block stays within
    `max_chars` (0 disables it).
    """
    if max_chars <= 0:
        return ""
    dismissed_by_id = {}
    for finding in dismissed:
        normalized = normalize_finding(finding)
        if normalized is not None:
            normalized["state"] = "DISMISSED"
            reply = finding.reply if isinstance(finding, Finding) else finding.get("reply")
            if reply:
                normalized["reply"] = reply
            dismissed_by_id.setdefault(normalized["finding_id"], normalized)
    findings = [finding for finding in (state or {}).get("findings", [])
                if finding.get("finding_id") not in dismissed_by_id]
    active = [finding for finding in findings if finding.get("state") == "ACTIVE"]
    active.sort(key=lambda finding: str(finding.get("last_seen") or ""), reverse=True)
    resolved = [finding for finding in findings if finding.get("state") == "RESOLVED"]
    resolved.sort(key=lambda finding: str(finding.get("resolved_at") or ""), reverse=True)
    entries = []
    context_chars = 2  # JSON array brackets.
    for finding in active + list(dismissed_by_id.values()) + resolved:
        entry = _previous_finding_entry(finding)
        entry_chars = len(json.dumps([entry], ensure_ascii=False, indent=2)) - 2
        if context_chars + entry_chars <= max_chars:
            entries.append(entry)
            context_chars += entry_chars
    return json.dumps(entries, ensure_ascii=False, indent=2) if entries else ""


def _render_resolved_section(state: Mapping[str, Any], *, gfm_markdown: bool = True) -> str:
    resolved = [finding for finding in state.get("findings", []) if finding.get("state") == "RESOLVED"]
    if not resolved:
        return ""
    resolved.sort(
        key=lambda finding: (
            str(finding.get("resolved_at") or ""),
            str(finding.get("finding_id") or ""),
        ),
        reverse=True,
    )
    title = f"✅ {t('review.resolved_findings')}"
    lines = ["<details>", f"<summary>{title}</summary>", ""] if gfm_markdown else [f"## {title}", ""]
    for finding in resolved:
        location = _location_code_span(_finding_location(finding))
        body = finding["body"]
        if body.startswith(_STORED_POSSIBLE_ISSUE_HEADER):
            body = f"**{t('review.possible_issue')}**\n\n{body.removeprefix(_STORED_POSSIBLE_ISSUE_HEADER)}"
        lines.extend([f"### {location}", "", body, ""])
    if gfm_markdown:
        lines.append("</details>")
    return "\n".join(lines).rstrip()


def _finding_location(finding: Mapping[str, Any]) -> str:
    location = str(finding.get("path") or "")
    start = finding.get("line_start")
    if start:
        location += f":{start}"
        end = finding.get("line_end")
        if end and end != start:
            location += f"-{end}"
    return location


def _location_code_span(location: str) -> str:
    # Keep repository-controlled filenames inside one Markdown code span, the way the
    # review coverage footer does. A path containing the state-marker opener must not
    # survive raw: append_review_state would treat it as the hidden marker and cut the
    # rest of the review.
    return _markdown_code_span(location.replace("<!--", "<\\!"))


def render_lifecycle_summary(
    previous_state: Mapping[str, Any] | None,
    result: ReconciliationResult | None,
) -> str:
    """Render the 'since the last review' delta for the top of a review body.

    Deterministic rendering of what reconciliation already computed: how many findings
    were open on the previous HEAD, which the pushes since then addressed, which
    reappeared after an earlier resolution, and how many remain open or are new. No
    section on a first review or when nothing changed in either direction; zero-count
    lines are omitted. Reconciled state keeps RESOLVED records for the resolved
    section, so only ACTIVE records count as present here.
    """
    if previous_state is None or result is None:
        return ""
    previous_findings = [
        finding for finding in (previous_state or {}).get("findings", []) if isinstance(finding, Mapping)
    ]
    previous_by_id = {finding.get("finding_id"): finding for finding in previous_findings}
    previous_active_ids = [
        finding.get("finding_id")
        for finding in previous_findings
        if finding.get("state") == "ACTIVE"
    ]
    current_ids = [
        finding.get("finding_id")
        for finding in result.state.get("findings", [])
        if isinstance(finding, Mapping) and finding.get("state") == "ACTIVE"
    ]
    resolved = [finding_id for finding_id in result.resolved_ids if finding_id in previous_by_id]
    reopened_ids = set(result.reopened_ids)
    reopened = [finding_id for finding_id in result.reopened_ids if finding_id in previous_by_id]
    new_ids = [finding_id for finding_id in current_ids if finding_id not in previous_by_id]
    still_open = [
        finding_id
        for finding_id in previous_active_ids
        if finding_id in current_ids and finding_id not in reopened_ids
    ]
    if not (resolved or reopened or new_ids):
        return ""
    lines = []
    if previous_active_ids:
        header_key = (
            "review.lifecycle_header_single" if len(previous_active_ids) == 1 else "review.lifecycle_header"
        )
        lines.extend([t(header_key, count=len(previous_active_ids)), ""])
    if resolved:
        items = ", ".join(
            _location_code_span(_finding_location(previous_by_id[f])) for f in resolved if f in previous_by_id
        )
        lines.append(t("review.lifecycle_addressed", count=len(resolved), items=items))
    if reopened:
        items = ", ".join(
            _location_code_span(_finding_location(previous_by_id[f])) for f in reopened if f in previous_by_id
        )
        lines.append(t("review.lifecycle_reappeared", count=len(reopened), items=items))
    if still_open:
        lines.append(t("review.lifecycle_still_open", count=len(still_open)))
    if new_ids:
        lines.append(t("review.lifecycle_new", count=len(new_ids)))
    return "\n".join(lines)


def trim_review_state_link(state: dict, removable: Iterable[dict], budget: int) -> None:
    """Drop absent observations in priority order until the encoded marker fits."""
    for item in removable:
        if len(_state_link(serialize_review_state(state))) <= budget:
            break
        state["findings"].remove(item)


def _state_link(marker: str) -> str:
    return _LINK_PREFIX + base64.urlsafe_b64encode(marker.encode()).decode()


def append_review_state(
    review_body: str,
    state: Mapping[str, Any],
    max_chars: int | None = None,
    *,
    link_marker: bool = False,
    gfm_markdown: bool = True,
) -> str:
    """Append the resolved section and hidden marker within an optional limit.

    The optional limit is reserved for the complete hidden marker.
    """
    raw_body = review_body or ""
    namespace_count = raw_body.count(_STATE_MARKER_NAMESPACE)
    if namespace_count == 1:
        body = _STATE_MARKER_RE.sub("", raw_body).rstrip()
        if _STATE_MARKER_NAMESPACE in body:
            body = body.split(_STATE_MARKER_NAMESPACE, 1)[0].rstrip()
    elif namespace_count > 1:
        body = raw_body.split(_STATE_MARKER_NAMESPACE, 1)[0].rstrip()
    else:
        body = raw_body.rstrip()
    # Resolved finding prose may quote the marker after the incoming body was cleaned.
    resolved_section = _render_resolved_section(state, gfm_markdown=gfm_markdown).replace(
        _STATE_MARKER_NAMESPACE, _STATE_MARKER_NAMESPACE.replace("<!--", r"<\!--", 1)
    )
    human_body = "\n\n".join(
        section
        for section in (body, resolved_section)
        if section
    )
    marker = serialize_review_state(state)
    if link_marker:
        human_body = human_body.replace(_LINK_NAMESPACE, r"[pr-agent-review-state\]:")
        marker = _state_link(marker)
    if max_chars is not None:
        if not isinstance(max_chars, int) or max_chars < len(marker) + 1:
            raise ValueError(
                "Comment limit is too small for the persistent "
                "review state marker"
            )
        human_budget = max_chars - len(marker) - 3
        if link_marker and human_body and human_budget <= 0:
            raise ValueError("Comment limit is too small for the review heading and state link")
        if len(human_body) > human_budget:
            if human_budget <= 0:
                human_body = ""
            elif human_budget < 3:
                human_body = human_body[:human_budget]
            else:
                human_body = human_body[: human_budget - 3] + "..."
    sections = [section for section in (human_body, marker) if section]
    return "\n\n".join(sections).rstrip() + "\n"
