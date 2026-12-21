"""Cross-run deduplication of inline (line-anchored) comments.

Implements the feature requested in issue #2037: when the agent runs more
than once on the same PR/MR, it re-posts identical inline suggestions on
every run, cluttering the discussion (observed in particular on GitLab).
This module fingerprints each inline comment and embeds the fingerprint as
an HTML-comment marker in the posted body. On later runs the existing
comment bodies are scanned for those markers to rebuild the set of
already-posted fingerprints, and any suggestion whose fingerprint is already
present is skipped.

Two fingerprints are computed per comment and matched with OR semantics:

- Body fingerprint: SHA-256 over (relevant_file, anchor line, normalised
  body). The category/importance tag and the ``**Suggestion:**`` lead are
  stripped first, then formatting whitespace is collapsed while preserving
  line structure, indentation, and quoted string contents.
- Code fingerprint: SHA-256 over (relevant_file, anchor line, normalised
  contents of the first ```suggestion fenced block). Returns None when the
  body has no suggestion block, in which case matching falls back to the
  body fingerprint alone.

The OR-match catches both "same prose, different code" and "same code,
different prose" re-emissions of the same defect, which are the two ways an
LLM tends to restate a finding across runs.

The feature is opt-in via ``config.persistent_inline_comments`` (default
false) and is wired into the GitHub, GitLab, and Azure DevOps providers. The
marker-scan store needs no external infrastructure; a different backend
(database, cache) could populate the same load/seen/add interface.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator

from pr_agent.algo.utils import iter_suggestion_blocks

_MARKER_URL = r"https://github.com/The-PR-Agent/pr-agent"
BODY_MARKER_RE = re.compile(
    rf"<!-- pr-agent-dedup: ([a-f0-9]{{12}}) -->|\[pr-agent-dedup: "
    rf"([a-f0-9]{{12}})\]: {_MARKER_URL}"
)
CODE_MARKER_RE = re.compile(
    rf"<!-- pr-agent-dedup-code: ([a-f0-9]{{12}}) -->|\[pr-agent-dedup-code: "
    rf"([a-f0-9]{{12}})\]: {_MARKER_URL}"
)
KEY_ISSUE_LOCATION_MARKER_RE = re.compile(
    rf"<!-- pr-agent-key-issue-location: ([a-f0-9]{{12}}) -->|"
    rf"\[pr-agent-key-issue-location: ([a-f0-9]{{12}})\]: {_MARKER_URL}"
)
_MARKER_RES = (BODY_MARKER_RE, CODE_MARKER_RE, KEY_ISSUE_LOCATION_MARKER_RE)

# Info string of the fix block a review finding carries when it is not committable. Its second word
# keeps it apart from a code block in the finding's own text.
TEXT_FIX_INFO = "text fix"

_LEAD_RE = re.compile(r"^\*\*Suggestion:\*\*\s*", re.IGNORECASE)
_TAG_RE = re.compile(r"\[[^\]]+?,\s*importance:\s*\d+\]", re.IGNORECASE)
_DIFF_OPEN_RE = re.compile(r"^ {0,3}(`{3,})diff[^\n]*\n", re.MULTILINE)
_HORIZONTAL_WS = " \t\f\v"


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _starts_prefixed_string(text: str, index: int) -> bool:
    end = index
    while end > 0 and index - end < 2 and text[end - 1].lower() in "rbuf":
        end -= 1
    return end < index and (end == 0 or not _is_word_char(text[end - 1]))


def _normalise_whitespace(text: str) -> str:
    """Collapse formatting whitespace without flattening code structure.

    Line boundaries, leading indentation, and whitespace inside quoted string
    literals are kept because they can change behaviour or literal content.
    Other horizontal whitespace runs collapse to one space, blank lines are
    dropped, and line endings are normalised to ``\\n``.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    indent: list[str] = []
    line_start = True
    pending_space = False
    quote: str | None = None
    triple = False
    line_comment = False
    i = 0
    n = len(text)

    def emit_char(ch: str) -> None:
        nonlocal line_start, pending_space
        if line_start:
            if indent:
                out.extend(indent)
                indent.clear()
            line_start = False
        elif pending_space:
            out.append(" ")
            pending_space = False
        out.append(ch)

    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                out.append(ch)
                out.append(text[i + 1])
                i += 2
            elif triple and text.startswith(quote * 3, i):
                out.append(quote * 3)
                i += 3
                quote = None
                triple = False
            elif not triple and ch == quote:
                out.append(ch)
                i += 1
                quote = None
            else:
                out.append(ch)
                i += 1
            continue
        if line_comment:
            if ch == "\n":
                line_comment = False
                if out and out[-1] != "\n":
                    out.append("\n")
                line_start = True
                pending_space = False
            elif ch in _HORIZONTAL_WS:
                pending_space = True
            else:
                emit_char(ch)
            i += 1
            continue
        if ch == "\n":
            indent.clear()
            pending_space = False
            if out and out[-1] != "\n":
                out.append("\n")
            line_start = True
            i += 1
            continue
        if ch in _HORIZONTAL_WS:
            if line_start:
                indent.append(ch)
            else:
                pending_space = True
            i += 1
            continue
        if ch == "#":
            emit_char(ch)
            line_comment = True
            i += 1
            continue
        if ch in ("'", '"', "`"):
            if ch == "'" and i > 0 and _is_word_char(text[i - 1]) and not _starts_prefixed_string(text, i):
                emit_char(ch)
                i += 1
                continue
            if line_start:
                if indent:
                    out.extend(indent)
                    indent.clear()
                line_start = False
            elif pending_space:
                out.append(" ")
                pending_space = False
            if ch != "`" and text.startswith(ch * 3, i):
                out.append(ch * 3)
                quote = ch
                triple = True
                i += 3
            else:
                out.append(ch)
                quote = ch
                triple = False
                i += 1
            continue
        emit_char(ch)
        i += 1
    return "".join(out).strip("\n")


def has_marker(body: str) -> bool:
    """True only if the body carries a well-formed dedup marker (12-hex),
    so incidental text mentioning the marker syntax is not mistaken for one."""
    return bool(BODY_MARKER_RE.search(body or "") or CODE_MARKER_RE.search(body or ""))


def is_agent_inline_comment(body: str) -> bool:
    body = (body or "").lstrip()
    return has_marker(body) or bool(_LEAD_RE.match(body))


def marker_fingerprints(body: str) -> set:
    """All dedup-marker fingerprints embedded in one comment body."""
    found = set()
    for marker_re in _MARKER_RES:
        for match in marker_re.finditer(body or ""):
            found.update(group for group in match.groups() if group)
    return found


def _strip_markers(body: str) -> str:
    """Remove embedded dedup markers so a pre-marked body fingerprints the
    same as its original (markers are appended after marking)."""
    body = BODY_MARKER_RE.sub("", body or "")
    body = CODE_MARKER_RE.sub("", body)
    body = KEY_ISSUE_LOCATION_MARKER_RE.sub("", body)
    return body


def strip_markers(body: str) -> str:
    """Remove well-formed dedup markers from a comment body, keeping any text that merely quotes them."""
    return _strip_markers(body)


def _body_fingerprint(relevant_file: str, target_line_no, body: str, max_chars: int | None) -> str:
    normalised = _LEAD_RE.sub("", _strip_markers(body))
    normalised = _TAG_RE.sub("", normalised)
    normalised = _normalise_whitespace(normalised).lower()
    if max_chars is not None:
        normalised = normalised[:max_chars]
    key = f"{relevant_file}|{target_line_no}|{normalised}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def body_fingerprint(relevant_file: str, target_line_no, body: str) -> str:
    return _body_fingerprint(relevant_file, target_line_no, body, None)


def full_body_fingerprint(relevant_file: str, target_line_no, body: str) -> str:
    return _body_fingerprint(relevant_file, target_line_no, body, None)


def key_issue_fingerprint(relevant_file: str, body: str) -> str:
    key = f"{relevant_file}|{body}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def key_issue_location_fingerprint(fingerprint: str, start_line: int, end_line: int) -> str:
    key = f"{fingerprint}|{start_line}|{end_line}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def code_fingerprint(relevant_file: str, target_line_no, body: str) -> str | None:
    code = extract_suggestion_code(body)
    if not code:
        return None
    # Do not lower-case: code is case-sensitive, so case-only differences
    # must produce distinct fingerprints.
    code = _normalise_whitespace(code)
    if not code:
        return None
    key = f"{relevant_file}|{target_line_no}|code|{code}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def extract_suggestion_code(body: str) -> str | None:
    body = _strip_markers(body)
    block = next(iter_suggestion_blocks(body), None)
    if block is not None and block[2] is not None:
        return block[2].strip("\n")
    opener = _DIFF_OPEN_RE.search(body)
    if opener:
        closer = re.compile(
            rf"^ {{0,3}}{opener.group(1)}`*[ \t]*\r?$", re.MULTILINE
        ).search(body, opener.end())
        if closer:
            return _reconstruct_improved_code(body[opener.end():closer.start()])
    return None


def _reconstruct_improved_code(diff_text: str) -> str | None:
    """Rebuild the post-change code from a unified diff inside a ```diff fence.

    Context and added lines drop their leading space or ``+`` prefix and removed
    lines are dropped, mirroring how Azure DevOps renders a suggestion as a diff
    block."""
    lines = []
    for line in diff_text.splitlines():
        if line.startswith((" ", "+")):
            lines.append(line[1:])
        elif line.startswith("-"):
            continue
    if not lines:
        return None
    return "\n".join(lines).strip("\n")


def _render_marker(prefix: str, fingerprint: str, git_provider=None) -> str:
    supports_html = getattr(git_provider, "supports_html_comment_markers", lambda: True)
    if supports_html() is False:
        return f"[{prefix}: {fingerprint}]: https://github.com/The-PR-Agent/pr-agent"
    return f"<!-- {prefix}: {fingerprint} -->"


def build_markers(body_fp: str, code_fp: str | None, git_provider=None) -> str:
    markers = [_render_marker("pr-agent-dedup", body_fp, git_provider)]
    if code_fp is not None:
        markers.append(_render_marker("pr-agent-dedup-code", code_fp, git_provider))
    return "\n".join(markers)


def _append_markers(body: str, markers: str, max_chars: int | None) -> str:
    suffix = f"\n\n{markers}"
    if max_chars and len(body) + len(suffix) > max_chars:
        body = body[: max(0, max_chars - len(suffix))]
    return f"{body}{suffix}"


def body_with_markers(body: str, body_fp: str, code_fp: str | None,
                      max_chars: int | None = None, git_provider=None) -> str:
    """Append the dedup marker(s) to a comment body. If max_chars is given and
    body + markers would exceed it, the body is clipped (never the markers) so
    the fingerprint marker always survives for the next run's scan."""
    return _append_markers(body, build_markers(body_fp, code_fp, git_provider), max_chars)


def body_with_carried_markers(body: str, source: str, max_chars: int | None = None) -> str:
    """Append the markers of *source* that *body* lacks, so a rewritten comment stays recognisable."""
    found = []
    for marker_re in _MARKER_RES:
        for match in marker_re.finditer(source or ""):
            if match.group(0) not in body and match.group(0) not in found:
                found.append(match.group(0))
    return _append_markers(body, "\n".join(found), max_chars) if found else body


def key_issue_body_with_markers(body: str, body_fp: str, location_fp: str,
                                max_chars: int | None = None, git_provider=None) -> str:
    markers = (f"{build_markers(body_fp, None, git_provider)}\n"
               f"{_render_marker('pr-agent-key-issue-location', location_fp, git_provider)}")
    return _append_markers(body, markers, max_chars)


def iter_existing_inline_comment_bodies(git_provider) -> Iterator[str]:
    """Yield existing comment bodies through the provider's deduplication capability.

    Unsupported providers raise NotImplementedError so the store can degrade
    to within-run dedup only.
    """
    persistent_bodies = getattr(git_provider, "get_persistent_comment_bodies", None)
    if not callable(persistent_bodies):
        raise NotImplementedError(
            f"inline-comment dedup not implemented for {type(git_provider).__name__}"
        )
    yield from persistent_bodies()


def can_verify_inline_comment_publication(git_provider) -> bool:
    return (callable(getattr(git_provider, "get_persistent_comment_bodies", None)) and
            callable(getattr(git_provider, "get_recent_inline_comment_bodies", None)))


class InlineCommentStore:
    """Set of already-posted inline-comment fingerprints for one PR/MR.

    The existing comment bodies are scanned lazily on first lookup and the
    seen-set is held in memory for the rest of the run. A failure to list
    existing comments degrades to within-run dedup only and never raises
    into the publish path.
    """

    def __init__(self, git_provider):
        self._git_provider = git_provider
        self._keys: set = set()
        self._released: set = set()
        self._loaded = False
        self._load_failed = False

    def load(self) -> set:
        if self._loaded:
            return self._keys
        try:
            for body in iter_existing_inline_comment_bodies(self._git_provider):
                self.add_body(body)
            fingerprints = getattr(
                self._git_provider, "get_existing_inline_comment_fingerprints", None
            )
            if callable(fingerprints):
                for fingerprint in fingerprints():
                    self.add(fingerprint)
        except Exception as e:
            self._load_failed = True
            from pr_agent.log import get_logger
            get_logger().info(
                f"Persistent inline comments: could not load existing comments, "
                f"within-run dedup only. error={e}"
            )
        self._keys -= self._released
        self._loaded = True
        return self._keys

    @property
    def load_failed(self) -> bool:
        return self._load_failed

    def seen(self, fingerprint: str | None) -> bool:
        if fingerprint is None:
            return False
        return fingerprint in self.load()

    def add(self, fingerprint: str | None) -> None:
        if fingerprint is not None:
            self._keys.add(fingerprint)

    def add_body(self, body: str) -> None:
        self._keys |= marker_fingerprints(body)

    def release(self, fingerprints) -> None:
        """Forget fingerprints whose threads the outdated-thread sweep resolved, so they
        stop suppressing their own replacements. Applied to what is already loaded and
        again after any later load, since the sweep and the load can run in either order.
        Human-resolved threads never reach here and stay suppressive."""
        self._released |= set(fingerprints)
        self._keys -= self._released


def get_inline_comment_store(git_provider) -> InlineCommentStore:
    """Return the per-provider store, creating and caching it on first use."""
    store = getattr(git_provider, "_inline_comment_store", None)
    if store is None:
        store = InlineCommentStore(git_provider)
        git_provider._inline_comment_store = store
    return store
