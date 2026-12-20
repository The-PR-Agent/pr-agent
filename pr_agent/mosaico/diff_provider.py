"""DiffInputProvider — a GitProvider that feeds a SUPPLIED unified diff to pr-agent's
commands (no host, no checkout). Used by the MOSAICO path (b): the inbound text is a
pasted unified diff. INPUT methods are real; publish/label/comment/reaction methods
are safe no-op stubs (with publish_output=False the commands render into
get_settings().data rather than calling the publish path).

The diff is parsed by parse_unified_diff(); per-request the parsed files/languages/title
are read from MOSAICO.INPUT on the (context) settings.
"""
import io
import re
from urllib.parse import unquote, urlsplit

from pr_agent.agent.request_policy import policy_metadata
from pr_agent.algo.file_filter import filter_ignored_with_status
from pr_agent.algo.git_patch_processing import count_patch_lines, to_hunk_only_patch
from pr_agent.algo.language_handler import partition_files_by_language_filter
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.git_provider import GitProvider


class _PullRequestMimic:
    """Mimics the PullRequest object the commands touch (.title, .diff_files)."""

    def __init__(self, title: str, diff_files: list[FilePatchInfo]):
        self.title = title
        self.diff_files = diff_files


# git C-quotes a path (core.quotePath) holding '"', '\\', control or non-ASCII bytes.
_QUOTED_PATH = r'"(?:[^"\\]|\\.)*"'
_DIFF_GIT_PREFIX = "diff --git "
_DIFF_GIT_RE = re.compile(
    rf'^diff --git (?P<a>{_QUOTED_PATH}|a/.+?|\S+) (?P<b>{_QUOTED_PATH}|b/.+|\S+)$'
)
_C_ESCAPE_RE = re.compile(rb'\\([0-7]{3}|.)')
_C_ESCAPES = {b"a": b"\a", b"b": b"\b", b"t": b"\t", b"n": b"\n", b"v": b"\v", b"f": b"\f", b"r": b"\r"}
_KNOWN_PREFIXES = ("a/", "b/", "i/", "w/", "c/", "o/")


def _unquote_git_path(path: str) -> str:
    if len(path) < 2 or path[0] != '"' or path[-1] != '"':
        return path

    def decode(m: re.Match) -> bytes:
        esc = m.group(1)
        return bytes([int(esc, 8)]) if len(esc) == 3 else _C_ESCAPES.get(esc, esc)

    return _C_ESCAPE_RE.sub(decode, path[1:-1].encode()).decode(errors="replace")


def _clean_file_header_path(raw: str) -> str:
    # git appends a tab to ---/+++ paths that contain a space
    return _unquote_git_path(raw.rstrip("\t"))


def _strip_known_prefix(path: str) -> str:
    for prefix in _KNOWN_PREFIXES:
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def _infer_prefixes(a: str, b: str) -> tuple[str, str] | None:
    """Infer source/destination prefixes when both paths share a path suffix."""
    i, j = len(a), len(b)
    while i > 0 and j > 0 and a[i - 1] == b[j - 1]:
        i -= 1
        j -= 1
    if i == len(a):
        return None
    while not ((i == 0 or a[i - 1] == "/") and (j == 0 or b[j - 1] == "/")):
        i += 1
        j += 1
        if i >= len(a) or j >= len(b):
            return None
    return a[:i], b[:j]


def _parse_git_header(header: str) -> tuple[str, str, str | None, str | None] | None:
    if not header.startswith(_DIFF_GIT_PREFIX):
        return None
    m = _DIFF_GIT_RE.match(header)
    regex_candidate = None
    if m:
        raw_a = _unquote_git_path(m.group("a"))
        raw_b = _unquote_git_path(m.group("b"))
        inferred = _infer_prefixes(raw_a, raw_b)
        if inferred is None:
            regex_candidate = (None, raw_a, raw_b, None, None)
        else:
            regex_candidate = (len(inferred[0]) + len(inferred[1]), raw_a, raw_b, inferred[0], inferred[1])
    splitter_candidate = None
    if '"' not in header:
        body = header[len(_DIFF_GIT_PREFIX):]
        best = None
        for idx, ch in enumerate(body):
            if ch != " ":
                continue
            left, right = body[:idx], body[idx + 1:]
            if not left or not right:
                continue
            inferred = _infer_prefixes(left, right)
            if inferred is None:
                continue
            score = len(inferred[0]) + len(inferred[1])
            if best is None or score < best[0]:
                best = (score, left, right, inferred[0], inferred[1])
        splitter_candidate = best
    if regex_candidate is not None and splitter_candidate is not None:
        if regex_candidate[0] is None or splitter_candidate[0] < regex_candidate[0]:
            return splitter_candidate[1:]
        return regex_candidate[1:]
    if regex_candidate is not None:
        return regex_candidate[1:]
    if splitter_candidate is not None:
        return splitter_candidate[1:]
    return None


def _normalize_path(raw: str, prefix: str | None) -> str:
    path = _clean_file_header_path(raw)
    if path == "/dev/null":
        return ""
    if prefix is not None:
        return path.removeprefix(prefix)
    return _strip_known_prefix(path)


def parse_unified_diff(diff_text: str) -> list[FilePatchInfo]:
    """Parse a supplied unified diff (git format) into a list of FilePatchInfo.

    Splits on ``diff --git`` headers independent of the configured path prefixes;
    per file: filename = the b/ path, patch = that file's hunk body, edit_type
    inferred from new/deleted/rename file modes, and head/base file content
    reconstructed best-effort from +/-/context lines. File paths are taken from
    the ``---``/``+++`` headers when present, since those headers do not
    ambiguously split paths containing `` b/``. Degrades gracefully: a blob with
    no ``diff --git`` header yields []."""
    if not diff_text or not isinstance(diff_text, str):
        return []

    lines = list(io.StringIO(diff_text, newline="\n"))
    # Find the start index of each "diff --git" section.
    starts = [i for i, ln in enumerate(lines) if ln.startswith(_DIFF_GIT_PREFIX)]
    if not starts:
        return []
    starts.append(len(lines))

    files: list[FilePatchInfo] = []
    for idx in range(len(starts) - 1):
        section = lines[starts[idx]:starts[idx + 1]]
        header = section[0].rstrip("\r\n")
        parsed_header = _parse_git_header(header)
        a_path = b_path = ""
        src_prefix = dst_prefix = None
        if parsed_header is not None:
            raw_a, raw_b, src_prefix, dst_prefix = parsed_header
            if src_prefix is not None:
                a_path = raw_a.removeprefix(src_prefix)
                b_path = raw_b.removeprefix(dst_prefix)
            else:
                a_path = _strip_known_prefix(raw_a)
                b_path = _strip_known_prefix(raw_b)
        # Split at the midpoint instead of searching ambiguous " b/" substrings.
        if header.startswith("diff --git a/"):
            rest = header[len("diff --git a/"):]
            path_length = (len(rest) - 3) // 2
            if (path_length > 0 and len(rest) == 2 * path_length + 3
                    and rest[path_length:path_length + 3] == " b/"
                    and rest[:path_length] == rest[path_length + 3:]):
                a_path = b_path = rest[:path_length]

        edit_type = EDIT_TYPE.MODIFIED
        old_filename = None
        rename_to = None
        minus_raw = None
        plus_raw = None
        for ln in section[1:]:
            s = ln.rstrip("\r\n")
            if s.startswith("@@"):
                break
            if s.startswith("--- "):
                minus_raw = s[4:]
            elif s.startswith("+++ "):
                plus_raw = s[4:]
            if s.startswith("new file mode"):
                edit_type = EDIT_TYPE.ADDED
            elif s.startswith("deleted file mode"):
                edit_type = EDIT_TYPE.DELETED
            elif s.startswith("rename from "):
                edit_type = EDIT_TYPE.RENAMED
                old_filename = _unquote_git_path(s[len("rename from "):])
            elif s.startswith("rename to "):
                edit_type = EDIT_TYPE.RENAMED
                # The diff header is ambiguous when paths contain " b/".
                rename_to = _unquote_git_path(s[len("rename to "):])
        if src_prefix is None and minus_raw is not None and plus_raw is not None:
            minus_clean = _clean_file_header_path(minus_raw)
            plus_clean = _clean_file_header_path(plus_raw)
            if minus_clean != "/dev/null" and plus_clean != "/dev/null":
                inferred = _infer_prefixes(minus_clean, plus_clean)
                if inferred is not None:
                    src_prefix, dst_prefix = inferred
        if minus_raw is not None:
            a_path = _normalize_path(minus_raw, src_prefix)
        if plus_raw is not None:
            b_path = _normalize_path(plus_raw, dst_prefix)
        if rename_to is not None:
            b_path = rename_to
        if (
            edit_type not in (EDIT_TYPE.ADDED, EDIT_TYPE.DELETED)
            and a_path != b_path
            and old_filename is None
            and a_path
        ):
            old_filename = a_path

        # Best-effort reconstruct head/base file content from hunk lines.
        base_lines: list[str] = []
        head_lines: list[str] = []
        in_hunk = False
        for ln in section:
            if ln.startswith("@@"):
                in_hunk = True
                continue
            if not in_hunk:
                continue
            # diff metadata lines that can appear mid-section
            if ln.startswith("\\ No newline"):
                continue
            if ln.startswith("+"):
                head_lines.append(ln[1:])
            elif ln.startswith("-"):
                base_lines.append(ln[1:])
            elif ln.startswith(" "):
                base_lines.append(ln[1:])
                head_lines.append(ln[1:])
            # other lines (e.g. index/+++/---) are ignored for content reconstruction

        filename = b_path or a_path
        patch = to_hunk_only_patch("".join(section))
        num_plus_lines, num_minus_lines = count_patch_lines(patch)
        files.append(FilePatchInfo(
            base_file="".join(base_lines),
            head_file="".join(head_lines),
            patch=patch,
            filename=filename,
            edit_type=edit_type,
            old_filename=old_filename,
            num_plus_lines=num_plus_lines,
            num_minus_lines=num_minus_lines,
            head_file_is_complete=False,
        ))
    return files


class DiffInputProvider(GitProvider):
    """GitProvider over a supplied unified diff. Constructed like every other provider
    with a single positional ``pr_url`` arg (unused here); reads the parsed diff,
    languages and title from MOSAICO.INPUT on the (context) settings."""

    def __init__(self, pr_url: str | None = None):
        self.pr_url = pr_url
        mosaico_input = get_settings().get("MOSAICO.INPUT", {}) or {}
        self.diff_files: list[FilePatchInfo] = list(mosaico_input.get("files", []) or [])
        self._languages = dict(mosaico_input.get("languages", {}) or {})
        self._title = mosaico_input.get("title", "") or ""
        self._source_url = mosaico_input.get("source_url")
        self.pr = _PullRequestMimic(self._title, self.diff_files)

    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        # Preserve repository identity when the router fetched a public PR diff.
        # A pasted patch has no repository, author, labels or branch metadata.
        repo = ""
        if self._source_url:
            path = unquote(urlsplit(self._source_url).path).strip("/")
            repo = re.split(r"/(?:-/)?(?:pull|pulls|merge_requests|pullrequest|pull-requests)/", path)[0]
        # The display title is a URL or "Supplied diff", not the hosted PR title.
        return policy_metadata(title=None, sender="", repo_full_name=repo,
                               source_branch="", target_branch="")

    # ---- INPUT methods (real) ----
    def is_supported(self, capability: str) -> bool:
        # Steer commands to the simplest render branches (no gfm table, no inline comments, no labels).
        return False

    def get_diff_files(self) -> list[FilePatchInfo]:
        metadata_files, ignore_complete = filter_ignored_with_status(list(self.diff_files), platform="mosaico")
        self.filtered_diff_file_names = partition_files_by_language_filter(metadata_files)[1] if ignore_complete else []
        return self.diff_files

    def get_files(self) -> list:
        return [f.filename for f in self.diff_files]

    def get_languages(self):
        return self._languages

    def get_pr_branch(self):
        return ""

    def get_commit_messages(self) -> str:
        return ""

    def get_pr_description_full(self) -> str:
        return ""

    def get_user_id(self):
        return -1

    def get_repo_settings(self):
        return ""

    # ---- publish / label / comment / reaction (safe no-op stubs) ----
    def publish_description(self, pr_title: str, pr_body: str):
        pass

    def publish_code_suggestions(self, code_suggestions: list) -> bool:
        return True

    def publish_comment(self, pr_comment: str, is_temporary: bool = False):
        pass

    def publish_inline_comment(self, body: str, relevant_file: str,
                               relevant_line_in_file: str, original_suggestion=None):
        pass

    def publish_inline_comments(self, comments: list):
        pass

    def remove_initial_comment(self):
        pass

    def remove_comment(self, comment):
        pass

    def get_issue_comments(self):
        return []

    def publish_labels(self, labels):
        pass

    def get_pr_labels(self, update=False):
        return []

    def add_eyes_reaction(self, issue_comment_id: int, disable_eyes: bool = False) -> int | None:
        return None

    def remove_reaction(self, issue_comment_id: int, reaction_id: int) -> bool:
        return True
