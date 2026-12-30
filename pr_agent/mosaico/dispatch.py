"""Text router: turn inbound MOSAICO text into a pr-agent command and return the
rendered markdown.

Three paths:
  (a) a host PR URL  -> fetch the public unified diff by appending '.diff', then
      route through the token-free mosaico_diff provider.  Fails honestly if the
      repo is private / host unsupported.
  (b) a supplied unified diff -> set MOSAICO.INPUT + CONFIG.GIT_PROVIDER="mosaico_diff"
      on the context settings, run the verb via DiffInputProvider.
  (c) free-text with no PR URL and no diff -> honest guidance (ask needs a PR/diff).

Inbound text may be a whole forwarded conversation, one part per turn: "{role}: {content}".

Capture is DEFENSIVE everywhere: get_settings().get("data", {}).get("artifact", "")
(several command paths never set it, and handle_request swallows exceptions -> False).
route_and_run_result NEVER raises; on failure/empty it returns an honest fallback string."""
import asyncio
import re
from collections import deque
from contextvars import ContextVar
from typing import NamedTuple

import aiohttp

from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.language_handler import build_language_file_matcher
from pr_agent.algo.url_safety import (
    MAX_SAFE_REDIRECTS,
    with_safe_redirects,
)
from pr_agent.algo.url_safety import (
    url_is_safe as _url_is_safe,
)
from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger
from pr_agent.mosaico.diff_provider import parse_unified_diff
from pr_agent.mosaico.native import LabelledTaskHandler

_VALID_VERBS = ("review", "improve", "describe", "ask")
_DEFAULT_VERB = "review"

_DIFF_FETCH_TIMEOUT_S = 20
_DIFF_FETCH_MAX_BYTES = 4_000_000  # ~4 MB; larger diffs exceed model context anyway
_DIFF_FETCH_MAX_REDIRECTS = MAX_SAFE_REDIRECTS

# PR-URL detection: github/gitlab/bitbucket/azure-style hosts with a PR/MR path.
_URL_TOKEN_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PR_PATH_RE = re.compile(r"/(?:pull|pulls|merge_requests|pullrequest|pull-requests)/\d+", re.IGNORECASE)
_VERB_TOKEN_RE = re.compile(rf"/?({'|'.join(_VALID_VERBS)})\b")

# Diff detection: a ```diff fence or a raw unified-diff header.
_DIFF_FENCE_RE = re.compile(r"```\s*diff", re.IGNORECASE)
_DIFF_HEADER_RE = re.compile(r"^diff --git ", re.MULTILINE)
_UNIFIED_HUNK_RE = re.compile(r"^@@ .* @@", re.MULTILINE)

_DIFF_START_RE = re.compile(r"^(?:diff --git |@@ )")
_DIFF_BODY_LINE_RE = re.compile(
    r"^(?:diff --git |index [0-9a-fA-F]|--- |\+\+\+ |@@ "
    r"|(?:old|new) mode \d|(?:new|deleted) file mode \d"
    r"|(?:similarity|dissimilarity) index \d|rename (?:from|to) |copy (?:from|to) "
    r"|Binary files .*differ$|GIT binary patch$"
    r"|[ +\-\\]|$)"
)

# The live label is "agent", not "assistant" — matching only "assistant" is a no-op live.
_ROLE_LINE_RE = re.compile(r"^(user|agent|assistant)[ \t]*:[ \t]*", re.IGNORECASE)
_USER_ROLES = ("user",)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|avoid|skip|without|don'?t|do\s+not|instead\s+of|rather\s+than)\b"
    r"(?:\s+\w+){0,2}\s*/?$",
    re.IGNORECASE,
)

# The "not" guard keeps "do not review" an instruction; a real question still has its '?'.
_QUESTION_OPENER_RE = re.compile(
    r"\s*(what|why|how|when|where|who|which|is|are|does|do|can|should)\b(?!\s+not\b)", re.IGNORECASE
)


# The staged native handler factory of the request being routed; None keeps the shipping handler.
_ai_handler: ContextVar = ContextVar("mosaico_ai_handler", default=None)


def _new_agent(agent_class, command):
    handler = _ai_handler.get()
    if isinstance(handler, LabelledTaskHandler):
        handler = handler.for_command(command)
    return agent_class() if handler is None else agent_class(ai_handler=handler)


class RouteResult(NamedTuple):
    """Routing outcome: rendered text + whether it succeeded (drives A2A complete vs failed)."""
    text: str
    ok: bool


class _Turn(NamedTuple):
    role: str
    content: str

    @property
    def is_user(self) -> bool:
        return self.role in _USER_ROLES


def _split_turns(text: str) -> list["_Turn"]:
    """Conservative on purpose: a blob must open with a role label AND carry at least two."""
    if not text:
        return []
    lines = text.split("\n")
    starts = [i for i, line in enumerate(lines) if _ROLE_LINE_RE.match(line)]
    if len(starts) < 2:
        return []
    first_content = next((i for i, line in enumerate(lines) if line.strip()), None)
    if starts[0] != first_content:
        return []
    turns = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        m = _ROLE_LINE_RE.match(lines[start])
        body = "\n".join([lines[start][m.end():]] + lines[start + 1:end])
        turns.append(_Turn(m.group(1).lower(), body.strip("\n")))
    return turns


def _routing_prefix(text: str) -> str:
    """Bound detection work without turning a cut token into a different PR/verb."""
    limit = get_settings().get("MOSAICO.ROUTING_SCAN_MAX_CHARS", 65536)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("mosaico.routing_scan_max_chars must be a positive integer")
    text = text or ""
    end = min(len(text), limit)
    if end < len(text) and not text[end].isspace():
        while end and not text[end - 1].isspace():
            end -= 1
    return text[:end]


def _explicit_verb(text: str) -> str | None:
    """Return the first non-negated command, scanning each whitespace token once."""
    low = _routing_prefix(text).lower()
    prior_starts = deque(maxlen=4)
    for token in re.finditer(r"\S+", low):
        match = _VERB_TOKEN_RE.match(token.group())
        if match:
            at = token.start() + match.start(1)
            start = prior_starts[0] if prior_starts else token.start()
            if not _NEGATION_RE.search(low[start:at]):
                return match.group(1)
        prior_starts.append(token.start())
    return None


def _reads_as_question(text: str) -> bool:
    low = (text or "").lower()
    return "?" in low or bool(_QUESTION_OPENER_RE.match(low))


def _resolve_verb(user_segments: list) -> str:
    prose = [_diff_prose(seg) for seg in user_segments]
    if not prose:
        return _DEFAULT_VERB
    verb = _explicit_verb(prose[0])
    if verb:
        return verb
    if _reads_as_question(prose[0]):
        return "ask"
    for older in prose[1:]:
        verb = _explicit_verb(older)
        if verb:
            return verb
    return _DEFAULT_VERB


def _find_pr_url(text: str):
    for candidate in _URL_TOKEN_RE.finditer(_routing_prefix(text)):
        url = candidate.group()
        path = _PR_PATH_RE.search(url)
        if path:
            return url[:path.end()]
    return None


def _looks_like_diff(text: str) -> bool:
    if not text:
        return False
    return bool(_DIFF_FENCE_RE.search(text) or _DIFF_HEADER_RE.search(text) or _UNIFIED_HUNK_RE.search(text))


def _diff_fence_opening(line: str) -> tuple[str, str] | None:
    """Split a line ending in a ```diff fence into (text before the fence, the backticks)."""
    head = line.rstrip()
    if head[-4:].lower() != "diff":
        return None
    head = head[:-4].rstrip(" \t")
    before = head.rstrip("`")
    if len(head) - len(before) < 3:
        return None
    return before, head[len(before):]


def _split_fenced_diffs(text: str) -> tuple[list[str], str]:
    """Return the bodies of the ```diff blocks in text, and the text with those blocks replaced by a space.

    A block closes only on a line of backticks at least as long as its opening fence. Diff lines start
    with ' ', '+', '-' or '\\', so a ``` inside a changed or context line stays part of the diff.
    An unclosed block is left in the text.
    """
    bodies, prose = [], []
    body, fence, before_fence = None, "", ""
    for line in text.splitlines(keepends=True):
        if body is None:
            opening = _diff_fence_opening(line)
            if opening:
                (before_fence, fence), body = opening, [line]
            else:
                prose.append(line)
        elif (closing := line.rstrip()).startswith(fence) and not closing.strip("`"):
            bodies.append("".join(body[1:]))
            prose.extend((before_fence, " "))
            body = None
        else:
            body.append(line)
    if body is not None:
        prose.extend(body)
    return bodies, "".join(prose)


def _extract_diff(text: str) -> str:
    """Return the unified-diff body, unwrapping a ```diff fence if present."""
    fences, _ = _split_fenced_diffs(text)
    if fences:
        return fences[-1]
    return text


def _diff_prose(text: str) -> str:
    """The natural-language prose around a supplied diff, used for verb detection so
    punctuation inside the patch body ('?' in a ternary/regex/comment) does not flip the
    default 'review' into 'ask'. A genuine question in the surrounding prose (e.g.
    'what changed here?') is preserved."""
    # Drop a fenced ```diff ... ``` block entirely.
    fences, without_fence = _split_fenced_diffs(text)
    if fences:
        return without_fence
    kept, in_diff = [], False
    for line in text.split("\n"):
        if _DIFF_START_RE.match(line):
            in_diff = True
            continue
        if in_diff:
            if _DIFF_BODY_LINE_RE.match(line):
                continue
            in_diff = False
        kept.append(line)
    return "\n".join(kept)


def _capture_artifact() -> str:
    data = get_settings().get("data", {}) or {}
    return (data.get("artifact", "") or "").strip()


def _empty_fallback(verb: str) -> str:
    return f"PR-Agent {verb}: no output produced (e.g. no files/changes detected)."


def _error_fallback(verb: str) -> str:
    return f"PR-Agent could not complete the {verb} (internal error; see agent logs)."


def _ask_needs_context_fallback() -> str:
    """Honest guidance for a context-free input (no PR URL, no diff). Every verb needs a
    PR/diff to act on, so we return guidance rather than invoking a command that would fail."""
    return "PR-Agent requires a PR URL or a supplied diff."


async def _fetch_public_diff(pr_url: str) -> str | None:
    """Fetch the public unified diff for a GitHub/GitLab PR/MR URL by appending '.diff'.
    Returns the diff text, or None on any failure. No auth - public repos only. SSRF-guarded:
    https-only and the host (and every redirect hop) must resolve to public IPs; degrades to
    None so the caller fails honestly."""
    diff_url = pr_url + ".diff"
    headers = {"User-Agent": "pr-agent-mosaico"}
    try:
        timeout = aiohttp.ClientTimeout(total=_DIFF_FETCH_TIMEOUT_S)
        async with (
            asyncio.timeout(_DIFF_FETCH_TIMEOUT_S),
            aiohttp.ClientSession(timeout=timeout, headers=headers) as session,
        ):
            async def _consume(response, url):
                if response.status != 200:
                    get_logger().info(f"MOSAICO: diff fetch {url} -> HTTP {response.status}")
                    return None
                # StreamReader.read(n) returns only buffered bytes; drain in chunks with a cap.
                chunks = []
                total = 0
                async for chunk in response.content.iter_chunked(65536):
                    total += len(chunk)
                    if total > _DIFF_FETCH_MAX_BYTES:
                        get_logger().info(f"MOSAICO: diff fetch {url} exceeds size cap; skipping.")
                        return None
                    chunks.append(chunk)
                raw = b"".join(chunks)
                text = raw.decode("utf-8", errors="replace")
                return text if text.strip() else None

            result = await with_safe_redirects(
                session,
                diff_url,
                _consume,
                max_redirects=_DIFF_FETCH_MAX_REDIRECTS,
                validator=_url_is_safe,
            )
            if result is None:
                get_logger().info(f"MOSAICO: diff fetch produced no diff for {diff_url}")
            return result
    except Exception as e:
        get_logger().info(f"MOSAICO: diff fetch failed for {diff_url}: {e}")
        return None


def _pr_fetch_failed_fallback(pr_url: str) -> str:
    return (f"PR-Agent could not fetch a public diff for {pr_url} "
            f"(private repo, unsupported host such as Azure DevOps/Bitbucket, "
            f"or the host blocked the request). "
            f"Paste the unified diff directly, or supply a git access token.")


async def _run_pr_agent(target: str, verb: str) -> "RouteResult":
    """Run a review/improve/describe verb via PRAgent.handle_request, defensively.
    publish_output=false makes the commands render into get_settings().data instead of the real PR;
    propagate_command_errors makes them re-raise, so a failure cannot read back as an empty run."""
    from pr_agent.agent.pr_agent import PRAgent
    settings = get_settings()
    propagate_before = settings.get("CONFIG.PROPAGATE_COMMAND_ERRORS", False)
    try:
        ok = await _new_agent(PRAgent, verb).handle_request(
            target,
            ["/" + verb, "--config.publish_output=false", "--config.publish_output_progress=false",
             "--config.propagate_command_errors=true"],
        )
    finally:
        settings.set("CONFIG.PROPAGATE_COMMAND_ERRORS", propagate_before)
    if ok is RequestOutcome.SKIPPED:
        return RouteResult("Request ignored by policy.", ok=True)
    if ok is False:
        return RouteResult(_error_fallback(verb), ok=False)
    artifact = _capture_artifact()
    return RouteResult(artifact, ok=True) if artifact else RouteResult(_empty_fallback(verb), ok=True)


async def _run_ask(target: str, question: str) -> "RouteResult":
    """Use the same policy boundary as other verbs; preserve literal question text."""
    from pr_agent.agent.pr_agent import PRAgent
    settings = get_settings()
    settings.set("data.answer", "")
    propagate_before = settings.get("CONFIG.PROPAGATE_COMMAND_ERRORS", False)
    try:
        ok = await _new_agent(PRAgent, "ask").handle_request(
            target, ["ask", encode_user_text_arg(question), "--config.publish_output=false",
                     "--config.publish_output_progress=false", "--config.propagate_command_errors=true"],
        )
    finally:
        settings.set("CONFIG.PROPAGATE_COMMAND_ERRORS", propagate_before)
    if ok is RequestOutcome.SKIPPED:
        return RouteResult("Request ignored by policy.", ok=True)
    if ok is False:
        return RouteResult(_error_fallback("ask"), ok=False)
    answer = (settings.get("data.answer", "") or "").strip()
    return RouteResult(answer, ok=True) if answer else RouteResult(_empty_fallback("ask"), ok=True)


def _simple_languages(files) -> dict:
    """Return configured language-name counts, tolerating an empty file list."""
    language_map = get_settings().get("language_extension_map_org", {}) or {}
    get_language = build_language_file_matcher(language_map)
    langs = {}
    for f in files:
        name = getattr(f, "filename", "") or ""
        language = get_language(name)
        if language:
            langs[language] = langs.get(language, 0) + 1
    return langs


async def _run_on_diff(diff_body: str, verb: str, text: str, title: str, empty_ok: bool = True) -> "RouteResult":
    """Parse a unified diff, install it as MOSAICO.INPUT under the mosaico_diff provider,
    and run the verb (token-free). Empty parse -> empty fallback (ok=True) when empty_ok is
    True (supplied-diff path); failure (ok=False) when empty_ok is False (PR-URL path, where
    an empty parse indicates the fetched body was not a real diff)."""
    parsed = parse_unified_diff(diff_body)
    if not parsed:
        if empty_ok:
            return RouteResult(_empty_fallback(verb), ok=True)
        return RouteResult(_pr_fetch_failed_fallback(title), ok=False)
    settings = get_settings()
    settings.set("MOSAICO.INPUT", {
        "files": parsed,
        "languages": _simple_languages(parsed),
        "title": title,
        "source_url": title if not empty_ok else None,
    })
    settings.set("CONFIG.GIT_PROVIDER", "mosaico_diff")
    if verb == "ask":
        return await _run_ask("mosaico://supplied-diff", text)
    return await _run_pr_agent("mosaico://supplied-diff", verb)


async def route_and_run_result(
    user_text: str, *, context_history: list[str] | None = None, ai_handler=None,
) -> "RouteResult":
    """Route inbound text; keep A2A context_history as literal user messages. Never raises.

    ``ai_handler`` is the staged native handler factory for this request alone, and None keeps the shipping one."""
    token = _ai_handler.set(ai_handler)
    try:
        return await _route_text(user_text, context_history)
    finally:
        _ai_handler.reset(token)


async def _route_text(user_text: str, context_history: list[str] | None) -> "RouteResult":
    try:
        text = user_text or ""
        # Keep A2A message boundaries explicit; only parse role labels for a
        # standalone forwarded conversation blob.
        if context_history is None:
            turns = _split_turns(text)
        else:
            turns = [_Turn("user", turn) for turn in [*context_history, text]]
        user_segments = [t.content for t in reversed(turns) if t.is_user] or [text]
        context_segments = [t.content for t in reversed(turns)] or [text]

        verb = _resolve_verb(user_segments)
        question = user_segments[0]

        for segment in context_segments:
            pr_url = _find_pr_url(segment)
            if pr_url:
                diff_body = await _fetch_public_diff(pr_url)
                if not diff_body:
                    return RouteResult(_pr_fetch_failed_fallback(pr_url), ok=False)
                return await _run_on_diff(diff_body, verb, question, title=pr_url, empty_ok=False)

            if _looks_like_diff(segment):
                return await _run_on_diff(_extract_diff(segment), verb, question, title="Supplied diff")

        # Path (c): free-text with no PR URL and no supplied diff. PRQuestions needs a
        # diff/PR to answer, so return honest guidance rather than a false internal error.
        return RouteResult(_ask_needs_context_fallback(), ok=True)
    except Exception:
        get_logger().exception("MOSAICO: route_and_run_result failed")
        return RouteResult(_error_fallback("request"), ok=False)
