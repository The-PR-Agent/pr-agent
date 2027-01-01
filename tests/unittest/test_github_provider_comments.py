"""
Tests for GitHub provider inline comment creation, publishing fallback,
and multi-line code suggestion payload shape.

These tests use ``GithubProvider.__new__(GithubProvider)`` to bypass network-bound
``__init__`` and inject minimal fake collaborators. No real GitHub API access.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlparse

import pytest
from github import GithubException
from github.PullRequest import PullRequest
from github.PullRequestComment import PullRequestComment
from requests.exceptions import RequestException

from pr_agent.git_providers import github_provider as gh_module
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.git_providers.github_provider import GithubProvider


class _FakeGithubException(GithubException):
    """A real GithubException with a shorter constructor for the provider's ``e.status`` check."""

    def __init__(self, status, data=None):
        super().__init__(status, data or {}, {})


class _FakePR:
    """Captures create_review calls; can be configured to raise on the first call."""

    def __init__(self, raise_on_first=None):
        self.create_review_calls = []
        self.create_review_comment_calls = []
        self._raise_on_first = raise_on_first
        self._calls = 0

    def create_review_comment(self, body, commit, path, subject_type=None):
        self.create_review_comment_calls.append({
            "body": body,
            "commit": commit,
            "path": path,
            "subject_type": subject_type,
        })
        return SimpleNamespace(id=2)

    def create_review(self, commit=None, event=None, comments=None):
        self._calls += 1
        self.create_review_calls.append({"commit": commit, "event": event, "comments": comments})
        if self._raise_on_first is not None and self._calls == 1:
            exc = self._raise_on_first
            self._raise_on_first = None
            raise exc
        return SimpleNamespace(id=1)


def _make_provider(pr=None, max_chars=65000):
    p = GithubProvider.__new__(GithubProvider)
    p.pr = pr if pr is not None else _FakePR()
    p.repo = "owner/repo"
    p.pr_num = 1
    p.max_comment_chars = max_chars
    p.last_commit_id = SimpleNamespace(sha="deadbeef")
    p.diff_files = []
    p.base_url = "https://api.github.com"
    return p


class _CommentPageRequester:
    per_page = 100
    is_not_lazy = False
    url = "https://api.github.test/repos/owner/repo/issues/1/comments"

    def __init__(self, count, page_size):
        self.count = count
        self.page_size = page_size
        self.pages = []
        self.bodies = {}

    def requestJsonAndCheck(self, method, url, parameters=None, headers=None):
        parsed = urlparse(url)
        assert method == "GET" and parsed.path == urlparse(self.url).path
        params = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
        params.update(parameters or {})
        assert int(params.get("per_page", 100)) == 100
        page = int(params.get("page", 1))
        self.pages.append(page)
        last = max(1, (self.count + self.page_size - 1) // self.page_size)
        links = [(last, "last")] if last > 1 else []
        if page < last:
            links.append((page + 1, "next"))
        if page > 1:
            links.append((page - 1, "prev"))
        response_headers = {"link": ", ".join(
            f'<{self.url}?per_page=100&page={number}>; rel="{relation}"'
            for number, relation in links
        )} if links else {}
        start = (page - 1) * self.page_size + 1
        end = min(page * self.page_size, self.count)
        return response_headers, [
            {"id": number, "url": f"{self.url}/{number}",
             "body": self.bodies.get(number, "## Legacy review" if number == self.count else "ordinary")}
            for number in range(start, end + 1)
        ]


def _make_comment_page_provider(reported, actual, page_size=100):
    requester = _CommentPageRequester(actual, page_size)
    attributes = {"issue_url": requester.url.removesuffix("/comments")}
    if reported is not None:
        attributes["comments"] = reported
    provider = _make_provider(PullRequest(requester, {}, attributes, completed=True))
    provider.github_client = SimpleNamespace(per_page=requester.per_page)
    return provider, requester


@pytest.mark.parametrize(
    ("reported", "actual", "page_size", "max_gets"),
    [
        (0, 0, 100, 1),
        (1, 1, 100, 1),
        (10, 10, 100, 1),
        (99, 99, 100, 1),
        (100, 100, 100, 2),
        (101, 101, 100, 2),
        (1000, 1000, 100, 2),
        (99, 101, 100, 3),
        (50, 1000, 100, 3),
        (None, 10, 100, 2),
        (True, 10, 100, 2),
        (-1, 10, 100, 2),
        # Simulate short responses that still advertise a next link for per_page=100.
        (10, 101, 30, 6),
    ],
)
def test_newest_issue_comments_preserve_sdk_pagination(reported, actual, page_size, max_gets):
    provider, requester = _make_comment_page_provider(reported, actual, page_size)

    comments = provider.get_issue_comments_newest_first()
    newest = next(iter(comments), None)

    assert (newest.id if newest is not None else None) == (actual or None)
    # Allow future SDK versions to reduce requests on the unchanged fallback path.
    assert 1 <= len(requester.pages) <= max_gets
    pages = list(requester.pages)
    first_ids = [comment.id for comment in comments]
    assert first_ids == list(range(actual, 0, -1))
    if actual < 100:
        # Repeat the traversal for the identity/legacy fallback contract.
        assert [comment.id for comment in comments] == first_ids
        assert requester.pages == pages


@pytest.mark.parametrize(("older_has_identity", "expected_id"), [(False, 2), (True, 1)])
def test_short_thread_preserves_persistent_identity_and_legacy_scans(older_has_identity, expected_id):
    provider, requester = _make_comment_page_provider(2, 2)
    identity = "<!-- pr-agent:review:full -->"
    if older_has_identity:
        requester.bodies[1] = f"## Legacy review\n\n{identity}"

    comment, _ = next(GitProvider._iter_persistent_comments(
        provider, [identity, "## Legacy review"], identity_marker=identity,
    ))

    assert comment.id == expected_id
    assert requester.pages == [1]


@pytest.mark.parametrize(("comment_id", "expected_ids"), [(1, [1, 2]), (2, [1, 2]), (99, [])])
def test_get_review_thread_comments_uses_list_payload_without_refetching(comment_id, expected_ids):
    requester = MagicMock()
    requester.requestJsonAndCheck.side_effect = AssertionError("The list response already contains the thread IDs")
    payloads = [{"id": 1}, {"id": 3}, {"id": 2, "in_reply_to_id": 1}, {"id": 4, "in_reply_to_id": 3}]
    # List-built objects remain completable; root payloads deliberately omit in_reply_to_id.
    comments = [PullRequestComment(requester, {}, {
        **payload, "url": f"https://api.github.com/repos/owner/repo/pulls/comments/{payload['id']}",
    }) for payload in payloads]
    provider = _make_provider(SimpleNamespace(get_comments=lambda: comments))

    thread = provider.get_review_thread_comments(comment_id)

    assert [comment.id for comment in thread] == expected_ids
    requester.requestJsonAndCheck.assert_not_called()


@pytest.mark.parametrize(
    ("output", "max_chars", "expected"),
    [
        pytest.param("short", 10, "short", id="short"),
        pytest.param("exact", 5, "exact", id="exact"),
        pytest.param("x" * 20, 10, ("x" * 7) + "...", id="truncated"),
        pytest.param("abcdef", -1, "", id="negative-limit"),
        pytest.param("abcdef", 0, "", id="zero-limit"),
        pytest.param("abcdef", 1, ".", id="one-character-limit"),
        pytest.param("abcdef", 2, "..", id="two-character-limit"),
        pytest.param("abcdef", 3, "...", id="three-character-limit"),
        pytest.param("😀" * 5, 4, "😀...", id="unicode-code-points"),
    ],
)
def test_limit_output_characters_respects_total_limit(output, max_chars, expected):
    provider = _make_provider()

    result = provider.limit_output_characters(output, max_chars)

    assert result == expected
    if max_chars >= 0:
        assert len(result) <= max_chars


def test_edit_comment_returns_false_on_github_failure():
    provider = _make_provider()
    comment = MagicMock()
    comment.edit.side_effect = gh_module.GithubException(500, "edit failed", {})

    assert provider.edit_comment(comment, "updated body") is False


def test_thread_reply_preserves_void_success_and_truncation():
    provider = _make_provider(max_chars=10)
    requester = MagicMock()
    requester.requestJsonAndCheck.return_value = ({}, {})
    provider.pr._requester = requester

    assert provider.reply_to_comment_from_comment_id(42, "x" * 20) is None
    requester.requestJsonAndCheck.assert_called_once_with(
        "POST", "https://api.github.com/repos/owner/repo/pulls/1/comments/42/replies",
        input={"body": "xxxxxxx..."},
    )


@pytest.mark.parametrize("error", [GithubException(500, "reply failed", {}), RequestException("network error")])
def test_thread_reply_propagates_failure_without_retry(error):
    provider = _make_provider()
    requester = MagicMock()
    requester.requestJsonAndCheck.side_effect = error
    provider.pr._requester = requester

    with pytest.raises(type(error)) as caught:
        provider.reply_to_comment_from_comment_id(42, "answer")

    assert caught.value is error
    requester.requestJsonAndCheck.assert_called_once()


@pytest.mark.parametrize(
    ("deployment_type", "agent_login", "comment_login", "expected"),
    [
        ("user", "pr-agent", "pr-agent", True),
        ("user", "pr-agent", "human", False),
        ("app", "review-app[bot]", "review-app[bot]", True),
        ("app", "review-app[bot]", "review-app[bot]-human", False),
    ],
)
def test_comment_authorship_uses_authenticated_github_identity(
    deployment_type, agent_login, comment_login, expected
):
    provider = _make_provider()
    provider.deployment_type = deployment_type
    provider.github_user_id = agent_login
    comment = SimpleNamespace(user=SimpleNamespace(login=comment_login))

    assert provider.is_comment_authored_by_pr_agent(comment) is expected


# ---------------------------------------------------------------------------
# create_inline_comment
# ---------------------------------------------------------------------------

def test_create_inline_comment_returns_line_payload(monkeypatch):
    """When a position is resolved, payload must include body/path/position."""
    provider = _make_provider()

    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda diff_files, rel_file, rel_line, abs_pos: (5, 42),
    )

    payload = provider.create_inline_comment("LGTM", "src/foo.py", "x = 1")

    assert payload == {"body": "LGTM", "path": "src/foo.py", "position": 5}


def test_create_inline_comment_returns_file_payload_when_position_unresolved(monkeypatch):
    """Keep unresolved findings visible as file-level review comments."""
    provider = _make_provider()

    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *a, **kw: (-1, -1),
    )

    payload = provider.create_inline_comment("body", "src/foo.py", "x = 1")
    assert payload == {
        "body": "body",
        "path": "src/foo.py",
        "subject_type": "file",
    }


def test_publish_inline_comment_uses_file_comment_endpoint_for_unresolved_position(monkeypatch):
    """File-level fallbacks must not be sent through create_review."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)

    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *args, **kwargs: (-1, -1),
    )

    provider.publish_inline_comment("body", "src/foo.py", "x = 1")

    assert fake_pr.create_review_calls == []
    assert fake_pr.create_review_comment_calls == [{
        "body": "body",
        "commit": provider.last_commit_id,
        "path": "src/foo.py",
        "subject_type": "file",
    }]


def test_create_inline_comment_normalizes_backticked_file_path(monkeypatch):
    """Use the repository path without Markdown wrapping for lookup and publication."""
    provider = _make_provider()
    recorded = {}

    def recording_resolver(diff_files, rel_file, rel_line, abs_pos):
        recorded["rel_file"] = rel_file
        return (3, 9)

    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        recording_resolver,
    )

    payload = provider.create_inline_comment("b", "  `src/foo.py`  ", "x = 1")

    assert recorded["rel_file"] == "src/foo.py"
    assert payload["path"] == "src/foo.py"


def test_create_inline_comment_normalizes_backticked_file_level_fallback(monkeypatch):
    """Use the normalized repository path when a backticked finding has no line anchor."""
    provider = _make_provider()
    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *a, **kw: (-1, -1),
    )

    payload = provider.create_inline_comment("body", "  `src/foo.py`  ", "x = 1")

    assert payload == {
        "body": "body",
        "path": "src/foo.py",
        "subject_type": "file",
    }


def test_create_inline_comment_payload_strips_surrounding_whitespace(monkeypatch):
    """Whitespace-only test: payload path is .strip()'d before being returned."""
    provider = _make_provider()
    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *a, **kw: (3, 9),
    )

    payload = provider.create_inline_comment("b", "  src/foo.py  ", "x = 1")
    assert payload["path"] == "src/foo.py"


def test_create_inline_comment_limits_body_length(monkeypatch):
    """Body longer than max_comment_chars must be truncated with trailing '...'."""
    provider = _make_provider(max_chars=10)
    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *a, **kw: (1, 1),
    )

    long_body = "A" * 50
    payload = provider.create_inline_comment(long_body, "f.py", "line")

    assert payload["body"].endswith("...")
    assert payload["body"] == "A" * 7 + "..."
    assert len(payload["body"]) == provider.max_comment_chars


def test_create_inline_comment_does_not_truncate_short_body(monkeypatch):
    provider = _make_provider(max_chars=100)
    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *a, **kw: (1, 1),
    )

    payload = provider.create_inline_comment("short", "f.py", "line")
    assert payload["body"] == "short"


# ---------------------------------------------------------------------------
# publish_inline_comment(s)
# ---------------------------------------------------------------------------

def test_publish_inline_comment_delegates_to_create_review(monkeypatch):
    """Single-comment publish path should result in a create_review call."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)
    monkeypatch.setattr(
        gh_module,
        "find_line_number_of_relevant_line_in_file",
        lambda *a, **kw: (2, 7),
    )

    provider.publish_inline_comment("hi", "src/foo.py", "x = 1")

    assert len(fake_pr.create_review_calls) == 1
    call = fake_pr.create_review_calls[0]
    assert call["commit"].sha == "deadbeef"
    assert call["comments"] == [{"body": "hi", "path": "src/foo.py", "position": 2}]


def test_publish_inline_comments_non_422_reraises():
    """Non-422 exceptions during create_review must propagate (no fallback)."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=500))
    provider = _make_provider(pr=fake_pr)

    with pytest.raises(_FakeGithubException) as excinfo:
        provider.publish_inline_comments(
            [{"body": "b", "path": "f.py", "position": 1}]
        )
    assert excinfo.value.status == 500
    # Only the original failing call was attempted - no fallback create_review.
    assert len(fake_pr.create_review_calls) == 1


def test_publish_inline_comments_disable_fallback_reraises_422():
    """When disable_fallback=True even a 422 must not trigger the fallback path."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)

    with pytest.raises(_FakeGithubException):
        provider.publish_inline_comments(
            [{"body": "b", "path": "f.py", "position": 1}],
            disable_fallback=True,
        )
    assert len(fake_pr.create_review_calls) == 1


def test_publish_inline_comments_422_triggers_fallback(monkeypatch):
    """On 422 the provider should invoke the verification-based fallback."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)

    called = {"n": 0, "args": None}

    def fake_fallback(comments):
        called["n"] += 1
        called["args"] = comments

    provider._publish_inline_comments_fallback_with_verification = fake_fallback

    comments = [{"body": "b", "path": "f.py", "position": 1}]
    provider.publish_inline_comments(comments)

    assert called["n"] == 1
    assert called["args"] == comments
    # The initial create_review attempt is the only one made directly here;
    # the fallback is stubbed out and would normally do further work.
    assert len(fake_pr.create_review_calls) == 1


def test_publish_inline_comments_fallback_failure_propagates(monkeypatch):
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)

    def broken_fallback(comments):
        raise RuntimeError("fallback boom")

    provider._publish_inline_comments_fallback_with_verification = broken_fallback

    with pytest.raises(RuntimeError, match="fallback boom"):
        provider.publish_inline_comments(
            [{"body": "b", "path": "f.py", "position": 1}]
        )


def test_publish_inline_comments_success_no_fallback():
    """On a clean create_review call no fallback should be invoked."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)

    sentinel = {"called": False}

    def should_not_run(_):
        sentinel["called"] = True

    provider._publish_inline_comments_fallback_with_verification = should_not_run

    provider.publish_inline_comments([{"body": "b", "path": "f.py", "position": 1}])

    assert sentinel["called"] is False
    assert len(fake_pr.create_review_calls) == 1


# ---------------------------------------------------------------------------
# publish_code_suggestions - multi-line vs single-line payload shape
# ---------------------------------------------------------------------------

def _stub_validation_passthrough(provider):
    """Bypass hunk-validation so we can directly assert the constructed payload."""
    provider.validate_comments_inside_hunks = lambda suggestions: suggestions


def test_publish_code_suggestions_multi_line_payload_shape():
    """Multi-line suggestions (end > start) must use start_line/start_side fields."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    captured = {}

    def capture(comments, disable_fallback=False):
        captured["comments"] = comments
        return True

    provider.publish_inline_comments = capture

    suggestions = [{
        "body": "```suggestion\nnew\n```",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 10,
        "relevant_lines_end": 14,
    }]

    assert provider.publish_code_suggestions(suggestions) is True

    assert "comments" in captured
    payload = captured["comments"][0]
    # publish_code_suggestions attaches internal '_dedup_body_fp' and '_dedup_code_fp'
    # fingerprints that publish_inline_comments consumes and strips before the GitHub API
    # call; they are not part of the API payload shape under test, so drop them first.
    assert "_dedup_body_fp" in payload
    assert "_dedup_code_fp" in payload
    payload = {
        key: value for key, value in payload.items()
        if key not in ("_dedup_body_fp", "_dedup_code_fp")
    }
    assert payload == {
        "body": "```suggestion\nnew\n```",
        "path": "src/foo.py",
        "line": 14,
        "start_line": 10,
        "start_side": "RIGHT",
    }
    # Multi-line payloads must NOT carry a top-level 'side'; GitHub infers it.
    assert "side" not in payload


def test_publish_code_suggestions_single_line_payload_shape():
    """When start == end the API shape differs: no start_line/start_side, side only."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    captured = {}
    provider.publish_inline_comments = lambda comments, disable_fallback=False: captured.setdefault("c", comments)

    suggestions = [{
        "body": "fix",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 7,
        "relevant_lines_end": 7,
    }]

    assert provider.publish_code_suggestions(suggestions) is True
    payload = captured["c"][0]
    # publish_code_suggestions attaches internal '_dedup_body_fp' and '_dedup_code_fp'
    # fingerprints that publish_inline_comments consumes and strips before the GitHub API
    # call; they are not part of the API payload shape under test, so drop them first.
    assert "_dedup_body_fp" in payload
    assert "_dedup_code_fp" in payload
    payload = {
        key: value for key, value in payload.items()
        if key not in ("_dedup_body_fp", "_dedup_code_fp")
    }
    assert payload == {
        "body": "fix",
        "path": "src/foo.py",
        "line": 7,
        "side": "RIGHT",
    }
    assert "start_line" not in payload and "start_side" not in payload


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param("**Suggestion:** fix\n```suggestion\n" + "A" * 100 + "\n```", "**Suggestion:** fix\n",
                     id="drops-suggestion-block"),
        pytest.param("A" * 100, "A" * 22 + "...", id="clamps-body-without-block"),
    ],
)
def test_publish_code_suggestions_limits_body_length(body, expected):
    """An oversized body drops its suggestion block before the clamp, so no truncated suggestion reaches GitHub."""
    provider = _make_provider(max_chars=25)

    payload = provider._build_code_suggestion_payload({
        "body": body,
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 7,
        "relevant_lines_end": 7,
    })

    assert payload["body"] == expected


def test_publish_code_suggestions_does_not_trim_short_body():
    provider = _make_provider(max_chars=25)

    payload = provider._build_code_suggestion_payload({
        "body": "```suggestion\nfix\n```",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 7,
        "relevant_lines_end": 7,
    })

    assert payload["body"] == "```suggestion\nfix\n```"


def test_publish_code_suggestions_skips_invalid_ranges():
    """Suggestions with missing/negative start, or end<start, must be skipped silently."""
    provider = _make_provider()
    _stub_validation_passthrough(provider)

    captured = {}
    provider.publish_inline_comments = lambda comments, disable_fallback=False: captured.setdefault("c", comments)

    suggestions = [
        {"body": "a", "relevant_file": "f.py",
         "relevant_lines_start": None, "relevant_lines_end": 5},
        {"body": "b", "relevant_file": "f.py",
         "relevant_lines_start": -1, "relevant_lines_end": 5},
        {"body": "c", "relevant_file": "f.py",
         "relevant_lines_start": 10, "relevant_lines_end": 3},
        {"body": "d", "relevant_file": "f.py",
         "relevant_lines_start": 4, "relevant_lines_end": 4},
    ]

    assert provider.publish_code_suggestions(suggestions) is True
    # Only the last (single-line) suggestion should be forwarded.
    assert len(captured["c"]) == 1
    assert captured["c"][0]["body"] == "d"


def test_publish_code_suggestions_returns_false_on_publish_error():
    """If publish_inline_comments raises, publish_code_suggestions returns False."""
    provider = _make_provider()
    _stub_validation_passthrough(provider)

    def boom(comments, disable_fallback=False):
        raise RequestException("nope")

    provider.publish_inline_comments = boom

    result = provider.publish_code_suggestions([{
        "body": "x", "relevant_file": "f.py",
        "relevant_lines_start": 1, "relevant_lines_end": 2,
    }])
    assert result is False


def test_publish_code_suggestions_422_fallback_all_dropped_returns_false(monkeypatch):
    """Regression test for #3223: When the 422 fallback drops all comments
    (0 verified, 0 repaired), publish_code_suggestions must return False so caller
    can trigger retry logic."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    # All comments are rejected during verification
    monkeypatch.setattr(
        provider,
        "_verify_code_comments",
        lambda comments: ([], [(c, Exception("invalid")) for c in comments]),
    )
    # No invalid comment can be repaired
    monkeypatch.setattr(
        provider,
        "_try_fix_invalid_inline_comments",
        lambda invalid_list: [],
    )

    suggestions = [{
        "body": "```suggestion\nsuggestion\n```",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 10,
        "relevant_lines_end": 12,
    }]

    result = provider.publish_code_suggestions(suggestions)
    assert result is False
    # Only the initial failing create_review call occurred; 0 fallback comments posted
    assert len(fake_pr.create_review_calls) == 1
    assert provider.get_recent_inline_comment_bodies() == []


def test_publish_code_suggestions_422_fallback_partial_success_returns_true(monkeypatch):
    """When 422 fallback successfully publishes at least one comment, return True
    to prevent duplicate comment creation by whole-batch retries."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    # 1 verified comment, 1 invalid comment
    def fake_verify(comments):
        return [comments[0]], [(comments[1], Exception("invalid"))]

    monkeypatch.setattr(provider, "_verify_code_comments", fake_verify)
    monkeypatch.setattr(provider, "_try_fix_invalid_inline_comments", lambda invalid_list: [])

    suggestions = [
        {
            "body": "```suggestion\nfirst\n```",
            "relevant_file": "src/foo.py",
            "relevant_lines_start": 1,
            "relevant_lines_end": 2,
        },
        {
            "body": "```suggestion\nsecond\n```",
            "relevant_file": "src/foo.py",
            "relevant_lines_start": 5,
            "relevant_lines_end": 6,
        },
    ]

    result = provider.publish_code_suggestions(suggestions)
    assert result is True
    # 1 initial failed batch call, 1 successful fallback call with the verified comment
    assert len(fake_pr.create_review_calls) == 2
    assert len(fake_pr.create_review_calls[1]["comments"]) == 1
    assert provider.get_recent_inline_comment_bodies() == ["```suggestion\nfirst\n```"]


def test_publish_code_suggestions_422_fallback_repaired_comment_success(monkeypatch):
    """When initial batch gets 422, verification rejects, but repairing succeeds and
    individual publish succeeds, return True."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    settings = SimpleNamespace(
        github=SimpleNamespace(try_fix_invalid_inline_comments=True),
        get=lambda key, default=None: default,
    )
    monkeypatch.setattr(gh_module, "get_settings", lambda: settings)

    monkeypatch.setattr(
        provider,
        "_verify_code_comments",
        lambda comments: ([], [(comments[0], Exception("invalid"))]),
    )
    repaired = [{"body": "fixed single line", "path": "src/foo.py", "line": 10, "side": "RIGHT"}]
    monkeypatch.setattr(provider, "_try_fix_invalid_inline_comments", lambda invalid: repaired)

    suggestions = [{
        "body": "```suggestion\nmulti\nline\n```",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 10,
        "relevant_lines_end": 12,
    }]

    result = provider.publish_code_suggestions(suggestions)
    assert result is True
    # Call 1: initial batch -> raises 422
    # Call 2: repaired comment via publish_inline_comments([comment], disable_fallback=True) -> succeeds
    assert len(fake_pr.create_review_calls) == 2
    assert fake_pr.create_review_calls[1]["comments"] == repaired
    assert provider.get_recent_inline_comment_bodies() == ["fixed single line"]


def test_publish_code_suggestions_422_fallback_repaired_comment_failure_returns_false(monkeypatch):
    """When repaired payload is generated but publishing that repaired comment fails,
    it must NOT count as published, and publish_code_suggestions must return False."""
    fake_pr = _FakePR(raise_on_first=_FakeGithubException(status=422))
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    settings = SimpleNamespace(
        github=SimpleNamespace(try_fix_invalid_inline_comments=True),
        get=lambda key, default=None: default,
    )
    monkeypatch.setattr(gh_module, "get_settings", lambda: settings)

    monkeypatch.setattr(
        provider,
        "_verify_code_comments",
        lambda comments: ([], [(comments[0], Exception("invalid"))]),
    )
    repaired = [{"body": "fixed single line", "path": "src/foo.py", "line": 10, "side": "RIGHT"}]
    monkeypatch.setattr(provider, "_try_fix_invalid_inline_comments", lambda invalid: repaired)

    calls = 0

    def fail_repaired(commit=None, event=None, comments=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _FakeGithubException(status=422)
        # with disable_fallback=True, this re-raises from publish_inline_comments
        raise _FakeGithubException(status=422)

    fake_pr.create_review = fail_repaired

    suggestions = [{
        "body": "```suggestion\nmulti\nline\n```",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 10,
        "relevant_lines_end": 12,
    }]

    result = provider.publish_code_suggestions(suggestions)
    assert result is False
    assert calls == 2
    assert provider.get_recent_inline_comment_bodies() == []


def test_publish_code_suggestions_normal_success():
    """Clean create_review call without 422 must return True."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    suggestions = [{
        "body": "normal",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 1,
        "relevant_lines_end": 1,
    }]

    result = provider.publish_code_suggestions(suggestions)
    assert result is True
    assert len(fake_pr.create_review_calls) == 1


def test_persistent_dedup_all_skipped_returns_true(monkeypatch):
    """When persistent_inline_comments is enabled and all comments are duplicates,
    publish_inline_comments and publish_code_suggestions must return True without
    calling create_review."""
    fake_pr = _FakePR()
    provider = _make_provider(pr=fake_pr)
    _stub_validation_passthrough(provider)

    settings = SimpleNamespace(
        get=lambda key, default=None: True if key == "config.persistent_inline_comments" else default,
        github=SimpleNamespace(try_fix_invalid_inline_comments=False),
    )
    monkeypatch.setattr(gh_module, "get_settings", lambda: settings)

    store = MagicMock()
    store.seen.return_value = True
    monkeypatch.setattr(gh_module, "get_inline_comment_store", lambda prov: store)

    comments = [{"path": "src/foo.py", "body": "already posted", "line": 5}]
    res_inline = provider.publish_inline_comments(comments)
    assert res_inline is True
    assert len(fake_pr.create_review_calls) == 0

    suggestions = [{
        "body": "already posted",
        "relevant_file": "src/foo.py",
        "relevant_lines_start": 5,
        "relevant_lines_end": 5,
    }]
    res_suggestions = provider.publish_code_suggestions(suggestions)
    assert res_suggestions is True
    assert len(fake_pr.create_review_calls) == 0


# ---------------------------------------------------------------------------
# resolve_comment_thread
# ---------------------------------------------------------------------------


def _make_graphql_response(data, errors=None):
    """Build a tuple mimicking PyGitHub's requestJson return for GraphQL."""
    body = {"data": data}
    if errors:
        body["errors"] = errors
    return (200, {}, json.dumps(body))


class _FakeRequester:
    """Records GraphQL calls and returns canned responses."""

    graphql_url = "https://api.github.com/graphql"

    def __init__(self, responses):
        self.calls = []
        self._responses = list(responses)

    def requestJsonAndCheck(self, method, url, input=None):
        self.calls.append(("check", method, url, input))
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return ({}, response)

    def requestJson(self, method, url, input=None):
        self.calls.append(("json", method, url, input))
        return self._responses.pop(0)

    def graphql_query(self, query, variables):
        response = self.requestJson("POST", self.graphql_url, input={"query": query, "variables": variables})
        if isinstance(response, Exception):
            raise response
        data = json.loads(response[2])
        if data.get("errors"):
            raise GithubException(400, data, {})
        return ({}, data)


def _make_provider_with_graphql(rest_comment_data, graphql_responses):
    """Build a provider wired with fake REST + GraphQL responses."""
    p = GithubProvider.__new__(GithubProvider)
    p.repo = "owner/repo"
    p.pr_num = 42
    p.base_url = "https://api.github.com"

    all_responses = [rest_comment_data] + graphql_responses
    requester = _FakeRequester(all_responses)
    p.pr = SimpleNamespace(_requester=requester)
    p.github_client = SimpleNamespace(_Github__requester=requester)
    return p, requester


def _make_threads_response(threads, has_next_page=False, end_cursor=None):
    """Build a GraphQL response for reviewThreads with pageInfo."""
    return _make_graphql_response({
        "repository": {"pullRequest": {"reviewThreads": {
            "pageInfo": {"hasNextPage": has_next_page, "endCursor": end_cursor},
            "nodes": threads,
        }}},
    })


class TestResolveCommentThread:
    def test_resolves_reply_after_first_hundred_comments(self):
        thread = {
            "id": "PRRT_target", "isResolved": False,
            "comments": {"nodes": [{"id": "PRR_root"}]},
        }
        resolved = _make_graphql_response({"resolveReviewThread": {"thread": {"isResolved": True}}})
        provider, requester = _make_provider_with_graphql(
            {"node_id": "PRR_reply101", "in_reply_to_id": 10},
            [{"node_id": "PRR_root"}, _make_threads_response([thread]), resolved],
        )

        assert provider.resolve_comment_thread(123) is True
        assert len(requester.calls) == 4
        assert requester.calls[0][2].endswith("/pulls/comments/123")
        assert requester.calls[1][:3] == ("check", "GET", "https://api.github.com/repos/owner/repo/pulls/comments/10")
        assert "reviewThreads(first: 100, after: $cursor)" in requester.calls[2][3]["query"]
        assert "comments(first: $comment_limit)" in requester.calls[2][3]["query"]
        assert requester.calls[2][3]["variables"]["comment_limit"] == 1
        assert 'threadId: "PRRT_target"' in requester.calls[3][3]["query"]

    @pytest.mark.parametrize(
        "root_error, expected_status",
        [(GithubException(404, {"message": "missing root response"}, None), "404"),
         (RequestException("private transport details"), "network error")],
        ids=["deleted-root", "network-error"],
    )
    def test_root_lookup_failure_falls_back_to_original_reply(self, monkeypatch, root_error, expected_status):
        logger = MagicMock()
        monkeypatch.setattr(gh_module, "get_logger", lambda: logger)
        thread = {
            "id": "PRRT_target", "isResolved": False,
            "comments": {"nodes": [{"id": "PRR_reply"}]},
        }
        resolved = _make_graphql_response({"resolveReviewThread": {"thread": {"isResolved": True}}})
        provider, requester = _make_provider_with_graphql(
            {"node_id": "PRR_reply", "in_reply_to_id": 10},
            [root_error, _make_threads_response([thread]), resolved],
        )

        assert provider.resolve_comment_thread(123) is True
        assert len(requester.calls) == 4
        assert requester.calls[1][:3] == ("check", "GET", "https://api.github.com/repos/owner/repo/pulls/comments/10")
        assert "reviewThreads(first: 100, after: $cursor)" in requester.calls[2][3]["query"]
        assert requester.calls[2][3]["variables"]["comment_limit"] == 100
        assert 'threadId: "PRRT_target"' in requester.calls[3][3]["query"]
        logger.warning.assert_called_once_with(f"Could not fetch root of comment 123: status {expected_status}")

    def test_resolves_thread_successfully(self):
        rest_data = {"node_id": "PRR_comment1"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])
        resolve_response = _make_graphql_response({
            "resolveReviewThread": {"thread": {"isResolved": True}},
        })

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response, resolve_response]
        )
        result = provider.resolve_comment_thread(123)

        assert result is True
        assert len(requester.calls) == 3
        assert "resolveReviewThread" in requester.calls[2][3]["query"]

    def test_already_resolved_thread_returns_true(self):
        rest_data = {"node_id": "PRR_comment1"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": True,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response]
        )
        result = provider.resolve_comment_thread(123)

        assert result is True
        assert len(requester.calls) == 2

    def test_handles_no_matching_thread(self):
        rest_data = {"node_id": "PRR_commentX"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_other"}]}},
        ])

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response]
        )
        result = provider.resolve_comment_thread(123)

        assert result is False
        assert len(requester.calls) == 2

    def test_handles_missing_node_id(self):
        rest_data = {}  # no node_id

        provider, requester = _make_provider_with_graphql(rest_data, [])
        result = provider.resolve_comment_thread(123)

        assert result is False
        assert len(requester.calls) == 1

    def test_handles_graphql_errors_in_resolve_mutation(self):
        rest_data = {"node_id": "PRR_comment1"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])
        error_response = _make_graphql_response(
            {"resolveReviewThread": None},
            errors=[{"message": "Insufficient permissions"}],
        )

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response, error_response]
        )
        result = provider.resolve_comment_thread(123)

        assert result is False
        assert len(requester.calls) == 3

    def test_handles_resolve_returning_false(self):
        rest_data = {"node_id": "PRR_comment1"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])
        resolve_response = _make_graphql_response({
            "resolveReviewThread": {"thread": {"isResolved": False}},
        })

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response, resolve_response]
        )
        result = provider.resolve_comment_thread(123)

        assert result is False
        assert len(requester.calls) == 3

    def test_handles_unexpected_mutation_response_format(self):
        """Mutation returns non-tuple — should return False, not fall through to True."""
        rest_data = {"node_id": "PRR_comment1"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response, "not-a-tuple"]
        )
        result = provider.resolve_comment_thread(123)

        assert result is False

    def test_handles_null_data_in_mutation_response(self):
        """Mutation body carries a null data field — should return False, not raise."""
        rest_data = {"node_id": "PRR_comment1"}
        threads_response = _make_threads_response([
            {"id": "PRRT_thread1", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])

        provider, requester = _make_provider_with_graphql(
            rest_data, [threads_response, _make_graphql_response(None)]
        )
        result = provider.resolve_comment_thread(123)

        assert result is False

    def test_paginates_to_find_thread(self):
        """Thread is on the second page — pagination must follow."""
        rest_data = {"node_id": "PRR_comment1"}
        page1 = _make_threads_response(
            [{"id": "PRRT_other", "isResolved": False,
              "comments": {"nodes": [{"id": "PRR_other"}]}}],
            has_next_page=True, end_cursor="cursor1",
        )
        page2 = _make_threads_response([
            {"id": "PRRT_target", "isResolved": False,
             "comments": {"nodes": [{"id": "PRR_comment1"}]}},
        ])
        resolve_response = _make_graphql_response({
            "resolveReviewThread": {"thread": {"isResolved": True}},
        })

        provider, requester = _make_provider_with_graphql(
            rest_data, [page1, page2, resolve_response]
        )
        result = provider.resolve_comment_thread(123)

        assert result is True
        assert requester.calls[2][3]["variables"]["cursor"] == "cursor1"
        assert "resolveReviewThread" in requester.calls[3][3]["query"]

    def test_handles_rest_api_exception(self):
        """REST call to fetch comment throws — should not propagate."""
        p = GithubProvider.__new__(GithubProvider)
        p.repo = "owner/repo"
        p.pr_num = 42
        p.base_url = "https://api.github.com"

        class _BrokenRequester:
            def requestJsonAndCheck(self, *a, **kw):
                raise RequestException("network error")
            def requestJson(self, *a, **kw):
                raise RequestException("network error")

        p.pr = SimpleNamespace(_requester=_BrokenRequester())
        p.github_client = SimpleNamespace(_Github__requester=_BrokenRequester())

        result = p.resolve_comment_thread(123)
        assert result is False


def test_app_comment_authorship_requires_grounded_identity_without_user_endpoint(monkeypatch):
    provider = _make_provider()
    provider.deployment_type = "app"
    provider.github_user_id = ""

    def fail_get_user():
        raise AssertionError("installation tokens must not use /user")

    provider.github_client = SimpleNamespace(get_user=fail_get_user)
    settings = SimpleNamespace(
        get=lambda key, default=None: (
            "review-app" if key == "GITHUB.APP_NAME" else default
        )
    )
    monkeypatch.setattr(gh_module, "get_settings", lambda: settings)

    bot_comment = SimpleNamespace(
        user=SimpleNamespace(login="review-app[bot]")
    )
    copied_marker_comment = SimpleNamespace(
        user=SimpleNamespace(login="review-app-human")
    )

    assert provider.supports_review_finding_state() is False
    with pytest.raises(RuntimeError, match="identity"):
        provider.is_comment_authored_by_pr_agent(bot_comment)
    with pytest.raises(RuntimeError, match="identity"):
        provider.is_comment_authored_by_pr_agent(copied_marker_comment)


def test_app_comment_authorship_uses_published_response_identity_when_app_name_is_stale(
    monkeypatch,
):
    provider = _make_provider()
    provider.deployment_type = "app"
    provider.github_user_id = ""
    response = SimpleNamespace(user=SimpleNamespace(login="actual-app[bot]"))
    provider.pr = SimpleNamespace(
        create_issue_comment=lambda _body: response,
    )
    provider.issue_main = None
    provider.github_client = SimpleNamespace(
        get_user=lambda: pytest.fail("installation tokens must not use /user")
    )
    settings = SimpleNamespace(
        get=lambda key, default=None: (
            "stale-app" if key == "GITHUB.APP_NAME" else default
        )
    )

    monkeypatch.setattr(gh_module, "get_settings", lambda: settings)

    assert provider.publish_comment("identity bootstrap") is response
    assert provider.github_user_id == "actual-app[bot]"
    actual_bot_comment = SimpleNamespace(
        user=SimpleNamespace(login="actual-app[bot]")
    )
    stale_bot_comment = SimpleNamespace(
        user=SimpleNamespace(login="stale-app[bot]")
    )

    assert provider.supports_review_finding_state() is True
    assert provider.is_comment_authored_by_pr_agent(actual_bot_comment) is True
    assert provider.is_comment_authored_by_pr_agent(stale_bot_comment) is False


def test_user_comment_authorship_resolves_authenticated_user():
    provider = _make_provider()
    provider.deployment_type = "user"
    provider.github_user_id = ""
    provider.github_client = SimpleNamespace(
        get_user=lambda: SimpleNamespace(raw_data={"login": "user-agent"})
    )
    comment = SimpleNamespace(user=SimpleNamespace(login="user-agent"))

    assert provider.supports_review_finding_state() is True
    assert provider.is_comment_authored_by_pr_agent(comment) is True


@pytest.mark.parametrize(
    ("separator", "suffix"),
    [("", ""), ("\f", ""), ("\u2028", ""), ("", "\f"), ("", "\u2028")],
    ids=["backslashes", "form-feed", "unicode-separator", "trailing-form-feed", "trailing-unicode-separator"],
)
def test_publish_code_suggestions_preserves_source_characters_in_fallback_diff(monkeypatch, separator, suffix):
    provider = _make_provider()
    provider.get_diff_files = lambda: [
        SimpleNamespace(
            filename="src/example.py",
            patch="@@ -10,2 +10,2 @@\n-old\n+new",
            language="python",
        )
    ]
    existing_code = f'pattern = r"\\1{separator}"{suffix}'
    improved_code = f'pattern = r"\\1\\n\\\\x{separator}"{suffix}'
    suggestion = {
        "body": f"**Suggestion:** preserve escapes\n```suggestion\n{improved_code}\n```",
        "relevant_file": "src/example.py",
        "relevant_lines_start": 9,
        "relevant_lines_end": 11,
        "original_suggestion": {
            "existing_code": existing_code,
            "improved_code": improved_code,
        },
    }

    published = []
    monkeypatch.setattr(provider, "publish_inline_comments", lambda comments: published.extend(comments) or True)

    assert provider.publish_code_suggestions([suggestion]) is True
    assert len(published) == 1
    result = published[0]

    assert result["start_line"] == 10
    assert result["line"] == 11
    assert "```suggestion" not in result["body"]
    assert "```diff" in result["body"]
    assert f"-{existing_code}" in result["body"]
    assert f"+{improved_code}" in result["body"]


@pytest.mark.parametrize(
    "start,end,expected_start,expected_end",
    [
        (9, 11, 10, 11),  # overlaps the hunk start
        (5, 7, 10, 10),  # wholly above the hunk
        (13, 15, 11, 11),  # wholly below the hunk
        (8, 13, 10, 11),  # encloses the hunk
    ],
)
def test_suggestion_near_a_hunk_is_published_inside_it(monkeypatch, start, end, expected_start, expected_end):
    provider = _make_provider()
    provider.max_comment_chars = 65000
    provider.get_diff_files = lambda: [
        SimpleNamespace(filename="src/example.py", patch="@@ -10,2 +10,2 @@\n-old\n+new\n ctx", language="python")
    ]
    published = []
    monkeypatch.setattr(provider, "publish_inline_comments", lambda comments: published.extend(comments) or True)

    assert provider.publish_code_suggestions([{
        "body": "```suggestion\nnew\n```",
        "relevant_file": "src/example.py",
        "relevant_lines_start": start,
        "relevant_lines_end": end,
        "original_suggestion": {"existing_code": "old", "improved_code": "new"},
    }]) is True

    assert len(published) == 1
    assert published[0].get("start_line", published[0]["line"]) == expected_start
    assert published[0]["line"] == expected_end
    assert "```suggestion" not in published[0]["body"]


@pytest.mark.parametrize(
    "start,end,expected_start,expected_end",
    [
        (5, 7, 10, 10),  # wholly above the hunk
        (13, 15, 11, 11),  # wholly below the hunk
    ],
)
def test_comment_near_a_hunk_is_moved_into_it_without_a_suggestion_block(
    monkeypatch, start, end, expected_start, expected_end
):
    """A finding without diff code has no suggestion block to rewrite, so it is only re-anchored."""
    provider = _make_provider()
    provider.max_comment_chars = 65000
    provider.get_diff_files = lambda: [
        SimpleNamespace(filename="src/example.py", patch="@@ -10,2 +10,2 @@\n-old\n+new\n ctx", language="python")
    ]
    published = []
    monkeypatch.setattr(provider, "publish_inline_comments", lambda comments: published.extend(comments) or True)
    body = "The loop reads past the end of the buffer."

    assert provider.publish_code_suggestions([{
        "body": body,
        "relevant_file": "src/example.py",
        "relevant_lines_start": start,
        "relevant_lines_end": end,
    }]) is True

    assert len(published) == 1
    assert published[0].get("start_line", published[0]["line"]) == expected_start
    assert published[0]["line"] == expected_end
    assert published[0]["body"].startswith(body)


@pytest.mark.parametrize(
    "patch",
    [
        "@@ -4 +3,0 @@\n-removed\n@@ -10 +9 @@\n-old\n+new\n",
        "@@ -9 +9 @@\n-old\n+new\u2028@@ -4 +4 @@\n",
    ],
    ids=["empty-head-range", "unicode-separator-in-content"],
)
def test_comment_is_moved_only_to_an_actual_head_line(monkeypatch, patch):
    provider = _make_provider()
    provider.max_comment_chars = 65000
    provider.get_diff_files = lambda: [SimpleNamespace(filename="example.txt", patch=patch, language="text")]
    published = []
    monkeypatch.setattr(provider, "publish_inline_comments", lambda comments: published.extend(comments) or True)

    assert provider.publish_code_suggestions([{
        "body": "The value is out of date.",
        "relevant_file": "example.txt",
        "relevant_lines_start": 4,
        "relevant_lines_end": 4,
    }]) is True

    assert [comment["line"] for comment in published] == [9]


def test_committable_block_without_diff_code_is_not_moved(monkeypatch):
    """A suggestion block carries its own line, so moving it would apply it elsewhere."""
    provider = _make_provider()
    provider.max_comment_chars = 65000
    provider.get_diff_files = lambda: [
        SimpleNamespace(filename="src/example.py", patch="@@ -10,2 +10,2 @@\n-old\n+new\n ctx", language="python")
    ]
    published = []
    monkeypatch.setattr(provider, "publish_inline_comments", lambda comments: published.extend(comments) or True)

    assert provider.publish_code_suggestions([{
        "body": "```suggestion\nnew\n```",
        "relevant_file": "src/example.py",
        "relevant_lines_start": 13,
        "relevant_lines_end": 15,
    }]) is True

    assert len(published) == 1
    assert published[0].get("start_line", published[0]["line"]) == 13
    assert published[0]["line"] == 15


def test_validate_comments_inside_hunks_does_not_partially_update_on_render_error(monkeypatch):
    provider = _make_provider()
    provider.get_diff_files = lambda: [
        SimpleNamespace(
            filename="src/example.py",
            patch="@@ -10,2 +10,2 @@\n-old\n+new",
            language="python",
        )
    ]
    original_body = "```suggestion\nnew\n```"
    suggestion = {
        "body": original_body,
        "relevant_file": "src/example.py",
        "relevant_lines_start": 9,
        "relevant_lines_end": 11,
        "original_suggestion": {
            "existing_code": "old",
            "improved_code": "new",
        },
    }
    monkeypatch.setattr(
        gh_module.difflib,
        "unified_diff",
        MagicMock(side_effect=AttributeError("render failed")),
    )

    validated = provider.validate_comments_inside_hunks([suggestion])
    result = validated[0]

    assert result["relevant_lines_start"] == 9
    assert result["relevant_lines_end"] == 11
    assert result["body"] == original_body


def test_validate_comments_inside_hunks_closes_details_before_trailing_markers():
    provider = _make_provider()
    provider.get_diff_files = lambda: [
        SimpleNamespace(
            filename="src/example.py",
            patch="@@ -10,2 +10,2 @@\n-old\n+new\n ctx",
            language="python",
        )
    ]
    marker = "<!-- pr-agent-dedup: aabbccddeeff -->\n<!-- pr-agent-key-issue-location: 112233445566 -->"
    suggestion = {
        "body": f"**Possible Issue**\n\nUse safe lookup.\n\n```suggestion\nvalue = data.get('k')\n```\n\n{marker}",
        "relevant_file": "src/example.py",
        "relevant_lines_start": 9,
        "relevant_lines_end": 11,
        "original_suggestion": {
            "existing_code": "value = data['k']",
            "improved_code": "value = data.get('k')",
        },
    }

    validated = provider.validate_comments_inside_hunks([suggestion])
    body = validated[0]["body"]

    assert "</details>" in body
    assert body.index("</details>") < body.index("<!-- pr-agent-dedup: aabbccddeeff -->")
    assert body.rstrip().endswith(marker)


def test_validate_comments_inside_hunks_omits_stray_details_without_suggestion_block():
    provider = _make_provider()
    provider.get_diff_files = lambda: [
        SimpleNamespace(
            filename="src/example.py",
            patch="@@ -10,2 +10,2 @@\n-old\n+new\n ctx",
            language="python",
        )
    ]
    original_body = "**Possible Issue**\n\nExplain the fix without a suggestion block."
    suggestion = {
        "body": original_body,
        "relevant_file": "src/example.py",
        "relevant_lines_start": 9,
        "relevant_lines_end": 11,
        "original_suggestion": {
            "existing_code": "old",
            "improved_code": "new",
        },
    }

    validated = provider.validate_comments_inside_hunks([suggestion])
    result = validated[0]

    assert result["relevant_lines_start"] == 10
    assert result["relevant_lines_end"] == 11
    assert "</details>" not in result["body"]
    assert result["body"] == original_body


def test_validate_comments_inside_hunks_fences_triple_backticks_in_fallback_diff():
    provider = _make_provider()
    provider.get_diff_files = lambda: [
        SimpleNamespace(
            filename="docs/example.md",
            patch="@@ -10,2 +10,2 @@\n-old\n+new\n ctx",
            language="markdown",
        )
    ]
    suggestion = {
        "body": "Update snippet\n\n````suggestion\n```python\nx = 2\n```\n````",
        "relevant_file": "docs/example.md",
        "relevant_lines_start": 9,
        "relevant_lines_end": 11,
        "original_suggestion": {
            "existing_code": "```python\nx = 1\n```",
            "improved_code": "```python\nx = 2\n```",
        },
    }

    validated = provider.validate_comments_inside_hunks([suggestion])
    body = validated[0]["body"]

    assert "````diff\n" in body
    assert "\n````\n\n</details>" in body
