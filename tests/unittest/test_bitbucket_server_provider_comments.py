from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from requests.exceptions import HTTPError

from pr_agent.algo.review_finding_state import (
    append_review_state,
    parse_review_state,
    reconcile_review_findings,
    serialize_review_state,
)
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.bitbucket_server_provider import (
    MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH,
    BitbucketServerProvider,
)


def _provider():
    provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
    provider.workspace_slug = "AAA"
    provider.repo_slug = "my-repo"
    provider.pr_num = 1
    provider.bitbucket_client = MagicMock()
    return provider


def test_publish_comment_caps_a_body_over_the_api_limit():
    # Comment.getText() is @RequiredString(size=32768). Validation rejects a
    # longer comment (HTTP 400), so an overlong review would fail the publish.
    provider = _provider()
    body = "A" * (MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH + 100)

    provider.publish_comment(body)

    published = provider.bitbucket_client.add_pull_request_comment.call_args.args[3]
    assert len(published) == MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH
    assert published.endswith("...")
    assert published.startswith("A")


def test_publish_comment_keeps_a_body_within_the_limit():
    provider = _provider()
    body = "A" * MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH

    provider.publish_comment(body)

    assert provider.bitbucket_client.add_pull_request_comment.call_args.args[3] == body


def test_publish_comment_skips_temporary_comments():
    provider = _provider()

    assert provider.publish_comment("temporary", is_temporary=True) is None
    provider.bitbucket_client.add_pull_request_comment.assert_not_called()


def test_edit_comment_caps_a_body_over_the_api_limit():
    provider = _provider()
    comment = SimpleNamespace(id=9, version=3)
    body = "B" * (MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH + 50)

    assert provider.edit_comment(comment, body) is True

    published = provider.bitbucket_client.update_pull_request_comment.call_args.args[4]
    assert len(published) == MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH
    assert published.endswith("...")
    assert published.startswith("B")


def test_publish_inline_comment_caps_a_body_over_the_api_limit():
    provider = _provider()
    provider._get_pr_comments_path = MagicMock(return_value="/comments")
    body = "C" * (MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH + 20)

    assert provider.publish_inline_comment(body, "src/app.py", 12) is True

    published = provider.bitbucket_client.post.call_args.kwargs["data"]["text"]
    assert len(published) == MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH
    assert published.endswith("...")
    assert published.startswith("C")


MULTI_LINE_BODY = "**Finding**\n\n```suggestion\nnew\n```"


def _multi_line_comment():
    return {"body": MULTI_LINE_BODY, "path": "src/app.py", "line": 14, "start_line": 12, "start_side": "RIGHT"}


def _http_error(status_code):
    return HTTPError(f"HTTP {status_code}", response=SimpleNamespace(status_code=status_code))


def test_multi_line_comment_spans_its_range_and_keeps_the_suggestion_block():
    provider = _provider()
    provider._get_pr_comments_path = MagicMock(return_value="/comments")

    assert provider.publish_inline_comments([_multi_line_comment()]) is True

    payload = provider.bitbucket_client.post.call_args.kwargs["data"]
    assert payload["text"] == MULTI_LINE_BODY
    assert payload["anchor"]["line"] == 14
    assert payload["anchor"]["multilineMarker"] == {"startLine": 12, "startLineType": "ADDED"}
    assert payload["anchor"]["multilineSpan"] == {"dstSpanStart": 12, "dstSpanEnd": 14}


def test_rejected_multi_line_comment_falls_back_to_a_code_block_on_its_first_line():
    # Versions without multi-line comments reject the marker with HTTP 400 (BSERV-4553).
    provider = _provider()
    provider._get_pr_comments_path = MagicMock(return_value="/comments")
    provider.bitbucket_client.post.side_effect = [_http_error(400), None]

    assert provider.publish_inline_comments([_multi_line_comment()]) is True

    payload = provider.bitbucket_client.post.call_args.kwargs["data"]
    assert payload["text"] == "**Finding**\n\n```\nnew\n```"
    assert payload["anchor"]["line"] == 12
    assert "multilineMarker" not in payload["anchor"]


def test_other_errors_on_a_multi_line_comment_are_not_retried():
    provider = _provider()
    provider._get_pr_comments_path = MagicMock(return_value="/comments")
    provider.bitbucket_client.post.side_effect = _http_error(500)

    assert provider.publish_inline_comments([_multi_line_comment()]) is False
    assert provider.bitbucket_client.post.call_count == 1


def test_multi_line_suggestion_payload_keeps_the_suggestion_block():
    provider = _provider()

    payload = provider._build_code_suggestion_payload({
        "body": MULTI_LINE_BODY,
        "relevant_file": "src/app.py",
        "relevant_lines_start": 12,
        "relevant_lines_end": 14,
    })

    assert payload["body"] == MULTI_LINE_BODY
    assert (payload["start_line"], payload["line"]) == (12, 14)


@pytest.mark.parametrize("committable, keeps_suggestion", [(True, True), (False, False)])
def test_committable_fix_keeps_its_suggestion_block(monkeypatch, committable, keeps_suggestion):
    monkeypatch.setitem(get_settings().pr_code_suggestions, "committable_code_suggestions", committable)
    provider = _provider()
    suggestion = {
        "body": MULTI_LINE_BODY,
        "original_suggestion": {"existing_code": "old\n", "improved_code": "new\n"},
    }

    prepared = provider._prepare_code_suggestion(suggestion)

    assert ("```suggestion" in prepared["body"]) is keeps_suggestion
    assert ("```diff" in prepared["body"]) is not keeps_suggestion


def _provider_from_init():
    bitbucket_client = MagicMock()
    bitbucket_client.get.return_value = {"version": "8.16"}
    bitbucket_client.get_pull_request.return_value = {}
    return BitbucketServerProvider(
        "https://git.example.com/projects/AAA/repos/my-repo/pull-requests/1",
        bitbucket_client=bitbucket_client,
    )


def test_init_sets_max_comment_chars_so_a_state_marker_survives_the_api_cap():
    # The reviewer fits its hidden state marker inside max_comment_chars. If
    # that attribute is missing, publish_comment caps the tail and the marker
    # is lost.
    provider = _provider_from_init()
    assert provider.max_comment_chars == MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH

    state = reconcile_review_findings(
        None,
        [{"body": "issue", "path": "app.py", "line_start": 1, "line_end": 1}],
        allow_resolution=True,
        head_sha="head",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    marker = serialize_review_state(state)
    long_review = "A" * (MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH + 200)

    prepared = append_review_state(long_review, state, max_chars=provider.max_comment_chars)
    assert len(prepared) <= provider.max_comment_chars
    assert marker in prepared
    parsed = parse_review_state(prepared)
    assert parsed.valid is True
    assert parsed.state == state

    provider.publish_comment(prepared)
    published = provider.bitbucket_client.add_pull_request_comment.call_args.args[3]
    assert len(published) <= MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH
    published_parsed = parse_review_state(published)
    assert published_parsed.valid is True
    assert published_parsed.state == state
    assert marker in published
