from unittest.mock import MagicMock

from pr_agent.algo.inline_comment_dedup import (
    InlineCommentStore,
    can_verify_inline_comment_publication,
    key_issue_body_with_markers,
)
from pr_agent.git_providers.bitbucket_server_provider import (
    MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH,
    BitbucketServerProvider,
)


def _activity(text, anchor=None, state="OPEN"):
    comment = {"id": 1, "version": 0, "text": text, "state": state}
    if anchor:
        comment["anchor"] = anchor
    return {"action": "COMMENTED", "comment": comment}


def _provider(activities):
    provider = BitbucketServerProvider.__new__(BitbucketServerProvider)
    provider.workspace_slug = "AAA"
    provider.repo_slug = "my-repo"
    provider.pr_num = 1
    provider._published_inline_comment_bodies = []
    provider.bitbucket_client = MagicMock()
    provider.bitbucket_client.get_pull_requests_activities.return_value = activities
    provider._get_pr_comments_path = MagicMock(return_value="/comments")
    return provider


def test_bitbucket_server_exposes_inline_dedup_capabilities():
    provider = _provider([_activity("old inline finding", anchor={"path": "src/app.py", "line": 3})])

    assert can_verify_inline_comment_publication(provider)
    assert provider.get_persistent_comment_bodies() == ["old inline finding"]
    assert provider.get_recent_inline_comment_bodies() == []


def test_store_loads_bitbucket_server_persistent_bodies_without_failure():
    provider = _provider([_activity("[pr-agent-dedup: abcdef123456]: https://github.com/The-PR-Agent/pr-agent")])
    store = InlineCommentStore(provider)
    store.load()
    assert not store.load_failed
    assert store.seen("abcdef123456")


def test_bitbucket_server_persistent_bodies_skip_deleted_and_other_activities():
    provider = _provider([
        _activity("deleted", state="DELETED"),
        {"action": "APPROVED"},
        _activity("valid"),
        _activity("valid"),
    ])

    assert provider.get_persistent_comment_bodies() == ["valid"]


def test_bitbucket_server_publish_records_body_and_preserves_markers():
    provider = _provider([])
    body = key_issue_body_with_markers(
        "x" * (MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH + 500), "abcdef123456", "123456abcdef",
        MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH, provider
    )

    assert provider.publish_inline_comment(body, "src/app.py", 10)

    published = provider.get_recent_inline_comment_bodies()
    assert published and "pr-agent-key-issue-location: 123456abcdef" in published[0]
    assert provider.get_persistent_comment_bodies() == published


def test_bitbucket_server_failed_publish_is_not_recorded():
    provider = _provider([])
    provider.bitbucket_client.post.side_effect = Exception("HTTP 400")

    assert provider.publish_inline_comment("finding", "src/app.py", 10) is False
    assert provider.get_recent_inline_comment_bodies() == []
