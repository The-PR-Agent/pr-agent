from unittest.mock import MagicMock

import pytest

from pr_agent.algo.comment_identity import render_description_with_author
from pr_agent.git_providers import gitlab_provider
from pr_agent.git_providers.gitlab_provider import (
    MAX_PR_DESCRIPTION_GITLAB_LENGTH,
    GitLabProvider,
)


def _provider():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.mr = MagicMock()
    provider.mr.title = "Existing title"
    provider.id_mr = 1
    return provider


def test_publish_description_caps_a_body_over_the_api_limit():
    # An overlong /describe body would fail the whole mr.save(), including a
    # title that already fits.
    provider = _provider()
    body = "B" * (MAX_PR_DESCRIPTION_GITLAB_LENGTH + 200)
    title = "A short title"

    provider.publish_description(title, body)

    published = provider.mr.description
    assert provider.mr.title == title
    assert len(published) == MAX_PR_DESCRIPTION_GITLAB_LENGTH
    assert published.endswith(" ... (description truncated due to length limit)")
    assert published.startswith("B")
    provider.mr.save.assert_called_once()


def test_publish_description_keeps_a_body_within_the_limit():
    provider = _provider()
    body = "### **Description**\n- Short change\n"

    provider.publish_description("AI title", body)

    assert provider.mr.title == "AI title"
    assert provider.mr.description == body
    provider.mr.save.assert_called_once()


def test_publish_description_preserves_title_when_none():
    provider = _provider()

    provider.publish_description(None, "updated body")

    assert provider.mr.title == "Existing title"
    assert provider.mr.description == "updated body"
    provider.mr.save.assert_called_once()


def test_publish_description_leaves_merge_request_unchanged_when_author_notes_do_not_fit(monkeypatch):
    provider = _provider()
    provider.mr.description = "Existing description"
    author = "Complete author notes."
    rendered = render_description_with_author("Generated summary.", author, "使用者描述")
    body = "<!-- pr-agent-generated -->\n" + rendered
    monkeypatch.setattr(gitlab_provider, "MAX_PR_DESCRIPTION_GITLAB_LENGTH", len(author))

    with pytest.raises(ValueError, match="cannot accommodate the complete author notes"):
        provider.publish_description("AI title", body)

    assert provider.mr.title == "Existing title"
    assert provider.mr.description == "Existing description"
    provider.mr.save.assert_not_called()
