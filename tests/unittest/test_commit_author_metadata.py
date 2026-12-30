from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from github.Commit import Commit

from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider


@pytest.fixture(params=[GithubProvider, GitLabProvider], ids=["github", "gitlab"])
def provider(request):
    provider = request.param.__new__(request.param)
    commits = [
        {
            "message": "First commit\n\nBody",
            "author_name": "Claude",
            "author_email": "claude@example.com",
            "committer_name": "Maintainer",
            "committer_email": "maintainer@example.com",
        },
        {"message": "Second commit", "committer_name": "  ", "committer_email": ""},
        {"message": "Third commit", "author_email": "author@example.com", "committer_name": "Maintainer"},
    ]
    if isinstance(provider, GithubProvider):
        provider.pr = MagicMock()
        provider.pr_commits = []
        provider.pr.get_commits.return_value = [
            Commit(
                requester=MagicMock(), headers={}, completed=True,
                attributes={"commit": {
                    "message": commit["message"],
                    "author": (
                        {"name": commit.get("author_name"), "email": commit.get("author_email")}
                        if "author_name" in commit or "author_email" in commit else None
                    ),
                    **({"committer": {
                        "name": commit.get("committer_name"), "email": commit.get("committer_email")
                    }} if "committer_name" in commit else {}),
                }},
            ) for commit in commits
        ]
    else:
        provider.mr = MagicMock()
        provider.mr.commits.return_value = SimpleNamespace(_list=commits)
    return provider


@pytest.fixture
def configure(provider, monkeypatch):
    def configure_settings(enabled, max_tokens):
        settings = {"CONFIG.INCLUDE_COMMIT_AUTHORS": enabled, "CONFIG.MAX_COMMITS_TOKENS": max_tokens}
        monkeypatch.setattr(f"{type(provider).__module__}.get_settings", lambda: settings)

    return configure_settings


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [
        (False, "1. First commit\n\nBody\n2. Second commit\n3. Third commit"),
        (True, "1. First commit\n\nBody\n   author: Claude <claude@example.com>\n"
               "   committer: Maintainer <maintainer@example.com>\n2. Second commit\n3. Third commit\n"
               "   author: <author@example.com>\n   committer: Maintainer"),
    ],
    ids=["disabled", "enabled"],
)
def test_commit_messages_include_identity_only_when_enabled(provider, configure, enabled, expected):
    configure(enabled, max_tokens=0)
    assert provider.get_commit_messages() == expected


def test_commit_messages_still_honor_disabled_token_budget(provider, configure):
    configure(True, max_tokens=-1)
    assert provider.get_commit_messages() == ""
