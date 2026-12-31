import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from giteapy.rest import ApiException

from pr_agent.git_providers.gitea_provider import GiteaProvider, RepoApi


def _gitea_provider_for_listing():
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.owner = "owner"
    provider.repo = "repo"
    provider.base_sha = "abc123"
    provider.base_ref = "main"
    provider.repo_api = MagicMock()
    return provider


def test_list_repo_directory_uses_the_pr_base_ref():
    provider = _gitea_provider_for_listing()
    provider.repo_api.list_directory_files.return_value = ["agent-docs/A.md", "agent-docs/B.md"]

    assert provider.list_repo_directory("agent-docs") == ["agent-docs/A.md", "agent-docs/B.md"]
    provider.repo_api.list_directory_files.assert_called_once_with("owner", "repo", "abc123", "agent-docs")


def test_list_repo_directory_can_use_the_default_branch():
    provider = _gitea_provider_for_listing()
    provider.repo_api.repo_get.return_value = SimpleNamespace(default_branch="trunk")
    provider.repo_api.list_directory_files.return_value = []

    provider.list_repo_directory("agent-docs", from_default_branch=True)
    provider.repo_api.list_directory_files.assert_called_once_with("owner", "repo", "trunk", "agent-docs")


def test_list_repo_directory_missing_directory_is_empty():
    provider = _gitea_provider_for_listing()
    provider.repo_api.list_directory_files.side_effect = ApiException(status=404)

    assert provider.list_repo_directory("nope") == []


def test_list_repo_directory_propagates_other_errors():
    provider = _gitea_provider_for_listing()
    provider.repo_api.list_directory_files.side_effect = ApiException(status=500)

    with pytest.raises(ApiException):
        provider.list_repo_directory("agent-docs")


def test_list_repo_directory_without_a_ref_cannot_list():
    provider = _gitea_provider_for_listing()
    provider.base_sha = None
    provider.base_ref = None

    assert provider.list_repo_directory("agent-docs") is None


def test_list_directory_files_keeps_only_regular_files():
    api = RepoApi.__new__(RepoApi)
    body = json.dumps([
        {"type": "file", "path": "agent-docs/A.md"},
        {"type": "dir", "path": "agent-docs/old"},
        {"type": "submodule", "path": "agent-docs/sub"},
        {"type": "file", "path": "agent-docs/B.md"},
    ]).encode()
    api.api_client = MagicMock()
    api.api_client.call_api.return_value = (SimpleNamespace(read=lambda: body), 200, {})

    assert api.list_directory_files("owner", "repo", "abc123", "/agent-docs/") == ["agent-docs/A.md", "agent-docs/B.md"]
    url = api.api_client.call_api.call_args.args[0]
    assert url == "/repos/owner/repo/contents/agent-docs"
    assert api.api_client.call_api.call_args.kwargs["query_params"] == [("ref", "abc123")]


def test_list_directory_files_of_a_file_path_is_empty():
    api = RepoApi.__new__(RepoApi)
    api.api_client = MagicMock()
    api.api_client.call_api.return_value = (SimpleNamespace(read=lambda: b'{"type": "file"}'), 200, {})

    assert api.list_directory_files("owner", "repo", "abc123", "README.md") == []
