"""Exercise the GitLab project/group label reads behind ignore_repo/group_labels."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from gitlab import GitlabError

from pr_agent.git_providers.gitlab_provider import GitLabProvider


@pytest.fixture
def provider():
    with patch.object(GitLabProvider, "_set_merge_request", lambda self, url: None), \
         patch("pr_agent.git_providers.gitlab_provider.get_settings") as mock_settings:
        mock_settings.return_value.get.side_effect = lambda key, default=None: {
            "GITLAB.URL": "https://gitlab.com",
            "GITLAB.PERSONAL_ACCESS_TOKEN": "fake_token",
        }.get(key, default)
        p = GitLabProvider("https://gitlab.com/test/repo/-/merge_requests/1")
    p.gl = MagicMock()
    p.id_project = "test/repo"
    p.mr = SimpleNamespace(title="t", source_branch="s", target_branch="main", labels=[])
    return p


def _labels(*names):
    # The label APIs expose label text as "name" (not "title"); model the real API response.
    return [{"name": name} for name in names]


def test_list_project_labels_reads_names(provider):
    provider.gl.projects.get.return_value.labels.list.return_value = _labels("no-ai-review", "bug")
    assert provider._list_project_labels() == ["no-ai-review", "bug"]
    provider.gl.projects.get.return_value.labels.list.assert_called_once_with(all=True)


def test_list_project_labels_reads_attribute_access(provider):
    provider.gl.projects.get.return_value.labels.list.return_value = \
        [SimpleNamespace(name="no-ai-review")]
    assert provider._list_project_labels() == ["no-ai-review"]


def test_list_project_labels_returns_empty_on_error(provider):
    provider.gl.projects.get.return_value.labels.list.side_effect = GitlabError("boom")
    assert provider._list_project_labels() == []


def test_list_group_labels_reads_parent_group(provider):
    project = provider.gl.projects.get.return_value
    # Project API responses mark group namespaces with kind "group", not a "type" field.
    project.namespace = {"id": 7, "kind": "group"}
    provider.gl.groups.get.return_value.labels.list.return_value = _labels("no-ai-review")
    assert provider._list_group_labels() == ["no-ai-review"]
    provider.gl.groups.get.assert_called_once_with(7)


def test_list_group_labels_empty_when_namespace_is_not_a_group(provider):
    project = provider.gl.projects.get.return_value
    project.namespace = {"id": 7, "kind": "user"}
    assert provider._list_group_labels() == []
    provider.gl.groups.get.assert_not_called()


def test_list_group_labels_returns_empty_on_error(provider):
    project = provider.gl.projects.get.return_value
    project.namespace = {"id": 7, "kind": "group"}
    provider.gl.groups.get.side_effect = GitlabError("boom")
    assert provider._list_group_labels() == []


@pytest.mark.parametrize("fields, calls", [
    ({"repo_labels"}, (True, False)),
    ({"group_labels"}, (False, True)),
    ({"labels"}, (False, False)),
    (set(), (False, False)),
])
def test_metadata_fetches_labels_only_when_requested(provider, fields, calls):
    project = provider.gl.projects.get.return_value
    project.labels.list.return_value = _labels("no-ai-review")
    project.namespace = {"id": 7, "kind": "group"}
    provider.gl.groups.get.return_value.labels.list.return_value = _labels("no-ai-review")

    metadata = provider.get_request_policy_metadata(fields)

    # Fetching a label type is what its metadata field being requested means; the other type is
    # neither fetched nor present in the metadata dict.
    assert project.labels.list.called is calls[0]
    assert provider.gl.groups.get.called is calls[1]
    assert ("repo_labels" in metadata) is calls[0]
    assert ("group_labels" in metadata) is calls[1]
    if calls[0]:
        assert metadata["repo_labels"] == ["no-ai-review"]
    if calls[1]:
        assert metadata["group_labels"] == ["no-ai-review"]
