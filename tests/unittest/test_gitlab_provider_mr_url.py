from types import SimpleNamespace

import pytest

from pr_agent.git_providers.gitlab_provider import GitLabProvider


def _provider(gitlab_url="https://gitlab.example.com"):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.gitlab_url = gitlab_url
    return provider


def test_parse_merge_request_url_handles_standard_project_path():
    project, mr_id = _provider()._parse_merge_request_url(
        "https://gitlab.example.com/group/project/-/merge_requests/1"
    )

    assert project == "group/project"
    assert mr_id == 1


def test_parse_merge_request_url_handles_nested_project_path():
    project, mr_id = _provider()._parse_merge_request_url(
        "https://gitlab.example.com/group/subgroup/project/-/merge_requests/42"
    )

    assert project == "group/subgroup/project"
    assert mr_id == 42


def test_parse_merge_request_url_handles_numeric_project_id_alias():
    project, mr_id = _provider()._parse_merge_request_url(
        "https://gitlab.example.com/projects/127014/-/merge_requests/30"
    )

    assert project == "127014"
    assert mr_id == 30


def test_parse_merge_request_url_keeps_non_ascii_numeric_project_namespace():
    project, mr_id = _provider()._parse_merge_request_url(
        "https://gitlab.example.com/projects/١٢٣/-/merge_requests/30"
    )

    assert project == "projects/١٢٣"
    assert mr_id == 30


def test_parse_merge_request_url_does_not_strip_projects_from_namespace():
    project, mr_id = _provider()._parse_merge_request_url(
        "https://gitlab.example.com/group/projects/project/-/merge_requests/7"
    )

    assert project == "group/projects/project"
    assert mr_id == 7


def test_get_line_link_uses_canonical_project_url_for_numeric_project_id():
    provider = _provider()
    provider.id_project = "127014"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com")
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/30",
        source_branch="feature/test",
    )

    assert provider.get_line_link("src/app.py", 12, 14) == (
        "https://gitlab.example.com/group/project/-/blob/feature/test/src/app.py"
        "?ref_type=heads#L12-14"
    )


def test_get_line_link_uses_numeric_alias_when_merge_request_url_is_unavailable():
    provider = _provider()
    provider.id_project = "127014"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com")
    provider.mr = SimpleNamespace(web_url="", source_branch="feature/test")

    assert provider.get_line_link("src/app.py", 12) == (
        "https://gitlab.example.com/projects/127014/-/blob/feature/test/src/app.py"
        "?ref_type=heads#L12"
    )


def test_get_line_link_keeps_standard_project_path():
    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com")
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature/test",
    )

    assert provider.get_line_link("src/app.py", 8) == (
        "https://gitlab.example.com/group/project/-/blob/feature/test/src/app.py"
        "?ref_type=heads#L8"
    )


def test_get_canonical_url_parts_uses_numeric_alias_when_merge_request_url_is_unavailable():
    provider = _provider()
    provider.pr_url = "https://gitlab.example.com/projects/127014/-/merge_requests/5"
    provider.id_project = "127014"
    provider.gl = SimpleNamespace(
        url="https://gitlab.example.com",
        projects=SimpleNamespace(get=lambda _: SimpleNamespace(default_branch="main")),
    )
    provider.mr = SimpleNamespace(web_url="")

    assert provider.get_canonical_url_parts(repo_git_url=None, desired_branch=None) == (
        "https://gitlab.example.com/projects/127014/-/blob/main",
        "?ref_type=heads",
    )


def test_get_canonical_url_parts_keeps_standard_project_path():
    provider = _provider()
    provider.pr_url = "https://gitlab.example.com/group/project/-/merge_requests/5"
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(
        url="https://gitlab.example.com",
        projects=SimpleNamespace(get=lambda _: SimpleNamespace(default_branch="main")),
    )
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/5"
    )

    assert provider.get_canonical_url_parts(repo_git_url=None, desired_branch=None) == (
        "https://gitlab.example.com/group/project/-/blob/main",
        "?ref_type=heads",
    )


@pytest.mark.parametrize("branch, expected", [
    # A '#' would otherwise start the URL fragment and swallow the file path and line anchor.
    ("project#456", "project%23456"),
    # A slash is a legal path separator in a branch name and must survive unencoded.
    ("feature/cache", "feature/cache"),
    ("feat/a#b", "feat/a%23b"),
])
def test_get_canonical_url_parts_encodes_branch_names(branch, expected):
    provider = _provider()
    provider.pr_url = "https://gitlab.example.com/group/project/-/merge_requests/5"
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(
        url="https://gitlab.example.com",
        projects=SimpleNamespace(get=lambda _: SimpleNamespace(default_branch=branch)),
    )
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/5"
    )

    assert provider.get_canonical_url_parts(repo_git_url=None, desired_branch=None) == (
        f"https://gitlab.example.com/group/project/-/blob/{expected}",
        "?ref_type=heads",
    )


@pytest.mark.parametrize("branch, expected", [
    ("project#456", "project%23456"),
    ("feature/cache", "feature/cache"),
])
def test_get_line_link_encodes_source_branch(branch, expected):
    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com")
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/5",
        source_branch=branch,
    )

    assert provider.get_line_link("src/app.py", 42) == (
        f"https://gitlab.example.com/group/project/-/blob/{expected}/src/app.py?ref_type=heads#L42"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://gitlab.example.com/grp/my-issues/-/merge_requests/1",
        "https://gitlab.example.com/grp/my-issues/-/issues/3",
        "https://gitlab.example.com/grp/my-issues/issues/3",
    ],
)
def test_git_repo_url_of_a_project_named_like_a_resource(url):
    assert _provider().get_git_repo_url(url) == "https://gitlab.example.com/grp/my-issues.git"


def test_git_repo_url_keeps_the_instance_sub_path():
    provider = _provider("https://example.com/gitlab")

    assert provider.get_git_repo_url(
        "https://example.com/gitlab/grp/merge_requests-bot/-/issues/3"
    ) == "https://example.com/gitlab/grp/merge_requests-bot.git"


def test_parse_merge_request_url_of_a_project_named_merge_requests():
    project, mr_id = _provider()._parse_merge_request_url(
        "https://gitlab.example.com/grp/merge_requests/-/merge_requests/5"
    )

    assert project == "grp/merge_requests"
    assert mr_id == 5


def test_parse_merge_request_url_rejects_an_issue_of_a_project_named_merge_requests():
    with pytest.raises(ValueError):
        _provider()._parse_merge_request_url("https://gitlab.example.com/grp/merge_requests/-/issues/5")


@pytest.mark.parametrize(
    "url",
    [
        "https://gitlab.example.com/grp/my-issues/merge_requests/42/diffs",
        "https://gitlab.example.com/grp/my-issues/-/merge_requests/42/diffs",
    ],
)
def test_merge_request_url_with_a_tab_suffix(url):
    assert _provider()._parse_merge_request_url(url) == ("grp/my-issues", 42)
    assert _provider().get_git_repo_url(url) == "https://gitlab.example.com/grp/my-issues.git"


@pytest.mark.parametrize("gitlab_url, repo_git_url, expected", [
    ("https://gitlab.com", "https://gitlab.com/group/docs.git", "https://gitlab.com/group/docs/-/blob/main"),
    (
        "https://gitlab.example.org",
        "https://gitlab.example.org/group/sub/docs.git",
        "https://gitlab.example.org/group/sub/docs/-/blob/main",
    ),
    (
        "https://gitlab.com",
        "https://gitlab.com/group/group.gitlab.io.git",
        "https://gitlab.com/group/group.gitlab.io/-/blob/main",
    ),
    (
        "https://example.org/gitlab",
        "https://example.org/gitlab/group/docs.git",
        "https://example.org/gitlab/group/docs/-/blob/main",
    ),
    (
        "https://gitlab.example.org",
        "https://oauth2:secret@gitlab.example.org/group/docs.git",
        "https://gitlab.example.org/group/docs/-/blob/main",
    ),
])
def test_get_canonical_url_parts_builds_prefix_from_explicit_repo_url(gitlab_url, repo_git_url, expected):
    assert _provider(gitlab_url).get_canonical_url_parts(repo_git_url=repo_git_url, desired_branch="main") == (
        expected,
        "?ref_type=heads",
    )


def test_get_canonical_url_parts_rejects_repo_url_without_host():
    assert _provider().get_canonical_url_parts(
        repo_git_url="git@gitlab.example.com:group/docs.git", desired_branch="main"
    ) == ("", "")


def test_get_line_link_uses_source_project_for_fork_merge_request():
    from unittest.mock import Mock

    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(
        url="https://gitlab.example.com",
        projects=SimpleNamespace(get=Mock(return_value=SimpleNamespace(
            web_url="https://gitlab.example.com/contributor/project"
        ))),
    )
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature/a#b",
        source_project_id=20,
        target_project_id=10,
    )

    expected = "https://gitlab.example.com/contributor/project/-/blob/feature/a%23b/src/app.py?ref_type=heads"
    assert provider.get_line_link("src/app.py", -1) == expected
    assert provider.get_line_link("src/app.py", 8, 10) == expected + "#L8-10"
    provider.gl.projects.get.assert_called_once_with(20)


def test_get_line_link_does_not_use_target_if_fork_project_cannot_be_read():
    from unittest.mock import Mock

    from gitlab.exceptions import GitlabGetError

    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(
        url="https://gitlab.example.com",
        projects=SimpleNamespace(get=Mock(side_effect=GitlabGetError("unavailable"))),
    )
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature",
        source_project_id=20,
        target_project_id=10,
    )

    assert provider.get_line_link("src/app.py", -1) == ""
    assert provider.get_line_link("src/other.py", 1) == ""
    provider.gl.projects.get.assert_called_once_with(20)


def test_get_line_link_keeps_submodule_link_without_fetching_fork():
    from unittest.mock import Mock

    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com", projects=SimpleNamespace(get=Mock()))
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature",
        source_project_id=20,
        target_project_id=10,
    )
    provider._submodule_links = {"sub/src.py": "https://gitlab.example.com/sub/repo/-/blob/sha/src.py"}

    assert provider.get_line_link("sub/src.py", 4) == "https://gitlab.example.com/sub/repo/-/blob/sha/src.py#L4"
    provider.gl.projects.get.assert_not_called()


def test_get_line_link_does_not_fetch_source_for_same_project():
    from unittest.mock import Mock

    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com", projects=SimpleNamespace(get=Mock()))
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature",
        source_project_id=10,
        target_project_id=10,
    )

    assert provider.get_line_link("src/app.py", -1) == (
        "https://gitlab.example.com/group/project/-/blob/feature/src/app.py?ref_type=heads"
    )
    provider.gl.projects.get.assert_not_called()


def test_get_line_link_omits_link_for_deleted_source_project():
    provider = _provider()
    provider.id_project = "group/project"
    provider.gl = SimpleNamespace(url="https://gitlab.example.com")
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature",
        source_project_id=None,
        target_project_id=10,
    )

    assert provider.get_line_link("src/app.py", -1) == ""


def test_get_line_link_refreshes_cache_if_source_project_changes():
    from unittest.mock import Mock

    provider = _provider()
    provider.id_project = "group/project"
    projects = Mock()
    projects.get.side_effect = [
        SimpleNamespace(web_url="https://gitlab.example.com/alice/project"),
        SimpleNamespace(web_url="https://gitlab.example.com/bob/project"),
    ]
    provider.gl = SimpleNamespace(url="https://gitlab.example.com", projects=projects)
    provider.mr = SimpleNamespace(
        web_url="https://gitlab.example.com/group/project/-/merge_requests/1",
        source_branch="feature",
        source_project_id=20,
        target_project_id=10,
    )

    assert "/alice/project/" in provider.get_line_link("src/app.py", -1)
    provider.mr.source_project_id = 30
    assert "/bob/project/" in provider.get_line_link("src/app.py", -1)
    assert projects.get.call_count == 2
