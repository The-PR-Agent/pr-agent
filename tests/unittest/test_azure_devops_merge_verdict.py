"""Azure DevOps answers for the merge recommendation's deterministic checks (pr_agent/algo/merge_verdict.py)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pr_agent.algo.merge_verdict import compute_merge_verdict
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.git_providers.azuredevops_provider import (
    AZURE_BUILD_POLICY_TYPE_ID,
    AZURE_COMMIT_DIFFS_PAGE,
    AZURE_STATUS_POLICY_TYPE_ID,
    MAX_AZURE_PR_COMMITS,
    MAX_AZURE_VERDICT_FILES,
    AzureDevopsProvider,
)
from pr_agent.git_providers.git_provider import IncrementalPR

AGENT_ID = "11111111-1111-1111-1111-111111111111"
MINIMUM_REVIEWERS_POLICY_TYPE_ID = "fa4e907d-c16b-4a4c-9dfa-4906e5d171dd"


def _change(path, change_type="edit", old_path=None):
    change = {"item": {"path": path, "gitObjectType": "blob"}, "changeType": change_type}
    if old_path:
        change["sourceServerItem"] = old_path
    return change


def _provider(changes=(), files=None):
    """A provider for PR 7 whose merge commit `head` merges the source into target commit `base`."""
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider.workspace_slug = "project"
    provider.repo_slug = "repo"
    provider.pr_num = 7
    provider.diff_files = None
    provider.incremental = IncrementalPR(False)
    provider._pr_iteration_changes_cache = list(changes)
    provider.pr = SimpleNamespace(
        last_merge_commit=SimpleNamespace(commit_id="head"),
        last_merge_target_commit=SimpleNamespace(commit_id="base"),
        target_ref_name="refs/heads/main",
        repository=SimpleNamespace(project=SimpleNamespace(id="project-id")),
        created_by=_person(),
    )
    provider.azure_devops_client = MagicMock()
    provider._azure_devops_connection = MagicMock()
    provider._agent_identities = lambda: {AGENT_ID}

    files = files or {}

    def get_item(repository_id, path, project, version_descriptor, download, include_content):
        key = (path, version_descriptor.version)
        if key not in files:
            raise RuntimeError(f"no {key}")
        return SimpleNamespace(content=files[key])

    provider.azure_devops_client.get_item.side_effect = get_item
    return provider


def _person(descriptor="aad.dXNlcg", display_name="Ada Lovelace", unique_name="ada@example.com", **extra):
    return SimpleNamespace(descriptor=descriptor, display_name=display_name, unique_name=unique_name,
                           is_container=False, **extra)


def _evaluation(status, type_id=AZURE_BUILD_POLICY_TYPE_ID, enabled=True, deleted=False):
    return SimpleNamespace(status=status, configuration=SimpleNamespace(
        type=SimpleNamespace(id=type_id), is_enabled=enabled, is_deleted=deleted))


def _status(state, status_id=1, iteration_id=2, name="sonar", creator="22222222-2222-2222-2222-222222222222"):
    return SimpleNamespace(state=state, id=status_id, iteration_id=iteration_id,
                           context=SimpleNamespace(genre="ci", name=name), created_by=SimpleNamespace(id=creator))


def _ci(provider, evaluations=(), statuses=(), iterations=(1, 2)):
    provider._azure_devops_connection.clients.get_policy_client.return_value.get_policy_evaluations.return_value = (
        list(evaluations))
    provider.azure_devops_client.get_pull_request_statuses.return_value = list(statuses)
    provider.azure_devops_client.get_pull_request_iterations.return_value = [
        SimpleNamespace(id=iteration) for iteration in iterations]
    return provider.get_head_ci_status()


# CI on reviewed head

def test_ci_passes_when_builds_and_statuses_pass():
    provider = _provider()
    assert _ci(provider, [_evaluation("approved")], [_status("succeeded")]) == "passed"
    artifact = provider._azure_devops_connection.clients.get_policy_client.return_value \
        .get_policy_evaluations.call_args.kwargs["artifact_id"]
    assert artifact == "vstfs:///CodeReview/CodeReviewId/project-id/7"


@pytest.mark.parametrize("evaluations, statuses, expected", [
    ([_evaluation("rejected")], [], "failed"),
    ([_evaluation("broken", AZURE_STATUS_POLICY_TYPE_ID)], [], "failed"),
    ([_evaluation("queued")], [], "pending"),
    ([_evaluation("running"), _evaluation("approved")], [], "pending"),
    ([_evaluation("rejected"), _evaluation("running")], [], "failed"),
    ([_evaluation("approved")], [_status("error")], "failed"),
    ([_evaluation("approved")], [_status("pending")], "pending"),
    ([_evaluation("someNewStatus")], [], "failed"),
])
def test_ci_combines_policies_and_statuses(evaluations, statuses, expected):
    assert _ci(_provider(), evaluations, statuses) == expected


def test_ci_is_none_without_builds_or_statuses():
    assert _ci(_provider(), [_evaluation("notApplicable")], [_status("notApplicable")]) == "none"


def test_ci_ignores_non_ci_policies_and_disabled_or_deleted_ones():
    evaluations = [
        _evaluation("rejected", MINIMUM_REVIEWERS_POLICY_TYPE_ID),
        _evaluation("rejected", enabled=False),
        _evaluation("rejected", deleted=True),
        _evaluation("approved"),
    ]
    assert _ci(_provider(), evaluations) == "passed"


def test_ci_reads_only_the_latest_status_of_the_latest_iteration():
    statuses = [
        _status("failed", status_id=1, iteration_id=1),           # an earlier push
        _status("failed", status_id=2, iteration_id=2),
        _status("succeeded", status_id=3, iteration_id=2),        # same context, posted later
        _status("succeeded", status_id=4, iteration_id=None, name="pr-wide"),
    ]
    assert _ci(_provider(), statuses=statuses) == "passed"


def test_ci_ignores_pr_agents_own_statuses():
    assert _ci(_provider(), [_evaluation("approved")], [_status("failed", creator=AGENT_ID.upper())]) == "passed"


def test_ci_only_answers_for_the_prs_current_head():
    provider = _provider()
    _ci(provider, [_evaluation("approved")])
    assert provider.get_head_ci_status("head") == "passed"
    assert provider.get_head_ci_status("an-older-commit") is None


def test_ci_is_unknown_when_azure_devops_fails():
    provider = _provider()
    provider._azure_devops_connection.clients.get_policy_client.return_value \
        .get_policy_evaluations.side_effect = RuntimeError("403")
    assert provider.get_head_ci_status() is None


def test_ci_is_unknown_without_a_connection():
    provider = _provider()
    provider._azure_devops_connection = None
    assert provider.get_head_ci_status() is None


# Head is current with its base

def _stale(provider, target_head="newer", pages=((),), all_included=True):
    provider.azure_devops_client.get_branch.return_value = SimpleNamespace(
        commit=SimpleNamespace(commit_id=target_head))
    provider.azure_devops_client.get_commit_diffs.side_effect = [
        SimpleNamespace(changes=list(page), all_changes_included=all_included) for page in pages]
    return provider.is_head_stale_against_base()


def test_current_when_the_target_branch_has_not_moved():
    provider = _provider([_change("/src/app.py")])
    assert _stale(provider, target_head="base") is False
    provider.azure_devops_client.get_commit_diffs.assert_not_called()
    assert provider.azure_devops_client.get_branch.call_args.kwargs["name"] == "main"


def test_stale_when_the_target_branch_changed_a_pr_file():
    provider = _provider([_change("/src/app.py")])
    assert _stale(provider, pages=[[_change("/README.md"), _change("/src/app.py")]]) is True
    kwargs = provider.azure_devops_client.get_commit_diffs.call_args.kwargs
    assert kwargs["base_version_descriptor"].base_version == "base"
    assert kwargs["target_version_descriptor"].target_version == "newer"
    assert kwargs["diff_common_commit"] is True


def test_stale_when_the_target_branch_changed_either_side_of_a_rename():
    provider = _provider([_change("/src/new.py", "rename", old_path="/src/old.py")])
    assert _stale(provider, pages=[[_change("/src/old.py")]]) is True
    provider = _provider([_change("/src/app.py")])
    assert _stale(provider, pages=[[_change("/src/moved.py", "rename", old_path="/src/app.py")]]) is True


def test_current_when_the_target_branch_changed_other_files():
    provider = _provider([_change("/src/app.py")])
    assert _stale(provider, pages=[[_change("/README.md")]]) is False


def test_staleness_reads_every_page():
    provider = _provider([_change("/src/app.py")])
    first = [_change(f"/other/{n}.py") for n in range(AZURE_COMMIT_DIFFS_PAGE)]
    assert _stale(provider, pages=[first, [_change("/src/app.py")]]) is True
    assert provider.azure_devops_client.get_commit_diffs.call_args.kwargs["skip"] == AZURE_COMMIT_DIFFS_PAGE


def test_staleness_is_unknown_past_the_change_cap(monkeypatch):
    monkeypatch.setattr("pr_agent.git_providers.azuredevops_provider.MAX_AZURE_BASE_CHANGES",
                        AZURE_COMMIT_DIFFS_PAGE)
    provider = _provider([_change("/src/app.py")])
    first = [_change(f"/other/{n}.py") for n in range(AZURE_COMMIT_DIFFS_PAGE)]
    assert _stale(provider, pages=[first]) is None


def test_staleness_is_unknown_when_azure_left_changes_out():
    provider = _provider([_change("/src/app.py")])
    assert _stale(provider, pages=[[_change("/README.md")]], all_included=False) is None


def test_staleness_is_unknown_without_a_reviewed_base_or_on_error():
    provider = _provider([_change("/src/app.py")])
    provider.pr.last_merge_target_commit = None
    assert provider.is_head_stale_against_base() is None

    provider = _provider([_change("/src/app.py")])
    provider.azure_devops_client.get_branch.side_effect = RuntimeError("404")
    assert provider.is_head_stale_against_base() is None


# Human authors

def _commit(name="Ada Lovelace", email="ada@example.com"):
    return SimpleNamespace(author=SimpleNamespace(name=name, email=email))


def _authors(provider, commits=None):
    provider.azure_devops_client.get_pull_request_commits.return_value = list(commits or [_commit()])
    return provider.are_all_authors_human()


def test_people_are_human():
    provider = _provider()
    assert _authors(provider) is True
    assert provider.azure_devops_client.get_pull_request_commits.call_args.kwargs["top"] == MAX_AZURE_PR_COMMITS + 1
    provider.pr.created_by = _person(descriptor="msa.dXNlcg")
    assert _authors(provider) is True


@pytest.mark.parametrize("creator", [
    _person(descriptor="aadsp.c3A"),                                                  # service principal
    _person(descriptor="svc.c3Zj", display_name="Project Collection Build Service (org)",
            unique_name="Build\\0a1b"),                                                # build service
    _person(descriptor="aad.dXNlcg", display_name="CoreBusiness Build Service (org)"),
    _person(descriptor="aad.dXNlcg", display_name="renovate[bot]"),
    None,
])
def test_service_accounts_and_bots_are_not_human(creator):
    provider = _provider()
    provider.pr.created_by = creator
    assert _authors(provider) is False


def test_creator_without_a_descriptor_is_unknown():
    provider = _provider()
    provider.pr.created_by = _person(descriptor=None)
    assert _authors(provider) is None


@pytest.mark.parametrize("commit", [
    _commit(name="renovate[bot]", email="renovate@example.com"),
    _commit(name="Renovate", email="29139614+renovate[bot]@users.noreply.github.com"),
    _commit(name="Project Collection Build Service (org)", email="0a1b@example.com"),
    _commit(name="", email=""),
    SimpleNamespace(author=None),
])
def test_bot_or_unknown_commit_authors_are_not_human(commit):
    assert _authors(_provider(), [_commit(), commit]) is False


def test_authors_are_unknown_past_the_commit_cap_or_on_error():
    assert _authors(_provider(), [_commit()] * (MAX_AZURE_PR_COMMITS + 1)) is None
    provider = _provider()
    provider.azure_devops_client.get_pull_request_commits.side_effect = RuntimeError("500")
    assert provider.are_all_authors_human() is None


# Complete diff for the changed-line cap and the risk checks

def test_verdict_diff_includes_files_the_review_filters_out():
    changes = [
        _change("/src/app.py"),
        _change("/package-lock.lock", "add"),     # a bad extension: get_diff_files leaves it out
        _change("/old.py", "delete"),
        _change("/src", "edit") | {"item": {"path": "/src", "gitObjectType": "tree"}},
    ]
    files = {
        ("/src/app.py", "head"): "a\nB\nc\n",
        ("/src/app.py", "base"): "a\nb\nc\n",
        ("/package-lock.lock", "head"): "1\n2\n3\n",
        ("/old.py", "base"): "x\ny\n",
    }
    provider = _provider(changes, files)

    verdict_files = provider.get_verdict_diff_files()

    by_name = {file.filename: file for file in verdict_files}
    assert sorted(by_name) == ["/old.py", "/package-lock.lock", "/src/app.py"]
    assert (by_name["/src/app.py"].num_plus_lines, by_name["/src/app.py"].num_minus_lines) == (1, 1)
    lock = by_name["/package-lock.lock"]
    assert (lock.num_plus_lines, lock.edit_type) == (3, EDIT_TYPE.ADDED)
    assert (by_name["/old.py"].num_minus_lines, by_name["/old.py"].edit_type) == (2, EDIT_TYPE.DELETED)
    read = {(c.kwargs["path"], c.kwargs["version_descriptor"].version)
            for c in provider.azure_devops_client.get_item.call_args_list}
    assert ("/old.py", "head") not in read and ("/package-lock.lock", "base") not in read


def test_verdict_diff_reads_a_renamed_files_old_path_at_the_base():
    files = {("/new.py", "head"): "a\nb\n", ("/old.py", "base"): "a\n"}
    provider = _provider([_change("/new.py", "edit, rename", old_path="/old.py")], files)

    [renamed] = provider.get_verdict_diff_files()

    assert (renamed.edit_type, renamed.old_filename, renamed.num_plus_lines) == (EDIT_TYPE.RENAMED, "/old.py", 1)


def test_verdict_diff_fails_closed_on_a_rename_without_its_old_path():
    # A large file renamed and cut down would otherwise count none of its deleted lines.
    files = {("/new.py", "head"): "a\n"}
    provider = _provider([_change("/new.py", "edit, rename")], files)
    provider.diff_files = [FilePatchInfo("", "a\n", patch="@@ +1 @@\n+a", filename="/new.py",
                                         edit_type=EDIT_TYPE.RENAMED, num_plus_lines=1, num_minus_lines=0)]

    with pytest.raises(ValueError, match="no usable old path"):
        provider.get_verdict_diff_files()
    provider.azure_devops_client.get_item.assert_not_called()


def test_verdict_diff_counts_no_lines_in_a_binary_file():
    files = {("/logo.png", "head"): "\x89PNG\x00\x01", ("/logo.png", "base"): "\x89PNG\x00\x02"}
    [binary] = _provider([_change("/logo.png")], files).get_verdict_diff_files()
    assert (binary.num_plus_lines, binary.num_minus_lines, binary.patch) == (0, 0, "")


def test_verdict_diff_reuses_the_reviews_full_diff():
    cached = FilePatchInfo("a\n", "b\n", patch="@@ -1 +1 @@\n-a\n+b", filename="/src/app.py",
                           num_plus_lines=1, num_minus_lines=1)
    provider = _provider([_change("/src/app.py")])
    provider.diff_files = [cached]

    assert provider.get_verdict_diff_files() == [cached]
    provider.azure_devops_client.get_item.assert_not_called()


def test_verdict_diff_does_not_reuse_an_incremental_diff():
    files = {("/src/app.py", "head"): "a\nb\nc\n", ("/src/app.py", "base"): "a\n"}
    provider = _provider([_change("/src/app.py")], files)
    provider.diff_files = [FilePatchInfo("a\nb\n", "a\nb\nc\n", patch="@@ +3 @@\n+c", filename="/src/app.py",
                                         num_plus_lines=1, num_minus_lines=0)]
    provider.incremental = IncrementalPR(True)
    provider.incremental.is_incremental = True

    [file] = provider.get_verdict_diff_files()

    assert file.num_plus_lines == 2


def test_verdict_diff_fails_closed():
    provider = _provider([_change("/src/app.py")], files={("/src/app.py", "head"): "a\n"})
    with pytest.raises(RuntimeError):
        provider.get_verdict_diff_files()

    provider = _provider([_change(f"/f{n}.py", "add") for n in range(MAX_AZURE_VERDICT_FILES + 1)])
    with pytest.raises(ValueError):
        provider.get_verdict_diff_files()

    provider = _provider([_change("/src/app.py")])
    provider.pr.last_merge_commit = None
    with pytest.raises(ValueError):
        provider.get_verdict_diff_files()


def test_all_checks_pass_for_a_small_clean_pr():
    files = {("/src/app.py", "head"): "a\nB\n", ("/src/app.py", "base"): "a\nb\n"}
    provider = _provider([_change("/src/app.py")], files)
    _ci(provider, [_evaluation("approved")])
    provider.azure_devops_client.get_branch.return_value = SimpleNamespace(commit=SimpleNamespace(commit_id="base"))
    provider.azure_devops_client.get_pull_request_commits.return_value = [_commit()]

    verdict = compute_merge_verdict(provider, provider.get_verdict_diff_files())

    assert [check["name"] for check in verdict["checks"] if not check["passed"]] == []
    assert verdict["recommendation"] == "no_concerns_found"
