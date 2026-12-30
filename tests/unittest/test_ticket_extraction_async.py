"""
Unit tests for async ticket extraction & caching in
``pr_agent.commands.ticket_pr_compliance_check``.

These tests are deterministic and fake-provider based — no live API or
network access is performed.
"""
import asyncio
import copy
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from github.Repository import Repository
from starlette_context import context, request_cycle_context

from pr_agent.algo.types import FilePatchInfo
from pr_agent.commands import ticket_pr_compliance_check as tpc
from pr_agent.commands.ticket_pr_compliance_check import (
    extract_and_cache_pr_tickets,
    extract_gitlab_ticket_references,
    extract_tickets,
)
from pr_agent.config_loader import get_settings
from pr_agent.git_providers import AzureDevopsProvider, GithubProvider, GitLabProvider
from tests.unittest._settings_helpers import restore_settings, snapshot_settings


class _ReverseIterationSet(set):
    """Use a set double whose iteration order cannot accidentally match insertion order."""

    def __init__(self):
        super().__init__()
        self._insertion_order = []

    def add(self, item):
        if item not in self:
            self._insertion_order.append(item)
        super().add(item)

    def __iter__(self):
        return iter(reversed(self._insertion_order))

    def __eq__(self, other):
        return set.__eq__(self, other)


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------

class _FakeLabel:
    def __init__(self, name):
        self.name = name


class _FakeIssue:
    def __init__(self, number, title="t", body="b", labels=None, raw_data=None):
        self.number = number
        self.title = title
        self.body = body
        self.labels = labels if labels is not None else []
        self.raw_data = raw_data or {}

    @property
    def pull_request(self):
        return self.raw_data.get("pull_request")


class _FakeRepoObj:
    """Mimics PyGithub Repository.get_issue lookup behaviour."""

    def __init__(self, issues_by_number=None, raise_for=None, full_name=None, private=False, visibility="public"):
        self.full_name = full_name
        self.private = private
        self.visibility = visibility
        self.organization = None
        self.owner = SimpleNamespace(login="org")
        self.has_in_collaborators = MagicMock(return_value=False)
        self.get_issue_calls = []
        self._issues = issues_by_number or {}
        self._raise_for = raise_for or set()

    def get_issue(self, number):
        self.get_issue_calls.append(number)
        if number in self._raise_for:
            raise RuntimeError(f"boom for issue {number}")
        if number not in self._issues:
            raise KeyError(f"unknown issue {number}")
        return self._issues[number]


class _FakeGithubClient:
    """Mimics PyGithub Github.get_repo lookup, counting calls."""

    def __init__(self, repos_by_name=None):
        self._repos = repos_by_name or {}
        for name, repo in self._repos.items():
            if repo.full_name is None:
                repo.full_name = name
        self.get_repo_calls = []

    def get_repo(self, full_name):
        self.get_repo_calls.append(full_name)
        if full_name not in self._repos:
            raise RuntimeError(f"no access to repository {full_name}")
        return self._repos[full_name]


def _make_github_provider(
    *,
    user_description="",
    branch="main",
    repo="org/repo",
    base_url_html="https://github.com",
    repo_obj=None,
    sub_issues_map=None,
    sub_issues_raises=False,
    github_client=None,
):
    """Build a GithubProvider that passes ``isinstance`` checks without __init__."""
    provider = GithubProvider.__new__(GithubProvider)
    provider.repo = repo
    provider.base_url_html = base_url_html
    provider.repo_obj = repo_obj
    provider.get_issue_content = lambda repository, number: repository.get_issue(number)
    provider.get_owning_namespace = lambda resolved=False: repo.split("/")[0]
    provider.github_client = github_client
    provider.get_user_description = lambda: user_description
    provider.get_pr_branch = lambda: branch

    sub_issues_map = sub_issues_map or {}

    def _fetch_sub_issues(ticket_url):
        if sub_issues_raises:
            raise RuntimeError("sub-issue fetch failed")
        return sub_issues_map.get(ticket_url, [])

    provider.fetch_sub_issues = _fetch_sub_issues
    return provider


def _make_azure_provider(work_items):
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider.get_linked_work_items = lambda: work_items
    return provider


def _make_gitlab_provider(user_description):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_project = "group/repo"
    provider.gitlab_url = "https://gitlab.com"
    provider.get_user_description = lambda: user_description

    issue = MagicMock(
        iid=7,
        web_url="https://gitlab.com/group/repo/-/issues/7",
        title="GitLab issue",
        description="Issue body",
        labels=["bug", "backend"],
        confidential=False,
    )
    project = MagicMock(visibility="public", issues_access_level="enabled", merge_requests_access_level="enabled")
    project.issues.get.return_value = issue
    provider.gl = MagicMock()
    provider.gl.projects.get.return_value = project
    return provider, project


# ---------------------------------------------------------------------------
# Settings snapshot helper
# ---------------------------------------------------------------------------

@pytest.fixture
def settings_snapshot():
    """Snapshot and restore settings keys mutated by these tests.

    Uses the shared sentinel-based helpers so that keys originally absent
    (including the dotted ``pr_reviewer.require_ticket_analysis_review``
    leaf) are truly removed on restore — never left as a ``None`` value
    that would leak into subsequent tests.
    """
    s = get_settings()
    snapshot = snapshot_settings(
        ["related_tickets", "pr_reviewer.require_ticket_analysis_review", "config.repo_context_sibling_repos",
         "config.extract_issue_from_branch"]
    )
    # Reset to known defaults for each test
    s.set("config.repo_context_sibling_repos", [])
    s.set("config.extract_issue_from_branch", True)
    s.set("related_tickets", [])
    s.set("pr_reviewer.require_ticket_analysis_review", False)
    try:
        yield s
    finally:
        restore_settings(snapshot)


@pytest.fixture
def scoped_ticket_settings():
    base = get_settings(use_context=False)
    base.get("pr_reviewer")  # Load the lazy defaults before copying them.
    settings = copy.deepcopy(base)
    settings.set("related_tickets", [])
    settings.set("pr_reviewer.require_ticket_analysis_review", True)
    settings.set("pr_reviewer.max_previous_findings_chars", 0)
    settings.set("config.repo_context_files", [])
    settings.set("config.publish_output", False)
    settings.set("config.propagate_command_errors", True)
    settings.set("jira", {})
    with request_cycle_context({"settings": settings}):
        yield settings


@pytest.mark.parametrize("kind", ["github", "github-uninitialized", "gitlab", "gitlab-sibling", "azure", "jira"])
async def test_ticket_reads_use_workers_and_request_settings(monkeypatch, scoped_ticket_settings, kind):
    calls = []

    def record(name, function):
        def call(*args, **kwargs):
            calls.append((name, threading.get_ident(), get_settings()))
            return function(*args, **kwargs)
        return call

    jira = SimpleNamespace(issue=record("jira", lambda key, fields: {"fields": {"summary": "Jira ticket"}}))
    monkeypatch.setattr(tpc, "_get_jira_client", lambda: jira)
    expected = []
    native_ids = [7]
    if kind.startswith("github"):
        child_url = "https://github.com/org/other/issues/8"
        parent_repo = _FakeRepoObj({7: _FakeIssue(7)})
        child_repo = _FakeRepoObj({8: _FakeIssue(8, raw_data={"sub_issues_summary": {"total": 0}})})
        provider = _make_github_provider(
            user_description=f"Fixes #7 {child_url} PROJ-9", repo_obj=parent_repo,
        )
        if kind == "github-uninitialized":
            provider.repo_obj = None
            provider.github_client = SimpleNamespace(get_repo=record("repo", lambda name: parent_repo))
            expected.append("repo")
        provider.get_sibling_repo = record("sibling", lambda name: child_repo)
        provider.get_issue_content = record("issue", lambda repo, number: repo.get_issue(number))
        provider.fetch_sub_issues = record("subissues", lambda url: [child_url])
        expected += ["issue", "subissues", "sibling", "issue"]
        native_ids = [7, 8]
    elif kind.startswith("gitlab"):
        reference = "group/other#7" if kind == "gitlab-sibling" else "#7"
        provider, project = _make_gitlab_provider(f"Fixes {reference} PROJ-9")
        provider.get_pr_branch = lambda: "main"
        issue = project.issues.get.return_value
        project.issues.get.side_effect = record("issue", lambda number: issue)
        if kind == "gitlab-sibling":
            provider.get_sibling_repo = record("sibling", lambda name: project)
            expected.append("sibling")
        expected.append("issue")
    elif kind == "azure":
        provider = _make_azure_provider([])
        provider.get_user_description = lambda: "PROJ-9"
        provider.get_pr_branch = lambda: "main"
        provider.get_linked_work_items = record("work_items", lambda: [{"id": 7, "body": "Work item"}])
        expected.append("work_items")
    else:
        provider = SimpleNamespace(get_user_description=lambda: "PROJ-9", get_pr_branch=lambda: "main")
        native_ids = []

    result = await extract_tickets(provider)

    assert [ticket["ticket_id"] for ticket in result] == [*native_ids, "PROJ-9"]
    assert [name for name, _, _ in calls] == [*expected, "jira"]
    assert all(thread_id != threading.get_ident() for _, thread_id, _ in calls)
    assert all(settings is scoped_ticket_settings for _, _, settings in calls)
    if kind.startswith("github"):
        assert result[0]["sub_issues"][0]["ticket_url"] == child_url
        assert child_repo.get_issue_calls == [8]  # Reuse the child when it is also linked directly.


@pytest.mark.parametrize("with_context", [False, True])
async def test_ticket_reads_keep_shared_settings_on_the_event_loop(monkeypatch, with_context):
    settings = get_settings(use_context=False)
    provider, project = _make_gitlab_provider("Fixes #7")
    provider.get_pr_branch = lambda: "main"
    calls = []
    issue = project.issues.get.return_value

    def fetch_issue(number):
        calls.append((threading.get_ident(), get_settings()))
        return issue

    def unexpected_worker(*args, **kwargs):
        pytest.fail("Shared settings must not be used from a worker")

    project.issues.get.side_effect = fetch_issue
    monkeypatch.setattr(tpc.asyncio, "to_thread", unexpected_worker)
    scope = request_cycle_context({"settings": settings}) if with_context else nullcontext()
    with scope:
        result = await extract_tickets(provider)

    assert [ticket["ticket_id"] for ticket in result] == [7]
    assert calls == [(threading.get_ident(), settings)]


@pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel"])
async def test_review_ticket_wait_keeps_loop_responsive(monkeypatch, scoped_ticket_settings, cancel):
    from pr_agent.commands import pr_reviewer as reviewer_module

    loop = asyncio.get_running_loop()
    started, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    calls = []
    repo = _FakeRepoObj({number: _FakeIssue(number) for number in (7, 8)})
    provider = _make_github_provider(user_description="Fixes #7 #8", repo_obj=repo)

    def fetch_issue(repository, number):
        calls.append(number)
        try:
            if number == 7:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(10)
            return repository.get_issue(number)
        finally:
            if number == 7:
                loop.call_soon_threadsafe(finished.set)

    provider.get_issue_content = fetch_issue
    provider.pr = SimpleNamespace(title="Update app", body="Fixes #7 #8")
    provider.git_files = ["app.py"]
    provider.get_languages = lambda: {"Python": 100}
    provider.get_files = lambda: ["app.py"]
    provider.get_diff_files = MagicMock(return_value=[
        FilePatchInfo(base_file="", head_file="", patch="", filename="app.py")
    ])
    provider.get_commit_messages = lambda: ""
    pr_url = "https://github.com/org/repo/pull/1"
    context["git_provider"] = {pr_url: provider}
    predict = AsyncMock()
    monkeypatch.setattr(reviewer_module, "retry_with_fallback_models", predict)
    reviewer = reviewer_module.PRReviewer(pr_url, ai_handler=SimpleNamespace)

    run = asyncio.create_task(reviewer.run())
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert not run.done()
        assert scoped_ticket_settings.get("related_tickets") == []
        if cancel:
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
    finally:
        release.set()
        await asyncio.wait_for(finished.wait(), 5)
        if not run.cancelled():
            await asyncio.wait_for(run, 5)

    provider.get_diff_files.assert_called_once_with()
    if cancel:
        assert calls == [7]
        assert scoped_ticket_settings.get("related_tickets") == []
        assert reviewer.vars["related_tickets"] == []
        predict.assert_not_awaited()
    else:
        assert calls == [7, 8]
        assert [ticket["ticket_id"] for ticket in reviewer.vars["related_tickets"]] == [7, 8]
        assert reviewer._raw_prompt_vars["related_tickets"] == reviewer.vars["related_tickets"]
        assert scoped_ticket_settings.get("related_tickets") == reviewer.vars["related_tickets"]
        predict.assert_awaited_once()


# ---------------------------------------------------------------------------
# Scenario 1: GitHub extraction merges description + branch, dedupes, caps
# ---------------------------------------------------------------------------

class TestGithubExtractionMerging:
    def test_equivalent_references_across_sources_leave_room_for_distinct_issues(self, settings_snapshot):
        repo_obj = _FakeRepoObj({n: _FakeIssue(n) for n in (7, 8, 9)})
        provider = _make_github_provider(
            user_description="https://github.com/ORG/REPO/issues/007 #8",
            branch="feature/7-duplicate",
            repo_obj=repo_obj,
        )
        provider.pr = SimpleNamespace(title="Fixes #9")
        result = asyncio.run(extract_tickets(provider))
        assert [ticket["ticket_id"] for ticket in result] == [7, 8, 9]
        assert repo_obj.get_issue_calls == [7, 8, 9]

    def test_oversized_zero_padded_reference_does_not_hide_valid_issue(self, settings_snapshot):
        repo_obj = _FakeRepoObj({7: _FakeIssue(7), 8: _FakeIssue(8)})
        long_url = f"https://github.com/org/repo/issues/{'0' * 4301}7"
        provider = _make_github_provider(
            user_description=f"{long_url} #7 #8", repo_obj=repo_obj,
        )
        result = asyncio.run(extract_tickets(provider))
        assert [ticket["ticket_id"] for ticket in result] == [7, 8]
        assert repo_obj.get_issue_calls == [7, 8]

    def test_skipped_pr_does_not_displace_later_issue(self, settings_snapshot):
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, raw_data={"pull_request": {"url": "pr"}}),
            **{number: _FakeIssue(number) for number in range(2, 6)},
        })
        provider = _make_github_provider(user_description="#1 #2 #3 #4 #5", repo_obj=repo_obj)
        repo_obj.get_issue = MagicMock(wraps=repo_obj.get_issue)
        result = asyncio.run(extract_tickets(provider))
        assert [ticket["ticket_id"] for ticket in result] == [2, 3, 4]
        assert [call.args[0] for call in repo_obj.get_issue.call_args_list] == [1, 2, 3, 4]

    def test_malformed_url_does_not_discard_surrounding_issues(self, settings_snapshot):
        provider = _make_github_provider(
            user_description=f"#1 https://github.com/org/repo/issues/{'9' * 4301} #2",
            repo_obj=_FakeRepoObj({1: _FakeIssue(1), 2: _FakeIssue(2)}),
        )
        result = asyncio.run(extract_tickets(provider))
        assert [ticket["ticket_id"] for ticket in result] == [1, 2]

    def test_pr_lookup_attempts_are_bounded(self, settings_snapshot):
        repo_obj = _FakeRepoObj({
            number: _FakeIssue(number, raw_data={"pull_request": {"url": "pr"}})
            for number in range(1, 100)
        })
        repo_obj.get_issue = MagicMock(wraps=repo_obj.get_issue)
        provider = _make_github_provider(
            user_description=" ".join(f"#{number}" for number in range(1, 100)), repo_obj=repo_obj,
        )
        assert asyncio.run(extract_tickets(provider)) == []
        assert repo_obj.get_issue.call_count == tpc.MAX_GITHUB_TICKET_LOOKUPS

    def test_pull_request_reference_is_skipped(self, settings_snapshot):
        repo_obj = _FakeRepoObj({
            56: _FakeIssue(56, raw_data={"pull_request": {"url": "https://api.github.com/repos/org/repo/pulls/56"}}),
            123: _FakeIssue(123, title="Real issue"),
        })
        provider = _make_github_provider(
            user_description="Related PR #56. Fixes #123.",
            repo_obj=repo_obj,
        )
        provider.fetch_sub_issues = MagicMock(return_value=[])

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["ticket_id"] for ticket in result] == [123]
        provider.fetch_sub_issues.assert_called_once_with("https://github.com/org/repo/issues/123")

    def test_branch_extraction_contributes_ticket_not_in_description(self, settings_snapshot):
        # Description mentions only #1; branch contributes #2. Without branch
        # extraction the result would be [1]; with it, [1, 2] (description first).
        desc = "Fixes #1"
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="One", body="body1"),
            2: _FakeIssue(2, title="Two", body="body2"),
        })
        provider = _make_github_provider(
            user_description=desc,
            branch="feature/2-dup",
            repo_obj=repo_obj,
        )
        result = asyncio.run(extract_tickets(provider))
        assert result is not None
        ids = [t["ticket_id"] for t in result]
        # Order is meaningful: description-derived ticket first, then branch.
        assert ids == [1, 2]

    def test_branch_duplicate_is_deduped_against_description(self, settings_snapshot):
        # Description references both #1 and #2; branch also points at #2.
        # The branch duplicate must not produce a second entry for #2.
        desc = "Fixes #1 and addresses #2"
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="One", body="body1"),
            2: _FakeIssue(2, title="Two", body="body2"),
        })
        provider = _make_github_provider(
            user_description=desc,
            branch="feature/2-dup",
            repo_obj=repo_obj,
        )
        result = asyncio.run(extract_tickets(provider))
        assert result is not None
        urls = [t["ticket_url"] for t in result]
        assert len(urls) == len(set(urls))
        ids = sorted(t["ticket_id"] for t in result)
        assert ids == [1, 2]

    def test_branch_only_extraction_produces_single_ticket(self, settings_snapshot):
        # Description carries no ticket references — the branch must still
        # surface its issue number on its own.
        repo_obj = _FakeRepoObj({
            77: _FakeIssue(77, title="From branch", body="bb"),
        })
        provider = _make_github_provider(
            user_description="No ticket reference here.",
            branch="feature/77-add-thing",
            repo_obj=repo_obj,
        )
        result = asyncio.run(extract_tickets(provider))
        assert result is not None
        assert len(result) == 1
        assert result[0]["ticket_id"] == 77
        assert result[0]["ticket_url"].endswith("/issues/77")

    def test_caps_total_tickets_to_three(self, settings_snapshot):
        # Description has 3 explicit URLs; branch adds a 4th — total must be
        # capped at 3 and the dropped one must be the branch-derived #13.
        desc = (
            "See https://github.com/org/repo/issues/10 "
            "and https://github.com/org/repo/issues/11 "
            "and https://github.com/org/repo/issues/12"
        )
        repo_obj = _FakeRepoObj({
            10: _FakeIssue(10),
            11: _FakeIssue(11),
            12: _FakeIssue(12),
            13: _FakeIssue(13),
        })
        provider = _make_github_provider(
            user_description=desc,
            branch="feature/13-extra",
            repo_obj=repo_obj,
        )
        result = asyncio.run(extract_tickets(provider))
        assert result is not None
        assert len(result) == 3
        ids = sorted(t["ticket_id"] for t in result)
        # The branch-derived #13 must be the one dropped: description tickets
        # come first in the merge order, so the cap drops the trailing entry.
        assert ids == [10, 11, 12]

    def test_branch_candidates_fill_remaining_slots_in_first_seen_order(self, settings_snapshot, monkeypatch):
        repo_obj = _FakeRepoObj({
            10: _FakeIssue(10),
            11: _FakeIssue(11),
            123: _FakeIssue(123),
            456: _FakeIssue(456),
        })
        repo_obj.get_issue = MagicMock(wraps=repo_obj.get_issue)
        provider = _make_github_provider(
            user_description="Fixes #10 and #11",
            branch="feature/123-fix/456-followup",
            repo_obj=repo_obj,
        )
        monkeypatch.setattr(tpc, "set", _ReverseIterationSet, raising=False)

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["ticket_id"] for ticket in result] == [10, 11, 123]
        assert [call.args[0] for call in repo_obj.get_issue.call_args_list] == [10, 11, 123]


# ---------------------------------------------------------------------------
# Scenario 1b: native title references follow existing parsing and fetch gates
# ---------------------------------------------------------------------------

class TestNativeTitleExtraction:
    @pytest.mark.parametrize("reference", ["#7", "org/repo#7", "https://github.com/org/repo/issues/7"])
    def test_github_title_reference_matches_description_context(self, settings_snapshot, reference):
        repo = _FakeRepoObj({7: _FakeIssue(7, title="Requirements", body="Issue context")})
        provider = _make_github_provider(repo_obj=repo)
        provider.pr = SimpleNamespace(title=f"Implement {reference}")

        result = asyncio.run(extract_tickets(provider))

        assert repo.get_issue_calls == [7]
        provider.get_user_description = lambda: reference
        provider.pr.title = "No reference"
        assert result == asyncio.run(extract_tickets(provider))
        assert result[0]["body"] == "Issue context"

    @pytest.mark.parametrize("reference", ["#7", "group/repo#7", "https://gitlab.com/group/repo/-/issues/7"])
    def test_gitlab_title_reference_matches_description_context(self, settings_snapshot, reference):
        provider, project = _make_gitlab_provider("")
        provider.mr = SimpleNamespace(title=f"Implement {reference}", source_branch="main")

        result = asyncio.run(extract_tickets(provider))

        provider.gl.projects.get.assert_called_once_with("group/repo")
        project.issues.get.assert_called_once_with(7)
        provider.get_user_description = lambda: reference
        provider.mr.title = "No reference"
        assert result == asyncio.run(extract_tickets(provider))
        assert result[0]["body"] == "Issue body"

    def test_github_description_branch_title_priority_and_dedupe(self, settings_snapshot):
        repo = _FakeRepoObj({iid: _FakeIssue(iid) for iid in range(1, 5)})
        provider = _make_github_provider(user_description="#1", branch="feature/2-work", repo_obj=repo)
        provider.pr = SimpleNamespace(title="#1 org/repo#2 #3 #4")

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["ticket_id"] for ticket in result] == [1, 2, 3]
        assert repo.get_issue_calls == [1, 2, 3]

    def test_github_title_does_not_extend_lookup_budget(self, settings_snapshot):
        limit = tpc.MAX_GITHUB_TICKET_LOOKUPS
        repo = _FakeRepoObj({iid: _FakeIssue(iid, raw_data={"pull_request": {}}) for iid in range(1, limit + 1)})
        provider = _make_github_provider(user_description=" ".join(f"#{iid}" for iid in range(1, limit + 1)),
                                         repo_obj=repo)
        provider.pr = SimpleNamespace(title=f"#{limit + 1}")

        assert asyncio.run(extract_tickets(provider)) == []
        assert repo.get_issue_calls == list(range(1, limit + 1))

    def test_github_title_refills_after_skipped_pr(self, settings_snapshot):
        repo = _FakeRepoObj({1: _FakeIssue(1, raw_data={"pull_request": {}}), 2: _FakeIssue(2)})
        provider = _make_github_provider(user_description="#1", repo_obj=repo)
        provider.pr = SimpleNamespace(title="#2")

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [2]
        assert repo.get_issue_calls == [1, 2]

    def test_github_custom_regex_is_description_only(self, settings_snapshot):
        snapshot = snapshot_settings(["config.description_issue_regex"])
        settings_snapshot.set("config.description_issue_regex", r"ticket-(\d+)")
        repo = _FakeRepoObj({iid: _FakeIssue(iid) for iid in (1, 2, 3, 1234567)})
        provider = _make_github_provider(user_description="ticket-1", repo_obj=repo)
        provider.pr = SimpleNamespace(title="Follow #2 ticket-3 #1234567")
        try:
            result = asyncio.run(extract_tickets(provider))
        finally:
            restore_settings(snapshot)

        assert [ticket["ticket_id"] for ticket in result] == [1, 2]
        assert repo.get_issue_calls == [1, 2]

    @pytest.mark.parametrize("provider_kind", ["github", "gitlab"])
    @pytest.mark.parametrize("title", [None, "", False, 0, 42, {"text": "#7"}])
    def test_invalid_title_preserves_description_context(self, settings_snapshot, provider_kind, title):
        if provider_kind == "github":
            repo = _FakeRepoObj({7: _FakeIssue(7)})
            provider = _make_github_provider(user_description="#7", repo_obj=repo)
            provider.pr = SimpleNamespace(title=title)
        else:
            provider, project = _make_gitlab_provider("#7")
            provider.mr = SimpleNamespace(title=title, source_branch="main")

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        if provider_kind == "github":
            assert repo.get_issue_calls == [7]
        else:
            project.issues.get.assert_called_once_with(7)

    @pytest.mark.parametrize("origin", ["https://github.com", "https://ghe.example.test"])
    def test_github_title_rejects_foreign_origin(self, settings_snapshot, origin):
        provider = _make_github_provider(base_url_html=origin, repo_obj=_FakeRepoObj({7: _FakeIssue(7)}))
        provider.pr = SimpleNamespace(title="https://foreign.example.test/org/repo/issues/7")
        provider.get_issue_content = MagicMock()

        assert asyncio.run(extract_tickets(provider)) == []
        provider.get_issue_content.assert_not_called()

    @pytest.mark.parametrize("approved", [False, True])
    def test_github_title_uses_existing_sibling_authorization(self, settings_snapshot, approved):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"] if approved else [])
        sibling = _FakeRepoObj({7: _FakeIssue(7)}, private=True, visibility="private")
        sibling.has_in_collaborators.return_value = True
        provider = _make_github_provider(repo_obj=_FakeRepoObj({}),
                                         github_client=_FakeGithubClient({"org/other": sibling}))
        provider.pr = SimpleNamespace(title="org/other#7")
        provider.set_command_actor("requester")

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["ticket_id"] for ticket in result] == ([7] if approved else [])
        assert sibling.get_issue_calls == ([7] if approved else [])
        assert provider.github_client.get_repo_calls == (["org/other"] if approved else [])
        if approved:
            sibling.has_in_collaborators.assert_called_once_with("requester")
        else:
            sibling.has_in_collaborators.assert_not_called()

    def test_github_title_transferred_issue_is_fetched_then_rejected(self, settings_snapshot):
        issue = _FakeIssue(7)
        issue.repository_url = "https://api.github.com/repos/org/other"
        repo = _FakeRepoObj({7: issue})
        repo.url = "https://api.github.com/repos/org/repo"
        provider = _make_github_provider(repo_obj=repo)
        provider.pr = SimpleNamespace(title="#7")
        provider.get_issue_content = GithubProvider.get_issue_content.__get__(provider)
        provider.fetch_sub_issues = MagicMock(return_value=[])

        assert asyncio.run(extract_tickets(provider)) == []
        assert repo.get_issue_calls == [7]
        provider.fetch_sub_issues.assert_not_called()

    def test_gitlab_description_title_priority_and_casefold_dedupe(self, settings_snapshot):
        provider, project = _make_gitlab_provider("#1")
        provider.mr = SimpleNamespace(title="GROUP/REPO#1 #2 #3 #4", source_branch="main")
        project.issues.get.side_effect = lambda iid: SimpleNamespace(
            iid=iid, web_url=f"https://gitlab.com/group/repo/-/issues/{iid}",
            title=f"Issue {iid}", description="Context", labels=[],
        )

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["ticket_id"] for ticket in result] == [1, 2, 3]
        assert [call.args[0] for call in project.issues.get.call_args_list] == [1, 2, 3]
        assert [call.args[0] for call in provider.gl.projects.get.call_args_list] == ["group/repo"]

    @pytest.mark.parametrize(
        "description,title,branch,expected",
        [
            ("", "No reference", "7-fix-export", [7]),
            ("#7", "No reference", "7-fix-export", [7]),
            ("#1", "#2", "7-fix-export", [1, 2, 7]),
            ("#1 #2 #3", "No reference", "7-fix-export", [1, 2, 3]),
            ("", "No reference", "2024-upgrade-deps", [2024]),
        ],
    )
    def test_gitlab_same_project_branch_fills_remaining_ticket_slots(
        self, settings_snapshot, description, title, branch, expected,
    ):
        provider, project = _make_gitlab_provider(description)
        provider.mr = SimpleNamespace(
            title=title, source_branch=branch, source_project_id=42, target_project_id=42,
        )
        project.issues.get.side_effect = lambda iid: SimpleNamespace(
            iid=iid, web_url=f"https://gitlab.com/group/repo/-/issues/{iid}",
            title=f"Issue {iid}", description="Context", labels=[],
        )

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == expected
        assert [call.args[0] for call in project.issues.get.call_args_list] == expected

    @pytest.mark.parametrize(
        "branch,source_project_id,target_project_id",
        [
            ("feature/7-fix", 42, 42),
            ("7fix", 42, 42),
            ("0-fix", 42, 42),
            ("007-fix", 42, 42),
            ("000000-fix", 42, 42),
            ("٠٧-fix", 42, 42),
            ("7٢-fix", 42, 42),
            ("1234567-fix", 42, 42),
            ("2026-11-15", 42, 42),
            ("2026-11-15-hotfix", 42, 42),
            ("2026-11/123-fix", 42, 42),
            ("feature/42-2026-11-15", 42, 42),
            ("7-fix", 10, 42),
            ("7-fix", None, 42),
        ],
    )
    def test_gitlab_branch_does_not_infer_ambiguous_or_fork_issues(
        self, settings_snapshot, branch, source_project_id, target_project_id,
    ):
        provider, project = _make_gitlab_provider("")
        provider.mr = SimpleNamespace(
            title="No reference", source_branch=branch,
            source_project_id=source_project_id, target_project_id=target_project_id,
        )

        assert asyncio.run(extract_tickets(provider)) == []
        project.issues.get.assert_not_called()

    @pytest.mark.parametrize("project_id", [None, ""])
    def test_gitlab_branch_does_not_infer_without_project_id(self, settings_snapshot, project_id):
        provider, _ = _make_gitlab_provider("")
        provider.id_project = project_id
        provider.mr = SimpleNamespace(
            title="No reference", source_branch="7-fix", source_project_id=42, target_project_id=42,
        )

        assert asyncio.run(extract_tickets(provider)) == []
        provider.gl.projects.get.assert_not_called()

    @pytest.mark.parametrize(
        "issues_access,mr_access,expected",
        [
            ("enabled", "enabled", [7]),
            ("enabled", "private", [7]),
            ("private", "private", [7]),
            ("private", "enabled", []),
            ("disabled", "enabled", []),
            (None, "enabled", []),
            ("enabled", None, []),
        ],
    )
    def test_gitlab_branch_only_issue_visibility_matches_mr_audience(
        self, settings_snapshot, issues_access, mr_access, expected,
    ):
        provider, project = _make_gitlab_provider("")
        provider.mr = SimpleNamespace(
            title="No reference", source_branch="7-fix",
            source_project_id=42, target_project_id=42,
        )
        project.issues_access_level = issues_access
        project.merge_requests_access_level = mr_access
        project.issues.get.return_value.confidential = False

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == expected
        provider.gl.projects.get.assert_called_once_with("group/repo")
        if expected:
            project.issues.get.assert_called_once_with(7)
        else:
            project.issues.get.assert_not_called()

    def test_gitlab_private_project_branch_issue_with_enabled_mrs(self, settings_snapshot):
        provider, project = _make_gitlab_provider("")
        provider.mr = SimpleNamespace(
            title="No reference", source_branch="7-fix",
            source_project_id=42, target_project_id=42,
        )
        project.visibility = "private"
        project.issues_access_level = "private"
        project.merge_requests_access_level = "enabled"

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        provider.gl.projects.get.assert_called_once_with("group/repo")
        project.issues.get.assert_called_once_with(7)

    @pytest.mark.parametrize("setting,expected", [(False, []), ("false", []), ("true", [7])])
    def test_gitlab_branch_respects_existing_disabled_setting(self, settings_snapshot, setting, expected):
        settings_snapshot.set("config.extract_issue_from_branch", setting)
        provider, project = _make_gitlab_provider("")
        provider.mr = SimpleNamespace(
            title="No reference", source_branch="7-fix", source_project_id=42, target_project_id=42,
        )
        project.issues.get.return_value.confidential = False

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == expected
        if expected:
            project.issues.get.assert_called_once_with(7)
        else:
            project.issues.get.assert_not_called()

    @pytest.mark.parametrize("setting,expected", [("false", []), ("true", [7])])
    def test_github_branch_uses_same_string_setting_semantics(self, settings_snapshot, setting, expected):
        settings_snapshot.set("config.extract_issue_from_branch", setting)
        urls = tpc.extract_ticket_links_from_branch_name("7-fix", "group/repo")
        assert urls == [f"https://github.com/group/repo/issues/{iid}" for iid in expected]

    def test_gitlab_missing_branch_metadata_preserves_explicit_tickets(self, settings_snapshot):
        provider, project = _make_gitlab_provider("#7")
        provider.mr = SimpleNamespace(title="No reference", source_project_id=42, target_project_id=42)

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        project.issues.get.assert_called_once_with(7)

    @pytest.mark.parametrize("description", ["", "#7"])
    def test_gitlab_branch_does_not_expose_implicitly_linked_confidential_issue(
        self, settings_snapshot, description,
    ):
        provider, project = _make_gitlab_provider(description)
        provider.mr = SimpleNamespace(
            title="No reference", source_branch="7-fix", source_project_id=42, target_project_id=42,
        )
        project.issues.get.return_value.confidential = True

        assert asyncio.run(extract_tickets(provider)) == []
        project.issues.get.assert_called_once_with(7)

    @pytest.mark.parametrize("numeric_project_id", ["42", 42])
    @pytest.mark.parametrize("branch,branch_enabled", [("7-fix", True), ("main", True), ("7-fix", False)])
    def test_gitlab_numeric_project_url_resolves_alias_independently_of_branch(
        self, settings_snapshot, numeric_project_id, branch, branch_enabled,
    ):
        settings_snapshot.set("config.extract_issue_from_branch", branch_enabled)
        provider, project = _make_gitlab_provider("")
        parsed_project_id, _ = provider._parse_merge_request_url(
            "https://gitlab.com/projects/42/-/merge_requests/9"
        )
        assert parsed_project_id == "42"
        provider.id_project = numeric_project_id
        provider.mr = SimpleNamespace(
            title="group/repo#7", source_branch=branch,
            source_project_id=42, target_project_id=42,
            web_url="https://gitlab.com/group/repo/-/merge_requests/9",
        )
        project.issues.get.return_value.confidential = False
        provider.get_sibling_repo = MagicMock(return_value=project)

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        provider.gl.projects.get.assert_called_once_with("42")
        project.issues.get.assert_called_once_with(7)
        provider.get_sibling_repo.assert_not_called()

    @pytest.mark.parametrize("project_id", ["42", 42])
    @pytest.mark.parametrize("description", ["group/repo#7 #7", "#7 group/repo#7"])
    def test_gitlab_numeric_project_alias_skips_explicit_local_confidential_issue(
        self, settings_snapshot, project_id, description,
    ):
        provider, project = _make_gitlab_provider(description)
        provider.id_project = project_id
        provider.mr = SimpleNamespace(
            title="No reference", source_branch="7-fix",
            source_project_id=42, target_project_id=42,
            web_url="https://gitlab.com/group/repo/-/merge_requests/9",
        )
        project.issues.get.return_value.confidential = True
        provider.get_sibling_repo = MagicMock(return_value=project)

        assert asyncio.run(extract_tickets(provider)) == []
        project.issues.get.assert_called_once_with(7)
        provider.gl.projects.get.assert_called_once_with("42")
        provider.get_sibling_repo.assert_not_called()

    def test_gitlab_numeric_project_alias_handles_default_port(self, settings_snapshot):
        provider, project = _make_gitlab_provider("")
        provider.gitlab_url = "https://gitlab.example.test/gitlab"
        provider.id_project = "42"
        provider.mr = SimpleNamespace(
            title="group/repo#8", source_branch="7-fix", source_project_id=42, target_project_id=42,
            web_url="https://gitlab.example.test:443/gitlab/group/repo/-/merge_requests/9",
        )
        project.issues.get.side_effect = lambda iid: SimpleNamespace(
            iid=iid, web_url=f"https://gitlab.example.test/gitlab/group/repo/-/issues/{iid}",
            title=f"Issue {iid}", description="Context", labels=[],
        )
        provider.get_sibling_repo = MagicMock(return_value=None)

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [8, 7]
        assert [call.args[0] for call in project.issues.get.call_args_list] == [8, 7]
        provider.get_sibling_repo.assert_not_called()

    @pytest.mark.parametrize(
        "branch,branch_enabled", [("7-fix", True), ("main", True), ("7-fix", False)],
    )
    def test_gitlab_numeric_project_url_preserves_explicit_confidential_filter(
        self, settings_snapshot, branch, branch_enabled,
    ):
        settings_snapshot.set("config.extract_issue_from_branch", branch_enabled)
        provider, project = _make_gitlab_provider("")
        provider.id_project = "42"
        provider.mr = SimpleNamespace(
            title="group/repo#7", source_branch=branch,
            source_project_id=42, target_project_id=42,
            web_url="https://gitlab.com/group/repo/-/merge_requests/9",
        )
        project.issues.get.return_value.confidential = True
        provider.get_sibling_repo = MagicMock(return_value=project)

        assert asyncio.run(extract_tickets(provider)) == []
        provider.gl.projects.get.assert_called_once_with("42")
        project.issues.get.assert_called_once_with(7)
        provider.get_sibling_repo.assert_not_called()

    def test_gitlab_title_does_not_extend_lookup_budget(self, settings_snapshot):
        limit = tpc.MAX_GITLAB_TICKET_LOOKUPS
        provider, project = _make_gitlab_provider(" ".join(f"#{iid}" for iid in range(1, limit + 1)))
        provider.mr = SimpleNamespace(title=f"#{limit + 1}", source_branch="main")
        project.issues.get.side_effect = RuntimeError("No access")

        assert asyncio.run(extract_tickets(provider)) == []
        assert [call.args[0] for call in project.issues.get.call_args_list] == list(range(1, limit + 1))

    def test_gitlab_title_refills_after_description_lookup_failure(self, settings_snapshot):
        provider, project = _make_gitlab_provider("#1")
        provider.mr = SimpleNamespace(title="#7", source_branch="main")
        issue = project.issues.get.return_value
        project.issues.get.side_effect = [RuntimeError("No access"), issue]

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        assert [call.args[0] for call in project.issues.get.call_args_list] == [1, 7]

    @pytest.mark.parametrize("path,expected", [("/gitlab", [7]), ("", []), ("/other", [])])
    def test_gitlab_title_uses_configured_base_path(self, settings_snapshot, path, expected):
        provider, project = _make_gitlab_provider("")
        provider.gitlab_url = "https://gitlab.example.test:8443/gitlab"
        provider.mr = SimpleNamespace(
            title=f"https://gitlab.example.test:8443{path}/group/repo/-/issues/7", source_branch="main",
        )

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == expected
        assert [call.args[0] for call in project.issues.get.call_args_list] == expected
        if expected:
            provider.gl.projects.get.assert_called_once_with("group/repo")
        else:
            provider.gl.projects.get.assert_not_called()


# ---------------------------------------------------------------------------
# Scenario 1c: tickets are fetched from the repository that owns them
# ---------------------------------------------------------------------------


class TestCrossRepoTicketResolution:
    def test_enterprise_full_url_fetches_same_instance_cross_repo_in_order(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/project"])
        enterprise = "https://ghe.example.test"
        pr_repo_obj = _FakeRepoObj({1: _FakeIssue(1, title="Local")})
        other_repo_obj = _FakeRepoObj({7: _FakeIssue(7, title="Enterprise cross-repo")})
        provider = _make_github_provider(
            user_description=(
                f"Fixes #1 and {enterprise}/org/project/issues/7, "
                f"again {enterprise}/org/project/issues/7"
            ),
            base_url_html=enterprise,
            repo_obj=pr_repo_obj,
            github_client=_FakeGithubClient({"org/project": other_repo_obj}),
        )

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["ticket_id"] for ticket in result] == [1, 7]
        assert result[1]["title"] == "Enterprise cross-repo"
        assert provider.github_client.get_repo_calls == ["org/project"]

    @pytest.mark.parametrize(
        "url",
        [
            "http://ghe.example.test/org/project/issues/7",
            "https://other.example.test/org/project/issues/7",
            "https://other.example.test/org/project/issues/7#issuecomment-123",
            "https://ghe.example.test.evil/org/project/issues/7",
            "https://user@ghe.example.test/org/project/issues/7",
            "https://ghe.example.test@evil.test/org/project/issues/7",
            "https://ghe.example.test:8443/org/project/issues/7",
            "https://ghe.example.test/org/project/issues/7/extra",
        ],
    )
    def test_untrusted_enterprise_full_url_never_fetches_repo(self, settings_snapshot, url):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/project"])
        client = _FakeGithubClient({"org/project": _FakeRepoObj({7: _FakeIssue(7)})})
        provider = _make_github_provider(
            user_description=f"See {url}",
            base_url_html="https://ghe.example.test",
            repo_obj=_FakeRepoObj({}),
            github_client=client,
        )

        assert asyncio.run(extract_tickets(provider)) == []
        assert client.get_repo_calls == []

    def test_enterprise_explicit_default_port_reuses_local_repo(self, settings_snapshot):
        repo_obj = _FakeRepoObj({7: _FakeIssue(7, title="Enterprise issue")})
        provider = _make_github_provider(
            user_description="See https://ghe.example.test:443/org/repo/issues/7",
            base_url_html="https://ghe.example.test",
            repo_obj=repo_obj,
            github_client=_FakeGithubClient(),
        )

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        assert provider.github_client.get_repo_calls == []

    def test_enterprise_comment_permalink_fetches_canonical_issue(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/project"])
        client = _FakeGithubClient({"org/project": _FakeRepoObj({7: _FakeIssue(7)})})
        provider = _make_github_provider(
            user_description="See https://ghe.example.test/org/project/issues/7#issuecomment-123",
            base_url_html="https://ghe.example.test",
            repo_obj=_FakeRepoObj({}),
            github_client=client,
        )

        result = asyncio.run(extract_tickets(provider))
        assert [ticket["ticket_id"] for ticket in result] == [7]
        assert result[0]["ticket_url"] == "https://ghe.example.test/org/project/issues/7"
        assert client.get_repo_calls == ["org/project"]

    def test_enterprise_nondefault_port_uses_configured_client(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/project"])
        client = _FakeGithubClient({"org/project": _FakeRepoObj({7: _FakeIssue(7)})})
        provider = _make_github_provider(
            user_description="See https://ghe.example.test:8443/org/project/issues/7",
            base_url_html="https://ghe.example.test:8443",
            repo_obj=_FakeRepoObj({}),
            github_client=client,
        )

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [7]
        assert client.get_repo_calls == ["org/project"]

    def test_ticket_in_other_repo_is_fetched_from_that_repo(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        # Both repositories happen to have an issue #5. The PR links the one in
        # ``org/other``, so the ``org/other`` issue must be the one returned —
        # not the same-numbered issue that exists in the PR's own repository.
        pr_repo_obj = _FakeRepoObj({5: _FakeIssue(5, title="Unrelated issue in PR repo")})
        other_repo_obj = _FakeRepoObj({5: _FakeIssue(5, title="Linked issue", body="linked")})
        provider = _make_github_provider(
            user_description="Relates to https://github.com/org/other/issues/5",
            repo="org/repo",
            repo_obj=pr_repo_obj,
            github_client=_FakeGithubClient({"org/other": other_repo_obj}),
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and len(result) == 1
        assert result[0]["title"] == "Linked issue"
        assert provider.github_client.get_repo_calls == ["org/other"]

    def test_same_repo_ticket_reuses_repo_obj_without_extra_api_call(self, settings_snapshot):
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, title="One")})
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo="org/repo",
            repo_obj=repo_obj,
            github_client=_FakeGithubClient(),
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and result[0]["title"] == "One"
        # The PR's own repository handle is reused — no repository lookup at all.
        assert provider.github_client.get_repo_calls == []

    def test_same_repo_differing_in_case_reuses_repo_obj(self, settings_snapshot):
        # GitHub repository names are case-insensitive, so a link spelled with
        # different case is the PR's own repository and must take the fast path.
        repo_obj = _FakeRepoObj({4: _FakeIssue(4, title="Four")})
        provider = _make_github_provider(
            user_description="See https://github.com/Org/Repo/issues/4",
            repo="org/repo",
            repo_obj=repo_obj,
            github_client=_FakeGithubClient(),
        )
        result = asyncio.run(extract_tickets(provider))
        assert [t["ticket_id"] for t in result] == [4]
        assert provider.github_client.get_repo_calls == []

    def test_unreachable_repo_is_skipped_without_failing_other_tickets(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/private"])
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, title="One")})
        provider = _make_github_provider(
            user_description="Fixes #1, see https://github.com/org/private/issues/9",
            repo="org/repo",
            repo_obj=repo_obj,
            # ``org/private`` is absent -> get_repo raises, e.g. no read access.
            github_client=_FakeGithubClient(),
        )
        result = asyncio.run(extract_tickets(provider))
        assert result is not None
        assert [t["ticket_id"] for t in result] == [1]

    def test_repeated_unreachable_repo_is_looked_up_once(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/private"])
        # A failed lookup is cached as well, so several tickets pointing at one
        # inaccessible repository do not repeat the failing call.
        provider = _make_github_provider(
            user_description=(
                "See https://github.com/org/private/issues/1 "
                "and https://github.com/org/private/issues/2"
            ),
            repo="org/repo",
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient(),
        )
        result = asyncio.run(extract_tickets(provider))
        assert result == []
        assert provider.github_client.get_repo_calls == ["org/private"]

    def test_repeated_foreign_repo_is_looked_up_once(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        other_repo_obj = _FakeRepoObj({
            5: _FakeIssue(5, title="Five"),
            6: _FakeIssue(6, title="Six"),
        })
        provider = _make_github_provider(
            user_description=(
                "See https://github.com/org/other/issues/5 "
                "and https://github.com/org/other/issues/6"
            ),
            repo="org/repo",
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient({"org/other": other_repo_obj}),
        )
        result = asyncio.run(extract_tickets(provider))
        assert sorted(t["ticket_id"] for t in result) == [5, 6]
        assert provider.github_client.get_repo_calls == ["org/other"]

    def test_ticket_on_another_github_host_is_skipped_not_read_from_pr_repo(self, settings_snapshot):
        # ``_parse_issue_url`` drops the host, so this ticket parses to the same
        # "org/repo" as the PR. It lives on a different GitHub instance, which the
        # PR's client cannot reach, so it must be skipped rather than served from
        # the PR's own repository.
        pr_repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="One"),
            7: _FakeIssue(7, title="Unrelated issue on the PR's host"),
        })
        provider = _make_github_provider(
            user_description="Fixes #1, see https://github.enterprise.local/org/repo/issues/7",
            repo="org/repo",
            base_url_html="https://github.com",
            repo_obj=pr_repo_obj,
            github_client=_FakeGithubClient(),
        )
        result = asyncio.run(extract_tickets(provider))
        assert [t["ticket_id"] for t in result] == [1]
        # Nor may it fall through to a lookup on the PR's (wrong) instance.
        assert provider.github_client.get_repo_calls == []

    @pytest.mark.parametrize("local_reference", ["", " ticket42"])
    def test_foreign_issue_url_custom_capture_never_fetches_a_local_issue(self, settings_snapshot, local_reference):
        saved = snapshot_settings(["config.description_issue_regex"])
        try:
            settings_snapshot.set("config.description_issue_regex", r"(\d+)")
            repo_obj = _FakeRepoObj({42: _FakeIssue(42), 99: _FakeIssue(99)})
            repo_obj.get_issue = MagicMock(wraps=repo_obj.get_issue)
            provider = _make_github_provider(
                user_description=f"https://github.com/other/project/issues/99{local_reference}",
                base_url_html="https://ghe.example.test",
                repo_obj=repo_obj,
                github_client=_FakeGithubClient(),
            )
            result = asyncio.run(extract_tickets(provider))
            expected = [42] if local_reference else []
            assert [ticket["ticket_id"] for ticket in result] == expected
            assert [call.args[0] for call in repo_obj.get_issue.call_args_list] == expected
            assert provider.github_client.get_repo_calls == []
        finally:
            restore_settings(saved)

    def test_api_host_form_counts_as_the_same_instance(self, settings_snapshot):
        # Sub-issue URLs may arrive in api.github.com form; that is the same
        # instance as the PR's https://github.com and must not be rejected.
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="Main"),
            99: _FakeIssue(99, title="Sub", body="s"),
        })
        sub_url = "https://api.github.com/repos/org/repo/issues/99"
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo="org/repo",
            base_url_html="https://github.com",
            repo_obj=repo_obj,
            github_client=_FakeGithubClient(),
            sub_issues_map={"https://github.com/org/repo/issues/1": [sub_url]},
        )
        result = asyncio.run(extract_tickets(provider))
        subs = result[0]["sub_issues"]
        assert [s["title"] for s in subs] == ["Sub"]
        assert provider.github_client.get_repo_calls == []

    def test_explicit_default_port_is_the_same_instance(self, settings_snapshot):
        # An explicit port must not make the host check reject an otherwise local
        # ticket — hosts are compared without port or userinfo.
        repo_obj = _FakeRepoObj({7: _FakeIssue(7, title="Seven")})
        provider = _make_github_provider(
            user_description="See https://github.com:443/org/repo/issues/7",
            repo="org/repo",
            base_url_html="https://github.com",
            repo_obj=repo_obj,
            github_client=_FakeGithubClient(),
        )
        result = asyncio.run(extract_tickets(provider))
        assert [t["ticket_id"] for t in result] == [7]
        assert provider.github_client.get_repo_calls == []

    def test_sub_issue_in_other_repo_is_fetched_from_that_repo(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        pr_repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="Main"),
            99: _FakeIssue(99, title="Unrelated issue in PR repo"),
        })
        other_repo_obj = _FakeRepoObj({99: _FakeIssue(99, title="Linked sub-issue", body="s")})
        sub_url = "https://github.com/org/other/issues/99"
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo="org/repo",
            repo_obj=pr_repo_obj,
            github_client=_FakeGithubClient({"org/other": other_repo_obj}),
            sub_issues_map={"https://github.com/org/repo/issues/1": [sub_url]},
        )
        result = asyncio.run(extract_tickets(provider))
        subs = result[0]["sub_issues"]
        assert len(subs) == 1
        assert subs[0]["title"] == "Linked sub-issue"
        assert provider.github_client.get_repo_calls == ["org/other"]


class TestTicketRepositoryAuthorization:
    @pytest.mark.parametrize("origin", ["https://github.com", "https://ghe.example.test"])
    def test_invalid_full_url_number_never_fetches_content(self, settings_snapshot, origin):
        provider = _make_github_provider(
            user_description=f"{origin}/org/repo/issues/1٢",
            base_url_html=origin,
            repo_obj=_FakeRepoObj({12: _FakeIssue(12)}),
        )
        provider.get_issue_content = MagicMock()
        assert asyncio.run(extract_tickets(provider)) == []
        provider.get_issue_content.assert_not_called()

    @pytest.mark.parametrize("origin", ["https://github.com", "https://ghe.example.test"])
    @pytest.mark.parametrize("full_url", [False, True])
    def test_unapproved_repository_is_never_resolved(self, settings_snapshot, origin, full_url):
        other = _FakeRepoObj({5: _FakeIssue(5), 6: _FakeIssue(6)})
        reference = (f"{origin}/org/other/issues/5 {origin}/org/other/issues/6"
                     if full_url else "org/other#5 org/other#6")
        provider = _make_github_provider(
            user_description=reference,
            base_url_html=origin,
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient({"org/other": other}),
        )
        provider.fetch_sub_issues = MagicMock(return_value=[])
        provider.get_sibling_repo = MagicMock(wraps=provider.get_sibling_repo)

        result, logs = _capture_logs(lambda: asyncio.run(extract_tickets(provider)))
        assert result == []
        assert logs.count("WARNING") == 1
        assert "Ignoring sibling repo absent from the host allowlist: org/other" in logs
        assert "ERROR" not in logs
        provider.get_sibling_repo.assert_called_once_with("org/other")
        assert provider.github_client.get_repo_calls == []
        assert other.get_issue_calls == []
        provider.fetch_sub_issues.assert_not_called()

    def test_unapproved_sub_issue_preserves_parent(self, settings_snapshot):
        other = _FakeRepoObj({5: _FakeIssue(5)})
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=_FakeRepoObj({1: _FakeIssue(1)}),
            github_client=_FakeGithubClient({"org/other": other}),
            sub_issues_map={"https://github.com/org/repo/issues/1": ["https://github.com/org/other/issues/5"]},
        )

        result, logs = _capture_logs(lambda: asyncio.run(extract_tickets(provider)))
        assert [ticket["ticket_id"] for ticket in result] == [1]
        assert result[0]["sub_issues"] == []
        assert provider.github_client.get_repo_calls == []
        assert other.get_issue_calls == []
        assert logs.count("WARNING") == 1
        assert "Ignoring sibling repo absent from the host allowlist: org/other" in logs
        assert "ERROR" not in logs
        assert "Failed to fetch sub-issue" not in logs

    @pytest.mark.parametrize("visibility", ["private", "internal"])
    @pytest.mark.parametrize("actor", [None, "requester"])
    def test_restricted_sibling_requires_requester_access(self, settings_snapshot, visibility, actor):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        other = _FakeRepoObj({5: _FakeIssue(5)}, private=visibility == "private", visibility=visibility)
        provider = _make_github_provider(
            user_description="org/other#5",
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient({"org/other": other}),
        )
        provider.set_command_actor(actor)
        if actor:
            provider.pr = SimpleNamespace(user=SimpleNamespace(login="author"))

        assert asyncio.run(extract_tickets(provider)) == []
        assert other.get_issue_calls == []
        if actor:
            other.has_in_collaborators.assert_called_once_with(actor)
        else:
            other.has_in_collaborators.assert_not_called()

    def test_allowlisted_case_variant_uses_requester_authorization(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        other = _FakeRepoObj({5: _FakeIssue(5)}, full_name="org/other", private=True, visibility="private")
        other.has_in_collaborators.return_value = True
        provider = _make_github_provider(
            user_description="ORG/Other#5",
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient({"ORG/Other": other}),
        )
        provider.set_command_actor("requester")

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [5]
        other.has_in_collaborators.assert_called_once_with("requester")
        assert other.get_issue_calls == [5]

    @pytest.mark.parametrize("requested,canonical", [("org/old", "org/renamed"), ("other/repo", "other/repo")])
    def test_alias_or_other_owner_is_rejected_before_issue_read(self, settings_snapshot, requested, canonical):
        settings_snapshot.set("config.repo_context_sibling_repos", [requested])
        other = _FakeRepoObj({5: _FakeIssue(5)}, full_name=canonical)
        provider = _make_github_provider(
            user_description=f"{requested}#5",
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient({requested: other}),
        )

        assert asyncio.run(extract_tickets(provider)) == []
        assert provider.github_client.get_repo_calls == [requested]
        assert other.get_issue_calls == []

    def test_requester_check_failure_is_cached_without_reading_issue(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        other = _FakeRepoObj({5: _FakeIssue(5), 6: _FakeIssue(6)}, private=True, visibility="private")
        other.has_in_collaborators.side_effect = RuntimeError("permission lookup failed")
        provider = _make_github_provider(
            user_description="org/other#5 org/other#6",
            repo_obj=_FakeRepoObj({}),
            github_client=_FakeGithubClient({"org/other": other}),
        )
        provider.set_command_actor("requester")

        assert asyncio.run(extract_tickets(provider)) == []
        assert provider.github_client.get_repo_calls == ["org/other"]
        other.has_in_collaborators.assert_called_once_with("requester")
        assert other.get_issue_calls == []

    def test_own_repository_without_cached_handle_needs_no_sibling_approval(self, settings_snapshot):
        repo = _FakeRepoObj({5: _FakeIssue(5)})
        provider = _make_github_provider(
            user_description="Fixes #5",
            github_client=_FakeGithubClient({"org/repo": repo}),
        )

        assert [ticket["ticket_id"] for ticket in asyncio.run(extract_tickets(provider))] == [5]
        assert provider.github_client.get_repo_calls == ["org/repo"]


# ---------------------------------------------------------------------------
# Scenario 2: Long body truncation
# ---------------------------------------------------------------------------

class TestBodyTruncation:
    def test_main_issue_body_truncated_to_10000_chars_plus_ellipsis(self, settings_snapshot):
        long_body = "x" * 10500
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, body=long_body)})
        provider = _make_github_provider(
            user_description="Fixes #1", repo_obj=repo_obj
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and len(result) == 1
        body = result[0]["body"]
        assert body.endswith("...")
        assert len(body) == 10000 + len("...")

    def test_short_body_not_truncated(self, settings_snapshot):
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, body="short")})
        provider = _make_github_provider(
            user_description="Fixes #1", repo_obj=repo_obj
        )
        result = asyncio.run(extract_tickets(provider))
        assert result[0]["body"] == "short"


# ---------------------------------------------------------------------------
# Scenario 3: get_issue failure on one ticket does not block others
# ---------------------------------------------------------------------------

class TestGetIssueFailureIsolated:
    def test_failure_on_one_issue_does_not_break_others(self, settings_snapshot):
        repo_obj = _FakeRepoObj(
            issues_by_number={2: _FakeIssue(2, title="Two")},
            raise_for={1},
        )
        provider = _make_github_provider(
            user_description="Fixes #1 and #2", repo_obj=repo_obj
        )
        records = []
        sink_id = tpc.get_logger().add(lambda message: records.append(message.record), level="ERROR")
        try:
            result = asyncio.run(extract_tickets(provider))
        finally:
            tpc.get_logger().remove(sink_id)
        assert result is not None
        ids = [t["ticket_id"] for t in result]
        assert ids == [2]
        assert len(records) == 1
        assert records[0]["level"].name == "ERROR"
        assert "Error getting main issue" in records[0]["message"]
        assert "RuntimeError: boom for issue 1" in records[0]["extra"]["artifact"]["traceback"]


# ---------------------------------------------------------------------------
# Scenario 4 + 5: sub-issue fetch success and exception handling
# ---------------------------------------------------------------------------

class TestSubIssues:
    @pytest.mark.parametrize("raw_data,should_fetch", [
        pytest.param({"sub_issues_summary": {"total": 0}}, False, id="zero"),
        pytest.param({"sub_issues_summary": {"total": 1}}, True, id="positive"),
        pytest.param({}, True, id="missing-summary"),
        pytest.param({"sub_issues_summary": None}, True, id="null-summary"),
        pytest.param({"sub_issues_summary": []}, True, id="malformed-summary"),
        pytest.param({"sub_issues_summary": {}}, True, id="missing-total"),
        pytest.param({"sub_issues_summary": {"total": None}}, True, id="null-total"),
        pytest.param({"sub_issues_summary": {"total": False}}, True, id="boolean-total"),
        pytest.param({"sub_issues_summary": {"total": "0"}}, True, id="string-total"),
        pytest.param({"sub_issues_summary": {"total": 0.0}}, True, id="float-total"),
        pytest.param({"sub_issues_summary": {"total": -1}}, True, id="negative-total"),
    ])
    def test_only_explicit_zero_skips_sub_issue_lookup(self, settings_snapshot, raw_data, should_fetch):
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="Parent", raw_data=raw_data),
            2: _FakeIssue(2, title="Child"),
        })
        provider = _make_github_provider(user_description="Fixes #1", repo_obj=repo_obj)
        sub_url = "https://github.com/org/repo/issues/2"
        provider.fetch_sub_issues = MagicMock(return_value=[sub_url] if should_fetch else [])

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["title"] for ticket in result] == ["Parent"]
        assert result[0]["sub_issues"] == (
            [{"ticket_url": sub_url, "title": "Child", "body": "b", "labels": ""}] if should_fetch else []
        )
        assert repo_obj.get_issue_calls == ([1, 2] if should_fetch else [1])
        if should_fetch:
            provider.fetch_sub_issues.assert_called_once_with("https://github.com/org/repo/issues/1")
        else:
            provider.fetch_sub_issues.assert_not_called()

    def test_zero_summary_reuses_completed_pygithub_issue(self, settings_snapshot):
        repo_url = "https://api.github.com/repos/org/repo"
        issue_url = f"{repo_url}/issues/1"
        requester = MagicMock(is_not_lazy=False, base_url="https://api.github.com")
        requester.requestJsonAndCheck.return_value = ({}, {
            "url": issue_url, "repository_url": repo_url, "number": 1,
            "title": "Parent", "body": "Parent body", "labels": [],
            "sub_issues_summary": {"total": 0},
        })
        repo_obj = Repository(requester, {}, {"url": repo_url, "full_name": "org/repo"}, completed=True)
        provider = _make_github_provider(user_description="Fixes #1", repo_obj=repo_obj)
        # Exercise the real provider read, including lazy completion and repository verification.
        del provider.get_issue_content
        provider.fetch_sub_issues = MagicMock(return_value=[])

        result = asyncio.run(extract_tickets(provider))

        assert result == [{
            "ticket_id": 1, "ticket_url": "https://github.com/org/repo/issues/1",
            "title": "Parent", "body": "Parent body", "labels": "", "sub_issues": [],
        }]
        requester.requestJsonAndCheck.assert_called_once()
        assert requester.requestJsonAndCheck.call_args.args == ("GET", issue_url)
        provider.fetch_sub_issues.assert_not_called()

    @pytest.mark.parametrize("sub_url", [
        "https://github.com/ORG/REPO/issues/002",
        "https://api.github.com/repos/ORG/REPO/issues/002",
    ], ids=["web", "api"])
    @pytest.mark.parametrize("order", [(1, 2), (2, 1)])
    def test_direct_and_sub_issue_share_reads_within_each_extraction(self, settings_snapshot, order, sub_url):
        child = _FakeIssue(2, title="Child", labels=[_FakeLabel("bug")])
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, title="Parent"), 2: child})
        provider = _make_github_provider(
            user_description="Fixes " + " and ".join(f"#{number}" for number in order),
            repo_obj=repo_obj,
            sub_issues_map={"https://github.com/org/repo/issues/1": [sub_url]},
        )

        for body in ("Original body", "Updated body"):
            child.body = body
            result = asyncio.run(extract_tickets(provider))
            assert [ticket["ticket_id"] for ticket in result] == list(order)
            parent_ticket = next(ticket for ticket in result if ticket["ticket_id"] == 1)
            child_ticket = next(ticket for ticket in result if ticket["ticket_id"] == 2)
            assert parent_ticket["sub_issues"] == [{
                "ticket_url": sub_url,
                "title": "Child",
                "body": body,
                "labels": "bug",
            }]
            assert child_ticket["body"] == body
            assert child_ticket["labels"] == "bug"

        assert repo_obj.get_issue_calls == list(order) * 2

    def test_failed_sub_issue_read_can_succeed_as_direct_reference(self, settings_snapshot):
        parent = _FakeIssue(1, title="Parent")
        child = _FakeIssue(2, title="Child")
        repo_obj = _FakeRepoObj()
        repo_obj.get_issue = MagicMock(side_effect=[parent, RuntimeError("temporary failure"), child])
        provider = _make_github_provider(
            user_description="Fixes #1 and #2",
            repo_obj=repo_obj,
            sub_issues_map={"https://github.com/org/repo/issues/1": ["https://github.com/org/repo/issues/2"]},
        )

        result = asyncio.run(extract_tickets(provider))

        assert [call.args[0] for call in repo_obj.get_issue.call_args_list] == [1, 2, 2]
        assert [ticket["title"] for ticket in result] == ["Parent", "Child"]
        assert result[0]["sub_issues"] == []

    def test_same_issue_number_in_different_repositories_is_not_reused(self, settings_snapshot):
        settings_snapshot.set("config.repo_context_sibling_repos", ["org/other"])
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, title="Parent"), 2: _FakeIssue(2, title="Local")})
        other = _FakeRepoObj({2: _FakeIssue(2, title="Other")})
        provider = _make_github_provider(
            user_description="Fixes #1 and #2",
            repo_obj=repo_obj,
            github_client=_FakeGithubClient({"org/other": other}),
            sub_issues_map={"https://github.com/org/repo/issues/1": ["https://github.com/org/other/issues/2"]},
        )

        result = asyncio.run(extract_tickets(provider))

        assert [ticket["title"] for ticket in result] == ["Parent", "Local"]
        assert result[0]["sub_issues"][0]["title"] == "Other"
        assert repo_obj.get_issue_calls == [1, 2]
        assert other.get_issue_calls == [2]

    def test_sub_issue_success_populates_and_truncates(self, settings_snapshot):
        long_sub_body = "y" * 10500
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="Main", body="m"),
            99: _FakeIssue(99, title="Sub", body=long_sub_body),
        })
        sub_url = "https://github.com/org/repo/issues/99"
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=repo_obj,
            sub_issues_map={"https://github.com/org/repo/issues/1": [sub_url]},
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and len(result) == 1
        subs = result[0]["sub_issues"]
        assert len(subs) == 1
        assert subs[0]["ticket_url"] == sub_url
        assert subs[0]["title"] == "Sub"
        assert subs[0]["body"].endswith("...")
        assert len(subs[0]["body"]) == 10000 + len("...")

    def test_sub_issue_fetch_exception_yields_empty_sub_issues(self, settings_snapshot):
        repo_obj = _FakeRepoObj({1: _FakeIssue(1, title="Main", body="m")})
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=repo_obj,
            sub_issues_raises=True,
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and len(result) == 1
        assert result[0]["sub_issues"] == []

    def test_single_sub_issue_failure_does_not_break_others(self, settings_snapshot):
        repo_obj = _FakeRepoObj(
            issues_by_number={
                1: _FakeIssue(1, title="Main"),
                99: _FakeIssue(99, title="OK", body="ok"),
            },
            raise_for={50},
        )
        sub_bad = "https://github.com/org/repo/issues/50"
        sub_good = "https://github.com/org/repo/issues/99"
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=repo_obj,
            sub_issues_map={
                "https://github.com/org/repo/issues/1": [sub_bad, sub_good]
            },
        )
        result = asyncio.run(extract_tickets(provider))
        subs = result[0]["sub_issues"]
        assert [s["ticket_url"] for s in subs] == [sub_good]

    def test_sub_issues_capped_at_max_limit(self, settings_snapshot):
        # 15 sub-issues linked to main issue #1; only MAX_SUB_ISSUES_PER_TICKET (10) should be fetched
        issues_dict = {1: _FakeIssue(1, title="Main", body="m")}
        sub_urls = []
        for i in range(101, 116):
            issues_dict[i] = _FakeIssue(i, title=f"Sub {i}", body=f"body {i}")
            sub_urls.append(f"https://github.com/org/repo/issues/{i}")

        repo_obj = _FakeRepoObj(issues_dict)
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=repo_obj,
            sub_issues_map={"https://github.com/org/repo/issues/1": sub_urls},
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and len(result) == 1
        subs = result[0]["sub_issues"]
        assert len(subs) == 10
        expected_urls = sub_urls[:10]
        assert [s["ticket_url"] for s in subs] == expected_urls

    def test_sub_issue_cap_keeps_lowest_issue_numbers(self, settings_snapshot):
        # Sub-issues #2-#13: as text, #10-#13 sort before #2 and would push out #8 and #9.
        issues_dict = {1: _FakeIssue(1, title="Main", body="m")}
        sub_urls = []
        for i in range(13, 1, -1):
            issues_dict[i] = _FakeIssue(i, title=f"Sub {i}", body=f"body {i}")
            sub_urls.append(f"https://github.com/org/repo/issues/{i}")
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=_FakeRepoObj(issues_dict),
            sub_issues_map={"https://github.com/org/repo/issues/1": sub_urls},
        )
        result = asyncio.run(extract_tickets(provider))
        subs = result[0]["sub_issues"]
        assert [s["ticket_url"] for s in subs] == [f"https://github.com/org/repo/issues/{i}" for i in range(2, 12)]

    def test_malformed_sub_issue_entries_skipped_safely(self, settings_snapshot):
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, title="Main", body="m"),
            101: _FakeIssue(101, title="Sub 101", body="b1"),
            102: _FakeIssue(102, title="Sub 102", body="b2"),
        })
        sub_valid_1 = "https://github.com/org/repo/issues/101"
        sub_valid_2 = "https://github.com/org/repo/issues/102"
        provider = _make_github_provider(
            user_description="Fixes #1",
            repo_obj=repo_obj,
            sub_issues_map={
                "https://github.com/org/repo/issues/1": [None, sub_valid_2, 12345, sub_valid_1, ""]
            },
        )
        result = asyncio.run(extract_tickets(provider))
        assert result and len(result) == 1
        subs = result[0]["sub_issues"]
        assert [s["ticket_url"] for s in subs] == [sub_valid_1, sub_valid_2]


# ---------------------------------------------------------------------------
# Scenario 6: labels — supports both object-style and string-style
# ---------------------------------------------------------------------------

class TestLabelExtraction:
    def test_object_labels_extracted_by_name(self, settings_snapshot):
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, labels=[_FakeLabel("bug"), _FakeLabel("urgent")]),
        })
        provider = _make_github_provider(
            user_description="Fixes #1", repo_obj=repo_obj
        )
        result = asyncio.run(extract_tickets(provider))
        assert result[0]["labels"] == "bug, urgent"

    def test_string_labels_also_supported(self, settings_snapshot):
        repo_obj = _FakeRepoObj({
            1: _FakeIssue(1, labels=["bug", "urgent"]),
        })
        provider = _make_github_provider(
            user_description="Fixes #1", repo_obj=repo_obj
        )
        result = asyncio.run(extract_tickets(provider))
        assert result[0]["labels"] == "bug, urgent"

    def test_label_iteration_failure_yields_empty_labels(self, settings_snapshot):
        class _Boom:
            def __iter__(self):
                raise RuntimeError("nope")

        issue = _FakeIssue(1)
        issue.labels = _Boom()
        repo_obj = _FakeRepoObj({1: issue})
        provider = _make_github_provider(
            user_description="Fixes #1", repo_obj=repo_obj
        )
        result = asyncio.run(extract_tickets(provider))
        assert result[0]["labels"] == ""


# ---------------------------------------------------------------------------
# Scenario 7: Azure DevOps linked work items mapping
# ---------------------------------------------------------------------------

class TestAzureDevopsExtraction:
    def test_linked_work_items_mapped_with_truncation(self, settings_snapshot):
        long_body = "z" * 10500
        work_items = [
            {
                "id": 1,
                "url": "https://dev.azure.com/o/p/_workitems/edit/1",
                "title": "WI 1",
                "body": long_body,
                "acceptance_criteria": "AC1",
                "tags": ["a", "b"],
            },
            {
                "id": 2,
                "url": "https://dev.azure.com/o/p/_workitems/edit/2",
                "title": "WI 2",
                "body": "short",
                "labels": [],
            },
        ]
        provider = _make_azure_provider(work_items)
        result = asyncio.run(extract_tickets(provider))
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["ticket_id"] == 1
        assert result[0]["title"] == "WI 1"
        assert result[0]["body"].endswith("...")
        assert len(result[0]["body"]) == 10000 + len("...")
        assert result[0]["requirements"] == "AC1"
        assert result[0]["labels"] == "a, b"
        assert result[1]["body"] == "short"
        assert result[1]["labels"] == ""
        assert result[1].get("requirements", "") == ""


# ---------------------------------------------------------------------------
# Scenario 7b: GitLab issues referenced in the MR description
# ---------------------------------------------------------------------------

class TestGitLabExtraction:
    def test_reference_limit_defaults_to_three_and_can_expand_for_lookup_refill(self):
        description = "#1 GROUP/REPO#1 " + " ".join(f"#{iid}" for iid in range(2, 12))
        assert extract_gitlab_ticket_references(description, "group/repo", "https://gitlab.com") == [
            ("group/repo", iid) for iid in range(1, 4)
        ]
        assert extract_gitlab_ticket_references(description, "group/repo", "https://gitlab.com", max_tickets=10) == [
            ("group/repo", iid) for iid in range(1, 11)
        ]

    @pytest.mark.parametrize(
        ("description", "repo_path", "gitlab_url", "expected"),
        [
            (
                "See https://gitlab.com/group/repo/-/issues/7.",
                "group/repo",
                "https://gitlab.com",
                [("group/repo", 7)],
            ),
            (
                "See (**`https://gitlab.com/group/repo/-/issues/7`**)",
                "group/repo",
                "https://gitlab.com",
                [("group/repo", 7)],
            ),
            (
                "https://gitlab.example.com:8443/gitlab/group/sub/repo/-/issues/7#note_42",
                "group/sub/repo",
                "https://gitlab.example.com:8443/gitlab",
                [("group/sub/repo", 7)],
            ),
            (
                "https://gitlab.com/group/repo/-/issues/007",
                "group/repo",
                "https://gitlab.com",
                [("group/repo", 7)],
            ),
            (
                "https://gitlab.com/group/repo/-/issues/7abc",
                "group/repo",
                "https://gitlab.com",
                [],
            ),
            (
                "https://gitlab.com/not-an-issue,https://gitlab.com/group/repo/-/issues/7",
                "group/repo",
                "https://gitlab.com",
                [("group/repo", 7)],
            ),
            (
                'https://gitlab.com:443/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com',
                [("group/repo", 7)],
            ),
            (
                'https://gitlab.com/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com:443',
                [("group/repo", 7)],
            ),
            (
                'http://gitlab.com:80/group/repo/-/issues/7',
                "group/repo",
                'http://gitlab.com',
                [("group/repo", 7)],
            ),
            (
                'http://gitlab.com/group/repo/-/issues/7',
                "group/repo",
                'http://gitlab.com:80',
                [("group/repo", 7)],
            ),
            (
                'https://GITLAB.com/group/repo/-/issues/7',
                "group/repo",
                'HTTPS://GitLab.COM',
                [("group/repo", 7)],
            ),
            (
                'https://user:password@gitlab.com/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com',
                [("group/repo", 7)],
            ),
            (
                'https://gitlab.com@other.example/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com',
                [],
            ),
            (
                'http://gitlab.com/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com',
                [],
            ),
            (
                'https://gitlab.com:8443/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com',
                [],
            ),
            (
                'https://gitlab.com/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com:8443',
                [],
            ),
            (
                'https://gitlab.com:8444/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com:8443',
                [],
            ),
            (
                'https://gitlab.com:bad/group/repo/-/issues/7 #8',
                "group/repo",
                'https://gitlab.com',
                [("group/repo", 8)],
            ),
            (
                'https://gitlab.com:65536/group/repo/-/issues/7 #8',
                "group/repo",
                'https://gitlab.com',
                [("group/repo", 8)],
            ),
            (
                'https://gitlab.com/group/repo/-/issues/7 #8',
                "group/repo",
                'https://gitlab.com:bad',
                [("group/repo", 8)],
            ),
            (
                'https://gitlab.com/group/repo/-/issues/7 #8',
                "group/repo",
                'ftp://gitlab.com',
                [("group/repo", 8)],
            ),
            (
                'https://gitlab.com/gitlab-other/group/repo/-/issues/7',
                "group/repo",
                'https://gitlab.com/gitlab',
                [],
            ),
            (
                "[other #7](https://gitlab.example.com/gitlab/group/other-project/-/issues/9) and #8",
                "group/repo",
                "https://gitlab.example.com/gitlab",
                [("group/other-project", 9), ("group/repo", 8)],
            ),
            (
                "[#7](https://gitlab.com/group/other-project/-/work_items/9)",
                "group/repo",
                "https://gitlab.com",
                [("group/other-project", 9)],
            ),
        ],
    )
    def test_url_reference_boundaries(self, description, repo_path, gitlab_url, expected):
        assert extract_gitlab_ticket_references(description, repo_path, gitlab_url) == expected

    @pytest.mark.parametrize(
        ("description", "expected"),
        [
            ("##7", []),
            ("group/proj#7", [("group/proj", 7)]),
            ("#7", [("group/repo", 7)]),
            ("#123456", [("group/repo", 123456)]),
            ("#1234567", []),
            ("group/proj#1234567", [("group/proj", 1234567)]),
            (
                "<!-- Closes #1234 or group/proj#56 or https://gitlab.com/group/repo/-/issues/78 --> #42",
                [("group/repo", 42)],
            ),
            ("See [#6211][release]\n\n[release]: https://example.com/changelog", []),
            ("@&#8203;contributor, &#65; and #42", [("group/repo", 42)]),
            ('<a href="https://example.com/changelog">#42</a> Fixes #7', [("group/repo", 7)]),
            ('class="bg-[#121212]" dark:bg-[#123456]', []),
            ("#0 group/proj#0 https://gitlab.com/group/repo/-/issues/000", []),
            ("#١٢ group/proj#١٢ https://gitlab.com/group/repo/-/issues/١٢", []),
            (f"group/proj#{'9' * 4301} #42", [("group/repo", 42)]),
        ],
    )
    def test_shorthand_reference_boundaries(self, description, expected):
        assert extract_gitlab_ticket_references(description, "group/repo", "https://gitlab.com") == expected

    @pytest.mark.parametrize(
        "reference",
        [
            "https://gitlab.com/group/repo/-/issues/7",
            "group/repo#7",
            "#7",
        ],
    )
    def test_issue_reference_is_mapped_to_ticket_context(self, reference, settings_snapshot):
        provider, project = _make_gitlab_provider(f"Fixes {reference}")

        result = asyncio.run(extract_tickets(provider))

        assert result is not None, "GitLab issue references must produce ticket context"
        assert result == [
            {
                "ticket_id": 7,
                "ticket_url": "https://gitlab.com/group/repo/-/issues/7",
                "title": "GitLab issue",
                "body": "Issue body",
                "labels": "bug, backend",
            }
        ]
        provider.gl.projects.get.assert_called_once_with("group/repo")
        project.issues.get.assert_called_once_with(7)

    @pytest.mark.parametrize("source", ["description", "title"])
    @pytest.mark.parametrize(
        ("linked_origin", "accepted"),
        [("http://gitlab.com", False), ("https://gitlab.com:8443", False), ("https://gitlab.com:443", True)],
    )
    def test_full_url_origin_controls_sdk_lookup(self, source, linked_origin, accepted, settings_snapshot):
        reference = f"{linked_origin}/group/repo/-/issues/7"
        provider, project = _make_gitlab_provider(reference if source == "description" else "")
        provider.mr = SimpleNamespace(title=reference if source == "title" else "No ticket", source_branch="main")
        # Derive the configured project from an MR URL accepted by the provider.
        provider.id_project, _ = provider._parse_merge_request_url(
            "https://gitlab.com/group/repo/-/merge_requests/4"
        )

        result = asyncio.run(extract_tickets(provider))

        if not accepted:
            assert result == []
            provider.gl.projects.get.assert_not_called()
            project.issues.get.assert_not_called()
        else:
            assert result == [{
                "ticket_id": 7,
                "ticket_url": "https://gitlab.com/group/repo/-/issues/7",
                "title": "GitLab issue",
                "body": "Issue body",
                "labels": "bug, backend",
            }]
            provider.gl.projects.get.assert_called_once_with("group/repo")
            project.issues.get.assert_called_once_with(7)


# ---------------------------------------------------------------------------
# Scenario 11: Unsupported provider returns None per current contract
# ---------------------------------------------------------------------------

class TestUnsupportedProvider:
    def test_non_github_non_azure_provider_returns_none(self, settings_snapshot):
        class _OtherProvider:
            pass

        result = asyncio.run(extract_tickets(_OtherProvider()))
        # Current contract: function returns implicit None for unsupported providers
        assert result is None


# ---------------------------------------------------------------------------
# Scenarios 8-10: extract_and_cache_pr_tickets behavior
# ---------------------------------------------------------------------------

class TestExtractAndCachePrTickets:
    def test_review_setting_disabled_returns_without_provider_calls(
        self, settings_snapshot
    ):
        settings_snapshot.set("pr_reviewer.require_ticket_analysis_review", False)
        calls = {"n": 0}

        class _Tripwire:
            def __getattr__(self, name):
                calls["n"] += 1
                raise AttributeError(
                    f"Provider should not be touched (attr={name})"
                )

        vars_ = {}
        result = asyncio.run(extract_and_cache_pr_tickets(_Tripwire(), vars_))
        assert result is None
        assert calls["n"] == 0
        assert "related_tickets" not in vars_

    def test_uses_existing_related_tickets_cache_without_extract(
        self, settings_snapshot, monkeypatch
    ):
        settings_snapshot.set("pr_reviewer.require_ticket_analysis_review", True)
        cached = [{"ticket_id": 42, "title": "cached"}]
        settings_snapshot.set("related_tickets", cached)

        async def _boom(_):
            raise AssertionError("extract_tickets should not be called when cache is set")

        monkeypatch.setattr(tpc, "extract_tickets", _boom)

        vars_ = {}
        # Provider value irrelevant — should never be used
        asyncio.run(extract_and_cache_pr_tickets(object(), vars_))
        assert vars_["related_tickets"] == cached

    @pytest.mark.parametrize("parent_url", ["u/main", " ", None])
    def test_stores_main_issue_before_sub_issues_in_related_tickets(
        self, settings_snapshot, monkeypatch, parent_url
    ):
        settings_snapshot.set("pr_reviewer.require_ticket_analysis_review", True)
        settings_snapshot.set("related_tickets", [])

        sub_a = {"ticket_url": "u/sub_a", "title": "sub_a", "body": "s1"}
        sub_b = {"ticket_url": "u/sub_b", "title": "sub_b", "body": "s2"}
        main_ticket = {
            "ticket_id": 1,
            "ticket_url": parent_url,
            "title": "main",
            "body": "m",
            "labels": "",
            "sub_issues": [sub_a, sub_b],
        }

        second_ticket = {"ticket_url": "u/second", "title": "second", "sub_issues": [sub_a]}
        main_ticket["sub_issues"].insert(0, second_ticket)
        bare_ticket = {"ticket_url": "u/bare", "title": "bare"}
        extracted = [main_ticket, second_ticket, bare_ticket]
        original = copy.deepcopy(extracted)

        async def _fake_extract(_):
            return extracted

        monkeypatch.setattr(tpc, "extract_tickets", _fake_extract)

        vars_ = {}
        asyncio.run(extract_and_cache_pr_tickets(object(), vars_))

        # Keep direct tickets before expansion; preserve child order and repeated records.
        stored = vars_["related_tickets"]
        assert stored[:3] == [main_ticket, second_ticket, bare_ticket]
        assert len(stored) == 7
        assert [ticket["ticket_url"] for ticket in stored[3:]] == [
            "u/second", "u/sub_a", "u/sub_b", "u/sub_a"
        ]
        for child, source in zip(stored[3:], [second_ticket, sub_a, sub_b, sub_a], strict=True):
            assert child is not source
            assert {key: value for key, value in child.items() if not key.startswith("parent_ticket_")} == source
        if parent_url == "u/main":
            assert [ticket["parent_ticket_url"] for ticket in stored[3:]] == [
                "u/main", "u/main", "u/main", "u/second"
            ]
            assert [ticket["parent_ticket_title"] for ticket in stored[3:]] == [
                "main", "main", "main", "second"
            ]
        else:
            assert all("parent_ticket_url" not in ticket for ticket in stored[3:6])
        assert stored[-1]["parent_ticket_url"] == "u/second"
        assert stored[4] is not stored[-1]
        assert "parent_ticket_url" not in stored[1]
        assert extracted == original
        # Settings cache is also populated
        assert get_settings().get("related_tickets") == stored

    def test_no_tickets_extracted_leaves_vars_untouched(
        self, settings_snapshot, monkeypatch
    ):
        settings_snapshot.set("pr_reviewer.require_ticket_analysis_review", True)
        settings_snapshot.set("related_tickets", [])

        async def _empty(_):
            return []

        monkeypatch.setattr(tpc, "extract_tickets", _empty)

        vars_ = {}
        asyncio.run(extract_and_cache_pr_tickets(object(), vars_))
        assert "related_tickets" not in vars_


# ---------------------------------------------------------------------------
# Scenario: GraphQL null values in GithubProvider.fetch_sub_issues
# ---------------------------------------------------------------------------

class _FakeRequester:
    """Mimic PyGithub's private requester: ``requestJson`` -> (status, headers, body)."""

    graphql_url = "https://api.github.com/graphql"

    def __init__(self, responses):
        self._responses = list(responses)
        self.queries = []

    def requestJson(self, verb, url, input=None):
        self.queries.append((input or {}).get("query", ""))
        return (200, {}, json.dumps(self._responses.pop(0)))


class _FakeClientWithRequester:
    """Mimic PyGithub's Github object for the GraphQL path only."""

    def __init__(self, responses):
        # Name matches the attribute the provider reads; it is not name-mangled
        # here because it already starts with a single underscore.
        self._Github__requester = _FakeRequester(responses)


def _provider_with_graphql(responses):
    """Build a GithubProvider exposing the real fetch_sub_issues over faked GraphQL."""
    provider = GithubProvider.__new__(GithubProvider)
    provider.github_client = _FakeClientWithRequester(responses)
    return provider


def _capture_logs(fn):
    """Run ``fn`` while capturing loguru output.

    pr-agent uses loguru; pytest's caplog does not see it because the sink was
    bound before pytest swapped sys.stderr. Add a sink directly, as done in
    test_extra_config_url.py.
    """
    from loguru import logger as loguru_logger

    lines = []
    sink_id = loguru_logger.add(lambda msg: lines.append(str(msg)), level="DEBUG")
    try:
        result = fn()
    finally:
        loguru_logger.remove(sink_id)
    return result, "\n".join(lines)


ISSUE_URL = "https://github.com/org/repo/issues/89"


class TestFetchSubIssuesNullGraphQLFields:
    """GitHub returns ``null`` — not a missing key — for unresolvable nodes.

    ``.get(key, {})`` only falls back on a *missing* key, so a present-but-null
    value yielded ``None`` and the next ``.get()`` in the chain raised
    ``AttributeError: 'NoneType' object has no attribute 'get'``.

    The exception was swallowed by the method's broad ``except``, so the return
    value alone cannot distinguish the bug from correct handling. These tests
    therefore assert on the log output, which is the only observable difference.
    """

    def test_null_issue_is_handled_without_traceback(self):
        """``repository.issue`` is null when the number belongs to a pull request."""
        responses = [{
            "data": {"repository": {"issue": None}},
            "errors": [{
                "type": "NOT_FOUND",
                "path": ["repository", "issue"],
                "message": "Could not resolve to an Issue with the number of 89.",
            }],
        }]
        provider = _provider_with_graphql(responses)

        result, logs = _capture_logs(lambda: provider.fetch_sub_issues(ISSUE_URL))

        assert result == set()
        assert "Failed to fetch sub-issues" not in logs, (
            "null repository.issue must take the 'Issue ID not found' branch, "
            "not raise into the broad except"
        )
        assert "Issue ID not found" in logs
        assert len(provider.github_client._Github__requester.queries) == 1

    def test_null_repository_is_handled_without_traceback(self):
        """``repository`` itself is null when the repo cannot be resolved."""
        provider = _provider_with_graphql([{"data": {"repository": None}}])

        result, logs = _capture_logs(lambda: provider.fetch_sub_issues(ISSUE_URL))

        assert result == set()
        assert "Failed to fetch sub-issues" not in logs
        assert "Issue ID not found" in logs

    def test_null_sub_issues_response_is_handled_without_traceback(self):
        """The issue can resolve even when its sub-issues data is null."""
        responses = [
            {"data": {"repository": {"issue": {"id": "I_kwDO_fake", "subIssues": None}}}},
        ]
        provider = _provider_with_graphql(responses)

        result, logs = _capture_logs(lambda: provider.fetch_sub_issues(ISSUE_URL))

        assert result == set()
        assert "Failed to fetch sub-issues" not in logs
        assert "Invalid sub-issues response structure" in logs

    def test_sub_issues_are_returned_when_present(self):
        """The complete supported direct-child set is requested and returned."""
        sub_issue_urls = {
            f"https://github.com/org/repo/issues/{number}"
            for number in range(1, 12)
        }
        responses = [
            {"data": {"repository": {"issue": {
                "id": "I_kwDO_fake",
                "subIssues": {"nodes": [{"url": url} for url in sub_issue_urls]},
            }}}},
        ]
        provider = _provider_with_graphql(responses)

        result, logs = _capture_logs(lambda: provider.fetch_sub_issues(ISSUE_URL))

        assert result == sub_issue_urls
        assert "Failed to fetch sub-issues" not in logs
        queries = provider.github_client._Github__requester.queries
        assert len(queries) == 1
        assert "issue(number: 89)" in queries[0]
        assert "subIssues(first: 100)" in queries[0]
