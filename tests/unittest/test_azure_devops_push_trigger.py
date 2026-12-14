import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pr_agent.config_loader import global_settings
from pr_agent.git_providers.azuredevops_provider import AzureDevopsProvider
from pr_agent.servers import azuredevops_server_webhook as webhook
from pr_agent.servers import utils as servers_utils

URL = "https://dev.azure.com/org/proj/_git/repo/pullrequest/1"
_yield = asyncio.sleep  # the fixture replaces asyncio.sleep


def updated_event(status="active"):
    return {
        "eventType": "git.pullrequest.updated",
        "resource": {
            "_links": {"web": {"href": URL}},
            "repository": {"name": "repo", "project": {"name": "proj"}},
            "pullRequestId": 1,
            "status": status,
        },
        "resourceContainers": {"collection": {"baseUrl": "https://dev.azure.com/org/"}},
    }


@pytest.fixture
def push_env(monkeypatch):
    settings = copy.deepcopy(global_settings)
    settings.set("AZURE_DEVOPS_SERVER.HANDLE_PUSH_TRIGGER", True)
    settings.set("AZURE_DEVOPS_SERVER.PUSH_COMMANDS", ["/describe", "/review"])
    settings.set("AZURE_DEVOPS_SERVER.PUSH_TRIGGER_MERGE_TIMEOUT", 10)
    monkeypatch.setattr(webhook, "get_settings", lambda: settings)
    monkeypatch.setattr(webhook, "_load_settings_for_automatic_event", AsyncMock(return_value=True))
    monkeypatch.setattr(webhook, "_handled_push_heads", {})
    monkeypatch.setattr(webhook.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(servers_utils, "_push_trigger_states_by_ttl", {})
    monkeypatch.setattr(servers_utils, "_active_push_trigger_states", {})
    provider = MagicMock()
    provider.get_push_commits.return_value = ("old-head", "new-head")
    provider.is_base_branch_merge.return_value = False
    provider.merge_status_for.return_value = "succeeded"
    provider.get_previous_review.return_value = SimpleNamespace(body="## PR Reviewer Guide")
    monkeypatch.setattr(webhook, "get_git_provider_with_context", lambda pr_url: provider)
    perform = AsyncMock()
    monkeypatch.setattr(webhook, "_perform_commands_azure", perform)
    monkeypatch.setattr(webhook, "PRAgent", MagicMock())
    return SimpleNamespace(settings=settings, provider=provider, perform=perform)


async def test_push_runs_push_commands_after_azure_merges_it(push_env):
    context = {}
    response = await webhook.handle_request_azure(updated_event(), context)

    assert response.status_code == 202
    assert context == {"event": "git.pullrequest.updated", "api_url": URL}
    push_env.provider.merge_status_for.assert_called_with("new-head")
    push_env.perform.assert_awaited_once()
    assert push_env.perform.await_args.args[0] == "push_commands"
    assert push_env.perform.await_args.args[2] == URL
    assert push_env.perform.await_args.kwargs == {"settings_loaded": True}
    assert push_env.settings.get("config.is_new_pr") is False


async def test_push_waits_while_azure_is_still_merging(push_env):
    push_env.provider.merge_status_for.side_effect = ["pending", "pending", "succeeded"]

    await webhook.handle_request_azure(updated_event(), {})

    assert push_env.provider.merge_status_for.call_count == 3
    assert webhook.asyncio.sleep.await_count == 2
    push_env.perform.assert_awaited_once()


async def test_push_gives_up_when_the_merge_is_not_ready_in_time(push_env):
    push_env.provider.merge_status_for.return_value = "pending"

    await webhook.handle_request_azure(updated_event(), {})

    # 10 s timeout, polled every 5 s: at 0, 5 and 10 s.
    assert push_env.provider.merge_status_for.call_count == 3
    push_env.perform.assert_not_awaited()


@pytest.mark.parametrize("merge_status", ["conflicts", "failure", "rejectedByPolicy"])
async def test_push_that_cannot_be_merged_is_skipped(push_env, merge_status):
    push_env.provider.merge_status_for.return_value = merge_status

    await webhook.handle_request_azure(updated_event(), {})

    push_env.perform.assert_not_awaited()


@pytest.mark.parametrize("heads", [
    ("same-head", "same-head"),  # a vote, reviewer or status change: no new iteration
    (None, "first-head"),  # one iteration: the created event handles it
    (None, None),
])
async def test_update_without_a_new_push_is_ignored(push_env, heads):
    push_env.provider.get_push_commits.return_value = heads

    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.merge_status_for.assert_not_called()
    push_env.perform.assert_not_awaited()


async def test_later_updates_do_not_rerun_a_handled_push(push_env):
    await webhook.handle_request_azure(updated_event(), {})
    # A vote after the push: the iterations still end with the same push.
    await webhook.handle_request_azure(updated_event(), {})

    push_env.perform.assert_awaited_once()

    push_env.provider.get_push_commits.return_value = ("new-head", "newer-head")
    await webhook.handle_request_azure(updated_event(), {})

    assert push_env.perform.await_count == 2


@pytest.mark.parametrize("status", ["completed", "abandoned"])
async def test_update_to_a_closed_pr_is_ignored(push_env, status):
    await webhook.handle_request_azure(updated_event(status), {})

    webhook._load_settings_for_automatic_event.assert_not_awaited()
    push_env.perform.assert_not_awaited()


@pytest.mark.parametrize(("setting", "value"), [
    ("AZURE_DEVOPS_SERVER.HANDLE_PUSH_TRIGGER", False),
    ("AZURE_DEVOPS_SERVER.HANDLE_PUSH_TRIGGER", "false"),
    ("AZURE_DEVOPS_SERVER.PUSH_COMMANDS", []),
])
async def test_push_trigger_off_or_without_commands_does_nothing(push_env, setting, value):
    push_env.settings.set(setting, value)

    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.get_push_commits.assert_not_called()
    push_env.perform.assert_not_awaited()


async def test_push_trigger_off_by_default():
    assert global_settings.get("AZURE_DEVOPS_SERVER.HANDLE_PUSH_TRIGGER") is False


async def test_settings_not_loadable_or_auto_feedback_off_does_nothing(push_env):
    webhook._load_settings_for_automatic_event.return_value = False

    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.get_push_commits.assert_not_called()
    push_env.perform.assert_not_awaited()


async def test_push_that_only_merges_the_target_branch_is_skipped(push_env):
    push_env.provider.is_base_branch_merge.return_value = True

    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.is_base_branch_merge.assert_called_once_with("new-head", "old-head")
    push_env.perform.assert_not_awaited()


@pytest.mark.parametrize("lookup", [{"return_value": None}, {"side_effect": RuntimeError("API down")}])
async def test_target_branch_merge_into_a_pr_never_reviewed_runs(push_env, lookup):
    # A PR created with conflicts gets no review; merging the target branch in is how its conflicts are
    # usually resolved, so that push is its first chance.
    push_env.provider.is_base_branch_merge.return_value = True
    push_env.provider.get_previous_review.configure_mock(**lookup)

    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.get_previous_review.assert_called_once_with(full=True, incremental=True)
    push_env.perform.assert_awaited_once()


async def test_ordinary_push_does_not_look_up_the_previous_review(push_env):
    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.get_previous_review.assert_not_called()
    push_env.perform.assert_awaited_once()


async def test_target_branch_merges_run_when_not_ignored(push_env):
    push_env.settings.set("AZURE_DEVOPS_SERVER.PUSH_TRIGGER_IGNORE_MERGE_COMMITS", False)
    push_env.provider.is_base_branch_merge.return_value = True

    await webhook.handle_request_azure(updated_event(), {})

    push_env.provider.is_base_branch_merge.assert_not_called()
    push_env.perform.assert_awaited_once()


async def test_updated_event_with_invalid_identity_is_ignored(push_env):
    data = updated_event()
    data["resource"]["_links"] = {}
    data["resource"]["pullRequestId"] = "1"

    assert await webhook.handle_request_azure(data, {}) is None
    push_env.perform.assert_not_awaited()


async def test_a_single_push_command_string_runs_as_one_command(monkeypatch):
    # As gitlab.push_commands: a string is one command, not iterated character by character.
    settings = copy.deepcopy(global_settings)
    settings.set("AZURE_DEVOPS_SERVER.PUSH_COMMANDS", "/review")
    monkeypatch.setattr(webhook, "get_settings", lambda: settings)
    agent = MagicMock()
    agent.handle_request = AsyncMock(return_value=True)

    await webhook._perform_commands_azure("push_commands", agent, URL, {}, settings_loaded=True)

    assert [call.args[1] for call in agent.handle_request.await_args_list] == [["/review"]]


# Provider


def _provider(pr=None):
    with patch.object(AzureDevopsProvider, "_get_azure_devops_client", return_value=(MagicMock(), MagicMock())):
        provider = AzureDevopsProvider()
    provider.workspace_slug = "proj"
    provider.repo_slug = "repo"
    provider.pr_num = 1
    provider.pr = pr
    return provider


def _iteration(sha):
    return SimpleNamespace(source_ref_commit=SimpleNamespace(commit_id=sha))


@pytest.mark.parametrize(("iterations", "expected"), [
    ([], (None, None)),
    (None, (None, None)),
    (["a"], (None, "a")),
    (["a", "b"], ("a", "b")),
    (["a", "b", "c"], ("b", "c")),
])
def test_get_push_commits_reads_the_last_two_iterations(iterations, expected):
    provider = _provider()
    provider.azure_devops_client.get_pull_request_iterations.return_value = (
        None if iterations is None else [_iteration(sha) for sha in iterations]
    )

    assert provider.get_push_commits() == expected
    provider.azure_devops_client.get_pull_request_iterations.assert_called_once_with(
        repository_id="repo", pull_request_id=1, project="proj"
    )


def _merge_provider(parents, target_head="target-head"):
    provider = _provider(SimpleNamespace(last_merge_target_commit=SimpleNamespace(commit_id=target_head)))
    provider.azure_devops_client.get_commit.return_value = SimpleNamespace(parents=parents)
    return provider


def test_merge_of_the_target_head_into_the_previous_head_is_a_base_branch_merge():
    provider = _merge_provider(["old-head", "target-head"])

    assert provider.is_base_branch_merge("new-head", "old-head") is True
    provider.azure_devops_client.get_commit.assert_called_once_with(
        commit_id="new-head", repository_id="repo", project="proj"
    )
    provider.azure_devops_client.get_merge_bases.assert_not_called()


def test_merge_of_an_older_target_commit_is_a_base_branch_merge():
    provider = _merge_provider(["old-head", "older-target"])
    provider.azure_devops_client.get_merge_bases.return_value = [SimpleNamespace(commit_id="older-target")]

    assert provider.is_base_branch_merge("new-head", "old-head") is True
    provider.azure_devops_client.get_merge_bases.assert_called_once_with(
        repository_name_or_id="repo", commit_id="older-target", other_commit_id="target-head", project="proj"
    )


@pytest.mark.parametrize("parents", [
    ["old-head"],  # an ordinary commit
    ["other", "target-head"],  # not on top of the previous head
    ["old-head", "target-head", "third"],
    [],
])
def test_other_commits_are_not_base_branch_merges(parents):
    assert _merge_provider(parents).is_base_branch_merge("new-head", "old-head") is False


def test_merge_of_a_commit_not_on_the_target_branch_is_not_a_base_branch_merge():
    provider = _merge_provider(["old-head", "feature-commit"])
    provider.azure_devops_client.get_merge_bases.return_value = [SimpleNamespace(commit_id="fork-point")]

    assert provider.is_base_branch_merge("new-head", "old-head") is False


def test_base_branch_merge_without_a_known_target_head_is_not_assumed():
    provider = _merge_provider(["old-head", "target-head"], target_head=None)

    assert provider.is_base_branch_merge("new-head", "old-head") is False


def _status_provider(source, merge_status):
    provider = _provider()
    provider.azure_devops_client.get_pull_request_by_id.return_value = SimpleNamespace(
        last_merge_source_commit=SimpleNamespace(commit_id=source) if source else None,
        merge_status=merge_status,
    )
    return provider


@pytest.mark.parametrize(("source", "merge_status", "expected"), [
    ("new-head", "succeeded", "succeeded"),
    ("new-head", "conflicts", "conflicts"),
    ("new-head", "PullRequestAsyncStatus.conflicts", "conflicts"),
    ("new-head", "queued", "pending"),
    ("new-head", "notSet", "pending"),
    ("new-head", None, "pending"),
    ("old-head", "succeeded", "pending"),  # Azure's merge is still of the previous push
    (None, "succeeded", "pending"),
])
def test_merge_status_for_waits_for_azures_merge_of_the_push(source, merge_status, expected):
    provider = _status_provider(source, merge_status)

    assert provider.merge_status_for("new-head") == expected


def test_merge_status_for_rereads_the_pr_and_drops_cached_diffs():
    provider = _status_provider("new-head", "succeeded")
    provider.diff_files = ["stale"]
    provider._diff_path_map = {"stale": "stale"}
    provider._pr_iteration_changes_cache = ["stale"]

    provider.merge_status_for("new-head")

    provider.azure_devops_client.get_pull_request_by_id.assert_called_once_with(pull_request_id=1, project="proj")
    assert provider.pr is provider.azure_devops_client.get_pull_request_by_id.return_value
    assert provider.diff_files is None
    assert provider._diff_path_map is None
    assert provider._pr_iteration_changes_cache is None


# Bursts of pushes


async def test_queued_run_handles_the_latest_push_not_its_own(push_env):
    # Push A runs, B's run queues, C's event is dropped (one running, one queued). The queued run must
    # handle C, the PR's latest push, and B is never run on its own.
    heads = {"latest": ("base", "A")}
    push_env.provider.get_push_commits.side_effect = lambda: heads["latest"]
    a_running, release_a = asyncio.Event(), asyncio.Event()
    ran = []

    async def perform(*args, **kwargs):
        ran.append(heads["latest"][1])
        if len(ran) == 1:
            a_running.set()
            await release_a.wait()

    push_env.perform.side_effect = perform

    run_a = asyncio.create_task(webhook.handle_request_azure(updated_event(), {}))
    async with asyncio.timeout(5):
        await a_running.wait()
    heads["latest"] = ("A", "B")
    run_b = asyncio.create_task(webhook.handle_request_azure(updated_event(), {}))
    async with asyncio.timeout(5):
        while servers_utils._active_push_trigger_states[URL].active_tasks < 2:  # B queued behind A
            await _yield(0)
    heads["latest"] = ("B", "C")
    await webhook.handle_request_azure(updated_event(), {})  # dropped: A running, B queued
    release_a.set()
    async with asyncio.timeout(5):
        await asyncio.gather(run_a, run_b)

    assert ran == ["A", "C"]
    push_env.provider.merge_status_for.assert_called_with("C")
    assert webhook._handled_push_heads[URL] == "C"


async def test_push_replaced_while_waiting_for_its_merge_is_left_to_the_newer_push(push_env):
    heads = {"latest": ("old-head", "new-head")}
    push_env.provider.get_push_commits.side_effect = lambda: heads["latest"]

    def merge_status(sha):
        heads["latest"] = ("new-head", "newer-head")  # pushed again while Azure merges new-head
        return "pending" if sha == "new-head" else "succeeded"

    push_env.provider.merge_status_for.side_effect = merge_status

    await webhook.handle_request_azure(updated_event(), {})

    push_env.perform.assert_not_awaited()
    assert URL not in webhook._handled_push_heads
    assert webhook.asyncio.sleep.await_count == 0  # stopped without waiting out the timeout

    await webhook.handle_request_azure(updated_event(), {})  # newer-head's own event

    push_env.perform.assert_awaited_once()
    assert webhook._handled_push_heads[URL] == "newer-head"


async def test_push_whose_merge_timed_out_runs_on_a_later_event(push_env):
    push_env.provider.merge_status_for.return_value = "pending"

    await webhook.handle_request_azure(updated_event(), {})

    push_env.perform.assert_not_awaited()
    assert URL not in webhook._handled_push_heads

    push_env.provider.merge_status_for.return_value = "succeeded"
    await webhook.handle_request_azure(updated_event(), {})  # e.g. a vote after Azure merged it

    push_env.perform.assert_awaited_once()


@pytest.mark.parametrize("skip", ["conflicts", "base_branch_merge"])
async def test_deliberately_skipped_push_is_not_retried(push_env, skip):
    if skip == "conflicts":
        push_env.provider.merge_status_for.return_value = "conflicts"
    else:
        push_env.provider.is_base_branch_merge.return_value = True

    await webhook.handle_request_azure(updated_event(), {})
    await webhook.handle_request_azure(updated_event(), {})

    push_env.perform.assert_not_awaited()
    assert webhook._handled_push_heads[URL] == "new-head"
    assert push_env.provider.merge_status_for.call_count == 1
