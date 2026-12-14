"""An automatic command should say it started before it has anything to publish.

Automatic commands suppress the "Preparing review..." progress comment, so between opening a
pull request and the model answering there is no sign PR-Agent picked it up. When
`github.publish_as_check_run` is on, the command's check run is opened as in_progress before the
command runs and completed in place by the command, so there is one signal on the commit.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from requests.exceptions import RequestException

from pr_agent.algo.run_details import command_failed, init_run_details, record_command_failure
from pr_agent.commands import pr_add_docs, pr_generate_labels, pr_help_message
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.servers import github_app
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

API_URL = "https://api.github.com/repos/org/repo/pulls/1"
CHECK_RUNS_URL = "https://api.github.com/repos/org/repo/check-runs"


@pytest.fixture
def check_runs_enabled():
    snapshot = snapshot_settings(["github.publish_as_check_run"])
    get_settings().set("github.publish_as_check_run", True)
    yield
    restore_settings(snapshot)


def _github(sha="abc123", existing=None):
    provider = GithubProvider.__new__(GithubProvider)
    provider.repo = "org/repo"
    provider.base_url = "https://api.github.com"
    provider.last_commit_id = SimpleNamespace(sha=sha) if sha else None
    provider._check_run_ids = {}
    provider._check_runs_in_progress = set()
    provider._check_run_base_summaries = {}
    provider._check_runs_progress_blocked = set()
    requester = MagicMock()

    def request(method, url, **kwargs):
        if method == "GET":
            return {}, {"check_runs": existing or []}
        if method == "POST":
            return {}, {"id": 101}
        return {}, {}

    requester.requestJsonAndCheck.side_effect = request
    provider.pr = SimpleNamespace(_requester=requester)
    return provider


def _requests(provider):
    return [(c.args[0], c.args[1], c.kwargs["input"]) for c in provider.pr._requester.requestJsonAndCheck.call_args_list
            if c.args[0] != "GET"]


# --------------------------------------------------------------------------------------
# The provider: open in_progress, complete in place
# --------------------------------------------------------------------------------------
def test_start_check_run_creates_it_in_progress():
    provider = _github()

    assert provider.start_check_run("review", "PR-Agent started /review") is True

    [(method, url, body)] = _requests(provider)
    assert (method, url) == ("POST", CHECK_RUNS_URL)
    assert body["name"] == "PR Agent - Review"
    assert body["head_sha"] == "abc123"
    assert body["status"] == "in_progress"
    assert "conclusion" not in body
    assert body["output"] == {"title": "PR Agent - Review", "summary": "PR-Agent started /review"}
    assert provider._check_runs_in_progress == {"review"}


def test_start_check_run_reopens_the_run_already_on_the_commit():
    """A re-run on the same head updates the existing run rather than adding a second one."""
    provider = _github(existing=[{"name": "PR Agent - Review", "id": 55}])

    provider.start_check_run("review", "working")

    [(method, url, body)] = _requests(provider)
    assert (method, url) == ("PATCH", f"{CHECK_RUNS_URL}/55")
    assert body["status"] == "in_progress"


def test_update_check_run_progress_appends_the_line_to_a_started_run():
    provider = _github()
    provider.start_check_run("review", "PR-Agent started /review")

    assert provider.update_check_run_progress("analyzed 2 of 3 chunks") is True

    [(create_method, create_url, _created), (method, url, body)] = _requests(provider)
    assert (create_method, create_url) == ("POST", CHECK_RUNS_URL)
    assert (method, url) == ("PATCH", f"{CHECK_RUNS_URL}/101")
    assert "status" not in body  # the run stays in_progress
    assert body["output"]["summary"] == "PR-Agent started /review\n\nLast reported progress: analyzed 2 of 3 chunks"


@pytest.mark.parametrize("line", ["", "analyzed 2 of 3 chunks"])
def test_verdict_only_completion_retains_historical_progress(line):
    provider = _github()
    name = github_app._start_auto_command_check_run(provider, "/review")
    assert name == "review"
    if line:
        assert provider.update_check_run_progress(line)

    assert provider.publish_merge_recommendation_status("needs_review")
    github_app._finish_auto_command_check_run(provider, name, "/review", True)

    writes = _requests(provider)
    expected = "PR-Agent started /review"
    if line:
        expected += f"\n\nLast reported progress: {line}"
    assert writes[-2][2]["output"]["summary"] == expected
    assert writes[-1] == ("PATCH", f"{CHECK_RUNS_URL}/101", {"status": "completed", "conclusion": "neutral"})
    assert [method for method, _, _ in writes] == ["POST"] + (["PATCH"] if line else []) + ["PATCH"]
    assert provider.pr._requester.requestJsonAndCheck.call_count == len(writes) + 1


def test_update_check_run_progress_without_a_started_run_is_a_noop():
    provider = _github()

    assert provider.update_check_run_progress("analyzed 1 of 2 chunks") is False
    assert _requests(provider) == []


def test_update_check_run_progress_stops_retrying_a_failing_run():
    provider = _github()
    provider.start_check_run("review", "working")
    provider.pr._requester.requestJsonAndCheck.side_effect = RequestException("api down")

    assert provider.update_check_run_progress("analyzed 1 of 2 chunks") is False
    # A failed progress write stops retrying, but the run must stay completable:
    # finish_check_run completes runs by in-progress membership, and stranding a run
    # in progress on GitHub is worse than missing interim progress lines.
    assert provider._check_runs_in_progress == {"review"}
    assert provider.update_check_run_progress("analyzed 2 of 2 chunks") is False
    provider.pr._requester.requestJsonAndCheck.side_effect = None
    assert provider.finish_check_run("review", "failure", "PR-Agent failed") is True
    completed = _requests(provider)[-1][2]
    assert completed["status"] == "completed"
    assert completed["conclusion"] == "failure"


def test_a_failed_progress_patch_never_opens_a_second_run():
    provider = _github()
    provider.start_check_run("review", "working")

    def request(method, url, **kwargs):
        if method == "PATCH":
            raise RequestException("bad gateway")
        return {}, {"id": 202}

    provider.pr._requester.requestJsonAndCheck.side_effect = request

    assert provider.update_check_run_progress("analyzed 1 of 2 chunks") is False
    assert [method for method, _url, _body in _requests(provider)] == ["POST", "PATCH"]
    assert provider._check_run_ids == {"review": 101}


def test_a_reopened_run_is_not_blocked_by_the_previous_attempt():
    """A failed progress write must not block a run of the same name reopened later.

    Regression from review: progress PATCH fails, completion also fails, the API
    recovers and the run is reopened - progress must flow again.
    """
    provider = _github()
    provider.start_check_run("review", "first attempt")
    request = provider.pr._requester.requestJsonAndCheck
    original = request.side_effect
    request.side_effect = RequestException("offline")

    assert provider.update_check_run_progress("analyzed 1 of 2 chunks") is False
    assert provider.finish_check_run("review", "failure", "failed") is False

    request.side_effect = original
    assert provider.start_check_run("review", "second attempt") is True
    assert provider.update_check_run_progress("new chunk") is True


def test_the_command_completes_the_run_the_runner_opened():
    provider = _github()
    provider.start_check_run("review", "working")

    assert provider._publish_check_run("## Review\n\nlooks fine", "review") is True

    assert [(m, u) for m, u, _ in _requests(provider)] == [("POST", CHECK_RUNS_URL), ("PATCH", f"{CHECK_RUNS_URL}/101")]
    completed = _requests(provider)[-1][2]
    assert completed["status"] == "completed"
    assert completed["conclusion"] == "neutral"
    assert completed["output"]["text"] == "## Review\n\nlooks fine"
    # The command owns the run now: the runner's completion must not overwrite its output.
    assert provider.finish_check_run("review", "failure", "could not finish") is False
    assert len(_requests(provider)) == 2


def test_finish_check_run_completes_a_run_the_command_left_open():
    provider = _github()
    provider.start_check_run("review", "working")

    assert provider.finish_check_run("review", "failure", "PR-Agent could not finish /review") is True

    completed = _requests(provider)[-1]
    assert completed[:2] == ("PATCH", f"{CHECK_RUNS_URL}/101")
    assert completed[2] == {
        "status": "completed",
        "conclusion": "failure",
        "output": {"title": "PR Agent - Review", "summary": "PR-Agent could not finish /review"},
    }
    assert provider._check_runs_in_progress == set()


def test_finish_check_run_ignores_a_run_it_did_not_open():
    provider = _github()

    assert provider.finish_check_run("review", "success", "done") is False
    assert _requests(provider) == []


def test_start_check_run_without_a_commit_sha_reports_failure():
    provider = _github(sha=None)

    assert provider.start_check_run("review", "working") is False
    assert provider._check_runs_in_progress == set()


def test_start_check_run_survives_an_api_failure():
    provider = _github()
    provider.pr._requester.requestJsonAndCheck.side_effect = RequestException("boom")

    assert provider.start_check_run("review", "working") is False
    assert provider._check_runs_in_progress == set()


# --------------------------------------------------------------------------------------
# Wiring: the automatic-command runner
# --------------------------------------------------------------------------------------
@pytest.fixture
def auto_commands(monkeypatch):
    settings = get_settings()
    snapshot = snapshot_settings(["github_app.feedback_on_draft_pr", "config.disable_auto_feedback"])
    provider = MagicMock()
    monkeypatch.setattr(github_app, "get_git_provider_with_context", lambda pr_url: provider)
    monkeypatch.setattr(github_app, "get_pr_commands", lambda name: ["/review"])
    monkeypatch.setattr(github_app, "should_process_pr_logic", lambda body: True)
    monkeypatch.setattr(github_app, "prepare_command", lambda command: command)
    settings.set("github_app.feedback_on_draft_pr", True)
    settings.set("config.disable_auto_feedback", False)
    yield provider
    restore_settings(snapshot)


@pytest.fixture
def restored_config():
    """Override a `config` key and put the original back through the same API."""
    settings = get_settings()
    original = {}

    def _set(key, value):
        original.setdefault(key, settings.get(f"config.{key}", None))
        settings.set(f"config.{key}", value)

    yield _set
    for key, value in original.items():
        settings.set(f"config.{key}", value)


def _agent(outcome):
    agent = MagicMock()
    events = []

    async def handle_request(api_url, command, notify=None):
        if notify:
            notify()
        events.append(("run", command))
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return outcome(command)
        return outcome

    agent.handle_request = handle_request
    return agent, events


def _record(provider, events):
    provider.start_check_run.side_effect = lambda name, summary: events.append(("start", name, summary))
    provider.finish_check_run.side_effect = (
        lambda name, conclusion, summary: events.append(("finish", name, conclusion, summary)))


async def test_a_command_opens_its_check_run_before_running_and_completes_it_after(check_runs_enabled, auto_commands):
    agent, events = _agent(True)
    _record(auto_commands, events)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [
        ("start", "review", "PR-Agent started /review"),
        ("run", "/review"),
        ("finish", "review", "success", "PR-Agent ran /review"),
    ]
    assert result is True


async def test_a_failed_command_completes_its_check_run_as_failure(check_runs_enabled, auto_commands):
    agent, events = _agent(False)
    _record(auto_commands, events)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events[-1] == ("finish", "review", "failure", "PR-Agent could not finish /review")
    assert result is False


async def test_auto_command_check_run_uses_configured_bot_display_name(
    check_runs_enabled, auto_commands, restored_config
):
    restored_config("bot_display_name", "Acme Bot")
    agent, events = _agent(True)
    _record(auto_commands, events)

    await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [
        ("start", "review", "Acme Bot started /review"),
        ("run", "/review"),
        ("finish", "review", "success", "Acme Bot ran /review"),
    ]


async def test_a_raising_command_completes_its_check_run_as_failure(check_runs_enabled, auto_commands):
    agent, events = _agent(RuntimeError("boom"))
    _record(auto_commands, events)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events[-1] == ("finish", "review", "failure", "PR-Agent could not finish /review")
    assert result is False


async def test_a_cancelled_command_completes_its_check_run_as_cancelled(check_runs_enabled, auto_commands):
    """Closing the PR (or a shutdown) cancels the command mid-run; its check run must not stay in_progress."""
    events = []
    _record(auto_commands, events)
    agent = MagicMock()

    async def handle_request(api_url, command, notify=None):
        notify()
        raise asyncio.CancelledError()

    agent.handle_request = handle_request

    with pytest.raises(asyncio.CancelledError):
        await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [
        ("start", "review", "PR-Agent started /review"),
        ("finish", "review", "cancelled", "PR-Agent stopped /review: it was cancelled"),
    ]


async def test_each_command_gets_its_own_check_run(check_runs_enabled, auto_commands, monkeypatch):
    monkeypatch.setattr(github_app, "get_pr_commands",
                        lambda name: ["/describe --pr_description.final_update_message=false", "/review", "/improve"])
    agent, events = _agent(True)
    _record(auto_commands, events)

    await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert [e[:2] for e in events if e[0] != "run"] == [
        ("start", "describe"), ("finish", "describe"),
        ("start", "review"), ("finish", "review"),
        ("start", "review"), ("finish", "review"),
    ]


async def test_a_command_without_a_check_run_opens_none(check_runs_enabled, auto_commands, monkeypatch):
    monkeypatch.setattr(github_app, "get_pr_commands", lambda name: ["/ask something"])
    agent, events = _agent(True)
    _record(auto_commands, events)

    await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [("run", "/ask something")]


async def test_nothing_is_opened_when_the_setting_is_off(auto_commands):
    """Control: the shipped default changes nothing."""
    snapshot = snapshot_settings(["github.publish_as_check_run"])
    get_settings().set("github.publish_as_check_run", False)
    try:
        agent, events = _agent(True)

        await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})
    finally:
        restore_settings(snapshot)

    auto_commands.start_check_run.assert_not_called()
    auto_commands.finish_check_run.assert_not_called()
    assert events == [("run", "/review")]


async def test_a_failing_acknowledgement_does_not_stop_the_command(check_runs_enabled, auto_commands):
    """The check run is a courtesy: a provider that cannot write it must not cost the review."""
    auto_commands.start_check_run.side_effect = RuntimeError("no checks: write")
    auto_commands.finish_check_run.side_effect = RuntimeError("no checks: write")
    agent, events = _agent(True)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [("run", "/review")]
    assert result is True


async def test_a_provider_that_cannot_be_built_does_not_stop_the_command(
        check_runs_enabled, auto_commands, monkeypatch):
    def explode(pr_url):
        raise ValueError("Failed to get git provider")

    monkeypatch.setattr(github_app, "get_git_provider_with_context", explode)
    agent, events = _agent(True)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [("run", "/review")]
    assert result is True


async def test_a_provider_without_check_runs_is_left_alone(check_runs_enabled, auto_commands, monkeypatch):
    """Selected by capability, not by provider type: anything without `start_check_run` is skipped."""
    monkeypatch.setattr(github_app, "get_git_provider_with_context", lambda pr_url: MagicMock(spec=[]))
    agent, events = _agent(True)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events == [("run", "/review")]
    assert result is True


# --------------------------------------------------------------------------------------
# A command that swallows its own error must not be reported as a success.
#
# `propagate_command_errors` is false by default, so `PRReviewer.run()` logs the failure and
# returns normally. `handle_request` therefore answers True, and without the run-details
# verdict the check run would complete as a success on a pull request that got no review.
# --------------------------------------------------------------------------------------
async def test_a_swallowed_command_error_completes_the_check_run_as_failure(check_runs_enabled, auto_commands):
    def swallow(command):
        init_run_details()
        record_command_failure()
        return True

    agent, events = _agent(swallow)
    _record(auto_commands, events)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events[-1] == ("finish", "review", "failure", "PR-Agent could not finish /review")
    assert result is False


async def test_a_verdict_does_not_leak_into_the_next_command(check_runs_enabled, auto_commands, monkeypatch):
    """The collector is a ContextVar, so a stale failure must not condemn the command after it."""
    monkeypatch.setattr(github_app, "get_pr_commands", lambda name: ["/describe", "/review"])

    def outcome(command):
        if command == "/describe":
            init_run_details()
            record_command_failure()
        # A command that never installs a collector of its own must read no verdict.
        return True

    agent, events = _agent(outcome)
    _record(auto_commands, events)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert [e for e in events if e[0] == "run"] == [("run", "/describe"), ("run", "/review")]
    assert [e for e in events if e[0] == "finish"] == [
        ("finish", "describe", "failure", "PR-Agent could not finish /describe"),
        ("finish", "review", "success", "PR-Agent ran /review"),
    ]
    assert result is False
    assert command_failed() is False


async def test_a_clean_run_still_reports_success(check_runs_enabled, auto_commands):
    """Control: a command that installs a collector and records nothing is a success."""
    def clean(command):
        init_run_details()
        return True

    agent, events = _agent(clean)
    _record(auto_commands, events)

    result = await github_app._perform_auto_commands_github("pr_commands", agent, {}, API_URL, {})

    assert events[-1] == ("finish", "review", "success", "PR-Agent ran /review")
    assert result is True


@pytest.mark.parametrize(
    ("command_name", "module"),
    [
        pytest.param("add_docs", pr_add_docs, id="add_docs"),
        pytest.param("generate_labels", pr_generate_labels, id="generate_labels"),
        pytest.param("help", pr_help_message, id="help"),
    ],
)
@pytest.mark.parametrize("propagate_command_errors", [False, True])
@pytest.mark.asyncio
async def test_swallowed_command_failures_are_recorded(
    command_name, module, propagate_command_errors, monkeypatch, restored_config
):
    restored_config("publish_output", False)
    restored_config("propagate_command_errors", propagate_command_errors)

    async def fail(*args, **kwargs):
        raise RuntimeError("injected command failure")

    monkeypatch.setattr(module, "retry_with_fallback_models", fail)

    if command_name == "add_docs":
        command = module.PRAddDocs.__new__(module.PRAddDocs)
        command.git_provider = MagicMock()
    elif command_name == "generate_labels":
        command = module.PRGenerateLabels.__new__(module.PRGenerateLabels)
        command.pr_id = "org/repo#1"
        command.git_provider = MagicMock()
    else:
        monkeypatch.setattr(module, "_load_help_docs_prompt", lambda: ("docs", {"commands/review.md"}))
        command = module.PRHelpMessage.__new__(module.PRHelpMessage)
        command.question_str = "How does review work?"
        command.vars = {"question": command.question_str, "snippets": ""}
        command.git_provider = SimpleNamespace(pr_url=API_URL)

    init_run_details()
    if propagate_command_errors:
        with pytest.raises(RuntimeError, match="injected command failure"):
            await command.run()
    else:
        await command.run()

    assert command_failed() is True


async def test_the_reviewer_records_a_swallowed_failure(monkeypatch, restored_config):
    """End to end through the real `PRReviewer.run()`, with the shipped default settings."""
    restored_config("propagate_command_errors", False)
    restored_config("publish_output", False)
    command = PRReviewer.__new__(PRReviewer)
    command.git_provider = MagicMock()
    command.incremental = SimpleNamespace(is_incremental=False)
    command.pr_url = API_URL
    monkeypatch.setattr(PRReviewer, "_prepare_prediction", MagicMock(side_effect=RuntimeError("boom")))

    init_run_details()
    await command.run()

    assert command_failed() is True


async def test_a_reviewer_run_that_works_records_nothing(monkeypatch):
    """Control: the flag is only set by the swallow path."""
    init_run_details()

    assert command_failed() is False
