import copy
import io
import os
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from starlette_context import context, request_cycle_context

from pr_agent import cli
from pr_agent.algo.run_details import init_run_details, record_command_failure
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.git_providers import get_git_provider

_CONSOLE_SCRIPT_FALLBACK = (
    "import sys; from pr_agent.cli import run; sys.exit(run())"
)
_SETTINGS_KEYS = [
    "config.propagate_command_errors",
    "config.cli_mode",
    "config.config_branch",
    "config.extra_config_url",
]


@pytest.fixture(autouse=True)
def restore_cli_settings():
    settings = get_settings()
    original = {key: settings.get(key, None) for key in _SETTINGS_KEYS}
    yield
    for key, value in original.items():
        settings.set(key, value)


def _run_with_result(monkeypatch, result, *, propagate_command_errors, recorded_failure=False):
    fake_settings = SimpleNamespace(
        config={"propagate_command_errors": propagate_command_errors},
        litellm={},
        set=MagicMock(),
    )

    async def fake_handle_request(*_args, **_kwargs):
        init_run_details()
        if recorded_failure:
            record_command_failure()
        return result

    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)
    monkeypatch.setattr(
        cli,
        "PRAgent",
        lambda: SimpleNamespace(handle_request=fake_handle_request),
    )
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)

    return cli.run(inargs=["--pr_url=https://example.com/org/repo/pull/1", "review"])


@pytest.mark.parametrize(
    ("request_result", "propagate_command_errors", "expected_status", "prints_help"),
    [
        (True, False, None, False),
        (True, True, None, False),
        (False, False, 1, True),
        (False, True, 1, True),
        (None, True, None, True),
        (0, True, None, True),
    ],
)
def test_run_maps_request_result_to_status(
    monkeypatch,
    capsys,
    request_result,
    propagate_command_errors,
    expected_status,
    prints_help,
):
    status = _run_with_result(
        monkeypatch,
        request_result,
        propagate_command_errors=propagate_command_errors,
    )

    assert status == expected_status
    assert ("usage:" in capsys.readouterr().out) is prints_help


@pytest.mark.parametrize(
    ("propagate_command_errors", "expected_status"),
    [
        (False, 1),
        (True, 1),
    ],
)
def test_run_maps_recorded_command_failure_to_status(monkeypatch, propagate_command_errors, expected_status):
    status = _run_with_result(
        monkeypatch,
        True,
        propagate_command_errors=propagate_command_errors,
        recorded_failure=True,
    )

    assert status == expected_status


def test_run_does_not_inherit_caller_or_previous_command_failure(monkeypatch):
    def run_commands():
        init_run_details()
        record_command_failure()
        assert _run_with_result(monkeypatch, True, propagate_command_errors=True) is None
        assert _run_with_result(
            monkeypatch, True, propagate_command_errors=True, recorded_failure=True
        ) == 1
        assert _run_with_result(monkeypatch, True, propagate_command_errors=True) is None

    copy_context().run(run_commands)


def test_run_reads_effective_setting_after_dispatch(monkeypatch):
    fake_settings = SimpleNamespace(
        config={"propagate_command_errors": False},
        litellm={},
        set=MagicMock(),
    )

    async def fake_handle_request(*_args, **_kwargs):
        fake_settings.config["propagate_command_errors"] = True
        return False

    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        cli,
        "PRAgent",
        lambda: SimpleNamespace(handle_request=fake_handle_request),
    )
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)

    assert cli.run(inargs=["--pr_url=https://example.com/org/repo/pull/1", "review"]) == 1


def test_run_drains_callbacks_before_returning_failure_status(monkeypatch):
    events = []
    fake_settings = SimpleNamespace(
        config={"propagate_command_errors": True},
        litellm={},
        set=MagicMock(),
    )

    async def fake_handle_request(*_args, **_kwargs):
        events.append("request")
        return False

    async def fake_drain(*_args, **_kwargs):
        events.append("drain")

    monkeypatch.setattr(cli, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        cli,
        "PRAgent",
        lambda: SimpleNamespace(handle_request=fake_handle_request),
    )
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: True)
    monkeypatch.setattr(cli, "drain_litellm_callbacks", fake_drain)

    status = cli.run(inargs=["--pr_url=https://example.com/org/repo/pull/1", "review"])

    events.append(f"status:{status}")
    assert events == ["request", "drain", "status:1"]


@pytest.mark.parametrize(
    ("repo_value", "cli_value", "expected_status"),
    [
        (False, True, 1),
        (True, None, 1),
        (True, False, 1),
    ],
)
@pytest.mark.parametrize("recorded_failure", [False, True])
def test_real_request_failure_uses_effective_propagation_setting(
    monkeypatch,
    repo_value,
    cli_value,
    expected_status,
    recorded_failure,
):
    from pr_agent.agent import pr_agent as pr_agent_module

    events = []
    expected_effective_value = repo_value if cli_value is None else cli_value

    class FailingReview:
        def __init__(self, *_args, **_kwargs):
            pass

        async def run(self):
            events.append("command")
            assert (
                get_settings().config.get("propagate_command_errors")
                is expected_effective_value
            )
            if recorded_failure:
                record_command_failure()
                return
            raise RuntimeError("controlled command failure")

    async def fake_drain(*_args, **_kwargs):
        events.append("callbacks")

    def fake_apply_repo_settings(*_args, **_kwargs):
        get_settings().set("CONFIG.PROPAGATE_COMMAND_ERRORS", repo_value)

    monkeypatch.setitem(pr_agent_module.command2class, "review", FailingReview)
    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", fake_apply_repo_settings)
    monkeypatch.setattr(pr_agent_module, "flush_telemetry", lambda: events.append("telemetry"))
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: True)
    monkeypatch.setattr(cli, "drain_litellm_callbacks", fake_drain)

    inargs = [
        "--pr_url=https://example.com/org/repo/pull/1",
        "review",
    ]
    if cli_value is not None:
        inargs.append(f"--config.propagate_command_errors={str(cli_value).lower()}")

    status = cli.run(inargs=inargs)

    events.append(f"status:{status}")
    assert events == [
        "command",
        "telemetry",
        "callbacks",
        f"status:{expected_status}",
    ]


@pytest.mark.parametrize(
    ("baseline", "override_source", "override", "first_succeeds", "expected_statuses"),
    [
        (False, "repository", True, False, [1, 1]),
        (False, "command", True, False, [1, 1]),
        (True, "repository", False, False, [1, 1]),
        (True, "command", False, False, [1, 1]),
        (False, "repository", True, True, [None, 1]),
        (False, "command", True, True, [None, 1]),
        (True, "repository", False, True, [None, 1]),
        (True, "command", False, True, [None, 1]),
    ],
)
def test_run_restores_propagation_setting_between_invocations(
    monkeypatch,
    baseline,
    override_source,
    override,
    first_succeeds,
    expected_statuses,
):
    from pr_agent.agent import pr_agent as pr_agent_module

    settings = get_settings()
    settings.set("CONFIG.PROPAGATE_COMMAND_ERRORS", baseline)
    apply_calls = 0
    observed_values = []
    request_results = iter([first_succeeds, False])

    class ControlledReview:
        def __init__(self, *_args, **_kwargs):
            pass

        async def run(self):
            observed_values.append(get_settings().config.get("propagate_command_errors"))
            if next(request_results):
                return
            raise RuntimeError("controlled command failure")

    def fake_apply_repo_settings(*_args, **_kwargs):
        nonlocal apply_calls
        if override_source == "repository" and apply_calls == 0:
            get_settings().set("CONFIG.PROPAGATE_COMMAND_ERRORS", override)
        apply_calls += 1

    monkeypatch.setitem(pr_agent_module.command2class, "review", ControlledReview)
    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", fake_apply_repo_settings)
    monkeypatch.setattr(pr_agent_module, "flush_telemetry", lambda: None)
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)

    first_inargs = ["--pr_url=https://example.com/org/repo/pull/1", "review"]
    if override_source == "command":
        first_inargs.append(f"--config.propagate_command_errors={str(override).lower()}")

    statuses = [
        cli.run(inargs=first_inargs),
        cli.run(inargs=["--pr_url=https://example.com/org/repo/pull/2", "review"]),
    ]

    assert observed_values == [override, baseline]
    assert statuses == expected_statuses
    assert settings.config.get("propagate_command_errors") is baseline


def test_run_restores_propagation_setting_when_callback_drain_raises(monkeypatch):
    settings = get_settings()
    settings.set("CONFIG.PROPAGATE_COMMAND_ERRORS", False)

    async def fake_handle_request(*_args, **_kwargs):
        get_settings().set("CONFIG.PROPAGATE_COMMAND_ERRORS", True)
        return False

    async def failing_drain(*_args, **_kwargs):
        raise RuntimeError("controlled callback failure")

    monkeypatch.setattr(
        cli,
        "PRAgent",
        lambda: SimpleNamespace(handle_request=fake_handle_request),
    )
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: True)
    monkeypatch.setattr(cli, "drain_litellm_callbacks", failing_drain)

    with pytest.raises(RuntimeError, match="controlled callback failure"):
        cli.run(inargs=["--pr_url=https://example.com/org/repo/pull/1", "review"])

    assert settings.config.get("propagate_command_errors") is False


def test_run_scopes_settings_and_target_caches_between_invocations(monkeypatch):
    expected_target_caches = ("git_provider", "repo_settings", "git_files", "diff_files", "extra_config_payloads")
    outer_settings = copy.deepcopy(global_settings)
    outer_settings.set("CONFIG.GIT_PROVIDER", "github")
    outer_context = {
        "settings": outer_settings,
        "installation_id": 42,
        "bitbucket_bearer_token": "test-token",
        "git_provider": {"outer": object()},
        "repo_settings": "outer-settings",
        "git_files": ["outer.py"],
        "diff_files": ["outer.diff"],
        "extra_config_payloads": {"https://config.example.test/shared.toml": b"outer-payload"},
    }
    seen = []

    class RecordingAgent:
        async def handle_request(self, target, _request, notify=None):
            seen.append(
                {
                    "target": target,
                    "provider": get_git_provider().__name__,
                    "installation_id": context.get("installation_id"),
                    "bitbucket_bearer_token": context.get("bitbucket_bearer_token"),
                    "caches": {key: context.get(key) for key in expected_target_caches},
                }
            )
            get_settings().set("config.cli_invocation_probe", target)
            return True

    with request_cycle_context(outer_context):
        settings_before = get_settings()
        context_before = context.copy()
        monkeypatch.setattr(cli, "PRAgent", RecordingAgent)
        monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
        monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)
        monkeypatch.setattr("sys.stdin", io.StringIO("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+b\n"))

        cli.run(inargs=["--pr_url=https://github.com/example/repo/pull/0", "review"])
        cli.run(inargs=["--stdin", "review"])
        cli.run(inargs=["--pr_url=https://github.com/example/repo/pull/1", "review"])

        assert get_settings() is settings_before
        assert context.copy() == context_before
        assert get_settings().get("config.cli_invocation_probe") is None

    assert [entry["provider"] for entry in seen] == ["GithubProvider", "PlainDiffGitProvider", "GithubProvider"]
    assert all(entry["installation_id"] == 42 for entry in seen)
    assert all(entry["bitbucket_bearer_token"] == "test-token" for entry in seen)
    assert all(tuple(entry["caches"]) == expected_target_caches for entry in seen)
    assert all(all(value is None for value in entry["caches"].values()) for entry in seen)


def test_run_without_a_target_does_not_enter_settings_scope(monkeypatch, capsys):
    def fail_if_entered():
        pytest.fail("no-target help must not enter the mutation scope")

    monkeypatch.setattr(cli, "_cli_settings_scope", fail_if_entered)

    assert cli.run(inargs=["review"]) is None
    assert "usage:" in capsys.readouterr().out


_MISPLACED_PR_URL = "--pr_url must appear before the command (for example: --pr_url=<URL> review)"
_MISPLACED_ISSUE_URL = "--issue_url must appear before the command (for example: --issue_url=<URL> similar_issue)"
_MISPLACED_STDIN = "--stdin must appear before the command (for example: --stdin review)"
_MISPLACED_DIFF_FILE = "--diff-file must appear before the command (for example: --diff-file=<path> review)"


@pytest.mark.parametrize(
    ("inargs", "message"),
    [
        (["review", "--pr_url=https://example.com/org/repo/pull/1"], _MISPLACED_PR_URL),
        (["review", "--pr_url", "https://example.com/org/repo/pull/1"], _MISPLACED_PR_URL),
        (["similar_issue", "--issue_url=https://example.com/org/repo/issues/1"], _MISPLACED_ISSUE_URL),
        (["review", "--stdin"], _MISPLACED_STDIN),
        (["review", "--diff-file=changes.diff"], _MISPLACED_DIFF_FILE),
        (
            ["review", "--pr_reviewer.extra_instructions=x", "--pr_url=https://example.com/org/repo/pull/1"],
            _MISPLACED_PR_URL,
        ),
        # An abbreviation argparse accepts before the command is recognised after it too.
        (["review", "--pr", "https://example.com/org/repo/pull/1"], _MISPLACED_PR_URL),
        # The first misplaced target option is the one reported.
        (["review", "--stdin", "--pr_url=https://example.com/org/repo/pull/1"], _MISPLACED_STDIN),
    ],
)
def test_run_rejects_target_option_after_command(monkeypatch, capsys, inargs, message):
    def fail_if_entered():
        pytest.fail("a misplaced target option must not enter the mutation scope")

    async def fail_if_dispatched(*_args, **_kwargs):
        pytest.fail("a misplaced target option must not dispatch a request")

    monkeypatch.setattr(cli, "_cli_settings_scope", fail_if_entered)
    monkeypatch.setattr(
        cli,
        "PRAgent",
        lambda: SimpleNamespace(handle_request=fail_if_dispatched),
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.run(inargs=inargs)

    assert exc_info.value.code == 2
    assert f"error: {message}\n" in capsys.readouterr().err


def test_run_forwards_target_option_text_after_correct_target(monkeypatch):
    seen = []

    async def recording_handle_request(target, request, notify=None):
        seen.append((target, request))
        return True

    monkeypatch.setattr(
        cli,
        "PRAgent",
        lambda: SimpleNamespace(handle_request=recording_handle_request),
    )
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)

    status = cli.run(
        inargs=["--pr_url=https://example.com/org/repo/pull/1", "ask", "why", "--pr_url", "matters"]
    )

    assert status is None
    assert len(seen) == 1
    target, request = seen[0]
    assert target == "https://example.com/org/repo/pull/1"
    assert request == ["ask", "why", "--pr_url", "matters"]


_PR_URL = "--pr_url=https://example.com/org/repo/pull/1"
_MISPLACED_MODEL = "--config.model must appear after the command (for example: review --config.model=<value>)"
_HOST_ONLY_PROVIDER = (
    "--config.git_provider cannot be set on the command line; use a host configuration file or an environment "
    "variable (for example: CONFIG__GIT_PROVIDER=<value>)"
)


@pytest.mark.parametrize(
    ("inargs", "message"),
    [
        (["--config.model=x", _PR_URL, "review"], _MISPLACED_MODEL),
        ([_PR_URL, "--config.model", "x", "review"], _MISPLACED_MODEL),
        (["--config.model", "review", _PR_URL, "review"], _MISPLACED_MODEL),
        (["--config.model=x", _PR_URL, "review", "--pr_reviewer.num_max_findings=1"], _MISPLACED_MODEL),
        (["--config-branch", "review", "--config.model=x", "review"], _MISPLACED_MODEL),
        (["--stdin", "--bogus", "--config.model=x", "review"], _MISPLACED_MODEL),
        ([_PR_URL, "--config.model=x"], _MISPLACED_MODEL),
        ([_PR_URL, "--config.model"], _MISPLACED_MODEL),
        (
            ["--pr_reviewer.extra_instructions=be nice", _PR_URL, "improve"],
            "--pr_reviewer.extra_instructions must appear after the command "
            "(for example: improve --pr_reviewer.extra_instructions=<value>)",
        ),
        (
            ["--config.model", "x", "--config.verbosity_level=2", "--config.model=y", "review"],
            "--config.model, --config.verbosity_level must appear after the command "
            "(for example: review --config.model=<value>)",
        ),
        ([_PR_URL, "--config.git_provider=gitea", "review"], _HOST_ONLY_PROVIDER),
        (["--config.model=x", "--config.git_provider=gitea"], f"{_MISPLACED_MODEL}; {_HOST_ONLY_PROVIDER}"),
        (
            ["--config.model=x", "doctor"],
            "--config.model cannot be set on the command line for doctor; use a host configuration file or an "
            "environment variable (for example: CONFIG__MODEL=<value>)",
        ),
    ],
)
def test_run_explains_setting_override_before_command(capsys, inargs, message):
    with pytest.raises(SystemExit) as exc_info:
        cli.run(inargs=inargs)

    assert exc_info.value.code == 2
    assert capsys.readouterr().err.endswith(f"error: {message}\n")


@pytest.mark.parametrize(
    ("inargs", "message"),
    [
        (["--bogus", _PR_URL, "review"], "unrecognized arguments: --bogus"),
        (["--bogus.=x", _PR_URL, "review"], "unrecognized arguments: --bogus.=x"),
        ([_PR_URL, "nope", "--config.model=x"], "argument command: invalid choice: 'nope'"),
        ([_PR_URL], "the following arguments are required: command"),
        (["--pr_url", "--config.model=x", "review"], "argument --pr_url: expected one argument"),
    ],
)
def test_run_keeps_argparse_error_without_misplaced_override(capsys, inargs, message):
    with pytest.raises(SystemExit) as exc_info:
        cli.run(inargs=inargs)

    assert exc_info.value.code == 2
    assert f"error: {message}" in capsys.readouterr().err


def test_run_shows_help_despite_misplaced_override(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.run(inargs=["--config.model=x", "--help"])

    assert exc_info.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_run_reports_validation_error_for_preparsed_args(capsys):
    args = cli.set_parser().parse_args(["--stdin", "--diff-file=changes.diff", "review"])

    with pytest.raises(SystemExit) as exc_info:
        cli.run(args=args)

    assert exc_info.value.code == 2
    assert "error: --stdin and --diff-file are mutually exclusive\n" in capsys.readouterr().err


@pytest.mark.parametrize("raised", [RuntimeError, KeyboardInterrupt])
def test_run_restores_outer_context_when_dispatch_raises(monkeypatch, raised):
    outer_settings = copy.deepcopy(global_settings)
    outer_context = {
        "settings": outer_settings,
        "installation_id": 42,
        "git_provider": {"outer": object()},
    }

    class FailingAgent:
        async def handle_request(self, *_args, **_kwargs):
            assert get_settings() is not outer_settings
            assert context.get("installation_id") == 42
            assert context.get("git_provider") is None
            raise raised("controlled dispatch failure")

    with request_cycle_context(outer_context):
        settings_before = get_settings()
        context_before = context.copy()
        monkeypatch.setattr(cli, "PRAgent", FailingAgent)
        monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
        monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)

        with pytest.raises(raised, match="controlled dispatch failure"):
            cli.run(inargs=["--pr_url=https://github.com/example/repo/pull/1", "review"])

        assert get_settings() is settings_before
        assert context.copy() == context_before


def _console_script_entrypoint(python_executable):
    console_script = Path(python_executable).with_name("pr-agent")
    if sys.platform == "win32":
        console_script = console_script.with_suffix(".exe")
    if console_script.is_file():
        return [str(console_script)]
    return [python_executable, "-c", _CONSOLE_SCRIPT_FALLBACK]


def test_console_script_maps_to_cli_run():
    with (Path(__file__).parents[2] / "pyproject.toml").open("rb") as pyproject:
        project = tomllib.load(pyproject)["project"]

    assert project["scripts"]["pr-agent"] == "pr_agent.cli:run"


def test_console_script_falls_back_in_source_only_environment(tmp_path):
    python_executable = str(tmp_path / "bin" / "python")
    assert _console_script_entrypoint(python_executable) == [
        python_executable,
        "-c",
        _CONSOLE_SCRIPT_FALLBACK,
    ]


def test_run_command_forwards_run_status(monkeypatch):
    def fake_run(*, args):
        assert args.pr_url == "https://example.com/org/repo/pull/1"
        assert args.command == "review"
        return 1

    monkeypatch.setattr(cli, "run", fake_run)

    assert cli.run_command("https://example.com/org/repo/pull/1", "/review") == 1


@pytest.fixture
def process_entrypoints():
    return (
        _console_script_entrypoint(sys.executable),
        [sys.executable, "-m", "pr_agent.cli"],
        [sys.executable, "-m", "pr_agent.cli_pip"],
        [sys.executable, "pr_agent/cli_pip.py"],
    )


@pytest.fixture
def argparse_entrypoints(process_entrypoints):
    return process_entrypoints[:2]


@pytest.fixture
def controlled_process_env(tmp_path):
    sitecustomize = tmp_path / "sitecustomize.py"
    sitecustomize.write_text(
        """
import os

from pr_agent.agent.pr_agent import PRAgent
from pr_agent.config_loader import get_settings


async def controlled_handle_request(self, pr_url, request, notify=None):
    get_settings().set(
        \"CONFIG.PROPAGATE_COMMAND_ERRORS\",
        os.environ.get(\"PR_AGENT_TEST_PROPAGATE\") == \"true\",
    )
    result = os.environ.get(\"PR_AGENT_TEST_RESULT\")
    if result == \"none\":
        return None
    if result == \"zero\":
        return 0
    return result == \"true\"


PRAgent.handle_request = controlled_handle_request
""".lstrip(),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(tmp_path), env.get("PYTHONPATH")) if part
    )
    return env


def _run_process_entrypoints(entrypoints, args, env):
    def run(entrypoint):
        completed = subprocess.run(
            [*entrypoint, *args],
            cwd=Path(__file__).parents[2],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return entrypoint, completed

    # Keep each CLI invocation in a fresh process; limit simultaneous startups
    # to avoid excessive memory use on CI runners.
    with ThreadPoolExecutor(max_workers=2) as executor:
        return list(executor.map(run, entrypoints))


@pytest.mark.parametrize(
    ("request_result", "propagate_command_errors", "expected_status"),
    [
        ("false", "true", 1),
        ("false", "false", 1),
    ],
)
def test_process_entrypoints_map_request_status(
    process_entrypoints,
    controlled_process_env,
    request_result,
    propagate_command_errors,
    expected_status,
):
    env = controlled_process_env.copy()
    env["PR_AGENT_TEST_RESULT"] = request_result
    env["PR_AGENT_TEST_PROPAGATE"] = propagate_command_errors

    args = ["--pr_url=https://example.com/org/repo/pull/1", "review"]
    for entrypoint, completed in _run_process_entrypoints(process_entrypoints, args, env):
        assert completed.returncode == expected_status, (
            entrypoint,
            completed.stdout,
            completed.stderr,
        )


def test_process_entrypoints_preserve_argparse_status(
    argparse_entrypoints,
    controlled_process_env,
):
    args = ["not-a-command"]
    for entrypoint, completed in _run_process_entrypoints(argparse_entrypoints, args, controlled_process_env):
        assert completed.returncode == 2, (
            entrypoint,
            completed.stdout,
            completed.stderr,
        )


def test_process_entrypoints_reject_target_option_after_command(
    argparse_entrypoints,
    controlled_process_env,
):
    args = ["review", "--pr_url=https://example.com/org/repo/pull/1"]
    for entrypoint, completed in _run_process_entrypoints(argparse_entrypoints, args, controlled_process_env):
        assert completed.returncode == 2, (
            entrypoint,
            completed.stdout,
            completed.stderr,
        )
        assert f"error: {_MISPLACED_PR_URL}" in completed.stderr, (entrypoint, completed.stderr)
