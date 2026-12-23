"""Exercise the shared launcher without credentials, inference, or remote writes."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SOURCE = Path(__file__).resolve().parents[2] / "examples" / "local_model.py"
_SPEC = importlib.util.spec_from_file_location("local_model_example", _SOURCE)
launcher = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(launcher)


@pytest.mark.parametrize(("provider", "url"), [
    ("github", "https://github.com/group/project/pull/7"),
    ("github", "https://github.internal/group/project/pull/7"),
    ("gitlab", "https://gitlab.com/group/project/-/merge_requests/7"),
    ("gitlab", "https://gitlab.internal/group/subgroup/project/-/merge_requests/7"),
])
@pytest.mark.parametrize("command", ["review", "describe", "ask"])
def test_shared_launcher_routes_both_forges_without_cloud_fallbacks(monkeypatch, provider, url, command):
    calls = []
    monkeypatch.setenv("CONFIG__MODEL", "openai/hosted-model")
    monkeypatch.setenv("CONFIG__FALLBACK_MODELS", '["openai/hosted-backup"]')
    monkeypatch.setenv("PR_AGENT_EXTRA_CONFIG_URL", "https://untrusted.example/settings")

    def execute(arguments, **options):
        calls.append((arguments, options["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", execute)
    arguments = ["--provider", provider, "--pr-url", url, "--json-output", "result.json", command]
    if command == "ask":
        arguments.append("Why does this change fail?")
    assert launcher.run(arguments) == 0
    preflight, operation = calls
    assert preflight[0] == [sys.executable, "-m", "pr_agent.cli", "doctor"]
    assert operation[0][:3] == [sys.executable, "-m", "pr_agent.cli"]
    assert operation[0][3:7] == ["--pr_url", url, "--json-output", "result.json"]
    assert operation[0][7] == command
    if command == "ask":
        assert operation[0][8:] == ["Why does this change fail?"]
    environment = operation[1]
    assert environment["CONFIG__GIT_PROVIDER"] == provider
    assert environment["CONFIG__MODEL"] == environment["CONFIG__MODEL_WEAK"] == "ollama_chat/qwen2.5-coder:1.5b"
    assert environment["CONFIG__FALLBACK_MODELS"] == "[]"
    assert environment["MODEL_ROUTING__ENABLE"] == "false"
    assert environment["CONFIG__USE_REPO_SETTINGS_FILE"] == "false"
    assert "PR_AGENT_EXTRA_CONFIG_URL" not in environment
    assert environment["OLLAMA__API_BASE"] == "http://127.0.0.1:11434"
    assert environment["LITELLM__CUSTOM_LLM_PROVIDER"] == "ollama_chat"


@pytest.mark.parametrize(("preflight_status", "operation_status", "expected_calls"), [
    (7, 0, 1), (0, 8, 2), (0, 0, 2),
])
def test_local_diff_propagates_failures(monkeypatch, preflight_status, operation_status, expected_calls):
    calls = []

    def execute(arguments, **options):
        calls.append(arguments)
        return SimpleNamespace(returncode=preflight_status if len(calls) == 1 else operation_status)

    monkeypatch.setattr(launcher.subprocess, "run", execute)
    assert launcher.run(["--diff-file", "change with spaces.diff", "--output", "review.md", "review"]) == (
        preflight_status or operation_status
    )
    assert len(calls) == expected_calls
    if len(calls) == 2:
        assert calls[1][3:] == ["--diff-file", "change with spaces.diff", "--output", "review.md", "review"]


@pytest.mark.parametrize("arguments", [
    ["--pr-url", "https://github.com/a/b/pull/1", "review"],
    ["--provider", "github", "--pr-url", "https://token@github.com/a/b/pull/1", "review"],
    ["--model", "openai/hosted-model", "doctor"],
    ["--model", "qwen3-coder:480b-cloud", "doctor"],
    ["--api-base", "https://api.openai.com/v1", "doctor"],
    ["--api-base", "http://localhost:invalid", "doctor"],
    ["--context-tokens", "1024", "doctor"],
    ["--diff-file", "change.diff", "ask"],
    ["--diff-file", "change.diff", "--output", "result.md", "describe"],
    ["--diff-file", "change.diff", "review", "unexpected question"],
    ["--diff-file", "change.diff", "doctor"],
    ["review"],
])
def test_invalid_arguments_fail_before_any_process(monkeypatch, arguments):
    def unexpected_process(*args, **kwargs):
        pytest.fail("Invalid input started PR-Agent")

    monkeypatch.setattr(launcher.subprocess, "run", unexpected_process)
    with pytest.raises(SystemExit) as error:
        launcher.run(arguments)
    assert error.value.code == 2


def test_doctor_runs_only_once(monkeypatch):
    calls = []

    def execute(arguments, **options):
        calls.append(arguments)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", execute)
    assert launcher.run(["doctor"]) == 0
    assert len(calls) == 1
