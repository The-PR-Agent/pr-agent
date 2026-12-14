"""Exercise the GitHub Action process and cancellation contracts without Docker."""

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name != "posix" or shutil.which("bash") is None, reason="Requires a POSIX shell")
def test_entrypoint_replaces_shell(tmp_path):
    python_stub = tmp_path / "python"
    python_stub.write_text('#!/bin/sh\nprintf "%s\\n" "$$" "$@"\nexit 42\n', encoding="utf-8")
    python_stub.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        ["bash", "-c", 'echo "$$"; exec bash "$1"', "bash", str(ROOT / "github_action/entrypoint.sh")],
        env=env, capture_output=True, text=True, timeout=10,
    )

    assert result.returncode == 42, result.stderr
    shell_pid, python_pid, runner_path = result.stdout.splitlines()
    assert python_pid == shell_pid
    assert runner_path == "/app/pr_agent/servers/github_action_runner.py"


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX process signals")
@pytest.mark.parametrize(("signals", "exit_codes"), [
    (("none",), (0,)),
    (("failed",), (1,)),
    (("failed", "SIGTERM"), (128 + signal.SIGTERM,)),
    (("failed", "SIGINT"), (-signal.SIGINT, 128 + signal.SIGINT)),
    (("SIGINT",), (-signal.SIGINT, 128 + signal.SIGINT)),
    (("SIGTERM",), (128 + signal.SIGTERM,)),
    (("SIGINT", "SIGTERM"), (128 + signal.SIGTERM,)),
    (("SIGTERM", "SIGTERM"), (128 + signal.SIGTERM,)),
    (("SIGTERM", "SIGINT"), (128 + signal.SIGTERM,)),
    (("SIGINT", "SIGINT"), (-signal.SIGINT, 128 + signal.SIGINT)),
    (("none", "SIGTERM"), (128 + signal.SIGTERM,)),
    (("none", "SIGINT"), (-signal.SIGINT, 128 + signal.SIGINT)),
])
def test_runner_drains_callbacks_on_cancellation(signals, exit_codes):
    # Run in a subprocess so a missing signal handler cannot terminate pytest itself.
    probe = """
import asyncio
import signal
import sys
from contextlib import nullcontext
from types import SimpleNamespace

from pr_agent.servers import github_action_runner as runner

async def run_action():
    if sys.argv[1] == "failed":
        runner._action_status.get().failed = True
        return
    if sys.argv[1] == "none":
        return
    signal.raise_signal(getattr(signal, sys.argv[1]))
    await asyncio.sleep(60)
    raise AssertionError("Action was not cancelled")

async def drain(_timeout):
    if len(sys.argv) > 2:
        signal.raise_signal(getattr(signal, sys.argv[2]))
    await asyncio.sleep(0)
    print("callbacks drained", flush=True)

runner.run_action = run_action
runner.drain_litellm_callbacks = drain
runner.litellm_callbacks_registered = lambda: True
runner._action_settings_scope = nullcontext
runner.get_settings = lambda: SimpleNamespace(get=lambda *_args: "INFO", litellm={})
runner.setup_logger = lambda **_kwargs: None
previous_handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
try:
    runner.main()
finally:
    assert all(signal.getsignal(signum) == handler for signum, handler in previous_handlers.items())
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, *signals],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )

    assert result.returncode in exit_codes, result.stderr
    assert "callbacks drained" in result.stdout.splitlines()


@pytest.mark.asyncio
@pytest.mark.parametrize("handler", [None, signal.SIG_IGN, lambda *_args: None])
async def test_runner_preserves_existing_sigterm_handler(monkeypatch, handler):
    from pr_agent.servers import github_action_runner as runner

    run = AsyncMock()
    register = Mock()
    monkeypatch.setattr(runner, "_run_action_and_drain", run)
    signal_stub = Mock(
        SIGTERM=signal.SIGTERM, SIG_DFL=signal.SIG_DFL, getsignal=Mock(return_value=handler), signal=register,
    )
    monkeypatch.setattr(runner, "signal", signal_stub)

    await runner._run_action_with_signals()

    run.assert_awaited_once_with()
    register.assert_not_called()
