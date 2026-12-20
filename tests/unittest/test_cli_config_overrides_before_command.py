"""Configuration overrides belong to the command whether written before or after it.

Regression for #5344: documented `--<section>.<key>=<value>` options were parsed as
unknown arguments when placed before the command name, although the same option was
accepted after the command.
"""
from pr_agent import cli
from pr_agent.agent import pr_agent as pr_agent_module
from pr_agent.config_loader import get_settings


def _run_review(monkeypatch, inargs):
    observed = {}

    class RecordingReview:
        def __init__(self, pr_url, ai_handler=None, args=None):
            observed["model"] = get_settings().get("config.model")

        async def run(self):
            observed["ran"] = True

    monkeypatch.setitem(pr_agent_module.command2class, "review", RecordingReview)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda _pr_url: None)
    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _pr_url: None)
    monkeypatch.setattr(pr_agent_module, "flush_telemetry", lambda: None)
    monkeypatch.setattr(cli, "inject_artifact_context", lambda: None)
    monkeypatch.setattr(cli, "litellm_callbacks_registered", lambda: False)

    status = cli.run(inargs=inargs)
    return status, observed


def test_config_override_before_command_is_applied(monkeypatch):
    status, observed = _run_review(
        monkeypatch,
        ["--pr_url=https://example.com/org/repo/pull/1", "--config.model=from-before", "review"],
    )

    assert status is None
    assert observed == {"model": "from-before", "ran": True}


def test_override_after_command_still_wins_over_one_before(monkeypatch):
    status, observed = _run_review(
        monkeypatch,
        [
            "--pr_url=https://example.com/org/repo/pull/1",
            "--config.model=from-before",
            "review",
            "--config.model=from-after",
        ],
    )

    assert status is None
    assert observed == {"model": "from-after", "ran": True}


def test_unknown_option_before_command_is_still_rejected(monkeypatch, capsys):
    monkeypatch.setattr(cli, "PRAgent", lambda: (_ for _ in ()).throw(AssertionError("must not dispatch")))

    try:
        cli.run(inargs=["--not-a-setting", "review"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("unknown option must exit with status 2")

    assert "unrecognized arguments: --not-a-setting" in capsys.readouterr().err
