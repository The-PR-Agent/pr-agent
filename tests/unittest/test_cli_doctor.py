"""Doctor preflight through the installed native handler contract."""

import io
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from pr_agent import cli, doctor
from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler
from pr_agent.config_loader import get_settings
from tests.unittest._sdk_llm_responses import _sdk_chat_response
from tests.unittest._settings_helpers import restore_settings, snapshot_settings


@pytest.fixture
def cli_settings(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    expected = {
        "CONFIG.MODEL": "gpt-6.1-sol",
        "CONFIG.MODEL_WEAK": "gpt-6.1-sol",
        "CONFIG.FALLBACK_MODELS": [],
        "CONFIG.REASONING_EFFORT": "medium",
        "OPENAI.KEY": "",
        "OPENAI.API_TYPE": "",
        "OPENAI.API_BASE": "",
        "PUSH_OUTPUTS": {},
        "LITELLM": {},
    }
    snapshot = snapshot_settings(expected)
    try:
        for name, value in expected.items():
            settings.set(name, value)
        yield settings
    finally:
        restore_settings(snapshot)


@pytest.mark.parametrize(("key", "code", "detail", "sends"), [
    ("private-fixture-key", 0, "3 of 3 checks passed", 1),
    ("", 1, "credential for 'openai' is missing", 0),
    ("dummy_key", 1, "credential for 'openai' is placeholder", 0),
])
def test_doctor_checks_the_configured_native_route(monkeypatch, cli_settings, capsys, key, code, detail, sends):
    cli_settings.set("OPENAI.KEY", key)
    requests = []
    capture = AgentAIHandler.from_settings

    def respond(request):
        requests.append(request)
        return _sdk_chat_response(request, model="gpt-6.1-sol")

    def build():
        return capture(lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr(AgentAIHandler, "from_settings", build)
    provider = Mock(side_effect=AssertionError("Doctor must not access the Git provider"))
    monkeypatch.setattr(cli, "PRAgent", provider)
    assert cli.run(inargs=["doctor"]) == code
    output = capsys.readouterr().out
    assert detail in output
    assert "private-fixture-key" not in output
    assert "dummy_key" not in output
    assert len(requests) == sends
    if sends:
        assert str(requests[0].url) == "https://api.openai.com/v1/chat/completions"
        assert requests[0].headers["authorization"] == f"Bearer {key}"
    else:
        assert "OPENAI_API_KEY" in output
        assert "model completion skipped" in output
    provider.assert_not_called()


@pytest.mark.parametrize(("channels", "expected_exit", "summary"), [
    (["stdout"], 0, "4 of 4 checks passed"), (["webhook"], 1, "3 of 4 checks passed"),
])
def test_doctor_checks_enabled_output_settings_after_ping(monkeypatch, cli_settings, capsys,
                                                         channels, expected_exit, summary):
    cli_settings.set("PUSH_OUTPUTS", {"enable": True, "channels": channels})
    cli_settings.set("OPENAI.KEY", "private-fixture-key")
    ping = AsyncMock(return_value=("ok", "stop"))
    monkeypatch.setattr(AgentAIHandler, "chat_completion", ping)
    check = doctor._check_output_sinks

    def after_ping(cfg):
        ping.assert_awaited_once()
        return check(cfg)

    monkeypatch.setattr(doctor, "_check_output_sinks", after_ping)
    assert cli.run(inargs=["doctor"]) == expected_exit
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == "✓ model completion succeeded"
    assert "push_outputs" in lines[3]
    assert lines[-1] == summary


@pytest.mark.parametrize(("model", "key", "ping", "message"), [
    ("", "", False, "config.model is empty"),
    ("unsupported/fixture", "", False, "model configuration could not be loaded"),
    ("gpt-6.1-sol", "private-fixture-key", True, "model completion failed (RuntimeError)"),
])
def test_doctor_failure_is_reported_without_reflecting_provider_details(
    monkeypatch, cli_settings, capsys, model, key, ping, message,
):
    cli_settings.set("CONFIG.MODEL", model)
    cli_settings.set("CONFIG.MODEL_WEAK", model)
    cli_settings.set("OPENAI.KEY", key)
    completion = AsyncMock(side_effect=RuntimeError("private-fixture-url secret-value"))
    monkeypatch.setattr(AgentAIHandler, "chat_completion", completion)
    assert cli.run(inargs=["doctor"]) == 1
    output = capsys.readouterr().out
    assert message in output
    assert "private-fixture-url" not in output and "secret-value" not in output
    assert completion.await_count == int(ping)


@pytest.mark.parametrize(("legacy_settings", "expected"), [
    ({"turn_off_message_logging": "private-fixture"}, "LITELLM.TURN_OFF_MESSAGE_LOGGING → AI.TURN_OFF_MESSAGE_LOGGING"),
    ({"suppress_debug_info": True}, "remove LITELLM.SUPPRESS_DEBUG_INFO"),
    ({"unknown-setting": "private-fixture"}, "review the legacy [litellm] settings"),
])
def test_doctor_names_stale_settings_and_stops_before_model_capture(
    monkeypatch, cli_settings, capsys, legacy_settings, expected,
):
    cli_settings.set("LITELLM", legacy_settings)
    build = Mock(side_effect=AssertionError("Stale config must stop before capture"))
    monkeypatch.setattr(AgentAIHandler, "from_settings", build)
    assert cli.run(inargs=["doctor"]) == 1
    output = capsys.readouterr().out
    assert expected in output
    assert "private-fixture" not in output
    build.assert_not_called()


def test_doctor_report_is_utf8_under_non_utf8_stdout(monkeypatch, cli_settings):
    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr("sys.stdout", stdout)
    assert cli.run(inargs=["doctor"]) == 1
    stdout.flush()
    assert b"credentials" not in raw.getvalue()
    assert "✗ credential" in raw.getvalue().decode("utf-8")
