"""Check the native CLI's unpublished result boundary."""

from unittest.mock import MagicMock

import httpx
import pytest
from dynaconf import Dynaconf
from starlette_context import context

from pr_agent.algo.ai_handlers import agent_ai_handler
from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler
from pr_agent.cli import _cli_settings_scope
from pr_agent.config_loader import safe_request_cycle_context
from tests.unittest._sdk_llm_responses import _sdk_chat_response


@pytest.mark.parametrize(("trusted", "publish", "verbosity", "show"), (
    (True, False, 2, True), (False, False, 2, False), (True, True, 2, False), (True, False, 1, False),
))
async def test_native_unpublished_cli_result_stays_out_of_logs(monkeypatch, capsys, trusted, publish, verbosity, show):
    settings = Dynaconf(
        settings_files=[], config={"publish_output": publish, "verbosity_level": verbosity, "cli_mode": True},
    )
    settings.set("AI.TURN_OFF_MESSAGE_LOGGING", False)
    monkeypatch.setattr(agent_ai_handler, "global_settings", {"AI.TURN_OFF_MESSAGE_LOGGING": True})
    logger = MagicMock()
    monkeypatch.setattr(agent_ai_handler, "get_logger", lambda: logger)
    transport = httpx.MockTransport(lambda wire: _sdk_chat_response(wire, model="gpt-4o", content="private-response"))
    handler = AgentAIHandler(
        model="gpt-4o", base_url="https://fixture.invalid/v1", api_key="owned-key", timeout=30,
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    with safe_request_cycle_context({"settings": settings, "_pr_agent_cli_invocation": trusted}):
        assert await handler.chat_completion("gpt-4o", "private-system", "private-user") == ("private-response", "stop")

    assert ("AI response:\nprivate-response" in capsys.readouterr().out) is show
    assert all(value not in repr(logger.mock_calls) for value in ("private-system", "private-user", "private-response"))


def test_cli_settings_scope_marks_only_the_owning_invocation():
    with safe_request_cycle_context({}):
        with _cli_settings_scope():
            assert context["_pr_agent_cli_invocation"] is True
        assert "_pr_agent_cli_invocation" not in context
