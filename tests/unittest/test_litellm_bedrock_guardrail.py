"""Verify configured Bedrock guardrails stay within the Converse transport."""

from unittest.mock import MagicMock

import pytest
from dynaconf import Dynaconf

from pr_agent.algo.ai_handlers import agent_ai_handler
from pr_agent.config_loader import safe_request_cycle_context
from pr_agent.config_security import REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION


def test_bedrock_section_is_host_only():
    assert REPO_OVERRIDABLE_KEYS_BY_HOST_SECTION["bedrock"] == frozenset()


def test_bedrock_mantle_refuses_configured_guardrail_before_send(monkeypatch):
    settings = Dynaconf(
        settings_files=[], config={"model": "bedrock_mantle/openai.gpt-oss-120b", "fallback_models": []},
        bedrock={"guardrail_identifier": "fixtureid", "guardrail_version": "DRAFT"},
    )
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "fixture-token")
    monkeypatch.setenv("AWS_USE_IMDS", "false")
    monkeypatch.delenv("AWS_PROFILE_NAME", raising=False)
    monkeypatch.delenv("AWS_ROLE_NAME", raising=False)
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    client = MagicMock()
    with (
        safe_request_cycle_context({"settings": settings}),
        pytest.raises(ValueError, match="Bedrock guardrails require the Converse route"),
    ):
        agent_ai_handler.AgentAIHandler.from_settings(http_client_factory=client)
    client.assert_not_called()
