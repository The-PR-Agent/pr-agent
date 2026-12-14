"""Verify request controls for the configured Anthropic thinking routes."""

import pytest
from dynaconf import Dynaconf

from pr_agent.algo.ai_handlers.agent_ai_handler import _capture_anthropic_controls


@pytest.mark.parametrize(("model", "adaptive", "extended", "temperature", "thinking", "output_config", "limit"), (
    ("claude-sonnet-5", False, True, None, None, None, 8192),
    ("anthropic/claude-opus-4-8", True, True, None, {"type": "adaptive"}, {"effort": "high"}, 8192),
    ("claude-opus-4-6", True, False, "caller", None, None, 8192),
    ("claude-opus-4-6", False, True, 1, {"type": "enabled", "budget_tokens": 3072}, None, 4096),
))
def test_configured_thinking_controls_follow_the_selected_model(
    model, adaptive, extended, temperature, thinking, output_config, limit,
):
    settings = Dynaconf(settings_files=[], config={
        "enable_claude_adaptive_thinking": adaptive, "enable_claude_extended_thinking": extended,
        "extended_thinking_budget_tokens": 3072, "extended_thinking_max_output_tokens": 4096,
        "reasoning_effort": "high",
    })
    assert _capture_anthropic_controls(settings, (model,), cap=8192)[model] == {
        "temperature": temperature, "thinking": thinking, "output_config": output_config, "max_tokens": limit,
    }


@pytest.mark.parametrize(("budget", "limit"), ((-1, 4096), ("2048", 4096), (4096, 2048)))
def test_configured_extended_thinking_rejects_invalid_budget(budget, limit):
    settings = Dynaconf(settings_files=[], config={
        "enable_claude_extended_thinking": True, "extended_thinking_budget_tokens": budget,
        "extended_thinking_max_output_tokens": limit,
    })
    with pytest.raises(ValueError, match="Anthropic extended thinking requires"):
        _capture_anthropic_controls(settings, ("claude-opus-4-6",), cap=8192)
