from types import SimpleNamespace

import pytest

import pr_agent.algo.ai_handlers.litellm_helpers as helpers
from pr_agent.algo.ai_handlers.agent_ai_handler import _capture_service_tier


@pytest.mark.parametrize(("value", "options", "reason"), (
    ('{"chat_template_kwargs": {"enable_thinking":false}}', {"chat_template_kwargs": {"enable_thinking": False}}, None),
    ('{"thinking_token_budget": 4000}', {"thinking_token_budget": 4000}, None),
    ('{"service_tier": "flex", "processing_mode": "fast"}', {"service_tier": "flex", "processing_mode": "fast"}, None),
    ('{"chat_template_kwargs": {}, "api_base": "http://x"}', None, "unsupported keys"),
    ('{"service_tier": "flex", "processing_mode": "fast"}', None, "cannot override existing parameters: service_tier"),
    ('["service_tier"]', None, "must be a JSON object"),
    ("{invalid}", None, "invalid JSON"),
))
def test_extra_body_options_preserve_or_merge_request(monkeypatch, value, options, reason):
    settings = SimpleNamespace(litellm=SimpleNamespace(extra_body=value))
    monkeypatch.setattr(helpers, "get_settings", lambda: settings)
    if reason is not None:
        kwargs = {"service_tier": "priority"}
        with pytest.raises(ValueError, match=reason):
            helpers._process_litellm_extra_body(kwargs)
        assert kwargs == {"service_tier": "priority"}
    else:
        kwargs = {"extra_body": {"provider": {"only": ["a"]}}}
        assert helpers._process_litellm_extra_body(kwargs) is kwargs
        assert kwargs == {"extra_body": {"provider": {"only": ["a"]}}, **options}
        with pytest.raises(ValueError, match="EXTRA_BODY"):
            _capture_service_tier(value)
