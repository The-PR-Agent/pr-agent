from types import SimpleNamespace

import pytest

import pr_agent.algo.ai_handlers.litellm_helpers as helpers


def _configure(monkeypatch, value):
    settings = SimpleNamespace(litellm=SimpleNamespace(extra_body=value))
    monkeypatch.setattr(helpers, "get_settings", lambda: settings)


@pytest.mark.parametrize(("value", "options"), (
    ('{"chat_template_kwargs": {"enable_thinking": false}}', {"chat_template_kwargs": {"enable_thinking": False}}),
    ('{"thinking_token_budget": 4000}', {"thinking_token_budget": 4000}),
    ('{"service_tier": "flex", "processing_mode": "fast"}', {"service_tier": "flex", "processing_mode": "fast"}),
))
def test_extra_body_options_are_merged_in_place(monkeypatch, value, options):
    _configure(monkeypatch, value)
    kwargs = {"extra_body": {"provider": {"only": ["a"]}}}
    assert helpers._process_litellm_extra_body(kwargs) is kwargs
    assert kwargs == {"extra_body": {"provider": {"only": ["a"]}}, **options}


@pytest.mark.parametrize(("value", "reason"), (
    ('{"chat_template_kwargs": {}, "api_base": "http://x"}', "unsupported keys"),
    ('{"service_tier": "flex", "processing_mode": "fast"}', "cannot override existing parameters: service_tier"),
    ('["service_tier"]', "must be a JSON object"), ("{invalid}", "invalid JSON"),
))
def test_invalid_extra_body_preserves_request(monkeypatch, value, reason):
    _configure(monkeypatch, value)
    kwargs = {"service_tier": "priority"}
    with pytest.raises(ValueError, match=reason):
        helpers._process_litellm_extra_body(kwargs)
    assert kwargs == {"service_tier": "priority"}
