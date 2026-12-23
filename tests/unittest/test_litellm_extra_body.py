import pytest

from pr_agent.algo.ai_handlers.agent_ai_handler import _capture_openai_body_options
from pr_agent.algo.ai_handlers.request_plan import merge_extra_body_options


@pytest.mark.parametrize(("value", "options", "reason"), (
    ('{"chat_template_kwargs": {"enable_thinking":false}}', {"chat_template_kwargs": {"enable_thinking": False}}, None),
    ('{"thinking_token_budget": 4000}', {"thinking_token_budget": 4000}, None),
    ('{"service_tier": "flex", "processing_mode": "fast"}', {"service_tier": "flex", "processing_mode": "fast"}, None),
    ('{"chat_template_kwargs": {}, "api_base": "http://x"}', None, "unsupported keys"),
    ('{"service_tier": "flex", "processing_mode": "fast"}', None, "cannot override existing parameters: service_tier"),
    ('["service_tier"]', None, "must be a JSON object"),
    ("{invalid}", None, "invalid JSON"),
))
def test_extra_body_options_preserve_or_merge_request(value, options, reason):
    if reason is not None:
        kwargs = {"service_tier": "priority"}
        with pytest.raises(ValueError, match=reason):
            merge_extra_body_options(kwargs, value)
        assert kwargs == {"service_tier": "priority"}
    else:
        kwargs = {"extra_body": {"provider": {"only": ["a"]}}}
        assert merge_extra_body_options(kwargs, value) is kwargs
        assert kwargs == {"extra_body": {"provider": {"only": ["a"]}}, **options}
        with pytest.raises(ValueError, match="EXTRA_BODY"):
            _capture_openai_body_options(value, gateway=False)
