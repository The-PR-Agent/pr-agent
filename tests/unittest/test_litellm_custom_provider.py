"""Verify the shared streaming settings boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pr_agent.algo.ai_handlers.provider_settings import capture_streaming_settings


@pytest.mark.parametrize(("raw", "expected", "warns"), (
    ([" API.OPENAI.COM ", None, "", "openai/v1"], ["api.openai.com", "openai/v1"], False),
    ((" OPENAI.AZURE.COM ",), ["openai.azure.com"], False),
    ([], [], False), ("api.openai.com", [], True), (None, [], False),
))
def test_streaming_config_captures_provider_and_fragments(raw, expected, warns):
    settings = SimpleNamespace(ai=SimpleNamespace(
        force_streaming_custom_llm_provider=" OpenAI ", force_streaming_api_base_substrings=raw,
    ))
    warning = Mock()
    assert capture_streaming_settings(lambda: settings, warn=warning) == ("openai", expected)
    assert warning.called is warns
