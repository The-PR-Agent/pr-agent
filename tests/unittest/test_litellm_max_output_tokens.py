"""Verify native output caps before capturing a provider request."""

from unittest.mock import Mock

import pytest

from pr_agent.algo.ai_handlers.provider_settings import MIN_MAX_OUTPUT_TOKENS, configured_request_output_cap


@pytest.mark.parametrize(("value", "expected", "warns"), (
    (None, 0, False), (0, 0, False), (False, 0, False), (" 0 ", 0, False), ("", 0, False),
    (-1, 0, True), ("bad", 0, True), (1, MIN_MAX_OUTPUT_TOKENS, True),
    (4096, 4096, False), (" 8192 ", 8192, False),
))
def test_output_cap_is_coerced_with_reasoning_headroom(value, expected, warns):
    warning = Mock()
    assert configured_request_output_cap(value, warn=warning) == expected
    assert warning.called is warns
