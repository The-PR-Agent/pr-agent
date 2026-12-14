"""Prompt-cache option parsing and the protected skills prefix boundary."""

import json

import pytest

from pr_agent.algo.ai_handlers.provider_settings import capture_cache_control_injection_points
from pr_agent.algo.ai_handlers.request_plan import split_system_prompt_for_skills_cache

_POINTS = [{"location": "message", "role": "system", "control": {"type": "ephemeral", "ttl": "1h"}}]


@pytest.mark.parametrize(("value", "expected"), (
    (_POINTS, _POINTS), (json.dumps(_POINTS), _POINTS), (None, None), ([], None), ("", None),
))
def test_accepts_toml_and_environment_cache_points(value, expected):
    assert capture_cache_control_injection_points(value) == expected


@pytest.mark.parametrize(("value", "message"), (
    ("{not valid json", "AI.CACHE_CONTROL_INJECTION_POINTS contains invalid JSON"),
    *((value, "must be a JSON/TOML array") for value in ({"location": "message"}, 42, {}, 0, False)),
))
def test_rejects_malformed_cache_points_as_configuration_errors(value, message):
    with pytest.raises(ValueError, match=message):
        capture_cache_control_injection_points(value)


@pytest.mark.parametrize(("has_system_point", "matches_prefix", "split"), (
    (True, True, True), (True, False, False), (False, True, False),
))
def test_skills_prefix_splits_only_at_matching_system_cache_point(has_system_point, matches_prefix, split):
    prefix = "Common repository skills.\n"
    suffix = "PR-specific review instructions."
    system = prefix + suffix if matches_prefix else suffix
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "local diff"}]
    points = _POINTS if has_system_point else [{"location": "message", "role": "user"}]

    split_system_prompt_for_skills_cache(messages, points, lambda: prefix)

    expected = [
        {"type": "text", "text": prefix, "cache_control": _POINTS[0]["control"]},
        {"type": "text", "text": suffix, "cache_control": _POINTS[0]["control"]},
    ] if split else system
    assert messages == [{"role": "system", "content": expected}, {"role": "user", "content": "local diff"}]
