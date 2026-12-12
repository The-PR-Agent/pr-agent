"""LITELLM.CACHE_CONTROL_INJECTION_POINTS pass-through for Anthropic prompt caching (PR #2405).

Covers the config-boundary handling that Qodo flagged: native TOML arrays, JSON-string
fallback, and deterministic config errors that must surface (not be retried or wrapped).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
import tenacity

import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_handler


class FakeBox:
    def __init__(self, values=None, **attrs):
        self._values = values or {}
        for key, value in attrs.items():
            setattr(self, key, value)

    def get(self, key, default=None):
        return self._values.get(key, default)


class FakeSettings:
    def __init__(self, config_values=None, settings_values=None):
        self.config = FakeBox(
            config_values or {},
            reasoning_effort=None,
            ai_timeout=30,
            custom_reasoning_model=False,
            max_model_tokens=32000,
            verbosity_level=0,
            model="gpt-4o",
        )
        self.litellm = FakeBox()
        self._settings_values = settings_values or {}

    def get(self, key, default=None):
        return self._settings_values.get(key, default)


def _mock_response():
    mock = MagicMock()
    response = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    mock.__getitem__.side_effect = response.__getitem__
    mock.dict.return_value = response
    return mock


def _settings(value):
    return lambda: FakeSettings(settings_values={"LITELLM.CACHE_CONTROL_INJECTION_POINTS": value})


@pytest.fixture
def model_call(monkeypatch):
    completion = AsyncMock(return_value=_mock_response())
    monkeypatch.setattr(litellm_handler, "acompletion", completion)
    return completion


_POINTS = [{"location": "message", "role": "system"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "model", "expected"), (
    (_POINTS, "claude-sonnet-5", _POINTS),
    ('[{"location": "message", "role": "system"}]', "claude-sonnet-5", _POINTS),
    *((value, "claude-sonnet-5", None) for value in (None, [], "")),
    (_POINTS, "gpt-4o", None),
))
async def test_cache_injection_points_forwarding(monkeypatch, model_call, value, model, expected):
    monkeypatch.setattr(litellm_handler, "get_settings", _settings(value))
    await litellm_handler.LiteLLMAIHandler().chat_completion(model=model, system="sys", user="usr")
    kwargs = model_call.call_args.kwargs
    if expected is None:
        assert "cache_control_injection_points" not in kwargs
    else:
        assert kwargs["cache_control_injection_points"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "message"), (
    ("{not valid json", "CACHE_CONTROL_INJECTION_POINTS"),
    *((value, "must be a JSON/TOML array") for value in ({"location": "message"}, 42, {}, 0, False)),
))
async def test_invalid_cache_injection_points_are_not_retried(monkeypatch, model_call, value, message):
    monkeypatch.setattr(litellm_handler, "get_settings", _settings(value))
    with pytest.raises(ValueError, match=message) as exc_info:
        await litellm_handler.LiteLLMAIHandler().chat_completion(model="claude-sonnet-5", system="sys", user="usr")
    assert not isinstance(exc_info.value, (openai.APIError, tenacity.RetryError))
    model_call.assert_not_called()


# A Bedrock application inference profile ARN carries no model name, so the thinking overrides
# tell PR-Agent to treat it as Claude for the prompt-caching pass-through (issue #3836).
_PROFILE_ARN = "bedrock/converse/arn:aws:bedrock:eu-central-1:123456789012:application-inference-profile/abc"


def _arn_settings(points, config_values=None):
    return lambda: FakeSettings(
        config_values=config_values or {},
        settings_values={
            "LITELLM.CACHE_CONTROL_INJECTION_POINTS": points,
            "aws.AWS_ACCESS_KEY_ID": "test-access-key",
            "aws.AWS_SECRET_ACCESS_KEY": "test-secret-key",
            "aws.AWS_REGION_NAME": "eu-central-1",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("config_values", "forwards"), (
    ({"claude_adaptive_thinking_models_override": [_PROFILE_ARN]}, True),
    ({"claude_extended_thinking_models_override": [_PROFILE_ARN]}, True),
    ({"claude_adaptive_thinking_models_override": []}, False),
))
async def test_arn_in_thinking_override_controls_cache_injection(monkeypatch, model_call, config_values, forwards):
    monkeypatch.setattr(litellm_handler, "get_settings", _arn_settings(_POINTS, config_values))
    monkeypatch.setattr(litellm_handler.litellm.utils, "supports_prompt_caching", lambda model: False)
    await litellm_handler.LiteLLMAIHandler().chat_completion(model=_PROFILE_ARN, system="sys", user="usr")
    kwargs = model_call.call_args.kwargs
    if forwards:
        assert kwargs["cache_control_injection_points"] == _POINTS
    else:
        assert "cache_control_injection_points" not in kwargs


def _warn_settings(points=None):
    return lambda: FakeSettings(
        settings_values={
            "LITELLM.CACHE_CONTROL_INJECTION_POINTS": points or [{"location": "message", "role": "system"}]
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "reason"), (
    ("claude-sonnet-5", "does not support prompt caching"),
    ("gpt-4o", "does not route to an Anthropic Claude model"),
))
async def test_warns_once_when_prompt_caching_cannot_apply(monkeypatch, model_call, model, reason):
    mock_logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: mock_logger)
    monkeypatch.setattr(litellm_handler, "_ANTHROPIC_CACHE_WARNING_LOG", set())
    monkeypatch.setattr(litellm_handler, "get_settings", _warn_settings())
    if model == "claude-sonnet-5":
        monkeypatch.setattr(litellm_handler.litellm.utils, "supports_prompt_caching", lambda model: False)
    handler = litellm_handler.LiteLLMAIHandler()
    for _ in range(2):
        await handler.chat_completion(model=model, system="sys", user="usr")
    assert model_call.call_count == 2
    warning_texts = [call.args[0] for call in mock_logger.warning.call_args_list]
    assert len([text for text in warning_texts if reason in text]) == 1
    if model == "claude-sonnet-5":
        assert model in warning_texts[0]
    else:
        assert "cache_control_injection_points" not in model_call.call_args.kwargs


def test_anthropic_routed_alias_without_metadata_is_silent(monkeypatch):
    # A provider-aliased Claude deployment (e.g. anthropic/my-deployment) may be absent from
    # litellm's cost map: best-effort metadata lookups must not emit a false warning.
    mock_logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: mock_logger)
    monkeypatch.setattr(litellm_handler, "_ANTHROPIC_CACHE_WARNING_LOG", set())
    monkeypatch.setattr(
        litellm_handler.litellm.utils, "supports_prompt_caching", MagicMock(side_effect=RuntimeError("no model"))
    )

    handler = litellm_handler.LiteLLMAIHandler()
    handler._warn_prompt_cache_conditions(
        "my-claude-gateway", "sys", "usr", [{"location": "message", "role": "system"}], request_provider="anthropic"
    )

    assert mock_logger.warning.call_count == 0


def test_openrouter_claude_route_skips_route_warning(monkeypatch):
    # LiteLLM writes cache_control into the OpenRouter payload for Claude models too,
    # so this route must not get the non-Anthropic warning.
    mock_logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: mock_logger)
    monkeypatch.setattr(litellm_handler, "_ANTHROPIC_CACHE_WARNING_LOG", set())

    handler = litellm_handler.LiteLLMAIHandler()
    handler._warn_prompt_cache_conditions(
        "openrouter/anthropic/claude-3.5-sonnet",
        "sys",
        "usr",
        [{"location": "message", "role": "system"}],
        request_provider="openrouter",
    )

    warning_texts = [call.args[0] for call in mock_logger.warning.call_args_list]
    assert not [text for text in warning_texts if "does not route to an Anthropic Claude model" in text]


@pytest.mark.asyncio
async def test_warns_when_cached_prefix_below_model_minimum(monkeypatch):
    mock_logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: mock_logger)
    monkeypatch.setattr(litellm_handler, "_ANTHROPIC_CACHE_WARNING_LOG", set())
    monkeypatch.setattr(litellm_handler, "get_settings", _warn_settings())
    monkeypatch.setattr(litellm_handler.litellm.utils, "supports_prompt_caching", lambda model: True)
    monkeypatch.setattr(litellm_handler.litellm, "get_model_info", lambda model: {"prompt_cache_min_tokens": 4096})
    monkeypatch.setattr(
        litellm_handler.LiteLLMAIHandler,
        "_estimate_cached_prefix_tokens",
        staticmethod(lambda system, user, points: 120),
    )

    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        handler = litellm_handler.LiteLLMAIHandler()
        await handler.chat_completion(model="claude-sonnet-5", system="sys", user="usr")

    assert mock_call.call_count == 1
    warning_texts = [call.args[0] for call in mock_logger.warning.call_args_list]
    assert len([text for text in warning_texts if "below the model's 4096 token minimum" in text]) == 1


@pytest.mark.asyncio
async def test_no_warning_when_support_and_prefix_match(monkeypatch):
    mock_logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: mock_logger)
    monkeypatch.setattr(litellm_handler, "_ANTHROPIC_CACHE_WARNING_LOG", set())
    monkeypatch.setattr(litellm_handler, "get_settings", _warn_settings())
    monkeypatch.setattr(litellm_handler.litellm.utils, "supports_prompt_caching", lambda model: True)
    monkeypatch.setattr(litellm_handler.litellm, "get_model_info", lambda model: {"prompt_cache_min_tokens": 1024})
    monkeypatch.setattr(
        litellm_handler.LiteLLMAIHandler,
        "_estimate_cached_prefix_tokens",
        staticmethod(lambda system, user, points: 2000),
    )

    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        handler = litellm_handler.LiteLLMAIHandler()
        await handler.chat_completion(model="claude-sonnet-5", system="sys", user="usr")

    assert mock_logger.warning.call_count == 0


@pytest.mark.asyncio
async def test_no_warning_without_cache_metadata_but_call_proceeds(monkeypatch):
    # A metadata lookup failure must be silent, not an error: the warning is best effort.
    mock_logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: mock_logger)
    monkeypatch.setattr(litellm_handler, "_ANTHROPIC_CACHE_WARNING_LOG", set())
    monkeypatch.setattr(litellm_handler, "get_settings", _warn_settings())
    monkeypatch.setattr(
        litellm_handler.litellm.utils, "supports_prompt_caching", MagicMock(side_effect=RuntimeError("no model"))
    )

    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        handler = litellm_handler.LiteLLMAIHandler()
        await handler.chat_completion(model="claude-sonnet-5", system="sys", user="usr")

    assert mock_call.call_count == 1
    assert mock_logger.warning.call_count == 0


def test_estimate_counts_prompt_prefix_up_to_targeted_message(monkeypatch):
    encoded = []

    class _FakeEncoder:
        @staticmethod
        def encode(text, **kwargs):
            encoded.append(text)
            return [1] * ((len(text) if text else 0) // 2 + 1)

    monkeypatch.setattr(
        "pr_agent.algo.token_handler.TokenEncoder.get_token_encoder",
        staticmethod(lambda model: _FakeEncoder()),
    )

    handler = litellm_handler.LiteLLMAIHandler()
    system_only = handler._estimate_cached_prefix_tokens(
        "pineapple", "banana", [{"location": "message", "role": "system"}]
    )
    assert encoded == ["pineapple"]
    user_only = handler._estimate_cached_prefix_tokens("pineapple", "banana", [{"location": "message", "role": "user"}])
    assert encoded == ["pineapple", "pineapple", "banana"]

    # Caching the user message also caches the system message that precedes it, so its
    # estimate must be strictly larger than the system-only one.
    assert system_only == len("pineapple") // 2 + 1 + 32
    assert user_only == len("pineapple") // 2 + 1 + len("banana") // 2 + 1 + 48
    assert user_only > system_only


def test_estimate_is_zero_without_targeted_role(monkeypatch):
    handler = litellm_handler.LiteLLMAIHandler()
    assert handler._estimate_cached_prefix_tokens("pineapple", "banana", [{"location": "message", "role": "none"}]) == 0
    assert handler._estimate_cached_prefix_tokens("pineapple", "banana", []) == 0


# The review commands open their system prompt with an identical skills block, so the handler
# splits it into its own text block and marks it as a cache breakpoint (#4007). The blocks
# concatenate back to the original prompt.
_SKILLS_CONTROL = {"type": "ephemeral", "ttl": "1h"}


async def _run_chat_completion(monkeypatch, points, model, system, skills_context="SKILL"):
    monkeypatch.setattr(litellm_handler, "get_settings", _settings(points))
    monkeypatch.setattr(litellm_handler, "get_skills_context", lambda: skills_context)
    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        handler = litellm_handler.LiteLLMAIHandler()
        await handler.chat_completion(model=model, system=system, user="usr")
    return mock_call


@pytest.mark.parametrize(("model", "role", "control", "skills_context", "split"), (
    pytest.param("claude-sonnet-5", "system", _SKILLS_CONTROL, "SKILL", True, id="explicit-ttl"),
    pytest.param("claude-sonnet-5", "system", None, "SKILL", True, id="default-control"),
    pytest.param("gpt-4o", "system", _SKILLS_CONTROL, "SKILL", False, id="non-claude"),
    pytest.param("claude-sonnet-5", "user", None, "SKILL", False, id="no-system-point"),
    pytest.param("claude-sonnet-5", "system", _SKILLS_CONTROL, "A DIFFERENT SKILL", False, id="prefix-mismatch"),
))
@pytest.mark.asyncio
async def test_claude_system_prompt_skills_cache_split(monkeypatch, model, role, control, skills_context, split):
    point = {"location": "message", "role": role}
    if control:
        point["control"] = control
    prefix = litellm_handler.render_skills_prefix(skills_context="SKILL")
    tail = "You are PR-Reviewer, a language model"
    system = prefix + tail

    mock_call = await _run_chat_completion(monkeypatch, [point], model, system, skills_context=skills_context)

    message = next(message for message in mock_call.call_args.kwargs["messages"] if message["role"] == "system")
    expected = system
    if split:
        expected = [
            {"type": "text", "text": text, "cache_control": control or {"type": "ephemeral"}} for text in (prefix, tail)
        ]
    assert message["content"] == expected
