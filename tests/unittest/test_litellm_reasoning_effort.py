from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import litellm.utils as litellm_utils
import pytest
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.utils import get_optional_params

import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_handler
from pr_agent.algo import (
    GPT6_MODELS,
    GPT6_MODELS_WITHOUT_NONE_EFFORT,
    GPT6_PROVIDER_BRIDGE_MODELS,
    GPT6_SOL_TIER_MODELS,
    GPT6_XHIGH_EXTRA_BODY_MODELS,
    token_budget,
)
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.algo.utils import ReasoningEffort

ACOMPLETION_PATCH_TARGET = 'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion'


def create_mock_settings(reasoning_effort_value):
    """Create a fake settings object with configurable reasoning_effort."""
    return type('', (), {
        'config': type('', (), {
            'reasoning_effort': reasoning_effort_value,
            'ai_timeout': 120,
            'custom_reasoning_model': False,
            'max_model_tokens': 32000,
            'verbosity_level': 0,
            'get': lambda self, key, default=None: default
        })(),
        'litellm': type('', (), {
            'get': lambda self, key, default=None: default
        })(),
        'get': lambda self, key, default=None: default
    })()


def create_mock_acompletion_response():
    """Create a properly structured mock response for acompletion."""
    mock_response = MagicMock()
    mock_response.__getitem__ = lambda self, key: {
        "choices": [{"message": {"content": "test"}, "finish_reason": "stop"}]
    }[key]
    mock_response.dict.return_value = {"choices": [{"message": {"content": "test"}, "finish_reason": "stop"}]}
    return mock_response


@pytest.fixture
def mock_logger():
    """Mock logger to capture info and warning calls."""
    with patch('pr_agent.algo.ai_handlers.litellm_ai_handler.get_logger') as mock_log:
        mock_log_instance = MagicMock()
        mock_log.return_value = mock_log_instance
        yield mock_log_instance


@pytest.fixture(autouse=True)
def _pin_reasoning_support_metadata(monkeypatch):
    """Pin the reasoning-support metadata this suite keys off.

    Keep reasoning-effort cases independent of LiteLLM's bundled cost map.
    Bare o3/o4/Gemini-2.5 ids and Claude family entries are marked as
    reasoning-capable; the handler still excludes Claude from the generic
    reasoning-effort path. Grok uses GROK_REASONING_EFFORT_LEVELS, so this
    fixture leaves its entries alone. All other bundled entries stay untouched.
    """
    reasoning_models = (
        "o3-mini", "o3-mini-2025-01-31", "o3", "o3-2025-04-16",
        "o4-mini", "o4-mini-2025-04-16", "gemini-2.5-pro", "gemini-2.5-flash",
        "claude-sonnet-4-5", "claude-haiku-4-5",
    )
    for model in reasoning_models:
        monkeypatch.setitem(litellm.model_cost, model, {"supports_reasoning": True})


class TestLiteLLMReasoningEffort:
    """
    Comprehensive test suite for GPT-5 reasoning_effort configuration handling.

    Tests cover:
    - Valid reasoning_effort values for GPT-5 models
    - Invalid reasoning_effort values with warning logging
    - Model detection (GPT-5 vs non-GPT-5)
    - Model suffix handling (_thinking vs regular)
    - Default fallback logic
    - Logging behavior (info and warning messages)
    - thinking_kwargs_gpt5 structure validation
    """

    # ========== Group 1: Valid Configuration Tests ==========

    @pytest.mark.parametrize("metadata_fallback", [False, True])
    @pytest.mark.parametrize(("model", "base", "request_model", "azure_mode"), [
        ("gpt-5.6_thinking", "gpt-5.6", "openai/gpt-5.6", False),
        ("gpt-5.6_thinking-sol", "gpt-5.6-sol", "openai/gpt-5.6-sol", False),
        ("azure/gpt-5.6_thinking-terra", "gpt-5.6-terra", "azure/gpt-5.6-terra", False),
        ("gpt-5.6_thinking-luna_thinking", "gpt-5.6-luna", "openai/gpt-5.6-luna", False),
        ("openai/gpt-5.6-sol_thinking", "gpt-5.6-sol", "openai/gpt-5.6-sol", False),
        ("azure/gpt-5.6-terra_thinking", "gpt-5.6-terra", "azure/gpt-5.6-terra", False),
        ("azure/openai/gpt-5.6-luna_thinking", "gpt-5.6-luna", "azure/gpt-5.6-luna", False),
        ("openai/azure/gpt-5.6_thinking", "gpt-5.6", "openai/gpt-5.6", False),
        ("gpt-5.6_thinking", "gpt-5.6", "azure/gpt-5.6", True),
        ("openai/gpt-5.6-sol_thinking", "gpt-5.6-sol", "azure/gpt-5.6-sol", True),
    ])
    async def test_legacy_alias_token_lookup_matches_handler(
        self, monkeypatch, mock_logger, model, base, request_model, azure_mode, metadata_fallback,
    ):
        """Pin both real paths to legacy aliases and explicit expected names, including infix forms."""
        settings = create_mock_settings("medium")
        settings.config.custom_model_max_tokens = 0
        settings.config.max_model_tokens = 0
        settings.openai = type("OpenAISettings", (), {"api_type": "azure", "key": "test-key"})()
        setting_values = {"OPENAI.API_TYPE": "azure"} if azure_mode else {}
        monkeypatch.setattr(settings, "get", lambda key, default=None: setting_values.get(key, default))
        monkeypatch.setattr(token_budget, "get_settings", lambda: settings)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
        for name in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        for name in ("api_key", "openai_key", "azure_key"):
            monkeypatch.setattr(litellm, name, None)
        monkeypatch.setattr(litellm_handler.openai, "api_key", None)

        expected_limit = token_budget.MAX_TOKENS[base]
        if metadata_fallback:
            # Force the real lookup through LiteLLM without depending on future model IDs.
            monkeypatch.delitem(token_budget.MAX_TOKENS, base)
        lookups = []

        def get_model_info(lookup_model):
            lookups.append(lookup_model)
            if lookup_model == request_model:
                return {"max_input_tokens": expected_limit}
            raise ValueError("Unexpected model name")

        monkeypatch.setattr(litellm, "get_model_info", get_model_info)
        token_limit = token_budget.get_max_tokens(model)
        assert token_limit == expected_limit
        assert lookups == ([request_model] if metadata_fallback else [])

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            handler = LiteLLMAIHandler()
            await handler.chat_completion(model=model, system="system", user="user")

        completion.assert_awaited_once()
        assert completion.call_args.kwargs["model"] == request_model
        assert completion.call_args.kwargs["reasoning_effort"] == "medium"
        if metadata_fallback:
            assert lookups[0] == completion.call_args.kwargs["model"]

    @pytest.mark.asyncio
    async def test_gpt5_valid_reasoning_effort_none(self, monkeypatch, mock_logger):
        """Test GPT-5 with valid reasoning_effort='none' from config."""
        fake_settings = create_mock_settings("none")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        # Mock acompletion to capture kwargs
        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Verify the call was made with correct reasoning_effort
            assert mock_completion.called
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "none"
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]

            # Verify info log
            mock_logger.info.assert_any_call("Using reasoning_effort='none' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_valid_reasoning_effort_low(self, monkeypatch, mock_logger):
        """Test GPT-5 with valid reasoning_effort='low' from config."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "low"
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
            mock_logger.info.assert_any_call("Using reasoning_effort='low' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_valid_reasoning_effort_medium(self, monkeypatch, mock_logger):
        """Test GPT-5 with valid reasoning_effort='medium' from config."""
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_valid_reasoning_effort_high(self, monkeypatch, mock_logger):
        """Test GPT-5 with valid reasoning_effort='high' from config."""
        fake_settings = create_mock_settings("high")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "high"
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
            mock_logger.info.assert_any_call("Using reasoning_effort='high' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_valid_reasoning_effort_xhigh(self, monkeypatch, mock_logger):
        """Test GPT-5 with valid reasoning_effort='xhigh' from config."""
        fake_settings = create_mock_settings("xhigh")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5.2",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "xhigh"
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
            mock_logger.info.assert_any_call("Using reasoning_effort='xhigh' for GPT-5 model")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "model_info", "expected_effort"),
        [
            ("azure/openai/gpt-5.2_thinking", {"supports_xhigh_reasoning_effort": True}, "xhigh"),
            ("openai/azure/gpt-5.1-codex", {"supports_xhigh_reasoning_effort": False}, "high"),
            ("gpt-5.2", {}, "xhigh"),
            ("gpt-5.2", LookupError("unavailable"), "xhigh"),
        ],
    )
    async def test_gpt5_reasoning_effort_max_uses_xhigh_metadata(
        self, monkeypatch, mock_logger, model, model_info, expected_effort,
    ):
        """Clamp max according to LiteLLM's xhigh metadata without losing the fallback."""
        fake_settings = create_mock_settings("max")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        lookups = []

        def get_model_info(lookup_model):
            lookups.append(lookup_model)
            if isinstance(model_info, Exception):
                raise model_info
            return model_info

        monkeypatch.setattr(litellm, "get_model_info", get_model_info)
        with patch(
            "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
            new_callable=AsyncMock,
        ) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(model=model, system="test system", user="test user")

        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["reasoning_effort"] == expected_effort
        assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
        assert lookups == ["gpt-5.2" if "gpt-5.2" in model else "gpt-5.1-codex"]

    @pytest.mark.asyncio
    async def test_gpt5_branch_does_not_apply_the_grok_clamp(self, monkeypatch, mock_logger):
        """Guard the GPT-5/Astra path from applying the Grok reasoning-effort clamp.

        The model ID satisfies both matchers on purpose; no known shipped ID does. Routing this path
        through _resolve_reasoning_effort() would cap 'max' at grok-4.5's 'high' instead of
        converting it to 'xhigh'. Real-model tests cannot reach that overlap, so a later dedup could
        reintroduce the clamp silently.
        """
        model = "gpt-5.2/grok-4.5"
        grok_levels = LiteLLMAIHandler._grok_reasoning_levels_for(model)
        assert LiteLLMAIHandler._is_gpt5_model(model)
        assert grok_levels and "xhigh" not in grok_levels
        fake_settings = create_mock_settings("max")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_model_info", lambda lookup_model: {})
        with patch(
            "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
            new_callable=AsyncMock,
        ) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(model=model, system="test system", user="test user")

        assert mock_completion.call_args[1]["reasoning_effort"] == "xhigh"

    @pytest.mark.asyncio
    async def test_gpt5_valid_reasoning_effort_minimal(self, monkeypatch, mock_logger):
        """Test GPT-5 with valid reasoning_effort='minimal' from config."""
        fake_settings = create_mock_settings("minimal")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "minimal"
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
            mock_logger.info.assert_any_call("Using reasoning_effort='minimal' for GPT-5 model")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "lookup_model", "model_info", "expected_effort"),
        [
            ("openai/azure/gpt-5.2_thinking", "gpt-5.2", {"supports_minimal_reasoning_effort": False}, "low"),
            ("gpt-5.4", "gpt-5.4", {"supports_minimal_reasoning_effort": False}, "low"),
            ("gpt-5.2", "gpt-5.2", {"supports_minimal_reasoning_effort": True}, "minimal"),
            ("gpt-5.2", "gpt-5.2", {}, "minimal"),
            ("gpt-5.2", "gpt-5.2", LookupError("unavailable"), "minimal"),
        ],
    )
    async def test_gpt5_reasoning_effort_minimal_uses_minimal_metadata(
        self, monkeypatch, mock_logger, model, lookup_model, model_info, expected_effort,
    ):
        """Clamp minimal to low when the model map rejects it, else keep it."""
        fake_settings = create_mock_settings("minimal")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        lookups = []

        def get_model_info(lookup):
            lookups.append(lookup)
            if isinstance(model_info, Exception):
                raise model_info
            return model_info

        monkeypatch.setattr(litellm, "get_model_info", get_model_info)
        with patch(
            "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
            new_callable=AsyncMock,
        ) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(model=model, system="test system", user="test user")

        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["reasoning_effort"] == expected_effort
        assert "reasoning_effort" in call_kwargs["allowed_openai_params"]
        assert lookups == [lookup_model]

    # ========== Group 2: Invalid Configuration Tests ==========

    @pytest.mark.asyncio
    async def test_gpt5_invalid_reasoning_effort_with_warning(self, monkeypatch, mock_logger):
        """Test GPT-5 with invalid reasoning_effort logs warning and uses default."""
        fake_settings = create_mock_settings("extreme")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Should default to 'medium'
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"

            # Verify warning logged
            mock_logger.warning.assert_called_once()
            warning_call = mock_logger.warning.call_args[0][0]
            assert "Invalid reasoning_effort 'extreme' in config" in warning_call
            assert "Valid values:" in warning_call

            # Verify info log
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_invalid_reasoning_effort_thinking_model(self, monkeypatch, mock_logger):
        """Test GPT-5 _thinking model with invalid reasoning_effort defaults to 'medium'."""
        fake_settings = create_mock_settings("invalid_value")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07_thinking",
                system="test system",
                user="test user"
            )

            # Should default to 'medium' (no special handling for _thinking models)
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"

            # Verify warning logged
            mock_logger.warning.assert_called_once()

            # Verify info log
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_none_config_defaults_to_medium(self, monkeypatch, mock_logger):
        """Test GPT-5 with None config defaults to 'medium' without warning."""
        fake_settings = create_mock_settings(None)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Should default to 'medium'
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"

            # No warning should be logged
            mock_logger.warning.assert_not_called()

            # Info log should show effort
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_none_config_thinking_model_defaults_to_medium(self, monkeypatch, mock_logger):
        """Test GPT-5 _thinking model with None config defaults to 'medium' without warning."""
        fake_settings = create_mock_settings(None)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07_thinking",
                system="test system",
                user="test user"
            )

            # Should default to 'medium' (no special handling for _thinking models)
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"

            # No warning should be logged
            mock_logger.warning.assert_not_called()

            # Info log
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    # ========== Group 3: Model Detection Tests ==========

    @pytest.mark.asyncio
    async def test_gpt5_model_detection_various_versions(self, monkeypatch, mock_logger):
        """Test various GPT-5 model version strings trigger the reasoning_effort logic."""
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        gpt5_models = [
            "gpt-5-2025-08-07",
            "gpt-5.1",
            "gpt-5.4",
            "gpt-5.4-nano",
            "gpt-5.4-nano-2026-03-17",
            "gpt-5.4-mini",
            "gpt-5.4-mini-2026-03-17",
            "gpt-5.4-2026-03-05",
            "gpt-5.5",
            "gpt-5.5-2026-04-23",
            "gpt-5.6",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-5-turbo",
            "gpt-5.1-codex",
            "gpt-5.3-codex",
        ]

        for model in gpt5_models:
            with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(
                    model=model,
                    system="test system",
                    user="test user"
                )

                # All should trigger GPT-5 logic
                call_kwargs = mock_completion.call_args[1]
                assert call_kwargs["reasoning_effort"] == "medium"
                assert "reasoning_effort" in call_kwargs["allowed_openai_params"]

    @pytest.mark.asyncio
    async def test_non_gpt5_model_no_thinking_kwargs(self, monkeypatch, mock_logger):
        """Test non-GPT-5 models do not trigger reasoning_effort logic."""
        fake_settings = create_mock_settings("high")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        non_gpt5_models = ["gpt-4o", "gpt-4-turbo", "claude-3-5-sonnet"]

        for model in non_gpt5_models:
            with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(
                    model=model,
                    system="test system",
                    user="test user"
                )

                # Should not have reasoning_effort in kwargs
                call_kwargs = mock_completion.call_args[1]
                assert "reasoning_effort" not in call_kwargs

    @pytest.mark.asyncio
    async def test_gpt5_suffix_removal(self, monkeypatch, mock_logger):
        """Test that _thinking suffix is properly removed from model name."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5_thinking",
                system="test system",
                user="test user"
            )

            # Model should be transformed to openai/gpt-5
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["model"] == "openai/gpt-5"

    # ========== Group 4: Model Suffix Handling Tests ==========

    @pytest.mark.asyncio
    async def test_gpt5_thinking_suffix_default_medium(self, monkeypatch, mock_logger):
        """Test _thinking suffix models default to 'medium' when config is None."""
        fake_settings = create_mock_settings(None)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07_thinking",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_regular_suffix_default_medium(self, monkeypatch, mock_logger):
        """Test regular GPT-5 models default to 'medium' when config is None."""
        fake_settings = create_mock_settings(None)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_thinking_suffix_config_overrides_default(self, monkeypatch, mock_logger):
        """Test that config overrides the default for _thinking models."""
        fake_settings = create_mock_settings("high")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07_thinking",
                system="test system",
                user="test user"
            )

            # Should use 'high' from config, not 'medium' default
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "high"
            mock_logger.info.assert_any_call("Using reasoning_effort='high' for GPT-5 model")

    # ========== Group 5: Logging Behavior Tests ==========

    @pytest.mark.asyncio
    async def test_gpt5_info_logging_configured_value(self, monkeypatch, mock_logger):
        """Test info log when using configured value."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Verify log
            mock_logger.info.assert_any_call("Using reasoning_effort='low' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_info_logging_default_value(self, monkeypatch, mock_logger):
        """Test info log when using default value."""
        fake_settings = create_mock_settings(None)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Verify log
            mock_logger.info.assert_any_call("Using reasoning_effort='medium' for GPT-5 model")

    @pytest.mark.asyncio
    async def test_gpt5_warning_only_for_invalid_non_none(self, monkeypatch, mock_logger):
        """Test warning logged only for invalid non-None values."""
        # Test None - should not warn
        fake_settings = create_mock_settings(None)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # No warning for None
            mock_logger.warning.assert_not_called()

        # Reset mock
        mock_logger.reset_mock()

        # Test invalid string - should warn
        fake_settings = create_mock_settings("ultra")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Warning should be logged for invalid value
            mock_logger.warning.assert_called_once()

    # ========== Group 6: Structure Validation Tests ==========

    @pytest.mark.asyncio
    async def test_thinking_kwargs_gpt5_structure(self, monkeypatch, mock_logger):
        """Test that thinking_kwargs_gpt5 has correct structure."""
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]

            # Verify structure
            assert "reasoning_effort" in call_kwargs
            assert call_kwargs["reasoning_effort"] == "medium"
            assert "allowed_openai_params" in call_kwargs
            assert isinstance(call_kwargs["allowed_openai_params"], list)
            assert "reasoning_effort" in call_kwargs["allowed_openai_params"]

    @pytest.mark.asyncio
    async def test_thinking_kwargs_not_created_for_non_gpt5(self, monkeypatch, mock_logger):
        """Test that thinking_kwargs_gpt5 is not created for non-GPT-5 models."""
        fake_settings = create_mock_settings("high")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-4o",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]

            # Should not have reasoning_effort keys
            assert "reasoning_effort" not in call_kwargs
            assert (
                call_kwargs.get("allowed_openai_params") is None
                or "reasoning_effort" not in call_kwargs.get("allowed_openai_params", [])
            )

    # ========== Group 7: Edge Cases ==========

    @pytest.mark.asyncio
    async def test_empty_string_reasoning_effort(self, monkeypatch, mock_logger):
        """Test empty string reasoning_effort is treated as invalid."""
        fake_settings = create_mock_settings("")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Should default to 'medium' and log warning
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            mock_logger.warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_case_sensitive_reasoning_effort(self, monkeypatch, mock_logger):
        """Test that reasoning_effort validation is case-sensitive."""
        fake_settings = create_mock_settings("LOW")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Should treat uppercase as invalid and default to 'medium'
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            mock_logger.warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_whitespace_reasoning_effort(self, monkeypatch, mock_logger):
        """Test that reasoning_effort with whitespace is treated as invalid."""
        fake_settings = create_mock_settings(" low ")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5-2025-08-07",
                system="test system",
                user="test user"
            )

            # Should treat value with whitespace as invalid
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            mock_logger.warning.assert_called_once()

    @pytest.mark.asyncio
    async def test_gpt5_prefix_match_only(self, monkeypatch, mock_logger):
        """Test that model.startswith('gpt-5') matching behavior.

        Note: The current logic uses startswith('gpt-5'), which means
        models like 'gpt-50' will also match (since 'gpt-50'.startswith('gpt-5') is True).
        This test documents the current behavior.
        """
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)

        # Test gpt-50 (will match due to startswith logic)
        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-50",
                system="test system",
                user="test user"
            )

            # Due to startswith('gpt-5'), gpt-50 will match and have reasoning_effort
            call_kwargs = mock_completion.call_args[1]
            assert "reasoning_effort" in call_kwargs

        # Reset mock
        mock_logger.reset_mock()

        # Test gpt-5 (should match)
        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="gpt-5",
                system="test system",
                user="test user"
            )

            # Should have reasoning_effort
            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"

    # ========== Group 8: Provider Prefix Handling ==========

    @pytest.mark.asyncio
    async def test_gpt5_with_openai_prefix_triggers_reasoning_effort(self, monkeypatch, mock_logger):
        """Regression: model="openai/gpt-5*" must enter the GPT-5 reasoning_effort path.

        Before the fix, startswith('gpt-5') was False for prefixed names, so the handler
        sent temperature=0.2 to litellm and the request failed with UnsupportedParamsError
        for gpt-5 codex models.
        """
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        # Isolate from runner env: LiteLLMAIHandler.__init__ branches on these vars.
        for _var in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(_var, raising=False)

        prefixed_models = [
            "openai/gpt-5",
            "openai/gpt-5.1-codex",
            "openai/gpt-5.1-codex-max",
            "openai/gpt-5.4-mini",
        ]

        for model in prefixed_models:
            with patch(
                'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion',
                new_callable=AsyncMock,
            ) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(
                    model=model,
                    system="test system",
                    user="test user"
                )

                call_kwargs = mock_completion.call_args[1]
                # GPT-5 path must trigger and drop temperature in favor of reasoning_effort
                assert call_kwargs["reasoning_effort"] == "medium", f"failed for {model}"
                assert "reasoning_effort" in call_kwargs["allowed_openai_params"], f"failed for {model}"
                assert "temperature" not in call_kwargs, f"temperature leaked for {model}"
                # Model name passed to litellm must keep the openai/ prefix exactly once
                assert call_kwargs["model"] == model, f"model double-prefixed: {call_kwargs['model']}"

    @pytest.mark.asyncio
    async def test_gpt5_with_openai_prefix_strips_thinking_suffix(self, monkeypatch, mock_logger):
        """Prefixed _thinking models must have the suffix removed without double-prefixing."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        # Isolate from runner env: LiteLLMAIHandler.__init__ branches on these vars.
        for _var in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(_var, raising=False)

        with patch(
            'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion',
            new_callable=AsyncMock,
        ) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(
                model="openai/gpt-5_thinking",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["model"] == "openai/gpt-5"
            assert call_kwargs["reasoning_effort"] == "low"

    @pytest.mark.asyncio
    async def test_gpt5_with_explicit_azure_prefix_preserves_routing(self, monkeypatch, mock_logger):
        """Explicit `azure/` prefix in user config must be preserved (not silently rewritten to openai/)."""
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        # Isolate from runner env: LiteLLMAIHandler.__init__ branches on these vars.
        for _var in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(_var, raising=False)

        with patch(
            'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion',
            new_callable=AsyncMock,
        ) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            # self.azure is False by default (no Azure AD creds in test env)
            await handler.chat_completion(
                model="azure/gpt-5.1-codex-max",
                system="test system",
                user="test user"
            )

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == "medium"
            assert "temperature" not in call_kwargs
            # Provider prefix from user config must be preserved verbatim
            assert call_kwargs["model"] == "azure/gpt-5.1-codex-max"

    @pytest.mark.asyncio
    async def test_gpt5_in_azure_mode_does_not_stack_prefixes(self, monkeypatch, mock_logger):
        """Azure mode must produce exactly one `azure/` prefix, even if user config also has a prefix."""
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        # Isolate from runner env: LiteLLMAIHandler.__init__ branches on these vars.
        for _var in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(_var, raising=False)

        # Cases: bare name, openai/-prefixed config, azure/-prefixed config — all in azure mode
        cases = [
            ("gpt-5.1-codex", "azure/gpt-5.1-codex"),
            ("openai/gpt-5.1-codex", "azure/gpt-5.1-codex"),
            ("azure/gpt-5.1-codex", "azure/gpt-5.1-codex"),
        ]

        for input_model, expected in cases:
            with patch(
                'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion',
                new_callable=AsyncMock,
            ) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                handler.azure = True  # simulate Azure-mode handler
                await handler.chat_completion(
                    model=input_model,
                    system="test system",
                    user="test user"
                )

                call_kwargs = mock_completion.call_args[1]
                # GPT-5 path must trigger
                assert call_kwargs["reasoning_effort"] == "medium", f"failed for {input_model}"
                assert "temperature" not in call_kwargs, f"temperature leaked for {input_model}"
                # Exactly one azure/ prefix, no stacked/duplicated provider segments
                assert call_kwargs["model"] == expected, (
                    f"wrong routing for {input_model}: got {call_kwargs['model']}, expected {expected}"
                )


class TestLiteLLMReasoningEffortGPT6:
    @staticmethod
    def _isolate_env(monkeypatch):
        for name in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY",
                     "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENROUTER_API_BASE",
                     "OPENROUTER_API_KEY", "OR_API_KEY", "AZURE_API_BASE",
                     "AZURE_OPENAI_ENDPOINT", "AZURE_AI_API_BASE"):
            monkeypatch.delenv(name, raising=False)

    @pytest.mark.parametrize("provider, effort, in_extra_body", [
        ("openai", "none", False),
        ("openai", "xhigh", False),
        ("openai", "max", False),
        ("azure", "none", True),
        ("azure", "xhigh", False),
    ])
    def test_litellm_forwards_terra_native_parameters(self, monkeypatch, provider, effort, in_extra_body):
        """Pin LiteLLM's native parameter forwarding independently of PR-Agent model registration."""
        monkeypatch.setattr(litellm, "drop_params", False)
        reasoning = (
            {"extra_body": {"reasoning_effort": effort}} if in_extra_body
            else {"reasoning_effort": effort}
        )
        params = get_optional_params(
            model="gpt-6.1-terra", custom_llm_provider=provider, max_completion_tokens=4096, **reasoning,
        )
        assert params["max_completion_tokens"] == 4096
        assert "max_tokens" not in params
        assert "temperature" not in params
        assert "max_tokens" not in params.get("extra_body", {})
        assert "temperature" not in params.get("extra_body", {})
        if in_extra_body:
            assert params["extra_body"]["reasoning_effort"] == effort
            assert "reasoning_effort" not in params
        else:
            assert params["reasoning_effort"] == effort
            assert "reasoning_effort" not in params.get("extra_body", {})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model, provider, exact, base, expected", [
        ("gpt-6.1-terra", "openai_like", None, False, None),
        ("gpt-6.1-terra_thinking", "", None, True, "effort"),
        ("openai_like/gpt-6.1-terra", "openai_like", False, True, None),
        ("openai_like/gpt-6.1-terra_thinking", "openai_like", None, True, None),
        ("openai_like/gpt-6.1-terra_thinking", "openai_like", False, True, None),
        ("openai_like/gpt-6.1-terra_thinking", "openai_like", True, False, "effort"),
        ("openrouter/openai/gpt-6.1-terra_thinking:nitro", "openrouter", None, True, "body"),
        ("openrouter/openai/gpt-6.1-terra_thinking:floor", "openrouter", False, True, None),
        ("openrouter/openai/gpt-6.1-terra_thinking:floor", "openrouter", True, False, "body"),
    ])
    async def test_gpt61_terra_custom_reasoning_uses_exact_metadata(
        self, monkeypatch, model, provider, exact, base, expected,
    ):
        settings = create_mock_settings("medium")
        monkeypatch.setattr(settings.litellm, "custom_llm_provider", provider, raising=False)
        if provider == "openrouter":
            settings.get = lambda key, default=None: {
                "OPENROUTER.API_BASE": "https://gateway.example.com/v1", "OPENROUTER.KEY": "router-key",
            }.get(key, default)
        elif not provider:
            settings.get = lambda key, default=None: (
                "https://gateway.example.com/v1" if key == "OPENAI.API_BASE" else default
            )
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
        monkeypatch.setitem(litellm.model_cost, "gpt-6.1-terra", {"supports_reasoning": True})
        if provider == "openrouter":
            base_alias = model.rsplit(":", 1)[0]
        elif not provider:
            base_alias = "openai/gpt-6.1-terra_thinking"
        else:
            base_alias = "openai_like/gpt-6.1-terra"
        monkeypatch.setitem(litellm.model_cost, base_alias, {"supports_reasoning": base})
        if exact is None:
            if model != "gpt-6.1-terra":
                monkeypatch.delitem(litellm.model_cost, model, raising=False)
        else:
            monkeypatch.setitem(litellm.model_cost, model, {"supports_reasoning": exact})
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(model=model, system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["model"] == model
        assert kwargs.get("reasoning_effort") == ("medium" if expected == "effort" else None)
        assert (kwargs.get("extra_body") or {}).get("reasoning") == (
            {"effort": "medium"} if expected == "body" else None
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("deployment_support, generic_support, unqualified_entry", [
        (False, True, None),
        (True, False, None),
        (True, False, {"input_cost_per_token": 0.0}),
        (False, True, {"supports_reasoning": True}),
        (True, False, {"supports_reasoning": False}),
    ])
    async def test_gpt61_terra_gateway_uses_deployment_metadata(
        self, monkeypatch, deployment_support, generic_support, unqualified_entry,
    ):
        settings = create_mock_settings("medium")
        monkeypatch.setattr(settings.litellm, "custom_llm_provider", "openai_like", raising=False)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
        model = "team-a/gpt-6.1-terra_thinking"
        if unqualified_entry is None:
            monkeypatch.delitem(litellm.model_cost, model, raising=False)
        else:
            monkeypatch.setitem(litellm.model_cost, model, unqualified_entry)
        monkeypatch.setitem(litellm.model_cost, f"openai_like/{model}", {
            "supports_reasoning": deployment_support,
        })
        monkeypatch.setitem(litellm.model_cost, "openai_like/gpt-6.1-terra_thinking", {
            "supports_reasoning": generic_support,
        })
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(model=model, system="system", user="user")

        assert completion.call_args.kwargs.get("reasoning_effort") == (
            "medium" if deployment_support else None
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [
        "gpt-6.1-terra_thinking", "openai/gpt-6.1-terra_thinking",
        "aiohttp_openai/gpt-6.1-terra_thinking",
    ])
    async def test_gpt61_terra_custom_openai_gateway_preserves_alias_and_parameters(self, monkeypatch, model):
        settings = create_mock_settings("medium")
        settings.get = lambda key, default=None: (
            "https://gateway.example.com/v1" if key == "OPENAI.API_BASE" else default
        )
        settings.config.get = lambda key, default=None: 4096 if key == "max_output_tokens" else default
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(model=model, system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["model"] == model
        assert kwargs["max_tokens"] == 4096
        assert "max_completion_tokens" not in kwargs
        assert "reasoning_effort" not in kwargs

    @pytest.mark.asyncio
    async def test_gpt61_terra_uses_captured_gateway_after_settings_change(self, monkeypatch):
        gateway = create_mock_settings("medium")
        gateway.config.custom_model_max_tokens = 16000
        gateway.get = lambda key, default=None: (
            "https://gateway.example.com/v1" if key == "OPENAI.API_BASE" else default
        )
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: gateway)
        self._isolate_env(monkeypatch)
        handler = LiteLLMAIHandler()

        native = create_mock_settings("medium")
        native.config.custom_model_max_tokens = 16000
        native.config.max_model_tokens = 0
        native.get = lambda key, default=None: (
            "https://api.openai.com/v1" if key == "OPENAI.API_BASE" else default
        )
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: native)
        monkeypatch.setattr(token_budget, "get_settings", lambda: native)
        assert handler.get_model_token_limits("gpt-6.1-terra", ignore_max_model_tokens=True) == (16000, None)
        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await handler.chat_completion(model="gpt-6.1-terra_thinking", system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["api_base"] == "https://gateway.example.com/v1"
        assert kwargs["model"] == "gpt-6.1-terra_thinking"
        assert "max_completion_tokens" not in kwargs
        assert "reasoning_effort" not in kwargs

    @pytest.mark.asyncio
    async def test_gpt61_terra_native_default_survives_late_gateway_setting(self, monkeypatch):
        native = create_mock_settings("medium")
        native.config.custom_model_max_tokens = 0
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: native)
        self._isolate_env(monkeypatch)
        handler = LiteLLMAIHandler()

        gateway = create_mock_settings("medium")
        gateway.config.custom_model_max_tokens = 16000
        gateway.get = lambda key, default=None: (
            "https://gateway.example.com/v1" if key == "OPENAI.API_BASE" else default
        )
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: gateway)
        monkeypatch.setattr(token_budget, "get_settings", lambda: gateway)
        assert handler.get_model_token_limits("gpt-6.1-terra", ignore_max_model_tokens=True) == (
            1050000, 922000,
        )
        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await handler.chat_completion(model="gpt-6.1-terra_thinking", system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["api_base"] == "https://api.openai.com/v1"
        assert kwargs["model"] == "openai/gpt-6.1-terra"
        assert kwargs["reasoning_effort"] == "medium"

    @pytest.mark.asyncio
    async def test_gpt61_terra_openrouter_uses_captured_openai_gateway_fallback(self, monkeypatch):
        gateway = create_mock_settings("medium")
        gateway.config.custom_model_max_tokens = 16000
        monkeypatch.setattr(gateway.litellm, "custom_llm_provider", "openrouter", raising=False)
        gateway.get = lambda key, default=None: {
            "OPENAI.API_BASE": "https://gateway.example.com/v1",
            "OPENAI.KEY": "gateway-key",
        }.get(key, default)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: gateway)
        self._isolate_env(monkeypatch)
        handler = LiteLLMAIHandler()

        native = create_mock_settings("medium")
        native.config.custom_model_max_tokens = 16000
        native.get = lambda key, default=None: {
            "OPENAI.API_BASE": "https://api.openai.com/v1",
            "OPENAI.KEY": "native-key",
        }.get(key, default)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: native)
        monkeypatch.setattr(token_budget, "get_settings", lambda: native)
        model = "openrouter/openai/gpt-6.1-terra_thinking"
        assert handler.get_model_token_limits(model, ignore_max_model_tokens=True) == (16000, None)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await handler.chat_completion(model=model, system="system", user="user")
        assert completion.call_args.kwargs["api_base"] == "https://gateway.example.com/v1"
        assert completion.call_args.kwargs["model"] == model

    @pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"])
    @pytest.mark.parametrize("provider", ["openai", "azure"])
    @pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
    def test_litellm_forwards_gpt6_reasoning(self, monkeypatch, model, provider, effort):
        monkeypatch.setattr(litellm, "drop_params", False)
        use_extra_body = model in GPT6_XHIGH_EXTRA_BODY_MODELS and (
            effort == "xhigh" or (provider == "azure" and effort == "none")
        )
        request_params = (
            {"extra_body": {"reasoning_effort": effort}}
            if use_extra_body
            else {"reasoning_effort": effort, "allowed_openai_params": ["reasoning_effort"]}
        )
        params = get_optional_params(
            model=model, custom_llm_provider=provider, max_completion_tokens=4096, **request_params
        )
        if "extra_body" in request_params:
            assert "reasoning_effort" not in params
            assert params["extra_body"]["reasoning_effort"] == effort
        else:
            assert params["reasoning_effort"] == effort
        assert params["max_completion_tokens"] == 4096
        assert "max_tokens" not in params
        assert "temperature" not in params

    # GPT-6.1 Sol is excluded: its model page lists no "none" effort, so PR-Agent clamps a
    # configured "none" to "low" before building the request. See
    # test_gpt6_reasoning_effort and test_gpt6_none_effort_is_clamped_for_models_without_it.
    @pytest.mark.parametrize(
        "model", [m for m in GPT6_MODELS if m not in GPT6_MODELS_WITHOUT_NONE_EFFORT]
    )
    @pytest.mark.parametrize("provider", ["openai", "azure"])
    def test_litellm_forwards_gpt6_none_reasoning(self, monkeypatch, model, provider):
        monkeypatch.setattr(litellm, "drop_params", False)
        request_params = (
            {"extra_body": {"reasoning_effort": "none"}}
            if provider == "azure"
            else {"reasoning_effort": "none", "allowed_openai_params": ["reasoning_effort"]}
        )
        params = get_optional_params(model=model, custom_llm_provider=provider, **request_params)
        if provider == "azure":
            assert "reasoning_effort" not in params
            assert params["extra_body"]["reasoning_effort"] == "none"
        else:
            assert params["reasoning_effort"] == "none"
        assert "temperature" not in params

    @pytest.mark.parametrize(("model", "none_expected"), [
        ("gpt-6-astra", "low"),
        ("gpt-6.3-astra", "low"),
        ("gpt-6-sol", "none"),
        ("gpt-6-luna", "none"),
        ("gpt-6.1-sol", "low"),
        ("gpt-6.1-terra", "none"),
    ])
    @pytest.mark.parametrize(("effort", "expected"), [
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
        ("none", None),
        ("minimal", "low"),
        (None, "medium"),
        ("invalid", "medium"),
    ])
    @pytest.mark.asyncio
    async def test_gpt6_reasoning_effort(self, monkeypatch, model, none_expected, effort, expected):
        fake_settings = create_mock_settings(effort)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            result = await LiteLLMAIHandler().chat_completion(
                model=model, system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        expected = none_expected if effort == "none" else expected
        assert kwargs["model"] == "openai/" + model
        if model in GPT6_XHIGH_EXTRA_BODY_MODELS and expected == "xhigh":
            assert "reasoning_effort" not in kwargs
            assert kwargs["extra_body"]["reasoning_effort"] == "xhigh"
        else:
            assert kwargs["reasoning_effort"] == expected
            assert kwargs["allowed_openai_params"] == ["reasoning_effort"]
        assert "temperature" not in kwargs
        assert kwargs["messages"] == [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "user"},
        ]
        assert result == ("test", "stop")

    @pytest.mark.parametrize("model", (*GPT6_SOL_TIER_MODELS, "gpt-6.1-terra", "gpt-6.3-astra"))
    @pytest.mark.parametrize("effort", ["none", "xhigh", "max"])
    @pytest.mark.asyncio
    async def test_azure_gpt6_reasoning_uses_extra_body_when_litellm_map_is_missing(
        self, monkeypatch, model, effort
    ):
        # A model whose page omits "none" never reaches this branch: the clamp above
        # rewrites the effort first, so only "xhigh"/"max" use extra_body there. Azure maps
        # "max" to "xhigh" for the provider-bridge models only; GPT-6.3 Astra keeps "max".
        expected_effort = "xhigh" if effort == "max" and model in GPT6_PROVIDER_BRIDGE_MODELS else effort
        if model in GPT6_MODELS_WITHOUT_NONE_EFFORT and effort == "none":
            expected_effort = ReasoningEffort.LOW.value
            extra_body_expected = False
        else:
            extra_body_expected = effort == "none" or (
                model in GPT6_XHIGH_EXTRA_BODY_MODELS and expected_effort == "xhigh"
            )
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: create_mock_settings(effort))
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            handler = LiteLLMAIHandler()
            handler.azure = True
            await handler.chat_completion(model=model, system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["model"] == "azure/" + model
        if extra_body_expected:
            assert "reasoning_effort" not in kwargs
            assert kwargs["extra_body"]["reasoning_effort"] == expected_effort
        else:
            # "none" was clamped before the extra_body decision, so the native
            # top-level parameter carries the supported "low" level instead.
            assert kwargs["reasoning_effort"] == expected_effort
            assert "extra_body" not in kwargs
        assert "temperature" not in kwargs

    @pytest.mark.parametrize("model", [
        "gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra",
    ])
    @pytest.mark.parametrize("prefix", ["", "openai/", "azure/", "azure/openai/"])
    @pytest.mark.parametrize("suffix", ["", "_thinking"])
    @pytest.mark.parametrize("azure", [False, True])
    @pytest.mark.asyncio
    async def test_gpt6_request_routing(self, monkeypatch, model, prefix, suffix, azure):
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            handler = LiteLLMAIHandler()
            handler.azure = azure
            await handler.chat_completion(
                model=f"{prefix}{model}{suffix}", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        provider = "azure/" if azure or prefix.startswith("azure/") else "openai/"
        assert kwargs["model"] == provider + model
        assert kwargs["reasoning_effort"] == "medium"
        assert "temperature" not in kwargs

    @pytest.mark.parametrize("model", [
        "gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra",
    ])
    @pytest.mark.asyncio
    async def test_gpt6_output_limit(self, monkeypatch, model):
        fake_settings = create_mock_settings("max")
        fake_settings.config.get = lambda key, default=None: 4096 if key == "max_output_tokens" else default
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(model=model, system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["max_completion_tokens"] == 4096
        assert "max_tokens" not in kwargs

    @pytest.mark.parametrize("model", [
        "gpt-6-astra", "gpt-6.3-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra",
    ])
    @pytest.mark.parametrize("prefix", ["", "openai/", "azure/", "azure/openai/"])
    @pytest.mark.parametrize("suffix", ["", "_thinking"])
    @pytest.mark.asyncio
    async def test_gpt6_probe_uses_max_completion_tokens(self, monkeypatch, model, prefix, suffix):
        fake_settings = create_mock_settings("medium")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)
        completion = AsyncMock()

        await LiteLLMAIHandler().probe_completion(
            f"{prefix}{model}{suffix}", max_tokens=17, _completion=completion,
        )

        kwargs = completion.call_args.kwargs
        provider = "azure/" if prefix.startswith("azure/") else "openai/"
        assert kwargs["model"] == provider + model
        assert kwargs["max_completion_tokens"] == 17
        assert "max_tokens" not in kwargs

    @pytest.mark.parametrize("model", [
        "gpt-6-sol-custom",
        "gpt-6-luna:latest",
        "gpt-6-other",
        "openai/vendor/gpt-6-sol",
        "openrouter/openai/gpt-6-sol",
        "ollama/gpt-6-luna",
        "gpt-6-sol_thinking-extra",
        # The dotted GPT-6.1 spelling must not widen the registry to undocumented tiers.
        "gpt-6.1",
        "gpt-6.1-luna",
        "gpt-6.1-astra",
        # The azure_ai/ and aiohttp_openai/ bridges admit Sol-tier ids only. Astra predates
        # that list, so adding it there would silently change its request shape.
        "azure_ai/gpt-6-astra",
        "aiohttp_openai/gpt-6-astra",
    ])
    def test_gpt6_model_name_does_not_overmatch(self, model):
        assert LiteLLMAIHandler._gpt6_model_name(model) is None

    # The maintained registry, transcribed from the OpenAI model pages:
    # https://developers.openai.com/api/docs/models/gpt-6-astra (no "none"),
    # .../gpt-6.3-astra (no "none"), .../gpt-6-sol and .../gpt-6-luna (accept "none"),
    # .../gpt-6.1-sol (no "none").
    @pytest.mark.parametrize(("model", "accepts_none"), [
        ("gpt-6-astra", False),
        ("gpt-6.3-astra", False),
        ("gpt-6-sol", True),
        ("gpt-6-luna", True),
        ("gpt-6.1-sol", False),
    ])
    def test_gpt6_none_effort_registry_matches_model_pages(self, model, accepts_none):
        assert (model in GPT6_MODELS_WITHOUT_NONE_EFFORT) is not accepts_none

    def test_gpt6_none_effort_registry_is_registered_subset(self):
        """The native GPT-6 clamp in _chat_completion_with_retry reaches this registry through
        _gpt6_model_name, which returns None for an id missing from GPT6_MODELS, so a member
        registered only here never matches. An explicit openrouter.reasoning_effort bypasses
        that native clamp and is clamped separately by _clamp_openrouter_reasoning_effort."""
        assert set(GPT6_MODELS_WITHOUT_NONE_EFFORT) <= set(GPT6_MODELS)

    @pytest.mark.parametrize("model", sorted(GPT6_MODELS_WITHOUT_NONE_EFFORT))
    @pytest.mark.parametrize("azure", [False, True])
    @pytest.mark.asyncio
    async def test_gpt6_none_effort_is_clamped_for_models_without_it(self, monkeypatch, model, azure):
        """A configured "none" must never reach a model whose page omits that level."""
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: create_mock_settings("none"))
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            handler = LiteLLMAIHandler()
            handler.azure = azure
            await handler.chat_completion(model=model, system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == ReasoningEffort.LOW.value
        assert "extra_body" not in kwargs
        assert "temperature" not in kwargs

    @pytest.mark.parametrize(("model", "expected"), [
        # GPT-6.1 Sol's page omits "none", so {"enabled": false} would silently turn a
        # supported reasoning model into a non-reasoning one instead of clamping the level.
        ("gpt-6.1-sol", {"effort": ReasoningEffort.LOW.value}),
        # Control: GPT-6 Sol does accept "none", so its OpenRouter mapping is unchanged.
        ("gpt-6-sol", {"enabled": False}),
    ])
    @pytest.mark.asyncio
    async def test_gpt6_openrouter_inherited_none_effort_respects_model_support(
        self, monkeypatch, model, expected
    ):
        """config.reasoning_effort="none" on an OpenRouter route must respect model support.

        This test covers the inherited config source, where the native GPT-6 clamp runs
        before the reasoning object is built. An explicit openrouter.reasoning_effort is a
        separate setting that bypasses this native clamp; it is clamped separately by
        _clamp_openrouter_reasoning_effort, covered in test_litellm_openrouter_controls.py.
        """
        fake_settings = create_mock_settings("none")
        monkeypatch.setattr(fake_settings.litellm, "custom_llm_provider", "openrouter", raising=False)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model=f"openrouter/openai/{model}", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["extra_body"]["reasoning"] == expected
        assert "reasoning_effort" not in kwargs


class TestLiteLLMReasoningEffortGemini:
    """Gemini 2.5/3.x reasoning_effort handling via litellm's bundled metadata.

    Gemini 2.5 and 3.x expose a thinking budget that LiteLLM maps from
    reasoning_effort. The support probe in chat_completion matches bare and
    provider-prefixed ids such as "vertex_ai/gemini-2.5-pro" and
    "gemini/gemini-3.5-flash". OpenRouter models use extra_body.reasoning instead
    and are covered by test_litellm_openrouter_controls.py.
    """

    def _isolate_env(self, monkeypatch):
        # LiteLLMAIHandler.__init__ branches on these; clear them for a deterministic handler.
        for _var in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(_var, raising=False)

    @pytest.mark.asyncio
    async def test_gemini_prefixed_forms_get_reasoning_effort(self, monkeypatch, mock_logger):
        """Bare and provider-prefixed Gemini 2.5/3.x ids all receive the configured reasoning_effort."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        gemini_models = [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini/gemini-2.5-pro",
            "vertex_ai/gemini-2.5-pro",
            "gemini-3.7-flash",
            "gemini/gemini-3.5-flash",
            "gemini/gemini-3.5-flash-lite",
            "vertex_ai/gemini-3.5-flash",
            "gemini/gemini-3.8-flash",
        ]

        for model in gemini_models:
            with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(model=model, system="test system", user="test user")

                call_kwargs = mock_completion.call_args[1]
                assert call_kwargs["reasoning_effort"] == "low", f"failed for {model}"
                # Gemini keeps temperature (it supports it) — unlike the GPT-5 path.
                assert call_kwargs["model"] == model, f"model mutated for {model}: {call_kwargs['model']}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "configured_effort", "expected_effort"),
        [
            ("gemini/gemini-4-argon", "high", "high"),
            ("vertex_ai/gemini-4-argon", "high", "high"),
            ("gemini/gemini-4-argon", "xhigh", "high"),
            ("vertex_ai/gemini-4-argon", "max", "high"),
            ("gemini/gemini-4-hydrogen", "xhigh", "xhigh"),
            ("vertex_ai/gemini-4-hydrogen", "xhigh", "xhigh"),
            ("gemini/gemini-4-hydrogen", "max", "xhigh"),
            ("vertex_ai/gemini-4-hydrogen", "minimal", "low"),
        ],
    )
    async def test_gemini_4_bundled_models_get_normalized_reasoning_effort(
        self, monkeypatch, mock_logger, model, configured_effort, expected_effort
    ):
        """Bundled Gemini 4 models receive normalized reasoning_effort through both provider prefixes.

        Bare "gemini-4-argon" and "gemini-4-hydrogen" spellings are absent from litellm's bundled
        cost map, so the probe leaves them on the no-effort path; the provider prefixes are the
        documented ids.
        """
        fake_settings = create_mock_settings(configured_effort)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(model=model, system="test system", user="test user")

            call_kwargs = mock_completion.call_args[1]
            assert call_kwargs["reasoning_effort"] == expected_effort, f"failed for {model}"

    @pytest.mark.parametrize(
        ("model", "configured_effort", "expected_thinking_level"),
        [
            ("gemini/gemini-4-argon", "minimal", "low"),
            ("gemini/gemini-4-argon", "high", "high"),
            ("gemini/gemini-4-argon", "xhigh", "high"),
            ("vertex_ai/gemini-4-argon", "max", "high"),
            ("gemini/gemini-4-hydrogen", "minimal", "low"),
            ("gemini/gemini-4-hydrogen", "xhigh", "xhigh"),
            ("vertex_ai/gemini-4-hydrogen", "xhigh", "xhigh"),
            ("vertex_ai/gemini-4-hydrogen", "max", "xhigh"),
        ],
    )
    def test_gemini_4_clamped_efforts_map_cleanly_in_litellm(
        self, model, configured_effort, expected_thinking_level
    ):
        """Clamped Gemini 4 efforts translate through LiteLLM's real provider mapper without error."""
        provider_name, bare_model = model.split("/", 1)
        handler = object.__new__(LiteLLMAIHandler)
        resolved = handler._resolve_reasoning_effort(model, configured_effort)

        provider_config = litellm.utils.ProviderConfigManager.get_provider_chat_config(
            model=bare_model,
            provider=litellm.LlmProviders(provider_name),
        )
        mapped = provider_config.map_openai_params(
            non_default_params={"reasoning_effort": resolved},
            optional_params={},
            model=bare_model,
            drop_params=False,
        )
        assert mapped["thinkingConfig"]["thinkingLevel"] == expected_thinking_level

    @pytest.mark.asyncio
    async def test_non_listed_gemini_gets_no_reasoning_effort(self, monkeypatch, mock_logger):
        """A Gemini id the bundled cost map does not flag as reasoning-capable must not receive reasoning_effort.

        Locks in the deliberate 3.x exclusions: gemini-3.1-flash and gemini-3.5-pro
        are absent from litellm's bundled cost map, and gemini-3.1-pro resolves
        only under the deepinfra/google/ prefix, so the metadata probe's suffix
        lookup never flags their native spellings. The bare "gemini-4-argon" and
        "gemini-4-hydrogen" spellings join them because litellm registers only their
        gemini/ and vertex_ai/ prefixed forms. Do not re-add them without checking
        the bundled registry first.
        """
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        for model in (
            "openrouter/google/gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini/gemini-3.1-flash",
            "gemini/gemini-3.1-pro",
            "gemini-3.5-pro",
            "gemini-4-argon",
            "gemini-4-hydrogen",
        ):
            with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(model=model, system="test system", user="test user")

                call_kwargs = mock_completion.call_args[1]
                assert "reasoning_effort" not in call_kwargs, f"unexpected reasoning_effort for {model}"

    @pytest.mark.asyncio
    async def test_suffix_match_does_not_overmatch(self, monkeypatch, mock_logger):
        """endswith('/' + id) must not match a model whose id is a substring without the slash boundary."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        # "my-gemini-2.5-pro" is not equal to and does not end with "/gemini-2.5-pro".
        with patch(ACOMPLETION_PATCH_TARGET, new_callable=AsyncMock) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()

            handler = LiteLLMAIHandler()
            await handler.chat_completion(model="my-gemini-2.5-pro", system="test system", user="test user")

            call_kwargs = mock_completion.call_args[1]
            assert "reasoning_effort" not in call_kwargs

    @pytest.mark.asyncio
    async def test_claude_models_excluded_from_reasoning_effort_path(self, monkeypatch, mock_logger):
        """Keep reasoning_effort off Claude models even though litellm metadata marks
        claude-sonnet-4-5 / claude-haiku-4-5 as reasoning-capable; pr-agent routes
        Claude reasoning only through the dedicated extended/adaptive thinking settings.
        """
        fake_settings = create_mock_settings("high")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        for model in ("claude-sonnet-4-5", "anthropic/claude-sonnet-4-5"):
            with patch(
                'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion',
                new_callable=AsyncMock,
            ) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(model=model, system="test system", user="test user")

                call_kwargs = mock_completion.call_args[1]
                assert "reasoning_effort" not in call_kwargs, f"reasoning_effort leaked for {model}"

    @pytest.mark.asyncio
    async def test_metadata_only_model_gets_reasoning_effort(self, monkeypatch, mock_logger):
        """Forward reasoning_effort to a model only litellm's bundled metadata flags.
        o1 was never in the removed SUPPORT_REASONING_EFFORT_MODELS list and is not
        pinned by the autouse fixture, so this goes red if the metadata probe stops
        being consulted.
        """
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)
        for model in ("o1", "openai/o1"):
            with patch(
                'pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion',
                new_callable=AsyncMock,
            ) as mock_completion:
                mock_completion.return_value = create_mock_acompletion_response()

                handler = LiteLLMAIHandler()
                await handler.chat_completion(model=model, system="test system", user="test user")

                call_kwargs = mock_completion.call_args[1]
                assert call_kwargs.get("reasoning_effort") == "low", f"reasoning_effort dropped for {model}"


class TestLiteLLMReasoningEffortTaggedModels:
    """Reasoning support is probed on the exact model id, so a ``:tag`` a local
    provider attaches (ollama/replicate Bedrock) must not fall through to the
    bare metadata entry. The OpenRouter caller strips its own routing suffix
    before this gate, so only non-OpenRouter tagged ids are exercised here.
    """

    def _isolate_env(self, monkeypatch):
        # LiteLLMAIHandler.__init__ branches on these; clear them for a deterministic handler.
        for name in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)

    @pytest.mark.asyncio
    async def test_tagged_ollama_id_does_not_fall_through_to_bare_entry(self, monkeypatch, mock_logger):
        """ollama/o3:latest must not receive reasoning_effort just because the bare o3
        entry is reasoning-capable; the tagged spelling is not what litellm registers.
        """
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="ollama/o3:latest", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert "reasoning_effort" not in kwargs
        assert "allowed_openai_params" not in kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [
        "ollama/deepseek-r1:8b",
        "gpt-oss:20b",
        "replicate/deepseek-ai/deepseek-r1:2025-01-12",
    ])
    async def test_tagged_non_reasoning_spellings_receive_no_effort(self, monkeypatch, mock_logger, model):
        """Tagged ids litellm does not register as reasoning-capable stay off the path."""
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(model=model, system="system", user="user")

        kwargs = completion.call_args.kwargs
        assert "reasoning_effort" not in kwargs, f"unexpected reasoning_effort for {model}"

    @pytest.mark.asyncio
    async def test_exact_tagged_spelling_still_enables_reasoning(self, monkeypatch, mock_logger):
        """A tagged id registered with its exact spelling still resolves to reasoning_effort."""
        monkeypatch.setitem(
            litellm.model_cost, "ollama/qwen3:8b", {"supports_reasoning": True}
        )
        fake_settings = create_mock_settings("low")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="ollama/qwen3:8b", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"


class TestLiteLLMReasoningEffortGrok:
    """Cover Grok-specific reasoning levels without duplicating generic OpenRouter tests."""

    def _isolate_env(self, monkeypatch):
        for variable in (
            "AWS_USE_IMDS",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_REGION_NAME",
            "OPENAI_API_KEY",
        ):
            monkeypatch.delenv(variable, raising=False)

    async def _run(self, monkeypatch, model, global_effort="medium", openrouter=None, custom_llm_provider=""):
        fake_settings = create_mock_settings(global_effort)
        monkeypatch.setattr(
            fake_settings.litellm,
            "custom_llm_provider",
            custom_llm_provider,
            raising=False,
        )
        if openrouter is not None:
            monkeypatch.setattr(
                fake_settings,
                "get",
                lambda key, default=None: {"openrouter": openrouter}.get(key, default),
            )
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        self._isolate_env(monkeypatch)

        with patch(
            "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
            new_callable=AsyncMock,
        ) as mock_completion:
            mock_completion.return_value = create_mock_acompletion_response()
            handler = LiteLLMAIHandler()
            await handler.chat_completion(model=model, system="test system", user="test user")
            return mock_completion.call_args[1]

    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("grok-4.5", {"low", "medium", "high"}),
            ("xai/grok-4.5-latest", {"low", "medium", "high"}),
            ("xai/grok-build-latest", {"low", "medium", "high"}),
            ("xai/grok-4.6", {"low", "medium", "high", "xhigh"}),
            ("xai/grok-4.3", {"low", "medium", "high"}),
            ("xai/grok-4.3-latest", {"low", "medium", "high"}),
            ("openrouter/x-ai/grok-4.6:nitro", {"low", "medium", "high", "xhigh"}),
            ("xai/grok-3-mini", None),
        ],
    )
    def test_grok_reasoning_levels_for(self, model, expected):
        assert LiteLLMAIHandler._grok_reasoning_levels_for(model) == expected

    @pytest.mark.parametrize(
        ("model", "configured", "expected"),
        [
            ("xai/grok-4.6", "none", "low"),
            ("xai/grok-4.6", "minimal", "low"),
            ("xai/grok-4.6", "max", "xhigh"),
            ("xai/grok-4.6", "xhigh", "xhigh"),
            ("xai/grok-4.5", "none", "low"),
            ("xai/grok-4.5", "max", "high"),
            ("xai/grok-4.5", "xhigh", "high"),
            ("xai/grok-4.5", "extreme", "extreme"),
            ("xai/grok-4.3", "none", "low"),
            ("xai/grok-4.3", "max", "high"),
            ("xai/grok-4.3-latest", "xhigh", "high"),
            ("openrouter/google/gemini-2.5-pro", "xhigh", "xhigh"),
        ],
    )
    def test_clamp_grok_reasoning_effort(self, model, configured, expected):
        assert LiteLLMAIHandler._clamp_grok_reasoning_effort(model, configured) == expected

    @pytest.mark.parametrize(
        ("model", "configured", "expected"),
        [
            ("gemini/gemini-3.7-flash", "none", "none"),
            ("gemini/gemini-3.7-flash", "minimal", "low"),
            ("vertex_ai/gemini-3.7-flash", "minimal", "low"),
            ("openrouter/google/gemini-3.7-flash", "minimal", "low"),
            ("gemini/gemini-3.8-flash", "none", "none"),
            ("gemini/gemini-3.8-flash", "minimal", "low"),
            ("vertex_ai/gemini-3.8-flash", "minimal", "low"),
            ("openrouter/google/gemini-3.8-flash", "minimal", "low"),
            ("openrouter/google/gemini-3.8-flash:nitro", "minimal", "low"),
            # Gemini 4 Argon documents low/medium/high thinking levels, like 3.7/3.8 Flash.
            ("gemini-4-argon", "minimal", "low"),
            ("gemini/gemini-4-argon", "minimal", "low"),
            ("vertex_ai/gemini-4-argon", "minimal", "low"),
            ("gemini/gemini-4-argon", "none", "none"),
            ("gemini/gemini-4-argon", "low", "low"),
            ("gemini/gemini-4-argon", "high", "high"),
            ("gemini/gemini-4-argon", "xhigh", "high"),
            ("gemini/gemini-4-argon", "max", "high"),
            ("gemini/gemini-3.7-flash", "xhigh", "high"),
            ("gemini/gemini-3.8-flash", "max", "high"),
            # Gemini 4 Hydrogen documents low/medium/high/xhigh thinking levels.
            ("gemini-4-hydrogen", "minimal", "low"),
            ("gemini/gemini-4-hydrogen", "minimal", "low"),
            ("vertex_ai/gemini-4-hydrogen", "minimal", "low"),
            ("openrouter/google/gemini-4-hydrogen:nitro", "minimal", "low"),
            ("gemini/gemini-4-hydrogen", "none", "none"),
            ("gemini/gemini-4-hydrogen", "low", "low"),
            ("gemini/gemini-4-hydrogen", "high", "high"),
            ("gemini/gemini-4-hydrogen", "xhigh", "xhigh"),
            ("gemini/gemini-4-hydrogen", "max", "xhigh"),
            ("vertex_ai/gemini-4-hydrogen", "max", "xhigh"),
            ("gemini/gemini-3.7-flash", "low", "low"),
            ("gemini/gemini-3.7-flash", "medium", "medium"),
            ("gemini/gemini-3.7-flash", "high", "high"),
            ("gemini/gemini-2.5-pro", "none", "none"),
            ("gemini/gemini-2.5-pro", "minimal", "minimal"),
        ],
    )
    def test_resolve_reasoning_effort_clamps_unsupported_gemini_levels(self, model, configured, expected):
        handler = object.__new__(LiteLLMAIHandler)
        assert handler._resolve_reasoning_effort(model, configured) == expected

    @pytest.mark.parametrize(
        ("model", "configured", "expected"),
        [
            # Sarvam's GLM models accept only low/high/max.
            ("sarvam/glm5.3", "none", "low"),
            ("sarvam/glm5.3", "minimal", "low"),
            ("sarvam/glm5.3", "low", "low"),
            ("sarvam/glm5.3", "medium", "high"),
            ("sarvam/glm5.3-flash", "medium", "high"),
            ("sarvam/glm5.3-flash", "high", "high"),
            ("sarvam/glm5.3-flash", "xhigh", "max"),
            ("sarvam/glm5.3-flash", "max", "max"),
            # Sarvam's other models accept every level.
            ("sarvam/sarvam-105b", "medium", "medium"),
            ("sarvam/sarvam-105b", "max", "high"),
            ("sarvam/sarvam-105b", "xhigh", "high"),
            ("sarvam/sarvam-105b", "minimal", "low"),
            ("sarvam/deepseekv4.1-flash-1017", "none", "none"),
            ("sarvam/deepseekv4.1-flash-1017", "medium", "high"),
            ("sarvam/deepseekv4.1-flash-1214", "none", "none"),
            ("sarvam/deepseekv4.1-flash-1214", "xhigh", "max"),
            ("sarvam/qwen38-27b", "none", "none"),
            ("sarvam/qwen38-27b", "high", "high"),
            ("sarvam/gemma4", "medium", "high"),
            ("sarvam/gemma4", "minimal", "low"),
            ("sarvam/gemma4", "xhigh", "max"),
            # The mapping is specific to Sarvam's GLM route.
            ("zai/glm-5.2", "medium", "medium"),
        ],
    )
    def test_resolve_reasoning_effort_maps_sarvam_glm_levels(self, model, configured, expected):
        handler = object.__new__(LiteLLMAIHandler)
        assert handler._resolve_reasoning_effort(model, configured) == expected

    @pytest.mark.parametrize(
        ("model", "effort"),
        [
            ("grok-4.5", "low"),
            ("grok-4.5-latest", "low"),
            ("grok-build-latest", "low"),
            ("grok-4.6", "xhigh"),
        ],
    )
    def test_xai_grok_litellm_reasoning_param_support(self, monkeypatch, model, effort):
        """Verify LiteLLM forwards reasoning_effort for every supported Grok alias."""
        monkeypatch.setattr(litellm, "drop_params", False)
        bundled_model_cost = GetModelCostMap.load_local_model_cost_map()
        pinned_model_cost = dict(litellm.model_cost)
        for model_key in (model, f"xai/{model}"):
            if model_key in bundled_model_cost:
                pinned_model_cost[model_key] = bundled_model_cost[model_key]
            else:
                pinned_model_cost.pop(model_key, None)
        try:
            with monkeypatch.context() as registry_patch:
                registry_patch.setattr(litellm, "model_cost", pinned_model_cost)
                litellm_utils._invalidate_model_cost_lowercase_map()
                params = get_optional_params(
                    model=model,
                    custom_llm_provider="xai",
                    reasoning_effort=effort,
                )
                assert params["reasoning_effort"] == effort
        finally:
            litellm_utils._invalidate_model_cost_lowercase_map()

    def test_openai_gateway_grok_litellm_reasoning_param_support(self, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", False)
        bundled_model_cost = GetModelCostMap.load_local_model_cost_map()
        pinned_model_cost = dict(litellm.model_cost)
        for model_key in ("x-ai/grok-4.6", "openai/x-ai/grok-4.6"):
            if model_key in bundled_model_cost:
                pinned_model_cost[model_key] = bundled_model_cost[model_key]
            else:
                pinned_model_cost.pop(model_key, None)
        try:
            with monkeypatch.context() as registry_patch:
                registry_patch.setattr(litellm, "model_cost", pinned_model_cost)
                litellm_utils._invalidate_model_cost_lowercase_map()
                params = get_optional_params(
                    model="x-ai/grok-4.6",
                    custom_llm_provider="openai",
                    reasoning_effort="xhigh",
                )
                assert params["reasoning_effort"] == "xhigh"
        finally:
            litellm_utils._invalidate_model_cost_lowercase_map()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model",
        [
            "xai/grok-4.5",
            "xai/grok-4.5-latest",
            "xai/grok-build-latest",
            "xai/grok-4.6",
        ],
    )
    async def test_xai_grok_forwards_reasoning_effort(self, monkeypatch, mock_logger, model):
        monkeypatch.setattr(
            litellm,
            "get_supported_openai_params",
            lambda **kwargs: ["temperature"]
            if kwargs["model"].endswith("grok-build-latest")
            else ["reasoning_effort", "temperature"],
        )
        call_kwargs = await self._run(monkeypatch, model, global_effort="low")

        assert call_kwargs["model"] == model
        assert call_kwargs["reasoning_effort"] == "low"
        if model.endswith("grok-build-latest"):
            assert call_kwargs["allowed_openai_params"] == ["reasoning_effort"]
        else:
            assert "allowed_openai_params" not in call_kwargs
        assert "temperature" in call_kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "configured", "expected"),
        [
            ("xai/grok-4.5", "xhigh", "high"),
            ("xai/grok-4.6", "max", "xhigh"),
        ],
    )
    async def test_xai_grok_clamps_reasoning_effort(self, monkeypatch, mock_logger, model, configured, expected):
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: ["reasoning_effort"])
        call_kwargs = await self._run(monkeypatch, model, global_effort=configured)

        assert call_kwargs["reasoning_effort"] == expected

    @pytest.mark.asyncio
    async def test_openai_gateway_grok_allows_reasoning_effort(self, monkeypatch, mock_logger):
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        call_kwargs = await self._run(monkeypatch, "openai/x-ai/grok-4.6", global_effort="max")

        assert call_kwargs["reasoning_effort"] == "xhigh"
        assert call_kwargs["allowed_openai_params"] == ["reasoning_effort"]

    @pytest.mark.asyncio
    async def test_custom_openai_provider_grok_allows_reasoning_effort(self, monkeypatch, mock_logger):
        probe = MagicMock(return_value=[])
        monkeypatch.setattr(litellm, "get_supported_openai_params", probe)
        call_kwargs = await self._run(
            monkeypatch,
            "grok-4.6",
            global_effort="max",
            custom_llm_provider="openai",
        )

        assert call_kwargs["reasoning_effort"] == "xhigh"
        assert call_kwargs["allowed_openai_params"] == ["reasoning_effort"]
        assert call_kwargs["custom_llm_provider"] == "openai"
        assert "temperature" not in call_kwargs
        assert any(
            call.kwargs == {"model": "grok-4.6", "custom_llm_provider": "openai"}
            for call in probe.call_args_list
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "configured", "expected"),
        [
            ("openrouter/x-ai/grok-4.5", "xhigh", "high"),
            ("openrouter/x-ai/grok-4.6", "xhigh", "xhigh"),
            ("openrouter/x-ai/grok-4.6:nitro", "max", "xhigh"),
            ("openrouter/x-ai/grok-4.6", "none", "low"),
        ],
    )
    async def test_openrouter_grok_clamps_final_effort(
        self, monkeypatch, mock_logger, model, configured, expected
    ):
        call_kwargs = await self._run(
            monkeypatch,
            model,
            global_effort="medium",
            openrouter={"reasoning_effort": configured},
        )

        assert call_kwargs["model"] == model
        assert "reasoning_effort" not in call_kwargs
        assert call_kwargs["extra_body"]["reasoning"] == {"effort": expected}

    @pytest.mark.asyncio
    async def test_openrouter_grok_budget_overrides_clamped_none(self, monkeypatch, mock_logger):
        call_kwargs = await self._run(
            monkeypatch,
            "openrouter/x-ai/grok-4.6",
            global_effort="high",
            openrouter={"reasoning_effort": "none", "reasoning_max_tokens": 8000},
        )

        assert call_kwargs["extra_body"]["reasoning"] == {"max_tokens": 8000}

    @pytest.mark.asyncio
    async def test_openrouter_grok_invalid_override_falls_back_to_global(self, monkeypatch, mock_logger):
        call_kwargs = await self._run(
            monkeypatch,
            "openrouter/x-ai/grok-4.6",
            global_effort="high",
            openrouter={"reasoning_effort": "extreme"},
        )

        assert call_kwargs["extra_body"]["reasoning"] == {"effort": "high"}


class TestAdditionalReasoningEffortModels:
    """Verify config.additional_reasoning_effort_models opts custom OpenAI-compatible
    model IDs into config.reasoning_effort.

    Keep the override additive so litellm's bundled reasoning metadata stays
    active and a fallback_models chain mixing a custom endpoint with a reasoning
    model keeps receiving the configured effort. When LiteLLM does not recognize the model,
    whitelist reasoning_effort through allowed_openai_params so the endpoint receives it.
    """

    def _settings(self, additional):
        """Build settings whose config.get resolves additional_reasoning_effort_models."""
        settings = create_mock_settings("low")
        settings.config.get = lambda key, default=None: {
            "additional_reasoning_effort_models": additional,
        }.get(key, default)
        return settings

    def _isolate_env(self, monkeypatch):
        # LiteLLMAIHandler.__init__ branches on these; clear them for a deterministic handler.
        for name in ("AWS_USE_IMDS", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY",
                     "AWS_SESSION_TOKEN", "AWS_REGION_NAME", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)

    @pytest.mark.asyncio
    async def test_custom_openai_model_forwards_reasoning_effort(self, monkeypatch, mock_logger):
        """Forward reasoning_effort to a config-registered model id and whitelist it when
        LiteLLM reports no support (gate 2 regression from issue #3459)."""
        fake_settings = self._settings(additional=["deepseek-v4-flash-0731"])
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="openai/deepseek-v4-flash-0731", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["allowed_openai_params"] == ["reasoning_effort"]

    @pytest.mark.asyncio
    async def test_custom_model_keeps_native_litellm_support(self, monkeypatch, mock_logger):
        """Avoid forcing the allowlist when LiteLLM already lists reasoning_effort for the model."""
        fake_settings = self._settings(additional=["deepseek-v4-flash-0731"])
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: ["reasoning_effort"])
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="openai/deepseek-v4-flash-0731", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"
        assert "allowed_openai_params" not in kwargs

    @pytest.mark.asyncio
    async def test_override_is_additive(self, monkeypatch, mock_logger):
        """Preserve reasoning_effort for built-in models when the override adds a custom id."""
        fake_settings = self._settings(additional=["deepseek-v4-flash-0731"])
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        self._isolate_env(monkeypatch)

        for model in (
            "openai/deepseek-v4-flash-0731",
            "gemini/gemini-2.5-pro",
        ):
            with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
                completion.return_value = create_mock_acompletion_response()
                await LiteLLMAIHandler().chat_completion(model=model, system="system", user="user")

            kwargs = completion.call_args.kwargs
            assert kwargs["reasoning_effort"] == "low", f"failed for {model}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("additional", [
        {"model": "deepseek-v4-flash-0731"},
        ["deepseek-v4-flash-0731", 123],
        [""],
    ])
    async def test_invalid_override_ignored(self, monkeypatch, mock_logger, additional):
        """Reject an unsupported override with a warning; the model just gets no effort."""
        fake_settings = self._settings(additional=additional)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="openai/deepseek-v4-flash-0731", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert "reasoning_effort" not in kwargs
        assert any(
            "additional_reasoning_effort_models" in call.args[0]
            for call in mock_logger.warning.call_args_list
        )

    @pytest.mark.asyncio
    async def test_env_string_override_forwards_reasoning_effort(self, monkeypatch, mock_logger):
        """Accept an env-style string override and forward reasoning_effort for its model."""
        fake_settings = self._settings(additional="deepseek-v4-flash-0731")
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: fake_settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="openai/deepseek-v4-flash-0731", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["allowed_openai_params"] == ["reasoning_effort"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("configured", "expected"), [("none", "low"), ("minimal", "low")])
    async def test_astra_normalization_survives_override(self, monkeypatch, mock_logger, configured, expected):
        """Keep the GPT-6 Astra none/minimal -> low conversion when gpt-6-astra is added via config."""
        settings = create_mock_settings(configured)
        settings.config.get = lambda key, default=None: {
            "additional_reasoning_effort_models": ["gpt-6-astra"],
        }.get(key, default)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="gpt-6-astra", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == expected
        assert kwargs["allowed_openai_params"] == ["reasoning_effort"]

    @pytest.mark.asyncio
    async def test_gpt5_max_normalization_survives_override(self, monkeypatch, mock_logger):
        """Keep the GPT-5 max -> xhigh conversion when a gpt-5 model is added via config."""
        settings = create_mock_settings("max")
        settings.config.get = lambda key, default=None: {
            "additional_reasoning_effort_models": ["gpt-5.6"],
        }.get(key, default)
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
        monkeypatch.setattr(litellm, "get_supported_openai_params", lambda **kwargs: [])
        self._isolate_env(monkeypatch)

        with patch.object(litellm_handler, "acompletion", new_callable=AsyncMock) as completion:
            completion.return_value = create_mock_acompletion_response()
            await LiteLLMAIHandler().chat_completion(
                model="gpt-5.6", system="system", user="user",
            )

        kwargs = completion.call_args.kwargs
        assert kwargs["reasoning_effort"] == "xhigh"
        assert "temperature" not in kwargs
        assert kwargs["allowed_openai_params"] == ["reasoning_effort"]
