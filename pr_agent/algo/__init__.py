# ---------------------------------------------------------------------------
# Canonical Claude model-family definitions.
#
# Each modern Claude family that follows the standard provider-prefix pattern
# (bare, anthropic/, vertex_ai/, bedrock/ with optional cross-region prefixes)
# is declared once here. The _generate_claude_registries() helper expands
# these declarations into the token counts and capability lists that callers
# consume via the public MAX_TOKENS and CLAUDE_EXTENDED_THINKING_MODELS
# registries.
#
# Historical / one-off Claude entries that do NOT follow the repeating
# provider-prefix pattern are left as static literals inside the registries
# themselves to avoid over-complicating the generator.
# ---------------------------------------------------------------------------

_DEFAULT_BEDROCK_REGIONS = ("global", "us", "eu", "au", "jp")

_CLAUDE_MODEL_FAMILIES = [
    # ── 1M-context models (no extended thinking) ─────────────────────────
    {
        "model_id": "claude-opus-4-8",
        "max_tokens": 1000000,
        "bedrock_regions": _DEFAULT_BEDROCK_REGIONS,
    },
    {
        "model_id": "claude-opus-5",
        "max_tokens": 1000000,
        "bedrock_regions": _DEFAULT_BEDROCK_REGIONS,
    },
    {
        "model_id": "claude-opus-5-5",
        "max_tokens": 1000000,
        "bedrock_regions": _DEFAULT_BEDROCK_REGIONS,
    },
    {
        "model_id": "claude-sonnet-5",
        "max_tokens": 1000000,
        "bedrock_regions": _DEFAULT_BEDROCK_REGIONS,
    },
    {
        "model_id": "claude-sonnet-5-5",
        "max_tokens": 1000000,
        "bedrock_regions": ("global", "us", "eu", "au"),
    },
    {
        "model_id": "claude-haiku-5-5",
        "max_tokens": 1000000,
        "bedrock_regions": _DEFAULT_BEDROCK_REGIONS,
    },
    {
        "model_id": "claude-opus-4-7",
        "max_tokens": 1000000,
        "bedrock_regions": ("global", "us"),
        "extra_bedrock": ("anthropic.claude-opus-4-7-v1:0",),
    },
    # ── Models with extended thinking ────────────────────────────────────
    {
        "model_id": "claude-sonnet-4-6",
        "max_tokens": 1000000,
        "bedrock_regions": ("us", "au", "eu", "jp", "apac", "global"),
        "extra_bedrock_regions": {
            "anthropic.claude-sonnet-4-6-v1:0": (
                "us", "au", "eu", "jp", "apac", "global",
            ),
        },
        "extended_thinking": True,
    },
    {
        "model_id": "claude-opus-4-6",
        "max_tokens": 1000000,
        "bedrock_name": "claude-opus-4-6-v1:0",
        "bedrock_regions": ("global", "eu", "au", "jp", "apac", "us"),
        "extra_aliases": {
            "claude-opus-4-6-20260120": 1000000,
            "anthropic/claude-opus-4-6-20260120": 1000000,
            "vertex_ai/claude-opus-4-6@20260120": 1000000,
            "bedrock/anthropic.claude-opus-4-6-20260120-v1:0": 1000000,
            "bedrock/us.anthropic.claude-opus-4-6-20260120-v1:0": 1000000,
        },
        "extended_thinking": True,
    },
    {
        "model_id": "claude-haiku-4-5-20251001",
        "max_tokens": 200000,
        "vertex": "claude-haiku-4-5@20251001",
        "bedrock_name": "claude-haiku-4-5-20251001-v1:0",
        "bedrock_regions": ("us", "eu", "au", "jp", "apac", "global"),
        "extended_thinking": True,
    },
    {
        "model_id": "claude-opus-4-5-20251101",
        "max_tokens": 200000,
        "vertex": "claude-opus-4-5@20251101",
        "bedrock_name": "claude-opus-4-5-20251101-v1:0",
        "bedrock_regions": ("global", "eu", "au", "jp", "apac", "us"),
        "extended_thinking": True,
    },
    {
        "model_id": "claude-sonnet-4-5-20250929",
        "max_tokens": 200000,
        "bare": False,  # bare not in MAX_TOKENS
        "vertex": "claude-sonnet-4-5@20250929",
        "bedrock_name": "claude-sonnet-4-5-20250929-v1:0",
        "bedrock_regions": ("us", "au", "eu", "jp", "global"),
        "extended_thinking": True,
    },
    # claude-fable-5-1 is a 1M-context model with the same registry shape
    # as Opus 5 / Sonnet 5 above; placed here next to its predecessor.
    {
        "model_id": "claude-fable-5-1",
        "max_tokens": 1000000,
        # Fable 5.1 exposes the global and US geo inference IDs on Bedrock;
        # EU/AU/JP geo inference IDs are not available.
        # Ref: https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock#regions
        "bedrock_regions": ("global", "us"),
    },
    {
        "model_id": "claude-fable-5-2",
        "max_tokens": 1000000,
        "bedrock_regions": ("global", "us"),
        "extra_aliases": {
            "azure_ai/claude-fable-5-2": 1000000,
            "bedrock/claude_platform/claude-fable-5-2": 1000000,
        },
    },
]


_ALLOWED_FAMILY_KEYS = {
    "model_id",
    "max_tokens",
    "anthropic",
    "bare",
    "vertex",
    "bedrock",
    "bedrock_name",
    "bedrock_regions",
    "extra_aliases",
    "extra_bedrock",
    "extra_bedrock_regions",
    "extended_thinking",
    "thinking_bedrock_regions",
}

_ALLOWED_EXTRA_ALIAS_KEYS = {
    "max_tokens",
    "extended_thinking",
}


def _validate_claude_model_family(fam: dict) -> None:
    """Validate that a Claude model family dict contains only supported keys."""
    unknown = set(fam) - _ALLOWED_FAMILY_KEYS
    if unknown:
        raise ValueError(
            f"unknown Claude family key(s) for {fam.get('model_id')}: {sorted(unknown)}"
        )
    for extra_alias, extra_val in fam.get("extra_aliases", {}).items():
        if isinstance(extra_val, dict):
            nested_unknown = set(extra_val) - _ALLOWED_EXTRA_ALIAS_KEYS
            if nested_unknown:
                raise ValueError(
                    f"unknown Claude extra-alias key(s) for {fam.get('model_id')} / {extra_alias}: "
                    f"{sorted(nested_unknown)}"
                )


def _generate_claude_registries(families=None):
    """Expand _CLAUDE_MODEL_FAMILIES into token counts and capability lists.

    Returns (claude_tokens, claude_extended_thinking) where:
      - claude_tokens: dict[str, int] of generated model-id -> context-window
      - claude_extended_thinking: list[str] of models supporting extended thinking
    """
    if families is None:
        families = _CLAUDE_MODEL_FAMILIES

    claude_tokens = {}
    claude_extended_thinking = []

    for fam in families:
        _validate_claude_model_family(fam)
        mid = fam["model_id"]
        tokens = fam.get("max_tokens")

        # -- Token counts -----------------------------------------------------
        if tokens is not None:
            if fam.get("bare", True):
                claude_tokens[mid] = tokens
            if fam.get("anthropic", True):
                claude_tokens[f"anthropic/{mid}"] = tokens
            vtx = fam.get("vertex", True)
            if vtx:
                vtx_name = vtx if isinstance(vtx, str) else mid
                claude_tokens[f"vertex_ai/{vtx_name}"] = tokens
            if fam.get("bedrock", True):
                b_name = fam.get("bedrock_name", mid)
                claude_tokens[f"bedrock/anthropic.{b_name}"] = tokens
                for reg in fam.get("bedrock_regions", ()):
                    claude_tokens[f"bedrock/{reg}.anthropic.{b_name}"] = tokens
                for extra in fam.get("extra_bedrock", ()):
                    claude_tokens[f"bedrock/{extra}"] = tokens
                for extra_name, regs in fam.get("extra_bedrock_regions", {}).items():
                    claude_tokens[f"bedrock/{extra_name}"] = tokens
                    for reg in regs:
                        claude_tokens[f"bedrock/{reg}.{extra_name}"] = tokens
            for extra_alias, extra_val in fam.get("extra_aliases", {}).items():
                if isinstance(extra_val, dict):
                    tok = extra_val.get("max_tokens", tokens)
                    if tok is not None:
                        claude_tokens[extra_alias] = tok
                    if extra_val.get("extended_thinking"):
                        claude_extended_thinking.append(extra_alias)
                else:
                    claude_tokens[extra_alias] = extra_val

        # -- CLAUDE_EXTENDED_THINKING_MODELS ----------------------------------
        thinking = fam.get("extended_thinking")
        if thinking:
            if isinstance(thinking, (list, tuple)):
                claude_extended_thinking.extend(thinking)
            else:
                if fam.get("anthropic", True):
                    claude_extended_thinking.append(f"anthropic/{mid}")
                claude_extended_thinking.append(mid)
                vtx = fam.get("vertex", True)
                if vtx:
                    vtx_name = vtx if isinstance(vtx, str) else mid
                    claude_extended_thinking.append(f"vertex_ai/{vtx_name}")
                if fam.get("bedrock", True):
                    b_name = fam.get("bedrock_name", mid)
                    claude_extended_thinking.append(f"bedrock/anthropic.{b_name}")
                    thinking_regions = fam.get(
                        "thinking_bedrock_regions", ("us", "au", "eu", "jp", "global")
                    )
                    claude_extended_thinking.extend(f"bedrock/{reg}.anthropic.{b_name}" for reg in thinking_regions)

    return claude_tokens, claude_extended_thinking



_claude_tokens, _claude_extended_thinking = (
    _generate_claude_registries()
)


GPT6_MODELS = ('gpt-6-astra', 'gpt-6.3-astra', 'gpt-6-sol', 'gpt-6-luna', 'gpt-6.1-sol', 'gpt-6.1-terra')
GPT6_OPENROUTER_ROUTING_SUFFIXES = (":nitro", ":floor", ":online", ":exacto")
# Sol-tier models share the OpenAI-compatible bridge: a non-native provider gets max_tokens
# instead of max_completion_tokens. On such a provider the id is a custom model, so reasoning
# needs an explicit additional_reasoning_effort_models opt-in and then rides as a top-level
# reasoning_effort. The tier advances on its own cadence, so GPT-6.1 Sol revises GPT-6 Sol
# rather than starting a new family.
GPT6_SOL_TIER_MODELS = ('gpt-6-sol', 'gpt-6-luna', 'gpt-6.1-sol')
# Terra shares provider-bridge routing but not all Sol-tier reasoning rules.
GPT6_PROVIDER_BRIDGE_MODELS = (*GPT6_SOL_TIER_MODELS, 'gpt-6.1-terra')
# GPT-6 models missing from LiteLLM's bundled model map. LiteLLM rejects reasoning_effort="xhigh"
# for an id it does not know, so PR-Agent sends that level through extra_body instead.
GPT6_XHIGH_EXTRA_BODY_MODELS = (*GPT6_SOL_TIER_MODELS, 'gpt-6.3-astra')
# GPT-6 models whose reasoning.effort omits "none", per their OpenAI model pages: their levels
# are low, medium (default), high, xhigh and max, so a configured "none" is clamped to "low".
GPT6_MODELS_WITHOUT_NONE_EFFORT = ('gpt-6-astra', 'gpt-6.3-astra', 'gpt-6.1-sol')
GPT6_MAX_INPUT_TOKENS = {
    "gpt-6-sol": 922000,
    "gpt-6-luna": 922000,
    "gpt-6.1-sol": 922000,
    "gpt-6.1-terra": 922000,
    "gpt-6.3-astra": 922000,
}


# MAX_TOKENS holds only entries that deliberately deviate from (or are absent
# from) LiteLLM's model registry. Exact LiteLLM duplicates were removed because
# get_max_tokens() already falls back to litellm.get_model_info() with the same
# value; generator-expanded Claude families (see _CLAUDE_MODEL_FAMILIES) remain
# because they also drive the extended-thinking registry and their 1M-context
# handling is a separate, deliberate judgement (issue #3196).
MAX_TOKENS = {
    'text-embedding-ada-002': 8192,
    'gpt-3.5-turbo': 16000,
    'gpt-3.5-turbo-0125': 16000,
    'gpt-4': 8000,
    'gpt-4-0613': 8000,
    'gpt-5.2': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.2-2025-12-11': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.2-codex': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.3-codex': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.4': 272000,  # 272K safe default without opt-in 1M context parameters
    'gpt-5.4-2026-03-05': 272000,  # 272K safe default without opt-in 1M context parameters
    'gpt-5.4-mini': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.4-mini-2026-03-17': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.4-nano': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.4-nano-2026-03-17': 400000,  # 400K, but may be limited by config.max_model_tokens
    'gpt-5.6': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-5.6-sol': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-5.6-terra': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-5.6-luna': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-6-astra': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-6.3-astra': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-6-sol': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-6-luna': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-6.1-sol': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'gpt-6.1-terra': 1050000,  # 1.05M, but may be limited by config.max_model_tokens
    'o1-mini': 128000,  # 128K, but may be limited by config.max_model_tokens
    'o1-mini-2024-09-12': 128000,  # 128K, but may be limited by config.max_model_tokens
    'o1-2024-12-17': 204800,  # 200K, but may be limited by config.max_model_tokens
    'o1': 204800,  # 200K, but may be limited by config.max_model_tokens
    'o3-mini': 204800,  # 200K, but may be limited by config.max_model_tokens
    'o3-mini-2025-01-31': 204800,  # 200K, but may be limited by config.max_model_tokens
    'zai/glm-5.2': 1000000,  # 1M per LiteLLM (issue #3196); kept pinned: absent from LiteLLM's bundled cost map
    'openai/qwq-plus': 131072,  # 131K context length, but may be limited by config.max_model_tokens
    "openrouter/auto": 2000000,  # 2M context length, but may be limited by config.max_model_tokens
    "openrouter/free": 200000,  # 200K context length, but may be limited by config.max_model_tokens
    "openrouter/fusion": 1000000,  # 1M context length, but may be limited by config.max_model_tokens
    "openrouter/pareto-code": 2000000,  # 2M context length, but may be limited by config.max_model_tokens
    # -- Vertex AI Claude --------------------------------------------------
    'vertex_ai/claude-sonnet-4@20250514': 200000,
    # -- Vertex AI non-Claude / Gemini -------------------------------------
    'vertex_ai/gemini-3.1-flash': 1048576,
    'vertex_ai/gemini-3.1-pro': 1048576,
    'vertex_ai/gemini-3.5-pro': 1048576,
    'vertex_ai/gemini-3.8-flash': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'vertex_ai/gemini-4-argon': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'vertex_ai/gemini-4-carbon': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'vertex_ai/gemini-4-hydrogen': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'vertex_ai/gemini-4-neon': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'gemini/gemini-3.1-flash': 1048576,
    'gemini/gemini-3.1-pro': 1048576,
    'gemini/gemini-3.5-pro': 1048576,
    'gemini/gemini-3.8-flash': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'gemini/gemini-4-argon': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'gemini/gemini-4-carbon': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'gemini/gemini-4-hydrogen': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    'gemini/gemini-4-neon': 1048576,  # kept pinned: absent from LiteLLM's bundled cost map
    # -- Non-Claude models -------------------------------------------------
    "bedrock_mantle/xai.grok-4.3": 1000000,
    # 1M context, but may be limited by config.max_model_tokens
    'dashscope/qwen3.8-max': 1000000,
    # 1M, qwen3.8-max is the actual DashScope model id (context_window 1M per QwenCode metadata),
    # but may be limited by config.max_model_tokens
    # -- Bedrock Kimi K3 (cross-region) --
    # https://aws.amazon.com/blogs/machine-learning/introducing-kimi-k3-on-amazon-bedrock/
    'bedrock/moonshotai.kimi-k3': 1000000,
    # Keep this pinned at 1M context: absent from LiteLLM's bundled cost map
    'bedrock/us.moonshotai.kimi-k3': 1000000,
    'bedrock/global.moonshotai.kimi-k3': 1000000,
    # Register the same models through Bedrock Converse; keep them pinned for the same reason
    'bedrock/converse/moonshotai.kimi-k3': 1000000,
    'bedrock/converse/us.moonshotai.kimi-k3': 1000000,
    'bedrock/converse/global.moonshotai.kimi-k3': 1000000,
    # -- Kimi K3 / K3.1 Pro (Moonshot / OpenAI-compatible) --
    'kimi-k3': 1000000,
    'kimi-k3.1-pro': 1000000,
    'openai/kimi-k3': 1000000,
    'openai/kimi-k3.1-pro': 1000000,
    'groq/llama-3.3-70b-versatile': 128000,
    'groq/llama-3.1-8b-instant': 128000,
    'sambanova/MiniMax-M3': 192000,
    'sambanova/MiniMax-M2.7': 192000,
    'sambanova/MiniMax-M2.5': 160000,
    'sambanova/Meta-Llama-3.3-70B-Instruct': 128000,
    'sambanova/gpt-oss-120b': 128000,
    'sambanova/DeepSeek-V3.1': 128000,
    'xai/grok-3-fast': 131072,
    "xai/grok-build-latest": 500000,  # kept pinned: absent from LiteLLM's bundled cost map
    "openrouter/x-ai/grok-4.5": 500000,  # kept pinned: absent from LiteLLM's bundled cost map
    "openrouter/x-ai/grok-4.6": 500000,  # kept pinned: absent from LiteLLM's bundled cost map
    "openrouter/anthropic/claude-sonnet-5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-sonnet-5.5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-sonnet-4.6": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-sonnet-4.5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-opus-5.5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-opus-5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-opus-4.8": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-opus-4.7": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-opus-4.6": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-haiku-5.5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-fable-5.2": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-fable-5.1": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/anthropic/claude-fable-5": 1000000,  # kept pinned: LiteLLM 1.108 reports 200000, OpenRouter lists 1M
    "openrouter/deepseek/deepseek-chat": 163840,  # kept pinned: absent from LiteLLM's bundled cost map
    'watsonx/meta-llama/llama-3-8b-instruct': 4096,
    "watsonx/meta-llama/llama-3-70b-instruct": 4096,
    "watsonx/meta-llama/llama-3-405b-instruct": 16384,
    "watsonx/ibm/granite-13b-chat-v2": 8191,
    "watsonx/ibm/granite-34b-code-instruct": 8191,
    "deepinfra/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B": 128000,
    "deepinfra/deepseek-ai/DeepSeek-R1-Distill-Llama-70B": 128000,
    'xiaomi_mimo/mimo-v2.5': 1048576,
    # 1M, matching the LiteLLM registry for mimo-v2.5, xiaomi_mimo/ is the native LiteLLM Xiaomi provider,
    # but may be limited by config.max_model_tokens
    'xiaomi_mimo/mimo-v2.5-pro': 1048576,
    # 1M, matching the LiteLLM registry for mimo-v2.5-pro, but may be limited by config.max_model_tokens
    # Sarvam AI, context_length from GET https://api.sarvam.ai/v2/models; may be limited by config.max_model_tokens
    'sarvam/sarvam-105b': 128000,
    'sarvam/sarvam-105b-conversations': 32000,
    'sarvam/glm5.3': 1048576,
    'sarvam/glm5.3-flash': 1048576,
    'sarvam/gemma4': 262144,
    'sarvam/deepseekv4.1-flash-1017': 1048576,
    'sarvam/deepseekv4.1-flash-1017-interactive': 1048576,
    'sarvam/deepseekv4.1-flash-1214': 1048576,
    'sarvam/qwen38-27b': 262144,
    # Provider-prefixed Claude model IDs generated from _CLAUDE_MODEL_FAMILIES
    **_claude_tokens,
}


OPENROUTER_ROUTER_MODEL_ALIASES = {
    "openrouter/auto": "openrouter/openrouter/auto",
    "openrouter/free": "openrouter/openrouter/free",
    "openrouter/fusion": "openrouter/openrouter/fusion",
    "openrouter/pareto-code": "openrouter/openrouter/pareto-code",
}


def normalize_litellm_model(model: str, custom_llm_provider: str = "") -> str:
    if custom_llm_provider.strip().lower() not in ("", "openrouter"):
        return model
    return OPENROUTER_ROUTER_MODEL_ALIASES.get(model, model)


USER_MESSAGE_ONLY_MODELS = [
    "deepseek/deepseek-reasoner",
    "o1-mini",
    "o1-mini-2024-09-12",
]

# Clamp OpenAI-only levels for always-on Grok reasoning; allow xhigh on 4.6+.
GROK_REASONING_EFFORT_LEVELS = {
    "grok-4.5": {"low", "medium", "high"},
    "grok-4.5-latest": {"low", "medium", "high"},
    "grok-build-latest": {"low", "medium", "high"},
    "grok-4.6": {"low", "medium", "high", "xhigh"},
    # 4.3 mirrors 4.5 and does not support xhigh.
    "grok-4.3": {"low", "medium", "high"},
    "grok-4.3-latest": {"low", "medium", "high"},
}

# Claude models that support "extended thinking" through the manual
# thinking={"type": "enabled", "budget_tokens": ...} request built by
# LiteLLMAIHandler._configure_claude_extended_thinking(). Only models that
# accept budget_tokens belong here. Adaptive-only models (Claude Opus 4.7/4.8,
# Opus 5/5.5, Sonnet 5/5.5, Haiku 5.5, Fable 5, Fable 5.1) reject budget_tokens with an HTTP 400 and must not be added
# without also adding an adaptive-thinking code path. This list is the built-in
# default; it can be replaced via the `claude_extended_thinking_models_override`
# configuration option.
#
# Generated from _CLAUDE_MODEL_FAMILIES:
CLAUDE_EXTENDED_THINKING_MODELS = list(_claude_extended_thinking)

# Models that require streaming mode
STREAMING_REQUIRED_MODELS = [
    "openai/qwq-plus"
]
