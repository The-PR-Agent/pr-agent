"""Model metadata used by token budgeting and request preparation."""

MODEL_INFO_SOURCE = "verified provider metadata"
MODEL_INFO_LOOKUP_NAME = "Provider model metadata"

# Preserve the known GPT-4o family context for callers that used bundled metadata.
# https://developers.openai.com/api/docs/models/compare?model=gpt-4o-mini
_GPT4O_CONTEXT_WINDOW = 128_000


def verified_model_info(model: str) -> dict[str, int] | None:
    if model.removeprefix("openai/") in ("gpt-4o", "gpt-4o-mini"):
        return {"max_input_tokens": _GPT4O_CONTEXT_WINDOW}
    return None

# Claude API values, including the Haiku 4.5 and Opus 4.5 snapshots.
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching#cache-limitations
_ANTHROPIC_PROMPT_CACHE_MIN_TOKENS = {
    "claude-fable-5": 512,
    "claude-fable-5-1": 512,
    "claude-haiku-4-5": 4096,
    "claude-haiku-4-5-20251001": 4096,
    "claude-haiku-5-5": 512,
    "claude-opus-4-5": 4096,
    "claude-opus-4-5-20251101": 4096,
    "claude-opus-4-6": 4096,
    "claude-opus-4-7": 2048,
    "claude-opus-4-8": 1024,
    "claude-opus-5": 512,
    "claude-opus-5-5": 512,
    "claude-sonnet-4-6": 1024,
    "claude-sonnet-5": 1024,
    "claude-sonnet-5-5": 512,
}


def model_info_input_limit(model_info) -> int | None:
    if not model_info:
        return None
    try:
        value = int(model_info.get("max_input_tokens"))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return value if value > 0 else None


def prompt_cache_min_tokens(model: str) -> object:
    """Read the provider's prompt-cache threshold for the model."""
    return _ANTHROPIC_PROMPT_CACHE_MIN_TOKENS.get(model.removeprefix("anthropic/"))
