"""Model metadata used by token budgeting and request preparation."""

from collections.abc import Callable

MODEL_INFO_SOURCE = "LiteLLM metadata"
MODEL_INFO_LOOKUP_NAME = "litellm.get_model_info"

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


def prepare_model_info_lookup(
    models: tuple[str, ...],
    lookup: Callable[[str], object] | None,
    *,
    require_exact: bool,
) -> tuple[tuple[str, ...], Callable[[str], object]]:
    """Bind the metadata lookup and verify exact registry keys for gateway aliases."""
    if lookup is None:
        import litellm

        lookup = litellm.get_model_info
    if require_exact:
        import litellm

        models = tuple(model for model in models if model_info_input_limit(litellm.model_cost.get(model)) is not None)
    return models, lookup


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
    minimum = _ANTHROPIC_PROMPT_CACHE_MIN_TOKENS.get(model.removeprefix("anthropic/"))
    if minimum is not None:
        return minimum

    import litellm

    return litellm.get_model_info(model).get("prompt_cache_min_tokens")
