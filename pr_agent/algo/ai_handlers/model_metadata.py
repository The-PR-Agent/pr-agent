"""Model metadata used by token budgeting and request preparation."""

from collections.abc import Callable

MODEL_INFO_SOURCE = "LiteLLM metadata"
MODEL_INFO_LOOKUP_NAME = "litellm.get_model_info"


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
    import litellm

    return litellm.get_model_info(model).get("prompt_cache_min_tokens")
