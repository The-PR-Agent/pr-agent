"""Standard text tariff for direct Mistral Small 4 Chat Completions."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS
from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# USD per million tokens, verified 2026-12-12.
# https://docs.mistral.ai/inference/pricing
# https://docs.mistral.ai/models/mistral-small-4-0-26-03
_MODEL = "mistral-small-2603"  # released 2026-03-16
_STANDARD_INPUT = Decimal("0.15")
_STANDARD_OUTPUT = Decimal("0.60")
MISTRAL_STANDARD_TEXT_COUNTS = "_mistral_standard_text_counts"


def estimate_mistral_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, metadata: dict,
) -> Decimal | None:
    """Price finalized, uncached text usage for the verified first-party snapshot."""
    origin = COMPATIBLE_CHAT_BASE_URLS["mistral"]
    if (
        route.provider != "mistral" or route.transport != "mistral" or route.transport_model != request.transport_model
        or request.transport_model != "mistral/mistral-small-latest"
        or (base_url or origin).rstrip("/") not in (origin, origin.removesuffix("/v1"))
        or request.streaming or request.service_tier is not None or metadata.get("model_name") != _MODEL
        or not request.messages or any(not isinstance(message.get("content"), str) for message in request.messages)
    ):
        return None

    usage = metadata.get("token_usage")
    counts = usage.get(MISTRAL_STANDARD_TEXT_COUNTS) if isinstance(usage, dict) else None
    if counts is None or metadata.get("service_tier") not in (None, "standard"):
        return None
    inputs, outputs = counts
    # The completion token total already includes thinking tokens.
    return _as_decimal_cost((inputs * _STANDARD_INPUT + outputs * _STANDARD_OUTPUT) / 1_000_000)


def mistral_standard_text_counts(usage: dict) -> tuple[int, int] | None:
    """Validate counts before the OpenAI SDK coerces raw JSON scalars."""
    # The Mistral REST API allows an account-specific default to select Priority.
    if usage.get("service_tier") != "standard":
        return None

    prompt = usage.get("prompt_tokens_details")
    completion = usage.get("completion_tokens_details")
    if any(details is not None and not isinstance(details, dict) for details in (prompt, completion)):
        return None
    prompt, completion = prompt or {}, completion or {}
    unpriced = (
        usage.get("prompt_audio_seconds"),
        usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"),
        prompt.get("cached_tokens"), prompt.get("cache_write_tokens"), prompt.get("cache_creation_tokens"),
        prompt.get("audio_tokens"), prompt.get("image_tokens"),
        completion.get("audio_tokens"), completion.get("image_tokens"),
    )
    if any(count is not None and (type(count) is not int or count != 0) for count in unpriced):
        return None

    inputs, outputs, total = (usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if any(type(count) is not int or count < 0 for count in (inputs, outputs, total)) or inputs + outputs != total:
        return None
    reasoning = completion.get("reasoning_tokens")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= outputs):
        return None
    return inputs, outputs
