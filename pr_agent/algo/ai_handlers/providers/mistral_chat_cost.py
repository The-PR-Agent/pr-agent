"""Standard text tariffs for direct Mistral Small 4 and Medium 3.5 Chat Completions."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS
from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# USD per million tokens: fresh input, cached input, output. Verified 2026-12-13.
# https://docs.mistral.ai/inference/pricing
# https://docs.mistral.ai/models/mistral-small-4-0-26-03
_SMALL = (Decimal("0.15"), Decimal("0.015"), Decimal("0.60"))
# https://mistral.ai/cloud/inference/
# https://docs.mistral.ai/inference/conversations/advanced/prompt-caching
# Released 2026-04-28 and callable through 2027-04-30: https://docs.mistral.ai/models
_MEDIUM = (Decimal("1.50"), Decimal("0.15"), Decimal("7.50"))
# Requested alias -> served snapshots. A rolling alias echoed back is never priced.
_TARIFFS = {
    "mistral/mistral-small-latest": {"mistral-small-2603": _SMALL},  # released 2026-03-16
    "mistral/mistral-medium-latest": {"mistral-medium-2604": _MEDIUM, "mistral-medium-3-5": _MEDIUM},
}
MISTRAL_STANDARD_TEXT_COUNTS = "_mistral_standard_text_counts"


def estimate_mistral_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, metadata: dict,
) -> Decimal | None:
    """Price finalized text usage for the verified snapshots."""
    origin = COMPATIBLE_CHAT_BASE_URLS["mistral"]
    served = metadata.get("model_name")
    prices = _TARIFFS.get(request.transport_model, {}).get(served) if isinstance(served, str) else None
    if (
        route.provider != "mistral" or route.transport != "mistral" or route.transport_model != request.transport_model
        or prices is None
        or (base_url or origin).rstrip("/") not in (origin, origin.removesuffix("/v1"))
        or request.streaming or request.service_tier is not None
        or not request.messages or any(not isinstance(message.get("content"), str) for message in request.messages)
    ):
        return None

    usage = metadata.get("token_usage")
    counts = usage.get(MISTRAL_STANDARD_TEXT_COUNTS) if isinstance(usage, dict) else None
    if (
        counts is None or metadata.get("service_tier") not in (None, "standard")
        or not isinstance(counts, tuple | list) or len(counts) != 3
        or any(type(count) is not int or count < 0 for count in counts) or counts[1] > counts[0]
    ):
        return None
    inputs, cached, outputs = counts
    fresh_rate, cached_rate, output_rate = prices
    # The completion token total already includes thinking tokens.
    return _as_decimal_cost(((inputs - cached) * fresh_rate + cached * cached_rate + outputs * output_rate) / 1_000_000)


def mistral_standard_text_counts(usage: dict) -> tuple[int, int, int] | None:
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
        prompt.get("cache_write_tokens"), prompt.get("cache_creation_tokens"),
        prompt.get("audio_tokens"), prompt.get("image_tokens"),
        completion.get("audio_tokens"), completion.get("image_tokens"),
    )
    if any(count is not None and (type(count) is not int or count != 0) for count in unpriced):
        return None

    inputs, outputs, total = (usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    # The nested count is a subset of prompt_tokens, and omitted means cold.
    cached = prompt.get("cached_tokens")
    cached = 0 if cached is None else cached
    if any(type(count) is not int or count < 0 for count in (inputs, outputs, total, cached)):
        return None
    if inputs + outputs != total or cached > inputs:
        return None
    reasoning = completion.get("reasoning_tokens")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= outputs):
        return None
    return inputs, cached, outputs
