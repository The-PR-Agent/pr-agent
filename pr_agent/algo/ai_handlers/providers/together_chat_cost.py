"""Public serverless tariff for direct Together AI Muse Glimmer 30B Chat Completions."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS
from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# USD per million tokens, active serverless catalog.
# https://docs.together.ai/docs/serverless/models
# https://docs.together.ai/docs/inference/chat/prompt-caching.md
_MODEL = "meta-models/Muse-Glimmer-30B"  # released 2026-08-10
_INPUT, _CACHED, _OUTPUT = Decimal("0.35"), Decimal("0.04"), Decimal("1.50")
TOGETHER_MUSE_TEXT_COUNTS = "_together_muse_text_counts"


def estimate_together_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, metadata: dict,
) -> Decimal | None:
    """Price finalized text usage for the verified model on the canonical endpoint."""
    origin = COMPATIBLE_CHAT_BASE_URLS["together_ai"]
    if (
        route.provider != "together_ai" or route.transport != "together_ai"
        or route.transport_model != request.transport_model or request.transport_model != f"together_ai/{_MODEL}"
        or (base_url or origin).rstrip("/") != origin
        or request.streaming or request.service_tier is not None or metadata.get("model_name") != _MODEL
        or metadata.get("service_tier") is not None
        or not request.messages or any(not isinstance(message.get("content"), str) for message in request.messages)
    ):
        return None

    usage = metadata.get("token_usage")
    counts = usage.get(TOGETHER_MUSE_TEXT_COUNTS) if isinstance(usage, dict) else None
    # A provider amount that was not recorded as positive is never replaced by the tariff.
    if (
        not isinstance(counts, tuple | list) or len(counts) != 3
        or any(type(count) is not int or count < 0 for count in counts)
        or "cost" in usage or "response_cost" in usage
    ):
        return None
    inputs, cached, outputs = counts
    return _as_decimal_cost(((inputs - cached) * _INPUT + cached * _CACHED + outputs * _OUTPUT) / 1_000_000)


def together_muse_text_counts(data: dict) -> tuple[int, int, int] | None:
    """Validate served identity and counts before the OpenAI SDK coerces raw JSON scalars."""
    usage = data.get("usage")
    if data.get("model") != _MODEL or not isinstance(usage, dict):
        return None
    if any(source.get(key) is not None for source in (data, usage) for key in ("service_tier", "service_tier_used")):
        return None

    prompt, completion = usage.get("prompt_tokens_details"), usage.get("completion_tokens_details")
    if any(details is not None and not isinstance(details, dict) for details in (prompt, completion)):
        return None
    prompt, completion = prompt or {}, completion or {}
    unpriced = (
        usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"),
        prompt.get("cache_write_tokens"), prompt.get("cache_creation_tokens"),
        prompt.get("audio_tokens"), prompt.get("image_tokens"),
        completion.get("audio_tokens"), completion.get("image_tokens"),
        completion.get("accepted_prediction_tokens"), completion.get("rejected_prediction_tokens"),
    )
    if any(count is not None and (type(count) is not int or count != 0) for count in unpriced):
        return None

    inputs, outputs, total = (usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    # The documented count is prompt_tokens_details.cached_tokens, with usage.cached_tokens as the fallback.
    reads = [count for count in (prompt.get("cached_tokens"), usage.get("cached_tokens")) if count is not None]
    if any(type(count) is not int or count < 0 for count in (inputs, outputs, total, *reads)) or len(set(reads)) > 1:
        return None
    cached = reads[0] if reads else 0
    if inputs + outputs != total or cached > inputs:
        return None
    # Reasoning tokens stay inside the completion total, as in the legacy tariff.
    reasoning = completion.get("reasoning_tokens")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= outputs):
        return None
    return inputs, cached, outputs
