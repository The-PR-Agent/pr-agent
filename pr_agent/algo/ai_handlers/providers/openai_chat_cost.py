"""USD tariff for prepared direct OpenAI text Chat Completions."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# Standard text rates per million tokens, verified 2026-12-12.
# https://developers.openai.com/api/docs/models/gpt-6.1-sol
# https://developers.openai.com/api/docs/models/gpt-6-luna
_STANDARD_RATES = {
    "gpt-6.1-sol": (Decimal(2), Decimal("0.10"), Decimal(10)),
    "gpt-6-luna": (Decimal("0.10"), Decimal("0.01"), Decimal("0.50")),
}
_TIER_MULTIPLIERS = {
    "default": Decimal(1),
    "standard": Decimal(1),
    "balanced": Decimal(1),  # Legacy uses Standard when the model has no Balanced tariff.
    "flex": Decimal("0.5"),
    "priority": Decimal(2),
    "fast": Decimal(2),
    "ultrafast": Decimal(6),
}


def estimate_openai_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, metadata: dict,
) -> Decimal | None:
    """Estimate a finalized direct chat response using the legacy tier precedence."""
    model = request.transport_model.removeprefix("openai/")
    rates = _STANDARD_RATES.get(model)
    if (
        rates is None or route.provider != "openai" or route.transport != "openai"
        or route.transport_model != request.transport_model or base_url.rstrip("/") != "https://api.openai.com/v1"
        or request.streaming or metadata.get("model_name") != model
        or not request.messages or any(not isinstance(message.get("content"), str) for message in request.messages)
    ):
        return None

    usage = metadata.get("token_usage")
    if not isinstance(usage, dict):
        return None
    served_tier = metadata.get("service_tier")
    if not isinstance(served_tier, str):
        served_tier = usage.get("service_tier")
    tier = served_tier.lower() if isinstance(served_tier, str) else ""
    if tier not in _TIER_MULTIPLIERS:
        # Preserve the estimated requested tier, with Standard as the final fallback.
        requested_tier = request.service_tier
        tier = requested_tier.lower() if isinstance(requested_tier, str) else ""
    if tier == "ultrafast" and model != "gpt-6.1-sol":
        return None
    factor = _TIER_MULTIPLIERS.get(tier, _TIER_MULTIPLIERS["standard"])

    prompt = usage.get("prompt_tokens_details")
    if prompt is not None and not isinstance(prompt, dict):
        return None
    prompt = prompt or {}
    reads, writes = (prompt.get(key) for key in ("cached_tokens", "cache_write_tokens"))
    if writes is None:
        writes = prompt.get("cache_creation_tokens")
    reads = 0 if reads is None else reads
    writes = 0 if writes is None else writes
    input_tokens, output_tokens, total_tokens = (
        usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    )
    if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens, total_tokens, reads, writes)):
        return None
    if input_tokens + output_tokens != total_tokens or reads + writes > input_tokens:
        return None

    input_rate, read_rate, output_rate = rates
    # Chat Completions uses 30-minute writes, and reasoning is included in output tokens.
    ordinary_tokens = input_tokens - reads - writes
    input_cost = ordinary_tokens * input_rate + reads * read_rate + writes * input_rate * Decimal("1.25")
    output_cost = output_tokens * output_rate
    if input_tokens > 272_000:
        input_cost *= 2
        output_cost *= Decimal("1.5")
    return _as_decimal_cost((input_cost + output_cost) * factor / 1_000_000)
