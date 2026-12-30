"""USD tariff for prepared direct OpenAI text completions."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.ai_handlers.providers.openai_compatible import is_direct_openai_chat_stream
from pr_agent.algo.run_details import _as_decimal_cost, read_positive_response_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# Standard text rates per million tokens, verified 2026-12-12.
# https://developers.openai.com/api/docs/models/gpt-6.1-sol
# https://developers.openai.com/api/docs/models/gpt-6-sol
# https://developers.openai.com/api/docs/models/gpt-6-luna
# https://developers.openai.com/api/docs/guides/prompt-caching#cache-lifetime
_STANDARD_RATES = {
    "gpt-6.1-sol": (Decimal(2), Decimal("0.10"), Decimal(10)),
    "gpt-6-sol": (Decimal(2), Decimal("0.20"), Decimal(10)),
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


def _image_question(message: dict) -> bool:
    """Recognize the single-image message shape built for /ask."""
    if message.get("role") != "user":
        return False
    match message.get("content"):
        case list([{"type": "text", "text": str()}, {"type": "image_url", "image_url": {"url": str(url)}}]):
            return bool(url)
    return False


def read_responses_cost_usage(payload: object) -> dict | None:
    """Capture only raw text token counters needed for direct Responses pricing."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return None

    keys = ("input_tokens", "output_tokens", "total_tokens")
    counts = {key: usage.get(key) for key in keys}
    if any(type(value) is not int for value in counts.values()):
        return None
    # A provider-billed amount keeps the shared precedence over the estimate.
    if "response_cost" in usage or "cost" in usage:
        counts["response_cost"] = read_positive_response_cost(None, usage)
    prompt = usage.get("input_tokens_details")
    if prompt is None:
        return counts
    if not isinstance(prompt, dict):
        return None

    details = {key: prompt[key] for key in ("cached_tokens", "cache_write_tokens") if key in prompt}
    if any(type(value) is not int for value in details.values()):
        return None
    split = prompt.get("cache_write_tokens_details")
    if split is not None:
        if not isinstance(split, dict):
            return None
        lifetimes = {key: split.get(key) for key in ("ttl_30m_tokens", "ttl_12h_tokens")}
        if any(type(value) is not int for value in lifetimes.values()):
            return None
        details["cache_write_tokens_details"] = lifetimes
    return {**counts, "input_tokens_details": details}


def estimate_openai_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, metadata: dict,
) -> Decimal | None:
    """Estimate a finalized direct response using the legacy tier precedence."""
    model = request.transport_model.removeprefix("openai/")
    responses = model.startswith("responses/")
    model = model.removeprefix("responses/")
    rates = _STANDARD_RATES.get(model)
    price_image = not responses and model in ("gpt-6.1-sol", "gpt-6-luna")
    if (
        rates is None or route.provider != "openai" or route.transport != "openai"
        or route.transport_model != request.transport_model or base_url.rstrip("/") != "https://api.openai.com/v1"
        or (request.streaming and not is_direct_openai_chat_stream(request, route, base_url))
        or metadata.get("model_name") != model
        or not request.messages
        or any(
            not isinstance(message.get("content"), str) and not (price_image and _image_question(message))
            for message in request.messages
        )
    ):
        return None

    usage = metadata.get("openai_responses_cost_usage" if responses else "token_usage")
    if not isinstance(usage, dict) or (
        (responses or request.streaming) and ("cost" in usage or "response_cost" in usage)
    ):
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

    prompt = usage.get("input_tokens_details" if responses else "prompt_tokens_details")
    if prompt is not None and not isinstance(prompt, dict):
        return None
    prompt = prompt or {}
    reads, writes = (prompt.get(key) for key in ("cached_tokens", "cache_write_tokens"))
    if writes is None and not responses:
        writes = prompt.get("cache_creation_tokens")
    reads = 0 if reads is None else reads
    writes = 0 if writes is None else writes
    input_tokens, output_tokens, total_tokens = (
        usage.get(key) for key in (
            ("input_tokens", "output_tokens", "total_tokens") if responses
            else ("prompt_tokens", "completion_tokens", "total_tokens")
        )
    )
    if any(type(value) is not int or value < 0 for value in (input_tokens, output_tokens, total_tokens, reads, writes)):
        return None
    if input_tokens + output_tokens != total_tokens or reads + writes > input_tokens:
        return None

    # Chat Completions uses 30-minute writes. Responses can report both lifetimes.
    long_writes = 0
    if responses and (split := prompt.get("cache_write_tokens_details")) is not None:
        if not isinstance(split, dict):
            return None
        short_writes, long_writes = split.get("ttl_30m_tokens"), split.get("ttl_12h_tokens")
        if any(type(value) is not int or value < 0 for value in (short_writes, long_writes)):
            return None
        if short_writes + long_writes != writes:
            return None
    elif responses and writes:
        return None

    input_rate, read_rate, output_rate = rates
    ordinary_tokens = input_tokens - reads - writes
    input_cost = ordinary_tokens * input_rate + reads * read_rate
    input_cost += (writes + long_writes) * input_rate * Decimal("1.25")
    # Reasoning is already included in output tokens.
    output_cost = output_tokens * output_rate
    if input_tokens > 272_000:
        input_cost *= 2
        output_cost *= Decimal("1.5")
    return _as_decimal_cost((input_cost + output_cost) * factor / 1_000_000)
