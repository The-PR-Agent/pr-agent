"""USD tariff for prepared direct Anthropic nonstream Messages."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest

# Standard global rates per million tokens: input, cache read, 5m write, 1h write, output.
# https://platform.claude.com/docs/en/about-claude/pricing#model-pricing
_OPUS_RATES = (Decimal(5), Decimal("0.50"), Decimal("6.25"), Decimal(10), Decimal(25))
_STANDARD_RATES = {
    "claude-sonnet-5": (Decimal(2), Decimal("0.20"), Decimal("2.50"), Decimal(4), Decimal(10)),
    "claude-opus-4-6": _OPUS_RATES,
    "claude-opus-4-8": _OPUS_RATES,
}


def estimate_anthropic_messages_cost(
    request: CompletionRequest, base_url: str, api_key: str, extra_headers: Mapping[str, str] | None, metadata: dict,
) -> Decimal | None:
    """Estimate a finalized direct Messages response from its Standard global usage."""
    model = request.transport_model.removeprefix("anthropic/")
    rates = _STANDARD_RATES.get(model)
    usage = metadata.get("usage")
    if (
        rates is None or base_url.rstrip("/") != "https://api.anthropic.com" or request.streaming
        or metadata.get("model_name") != model or not isinstance(usage, dict)
        # Subscription bearers and host auth or beta overrides do not prove a metered Standard API request.
        or not api_key or api_key.startswith("sk-ant-oat")
        or {name.lower() for name in extra_headers or ()} & {"anthropic-beta", "authorization", "x-api-key"}
        # Priority, Batch, fast, and regional inference have separate tariffs.
        or usage.get("service_tier") not in (None, "standard") or usage.get("speed") not in (None, "standard")
        or usage.get("inference_geo") not in (None, "global")
    ):
        return None

    split = usage.get("cache_creation")
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    reads, writes, writes_5m, writes_1h = (
        0 if count is None else count for count in (
            usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"),
            *((split or {}).get(key) for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")),
        )
    )
    counts = (input_tokens, output_tokens, reads, writes, writes_5m, writes_1h)
    # An aggregate without its TTL split, or a split that disagrees with the aggregate, cannot be priced.
    if any(type(count) is not int or count < 0 for count in counts) or writes != writes_5m + writes_1h:
        return None

    # Native input excludes reads and writes, and reasoning is already included in output tokens.
    input_rate, read_rate, rate_5m, rate_1h, output_rate = rates
    cost = (
        input_tokens * input_rate + reads * read_rate + writes_5m * rate_5m + writes_1h * rate_1h
        + output_tokens * output_rate
    )
    return _as_decimal_cost(cost / 1_000_000)
