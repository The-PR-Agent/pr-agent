"""Standard text rates for captured Amazon Bedrock Mantle responses."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# AWS AmazonBedrock offer 20261211204013, effective 2026-12-01. USD per million tokens.
# https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/20261211204013/index.json
# https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-120b.html
_MODEL = "openai.gpt-oss-120b"  # released 2025-08-05
_STANDARD_RATES = {
    "us-east-1": (Decimal("0.15"), Decimal("0.60")),  # K7EPD38WB9WRZSJH, UEJ6RRGVWV8HT4KC
    "us-west-2": (Decimal("0.15"), Decimal("0.60")),  # 6QUHD9JQET2MMRNN, 8NS37CANNXMSZHZQ
    "eu-west-1": (Decimal("0.18"), Decimal("0.70")),  # BFWUAC78A8TH3N3T, H5YC3DPMCWDEFCZ4
    "ap-northeast-1": (Decimal("0.18"), Decimal("0.73")),  # 5Z77A4H6R3YBVJQR, 743K65XVR8FZNYXF
}


def estimate_mantle_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, region: str | None, metadata: dict,
) -> Decimal | None:
    """Price finalized text usage on the matching first-party regional host."""
    rates = _STANDARD_RATES.get(region)
    origin = f"https://bedrock-mantle.{region}.api.aws/v1"
    if (
        rates is None or route.provider != "bedrock_mantle" or route.transport != "bedrock_mantle"
        or route.transport_model != request.transport_model or request.transport_model != f"bedrock_mantle/{_MODEL}"
        or base_url.rstrip("/") not in ("", origin, f"{origin}/chat/completions")
        or request.streaming or request.service_tier is not None or metadata.get("model_name") != _MODEL
        or metadata.get("service_tier") not in (None, "default", "standard")
    ):
        return None

    usage = metadata.get("token_usage")
    if not isinstance(usage, dict) or usage.get("service_tier") not in (None, "default", "standard"):
        return None
    prompt = usage.get("prompt_tokens_details")
    if (prompt is not None and not isinstance(prompt, dict)) or any(
        value not in (None, 0)
        for value in (
            (prompt or {}).get("cached_tokens"), (prompt or {}).get("cache_creation_tokens"),
            (prompt or {}).get("cache_write_tokens"),
            usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"),
        )
    ):
        return None
    inputs, outputs, total = (usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens"))
    if any(type(count) is not int or count < 0 for count in (inputs, outputs, total)) or inputs + outputs != total:
        return None

    # Reasoning tokens are already included in completion_tokens.
    input_rate, output_rate = rates
    return _as_decimal_cost((inputs * input_rate + outputs * output_rate) / 1_000_000)
