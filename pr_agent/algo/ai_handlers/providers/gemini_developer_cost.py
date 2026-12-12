"""USD tariff for prepared direct Gemini Developer API non-streaming text responses."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# Standard paid text USD per million tokens: (first UTC date, input, cache read, output); thoughts bill as output.
# Source dates carry no time zone: each starts 00:00 UTC and is read from the UTC clock when pricing a response.
# https://aistudio.google.com/docs/pricing#gemini-3.8-flash (and #gemini-3-flash-preview)
_TARIFFS = {
    "gemini-3.8-flash": (
        (date(2026, 9, 2), Decimal("0.75"), Decimal("0.075"), Decimal("3.75")),
        (date(2027, 1, 1), Decimal("1.50"), Decimal("0.15"), Decimal("7.50")),
    ),
    "gemini-3-flash-preview": ((date(2025, 12, 17), Decimal("0.50"), Decimal("0.05"), Decimal(3)),),
}
# Requested model -> (billed model, first UTC date it is served as that model); the response must name that model.
# 2.5 Pro billing: https://aistudio.google.com/docs/deprecations#gemini-2.5-pro-models
# 3.7 Flash redirect: https://aistudio.google.com/docs/changelog#10-08-2026
_BILLED_AS = {
    "gemini-3.8-flash": ("gemini-3.8-flash", date(2026, 9, 2)),
    "gemini-3-flash-preview": ("gemini-3-flash-preview", date(2025, 12, 17)),
    "gemini-3.7-flash": ("gemini-3.8-flash", date(2026, 10, 8)),
    "gemini-2.5-pro": ("gemini-3.8-flash", date(2026, 12, 1)),
}
_USAGE_FIELDS = (
    "promptTokenCount", "cachedContentTokenCount", "candidatesTokenCount", "thoughtsTokenCount",
    "toolUsePromptTokenCount", "totalTokenCount",
)


def _utc_today() -> date:
    return datetime.now(UTC).date()


def gemini_cost_basis(payload, reported_usage: dict[str, object]) -> dict[str, object]:
    """Keep only fields needed for pricing and preserve raw counter types."""
    usage = payload.usage_metadata
    details = (usage.prompt_tokens_details, usage.cache_tokens_details, usage.candidates_tokens_details)
    tier = reported_usage.get("serviceTier")
    return {
        "model_version": payload.model_version,
        "usage": {name: reported_usage.get(name) for name in _USAGE_FIELDS},
        "text_only": all(
            str(getattr(item.modality, "value", item.modality)) == "TEXT" or not item.token_count
            for items in details for item in items or ()
        ),
        "standard_tier": (tier is None or isinstance(tier, str) and tier.lower() in ("unspecified", "standard"))
        and reported_usage.get("trafficType") in (None, "ON_DEMAND"),
    }


def _is_first_party(base_url: str) -> bool:
    parts = urlsplit(base_url)
    try:
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "https" and parts.hostname == "generativelanguage.googleapis.com" and port is None
        and parts.username is None and parts.password is None and not parts.query and not parts.fragment
        and parts.path.rstrip("/") in ("/v1", "/v1alpha", "/v1beta")
    )


def estimate_gemini_developer_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str | None, metadata: dict,
) -> Decimal | None:
    """Price (prompt - cached) * input + cached * read + (candidates + thoughts) * output per million tokens.

    Unproven origins, billed models, dates and usage return None; the prompt count includes cached reads."""
    requested = request.transport_model.removeprefix("gemini/")
    billed_as = _BILLED_AS.get(requested)
    basis = metadata.get("gemini_cost_basis")
    if (
        billed_as is None or not isinstance(basis, dict) or not isinstance(base_url, str)
        or route.provider != "gemini" or route.transport != "gemini" or route.transport_model != request.transport_model
        or request.streaming or request.service_tier is not None or not _is_first_party(base_url)
        or not basis.get("text_only") or not basis.get("standard_tier")
    ):
        return None
    billed, served_from = billed_as
    today = _utc_today()
    if basis.get("model_version") != billed or today < served_from:
        return None
    rates = next((row for row in reversed(_TARIFFS[billed]) if row[0] <= today), None)
    usage = basis.get("usage")
    if rates is None or not isinstance(usage, dict):
        return None

    prompt, cached, candidates, thoughts, tool_use, total = (usage.get(name) for name in _USAGE_FIELDS)
    cached, thoughts, tool_use = (0 if value is None else value for value in (cached, thoughts, tool_use))
    counts = (prompt, cached, candidates, thoughts, tool_use, total)
    if any(type(value) is not int or value < 0 for value in counts) or tool_use or cached > prompt:
        return None
    if prompt + candidates + thoughts != total:
        return None

    _, input_rate, read_rate, output_rate = rates
    cost = (prompt - cached) * input_rate + cached * read_rate + (candidates + thoughts) * output_rate
    return _as_decimal_cost(cost / 1_000_000)
