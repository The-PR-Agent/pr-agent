"""Public time-of-day tariff for direct DeepSeek V4 Pro and Flash beta Chat Completions."""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from datetime import date, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING

from pr_agent.algo.ai_handlers.providers.openai_compatible import COMPATIBLE_CHAT_BASE_URLS
from pr_agent.algo.run_details import _as_decimal_cost

if TYPE_CHECKING:
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

# USD per million tokens off peak: cache miss, cache hit, output. Peak doubles all three.
# https://api-docs.deepseek.com/quick_start/pricing/
# The legacy Flash request slug is served and charged as V4.1 Flash 1017, and Pro as V4 Pro 0813.
_PRO = (Decimal("0.66"), Decimal("0.022"), Decimal("1.98"))
_FLASH = (Decimal("0.15"), Decimal("0.003"), Decimal("0.60"))
_TARIFFS = {
    "deepseek/deepseek-v4-pro": (_PRO, ("deepseek-v4-pro",)),
    "deepseek/deepseek-v4-flash": (_FLASH, ("deepseek-v4-flash", "deepseek-flash")),
}
_SERVED_SLUGS = tuple(slug for _, slugs in _TARIFFS.values() for slug in slugs)
# Beijing holidays use inclusive (month, first day, last day) ranges. Peak UTC hours share the Beijing date.
# https://www.beijing.gov.cn/cs/gncs/zcwj/202603/t20260327_4568275.html
# https://chinajob.mohrss.gov.cn/h5/c/2026-11-09/635850.shtml
_HOLIDAYS = {
    2026: ((1, 1, 3), (2, 15, 23), (4, 4, 6), (5, 1, 5), (6, 19, 21), (9, 25, 27), (10, 1, 7)),
    2027: ((1, 1, 3), (2, 5, 13), (4, 3, 5), (5, 1, 5), (6, 9, 9), (9, 15, 15), (10, 1, 7)),
}
# Seconds of the day where a weekday band starts, so the odd bands 1 and 3 are the 01:00 and 06:00 peaks.
_BAND_STARTS = (3600, 14400, 21600, 36000)
# Verified days: the rule was verified on the first day and the holiday calendar is frozen through 2027.
# A call outside them, or across a day or tariff band change, is not priced.
_EPOCH, _FIRST_DAY, _LAST_DAY = date(1970, 1, 1), date(2026, 12, 13), date(2027, 12, 31)
DEEPSEEK_TEXT_USAGE = "_deepseek_text_usage"
DEEPSEEK_SEND_WINDOW = "pr_agent_deepseek_send_window"


def utc_second() -> int | None:
    """Read the whole UTC second from the local clock, or None when the clock is unusable."""
    try:
        now = time.time()
    except Exception:
        return None
    if type(now) is int:
        return now
    return int(now) if type(now) is float and math.isfinite(now) else None


def _tariff_band(second: int) -> tuple[int, int, bool] | None:
    """Return the UTC day, contiguous band and peak flag of a verified second."""
    day, offset = divmod(second, 86_400)
    if not (_FIRST_DAY - _EPOCH).days <= day <= (_LAST_DAY - _EPOCH).days:
        return None
    calendar_day = _EPOCH + timedelta(days=day)
    if calendar_day.weekday() >= 5 or any(
        month == calendar_day.month and first <= calendar_day.day <= last
        for month, first, last in _HOLIDAYS[calendar_day.year]
    ):
        return day, 0, False
    band = bisect_right(_BAND_STARTS, offset)
    return day, band, band % 2 == 1


def estimate_deepseek_chat_cost(
    request: CompletionRequest, route: CompletionRoute, base_url: str, metadata: dict,
) -> Decimal | None:
    """Price finalized text usage when the send window and provider timestamp share one tariff band."""
    origin = COMPATIBLE_CHAT_BASE_URLS["deepseek"]
    tariff = _TARIFFS.get(request.transport_model)
    if (
        tariff is None or route.provider != "deepseek" or route.transport != "deepseek"
        or route.transport_model != request.transport_model
        or (base_url or origin).rstrip("/") != origin
        or request.streaming or request.service_tier is not None
        or metadata.get("model_name") not in tariff[1]
        or metadata.get("service_tier") is not None
        or not request.messages or any(not isinstance(message.get("content"), str) for message in request.messages)
    ):
        return None

    usage = metadata.get("token_usage")
    counts = usage.get(DEEPSEEK_TEXT_USAGE) if isinstance(usage, dict) else None
    # A provider amount that was not recorded as positive is never replaced by the tariff.
    if (
        not isinstance(counts, tuple | list) or len(counts) != 6
        or any(type(count) is not int or count < 0 for count in counts)
        or "cost" in usage or "response_cost" in usage
    ):
        return None
    misses, hits, outputs, created, sent, done = counts
    band = _tariff_band(created)
    if band is None or not sent <= created <= done or _tariff_band(sent) != band or _tariff_band(done) != band:
        return None
    fresh_rate, cached_rate, output_rate = tariff[0]
    price = misses * fresh_rate + hits * cached_rate + outputs * output_rate
    return _as_decimal_cost(price * (2 if band[2] else 1) / 1_000_000)


def deepseek_text_usage(data: dict, window: object) -> tuple[int, int, int, int, int, int] | None:
    """Validate served identity, counts and clocks before the OpenAI SDK coerces raw JSON scalars."""
    usage, created = data.get("usage"), data.get("created")
    if (
        data.get("model") not in _SERVED_SLUGS or not isinstance(usage, dict)
        or type(created) is not int or not isinstance(window, tuple) or len(window) != 2
        or any(type(second) is not int for second in window)
        or any(source.get(key) is not None for source in (data, usage) for key in ("service_tier", "service_tier_used"))
    ):
        return None

    prompt, completion = usage.get("prompt_tokens_details"), usage.get("completion_tokens_details")
    if any(details is not None and not isinstance(details, dict) for details in (prompt, completion)):
        return None
    prompt, completion = prompt or {}, completion or {}
    unpriced = (
        usage.get("cache_creation_input_tokens"), prompt.get("cache_write_tokens"),
        prompt.get("cache_creation_tokens"), prompt.get("audio_tokens"), prompt.get("image_tokens"),
        completion.get("audio_tokens"), completion.get("image_tokens"),
        completion.get("accepted_prediction_tokens"), completion.get("rejected_prediction_tokens"),
    )
    if usage.get("cache_read_input_tokens") is not None or any(
        count is not None and (type(count) is not int or count != 0) for count in unpriced
    ):
        return None

    inputs, outputs, total, hits, misses = (
        usage.get(key) for key in (
            "prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens",
            "prompt_cache_miss_tokens",
        )
    )
    nested = prompt.get("cached_tokens")
    if any(type(count) is not int or count < 0 for count in (inputs, outputs, total, hits, misses)):
        return None
    if hits + misses != inputs or inputs + outputs != total:
        return None
    if nested is not None and (type(nested) is not int or nested != hits):
        return None
    reasoning = completion.get("reasoning_tokens")
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= outputs):
        return None
    return misses, hits, outputs, created, *window
