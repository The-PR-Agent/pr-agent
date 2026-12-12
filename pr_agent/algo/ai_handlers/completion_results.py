"""Normalize visible model results for command consumers."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from langchain_core.messages import AIMessage


_FINISH_REASON_ALIASES = {
    "STOP": "stop",
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "MAX_TOKENS": "length",
    "model_context_window_exceeded": "length",
    "pause_turn": "length",
    "CONTINUATION": "length",
    "compaction": "length",
    "guardrail_intervened": "content_filter",
    "content_filtered": "content_filter",
    "SAFETY": "content_filter",
    "refusal": "content_filter",
    "tool_use": "tool_calls",
}


def normalize_finish_reason(reason: object) -> str | None:
    return _FINISH_REASON_ALIASES.get(reason, reason) if isinstance(reason, str) else None


class CompletionResult(BaseModel):
    """Visible text and finish reason from one model response."""

    text: str
    finish_reason: str | None = None
    cost_usd: Decimal | None = Field(default=None, exclude=True, repr=False)
    reported_cache_tokens: dict[str, int] = Field(default_factory=dict, exclude=True, repr=False)

    @classmethod
    def from_message(cls, message: AIMessage) -> CompletionResult:
        reason = message.response_metadata.get("finish_reason")
        provider = message.response_metadata.get("model_provider")
        if provider in ("anthropic", "bedrock_converse"):
            reason = normalize_finish_reason(reason)
        if provider == "bedrock_converse" and reason not in (
            "stop", "length", "tool_calls", "function_call", "content_filter",
        ):
            reason = "stop"
        return cls(text=str(message.text), finish_reason=reason if isinstance(reason, str) else None)
