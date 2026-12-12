"""Normalize visible model results for command consumers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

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

    @classmethod
    def from_message(cls, message: AIMessage) -> CompletionResult:
        reason = message.response_metadata.get("finish_reason")
        if message.response_metadata.get("model_provider") == "anthropic":
            reason = normalize_finish_reason(reason)
        return cls(text=str(message.text), finish_reason=reason if isinstance(reason, str) else None)
