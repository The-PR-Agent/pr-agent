"""Preserve native Messages streaming completion and usage semantics."""

from contextlib import aclosing

import httpx
from anthropic.types import Usage
from langchain_anthropic import ChatAnthropic
from pydantic import PrivateAttr
from tiktoken import get_encoding

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError


def estimate_missing_anthropic_stream_usage(
    messages: list[dict], text: str, reasoning: list[str],
) -> dict[str, int] | None:
    """Approximate missing usage for a finished Messages stream with cl100k_base."""
    try:
        encoding = get_encoding("cl100k_base")

        def count(value: str) -> int:
            return sum(
                len(encoding.encode(value[start:start + 1024], disallowed_special=()))
                for start in range(0, len(value), 1024)
            )

        input_tokens = 3 + sum(
            3 + count(message["role"]) + sum(count(block["text"]) for block in message["content"])
            for message in messages
        )
        return {"input_tokens": input_tokens, "output_tokens": count(text) + count("".join(reasoning))}
    except Exception:
        # Keep a successful answer if the offline tokenizer is unavailable.
        return None


class AnthropicStreamingChatModel(ChatAnthropic):
    """Adapt the first message delta while retaining SDK content conversion."""

    _start_usage: dict[str, object] = PrivateAttr(default_factory=dict)
    _unmetered_reasoning: list[str] = PrivateAttr(default_factory=list)
    _received_delta: bool = PrivateAttr(default=False)

    async def _astream(self, *args, **kwargs):
        self._start_usage = {}
        self._unmetered_reasoning = []
        self._received_delta = False
        async with aclosing(super()._astream(*args, **kwargs)) as stream:
            async for chunk in stream:
                yield chunk
                if self._received_delta:
                    break  # The legacy stream ends at its first delta, so later events and failures are not read.
        if not self._received_delta:
            raise InterruptedStreamError(
                "Anthropic stream ended before a message delta",
                request=httpx.Request("POST", self.model), body=None,
            )

    def _make_message_chunk_from_anthropic_event(self, event, *, stream_usage=True, **kwargs):
        if self._received_delta:
            return None, kwargs.get("block_start_event")
        reported = None
        if event.type == "message_start" and (usage := getattr(event.message, "usage", None)) is not None:
            self._start_usage = usage.model_dump(exclude_unset=True)
        elif event.type == "content_block_delta" and not self._start_usage:
            if event.delta.type == "thinking_delta" and event.delta.thinking:
                self._unmetered_reasoning.append(event.delta.thinking)
        elif event.type == "message_delta":
            # The first delta completes the legacy stream. Its cumulative usage can omit start fields.
            self._received_delta = True
            usage = self._start_usage.copy()
            if (delta_usage := getattr(event, "usage", None)) is not None:
                usage.update(delta_usage.model_dump(exclude_unset=True))
            update: dict[str, object] = {"usage": Usage(input_tokens=0, output_tokens=0).model_copy(update=usage)}
            if not event.delta.stop_reason:
                update["delta"] = event.delta.model_copy(update={"stop_reason": "end_turn"})
            event = event.model_copy(update=update)
            stream_usage = stream_usage and bool(usage)
            reported = usage if stream_usage else None
        chunk, block_start = super()._make_message_chunk_from_anthropic_event(
            event, stream_usage=stream_usage, **kwargs)
        if reported and chunk is not None:
            # The nonstream response reports its raw usage this way, which cache accounting and pricing read.
            chunk.response_metadata["usage"] = reported
        return chunk, block_start
