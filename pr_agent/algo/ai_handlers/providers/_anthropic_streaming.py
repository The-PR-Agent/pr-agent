"""Preserve native Messages streaming completion and usage semantics."""

from contextlib import aclosing

import httpx
from anthropic.types import Usage
from langchain_anthropic import ChatAnthropic
from pydantic import PrivateAttr

from pr_agent.algo.ai_handlers.completion_errors import InterruptedStreamError


class AnthropicStreamingChatModel(ChatAnthropic):
    """Adapt the first message delta while retaining SDK content conversion."""

    _start_usage: dict[str, object] = PrivateAttr(default_factory=dict)
    _received_delta: bool = PrivateAttr(default=False)

    async def _astream(self, *args, **kwargs):
        self._start_usage = {}
        self._received_delta = False
        async with aclosing(super()._astream(*args, **kwargs)) as stream:
            async for chunk in stream:
                yield chunk
        if not self._received_delta:
            raise InterruptedStreamError(
                "Anthropic stream ended before a message delta",
                request=httpx.Request("POST", self.model), body=None,
            )

    def _make_message_chunk_from_anthropic_event(self, event, *, stream_usage=True, **kwargs):
        if self._received_delta:
            return None, kwargs.get("block_start_event")
        if event.type == "message_start" and (usage := getattr(event.message, "usage", None)) is not None:
            self._start_usage = usage.model_dump(exclude_unset=True)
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
        return super()._make_message_chunk_from_anthropic_event(event, stream_usage=stream_usage, **kwargs)
