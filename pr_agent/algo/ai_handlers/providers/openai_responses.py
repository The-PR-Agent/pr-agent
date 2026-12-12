"""Adapt the prepared text-only OpenAI Responses route to ChatOpenAI."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_openai import ChatOpenAI

if TYPE_CHECKING:
    from langchain_core.language_models import LanguageModelInput
    from langchain_core.outputs import ChatResult


class OpenAIResponsesChatModel(ChatOpenAI):
    """Keep the request and finish reasons used by the legacy Responses route."""

    def _get_request_payload(self, input_: LanguageModelInput, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = payload["input"]
        roles = [message.get("role") for message in messages]
        if roles not in (["system", "user"], ["user"]) or any(
            not isinstance(message.get("content"), str) for message in messages
        ):
            raise ValueError("Expected a text-only Responses request with one user message")
        if roles[0] == "system":
            instructions = messages.pop(0)["content"]
            if instructions:
                payload["instructions"] = instructions
        messages[0]["content"] = [{"type": "input_text", "text": messages[0]["content"]}]
        payload.pop("stream", None)
        return payload

    async def _agenerate(self, *args, **kwargs) -> ChatResult:
        result = await super()._agenerate(*args, **kwargs)
        metadata = result.generations[0].message.response_metadata
        incomplete_reason = (metadata.get("incomplete_details") or {}).get("reason")
        if incomplete_reason == "content_filter":
            metadata["finish_reason"] = "content_filter"
        elif incomplete_reason is not None or metadata.get("status") == "incomplete":
            metadata["finish_reason"] = "length"
        else:
            metadata["finish_reason"] = "stop"
        return result
