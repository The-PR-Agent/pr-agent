"""Build chat models for OpenAI-compatible endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from httpx import AsyncClient
    from langchain_openai import ChatOpenAI


def build_openai_compatible_model(
    *,
    model: str,
    base_url: str,
    api_key: str,
    http_async_client: AsyncClient,
    timeout: float | None = None,
    temperature: float | None = None,
    probe_max_tokens: int | None = None,
) -> ChatOpenAI:
    """Use Chat Completions with the caller's request-scoped HTTP client."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        http_async_client=http_async_client,
        timeout=timeout,
        max_retries=0,
        use_responses_api=False,
        temperature=temperature,
        # The model's max_tokens option would be sent as max_completion_tokens.
        extra_body={"max_tokens": probe_max_tokens} if probe_max_tokens is not None else None,
    )
