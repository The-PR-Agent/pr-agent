"""Run text chat through a LangChain agent."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from math import isfinite
from typing import TYPE_CHECKING

import httpx
import openai

from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.completion_errors import EmptyTruncatedResponseError
from pr_agent.algo.ai_handlers.completion_results import CompletionResult
from pr_agent.algo.ai_handlers.completion_retry import retry_sdk_completion
from pr_agent.algo.ai_handlers.providers.openai_compatible import build_openai_chat_model
from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
from pr_agent.algo.run_details import record_ai_call
from pr_agent.config_loader import get_settings

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AnyMessage, UsageMetadata


async def run_agent_attempt(model: BaseChatModel, messages: list[dict]) -> list[AnyMessage]:
    """Run one tool-free model step and return the resulting messages."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langsmith import tracing_context

    with tracing_context(enabled=False):
        agent = create_agent(
            model,
            tools=[],
            middleware=[ModelCallLimitMiddleware(run_limit=1, exit_behavior="error")],
        )
        state = await agent.ainvoke({"messages": messages})
    return state["messages"]


async def complete_agent_attempt(
    model: str,
    messages: list[dict],
    *,
    http_client_factory: Callable[[], httpx.AsyncClient],
    build_model: Callable[[httpx.AsyncClient], Awaitable[BaseChatModel]],
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run one attempt and return its validated result and reported usage."""
    async with http_client_factory() as http_client:
        chat_model = await build_model(http_client)
        response = (await run_agent_attempt(chat_model, messages))[-1]

    result = CompletionResult.from_message(response)
    if not result.text or result.text.isspace():
        error_type = EmptyTruncatedResponseError if result.finish_reason == "length" else openai.APIError
        raise error_type(
            f"Empty content in model response (finish_reason: {result.finish_reason})",
            request=httpx.Request("POST", model),
            body=None,
        )
    return result, response.usage_metadata


class AgentAIHandler(BaseAiHandler):
    """Programmatic API-key handler for GPT-4o on Chat Completions."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout: float,
        http_client_factory: Callable[[], httpx.AsyncClient] = httpx.AsyncClient,
    ):
        if model not in ("gpt-4o", "openai/gpt-4o"):
            raise ValueError("AgentAIHandler requires gpt-4o or openai/gpt-4o")
        if not base_url or not base_url.strip() or not api_key or not api_key.strip():
            raise ValueError("AgentAIHandler requires an explicit base URL and API key")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
            raise ValueError("AgentAIHandler timeout must be a positive finite number of seconds")
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._timeout = timeout
        self._http_client_factory = http_client_factory

    @property
    def deployment_id(self) -> None:
        return None

    async def chat_completion(
        self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str | None = None,
    ) -> tuple[str, str | None]:
        if model != self._model:
            raise ValueError("AgentAIHandler requires the model selected at construction")
        if img_path:
            raise ValueError("AgentAIHandler supports text prompts")

        messages = self.build_request_messages(model, system, user)
        return await self._chat_completion_with_retry(model, messages, temperature)

    @retry_sdk_completion(lambda: get_settings())
    async def _chat_completion_with_retry(
        self, model: str, messages: list[dict], temperature: float,
    ) -> tuple[str, str | None]:
        request = CompletionRequest(
            model=model, transport_model=model, messages=messages, timeout=self._timeout,
            streaming=False, temperature=temperature,
        )
        route = CompletionRoute("openai", "openai", model)

        async def build_model(http_client):
            return await build_openai_chat_model(
                request, route, base_url=self._base_url, api_key=self._api_key, http_async_client=http_client,
            )

        result, usage = await complete_agent_attempt(
            model, messages, http_client_factory=self._http_client_factory, build_model=build_model,
        )
        record_ai_call(
            {
                "prompt_tokens": usage["input_tokens"],
                "completion_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
            } if usage is not None else None,
            model=model,
        )
        return result.text, result.finish_reason
