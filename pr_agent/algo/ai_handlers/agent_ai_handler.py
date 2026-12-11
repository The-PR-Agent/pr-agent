"""Run a model attempt through a LangChain agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AnyMessage


async def run_agent_attempt(model: BaseChatModel, messages: list[dict]) -> list[AnyMessage]:
    """Run one tool-free model step and return the resulting messages."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelCallLimitMiddleware

    agent = create_agent(
        model,
        tools=[],
        middleware=[ModelCallLimitMiddleware(run_limit=1, exit_behavior="error")],
    )
    state = await agent.ainvoke({"messages": messages})
    return state["messages"]
