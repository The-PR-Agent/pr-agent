from abc import ABC, abstractmethod
from datetime import date

from pr_agent.algo.instruction_context import append_protected_system_instructions


def api_version_text(api_version):
    """Return an API version setting as text.

    Dynaconf parses environment values as TOML, so an unquoted date-shaped Azure version such as
    OPENAI__API_VERSION=2024-06-01 arrives as a date, which the Azure clients reject.
    """
    return api_version.isoformat() if isinstance(api_version, date) else api_version


def resolve_ai_handler_factory(ai_handler=None):
    """Return the injected handler factory, else PRAgent's configured default.

    PRAgent is imported lazily because it imports the commands that call this.
    """
    if ai_handler is None:
        from pr_agent.agent.pr_agent import PRAgent

        ai_handler = PRAgent().ai_handler
    return ai_handler


class BaseAiHandler(ABC):
    """
    This class defines the interface for an AI handler to be used by the PR Agents.
    """

    @abstractmethod
    def __init__(self):
        pass

    @property
    @abstractmethod
    def deployment_id(self):
        pass

    def prompt_cache_active(self, model: str, *, prompt_tokens: int | None = None) -> bool:
        """Whether the handler expects Anthropic-style prompt caching for this call.

        Only the LiteLLM Claude path can know; other handlers keep the plain
        parallel chunk dispatch.
        """
        return False

    def build_request_messages(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        image_path: str | None = None,
    ) -> list[dict]:
        """Build the text-only message payload dispatched by the base handler contract."""
        system_prompt = append_protected_system_instructions(system_prompt)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    @abstractmethod
    async def chat_completion(self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str = None):
        """
        This method should be implemented to return a chat completion from the AI model.
        Args:
            model (str): the name of the model to use for the chat completion
            system (str): the system message string to use for the chat completion
            user (str): the user message string to use for the chat completion
            temperature (float): the temperature to use for the chat completion
        """
        pass
