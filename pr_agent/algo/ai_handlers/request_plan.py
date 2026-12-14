"""Plan model routes, messages, and request controls."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pr_agent.algo import GPT6_MODELS, GPT6_PROVIDER_BRIDGE_MODELS


@dataclass(frozen=True)
class CompletionRoute:
    """Provider and transport selected for a completion request."""

    provider: str | None
    transport: str | None
    transport_model: str | None


@dataclass(frozen=True)
class CompletionRequest:
    """Prepared chat inputs independent of endpoint credentials and provider bookkeeping."""

    model: str
    transport_model: str
    messages: list[dict] | None
    timeout: float | None
    streaming: bool
    temperature: float | None = None
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    seed: int | None = None
    service_tier: str | None = None
    extra_body_reasoning_effort: str | None = None
    user: str | None = None
    repetition_penalty: float | None = None
    processing_mode: str | None = None
    chat_template_kwargs: dict[str, object] | None = None
    thinking_token_budget: int | None = None
    thinking: dict[str, str | int] | None = None
    output_config: dict[str, str] | None = None
    cache_control_injection_points: list[object] | None = None
    bedrock_model_id: str | None = None
    bedrock_nontext_options: tuple[str, ...] = ()
    openrouter_reasoning: dict[str, object] | None = None
    openrouter_provider: dict[str, object] | None = None
    bedrock_guardrail_config: dict[str, str] | None = None


def strip_openai_azure_prefixes(model: str) -> str:
    """Strip stacked OpenAI/Azure routing prefixes, which Azure mode can prepend to a configured one."""
    while model.startswith(("openai/", "azure/")):
        model = model.removeprefix("openai/").removeprefix("azure/")
    return model


def gpt6_model_name(model: str) -> str | None:
    """Return the supported native GPT-6 model name without changing gateway model IDs."""
    if model.startswith(("azure_ai/", "aiohttp_openai/")):
        provider_model = model.split("/", 1)[1].removesuffix("_thinking")
        return provider_model if provider_model in GPT6_PROVIDER_BRIDGE_MODELS else None
    model = strip_openai_azure_prefixes(model).removesuffix("_thinking")
    return model if model in GPT6_MODELS else None


def output_token_limit_param(model: str, provider: str | None = None) -> str:
    """Return the completion-limit parameter used by the normalized request model."""
    if provider in ("azure_text", "text-completion-openai"):
        return "max_tokens"
    if (
        provider not in (None, "openai", "azure", "azure_ai", "openrouter")
        and gpt6_model_name(model) in GPT6_PROVIDER_BRIDGE_MODELS
    ):
        return "max_tokens"
    if model.startswith("openrouter/"):
        return (
            "max_completion_tokens"
            if gpt6_model_name(model.removeprefix("openrouter/")) == "gpt-6-astra"
            else "max_tokens"
        )
    return "max_completion_tokens" if gpt6_model_name(model) else "max_tokens"


def route_azure_model(
    model: str,
    deployment_id: str | None,
    *,
    provider_aliases: Mapping[str, str],
) -> str:
    """Rewrite model names in Azure mode while preserving other provider routes."""
    if "/" not in model:
        return "azure/" + model
    provider, model_name = model.split("/", 1)
    if provider not in ("azure_text", "openai") and provider_aliases.get(provider) != "openai":
        return model
    if provider in ("text-completion-openai", "azure_text"):
        return f"azure_text/{deployment_id or model_name}"
    return f"azure/{model_name}"


def build_message_payload(
    system_prompt: str,
    user_prompt: str,
    *,
    combine_prompts: bool,
    image_path: str | None = None,
) -> list[dict]:
    """Preserve the selected prompt roles and attach any image to the user message."""
    messages: list[dict] = []
    if combine_prompts:
        user_prompt = f"{system_prompt}\n\n\n{user_prompt}"
    else:
        messages.append({"role": "system", "content": system_prompt})

    content: str | list[dict] = user_prompt
    if image_path:
        content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": image_path}},
        ]
    messages.append({"role": "user", "content": content})
    return messages


def split_system_prompt_for_skills_cache(
    messages: list[dict], injection_points: list, render_prefix: Callable[[], str], *, omit_empty_suffix: bool = False,
) -> None:
    """Add a cache breakpoint at the end of the shared skills prefix when a system point targets the system message."""
    system_point = next(
        (point for point in injection_points if isinstance(point, dict) and point.get("role") == "system"), None,
    )
    if system_point is None:
        return
    system_index = next((index for index, message in enumerate(messages) if message.get("role") == "system"), None)
    if system_index is None:
        return
    content = messages[system_index].get("content")
    if not isinstance(content, str):
        return
    prefix = render_prefix()
    if not prefix or not content.startswith(prefix):
        return
    control = system_point.get("control") or {"type": "ephemeral"}
    suffix = content[len(prefix):]
    blocks = [{"type": "text", "text": prefix, "cache_control": control}]
    if suffix or not omit_empty_suffix:
        blocks.append({"type": "text", "text": suffix, "cache_control": control})
    messages[system_index]["content"] = blocks


def merge_extra_body_options(kwargs: dict, extra_body: str | bytes | bytearray | None) -> dict:
    """Merge configured request options after validating all their keys."""
    allowed_extra_body_keys = {"processing_mode", "service_tier", "chat_template_kwargs", "thinking_token_budget"}
    if extra_body:
        try:
            options = json.loads(extra_body)
            if not isinstance(options, dict):
                raise ValueError("AI.EXTRA_BODY must be a JSON object")
            unsupported_keys = set(options.keys()) - allowed_extra_body_keys
            if unsupported_keys:
                raise ValueError(
                f"AI.EXTRA_BODY contains unsupported keys: {', '.join(unsupported_keys)}. "
                f"Allowed keys: {', '.join(allowed_extra_body_keys)}"
            )
            colliding_keys = kwargs.keys() & options.keys()
            if colliding_keys:
                raise ValueError(f"AI.EXTRA_BODY cannot override existing parameters: {', '.join(colliding_keys)}")
            kwargs.update(options)
        except json.JSONDecodeError as e:
            raise ValueError(f"AI.EXTRA_BODY contains invalid JSON: {str(e)}") from e
    return kwargs
