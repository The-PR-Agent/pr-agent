"""Plan model routes, messages, and request controls."""

import json
from collections.abc import Mapping
from dataclasses import dataclass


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


def merge_extra_body_options(kwargs: dict, extra_body: str | bytes | bytearray | None) -> dict:
    """Merge configured request options after validating all their keys."""
    allowed_extra_body_keys = {"processing_mode", "service_tier", "chat_template_kwargs", "thinking_token_budget"}
    if extra_body:
        try:
            options = json.loads(extra_body)
            if not isinstance(options, dict):
                raise ValueError("LITELLM.EXTRA_BODY must be a JSON object")
            unsupported_keys = set(options.keys()) - allowed_extra_body_keys
            if unsupported_keys:
                raise ValueError(
                f"LITELLM.EXTRA_BODY contains unsupported keys: {', '.join(unsupported_keys)}. "
                f"Allowed keys: {', '.join(allowed_extra_body_keys)}"
            )
            colliding_keys = kwargs.keys() & options.keys()
            if colliding_keys:
                raise ValueError(f"LITELLM.EXTRA_BODY cannot override existing parameters: {', '.join(colliding_keys)}")
            kwargs.update(options)
        except json.JSONDecodeError as e:
            raise ValueError(f"LITELLM.EXTRA_BODY contains invalid JSON: {str(e)}") from e
    return kwargs
