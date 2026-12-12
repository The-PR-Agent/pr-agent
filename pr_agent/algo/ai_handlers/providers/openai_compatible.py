"""Build chat models for OpenAI-compatible endpoints."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from httpx import AsyncClient
    from langchain_openai import ChatOpenAI
    from openai import AsyncOpenAI, Omit

    from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_AZURE_DEFAULT_API_VERSION = "2025-02-01-preview"
_AZURE_V1_API_VERSIONS = {"preview", "latest", "v1"}


async def build_openai_chat_model(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    http_async_client: AsyncClient,
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str | Omit] | None = None,
    api_version: str | None = None,
    azure_ad_token: str | None = None,
    azure_oidc: AzureOIDCExchange | None = None,
    probe: bool = False,
) -> ChatOpenAI:
    """Build a native Chat Completions model from a prepared request and owned credentials."""
    azure_api_version = None
    if route.transport == "azure":
        if route.provider != "azure" or not route.transport_model or not base_url:
            raise ValueError("Expected a resolved native Azure chat route")
        azure_api_version = api_version or _AZURE_DEFAULT_API_VERSION
        if azure_ad_token and azure_ad_token.startswith("oidc/"):
            if azure_oidc is None:
                raise ValueError("Azure chat requires a captured API key or literal Entra token")
            azure_ad_token = await azure_oidc.resolve_for_sdk(
                azure_ad_token, base_url=base_url, api_version=azure_api_version, api_key=api_key,
            )
        if not api_key and not azure_ad_token:
            raise ValueError("Azure chat requires a captured API key or literal Entra token")

        model = route.transport_model.removeprefix("azure/")
        if azure_api_version in _AZURE_V1_API_VERSIONS:
            base_url = base_url.rstrip("/")
            if not urlsplit(base_url).path.endswith("/openai/v1"):
                base_url += "/openai/v1"
            api_key = api_key or azure_ad_token or ""
    elif route.transport in ("openai", "vercel_ai_gateway") and route.transport_model == request.transport_model:
        model = request.transport_model.removeprefix(f"{route.transport}/")
        if route.provider == route.transport == "openai" and route.transport_model == "openai/responses/gpt-4o":
            if request.streaming:
                raise ValueError("Expected a non-streaming OpenAI Responses request")
            return build_openai_compatible_model(
                model="gpt-4o", base_url=base_url, api_key=api_key, http_async_client=http_async_client,
                timeout=request.timeout, temperature=request.temperature, service_tier=request.service_tier,
                max_completion_tokens=(
                    request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
                ),
                user=request.user[:64] if request.user is not None else None,
                organization=organization, project=project, default_headers=default_headers,
                extra_headers=extra_headers, use_responses_api=True,
            )
    else:
        raise ValueError("Expected a resolved OpenAI or Vercel chat route for the prepared model")

    # The SDK merges extra_body into the JSON request after building its standard parameters.
    extra_body = {
        name: value for name, value in (
            ("max_tokens", request.max_tokens), ("reasoning_effort", request.extra_body_reasoning_effort),
            ("repetition_penalty", request.repetition_penalty), ("processing_mode", request.processing_mode),
            ("chat_template_kwargs", request.chat_template_kwargs),
            ("thinking_token_budget", request.thinking_token_budget),
        ) if value is not None
    }
    return build_openai_compatible_model(
        model=model,
        base_url=base_url, api_key=api_key, http_async_client=http_async_client,
        timeout=request.timeout, temperature=request.temperature, reasoning_effort=request.reasoning_effort,
        streaming=request.streaming, organization=organization, project=project,
        default_headers=default_headers, extra_headers=extra_headers, extra_body=extra_body or None,
        max_completion_tokens=request.max_completion_tokens, seed=request.seed, service_tier=request.service_tier,
        user=request.user, azure_api_version=azure_api_version, azure_ad_token=azure_ad_token, probe=probe,
    )


def build_openai_compatible_model(
    *,
    model: str,
    base_url: str,
    api_key: str,
    http_async_client: AsyncClient,
    timeout: float | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    max_completion_tokens: int | None = None,
    seed: int | None = None,
    service_tier: str | None = None,
    user: str | None = None,
    extra_body: Mapping[str, object] | None = None,
    probe: bool = False,
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str | Omit] | None = None,
    streaming: bool = False,
    azure_api_version: str | None = None,
    azure_ad_token: str | None = None,
    use_responses_api: bool = False,
) -> ChatOpenAI:
    """Use Chat Completions with the caller's request-scoped HTTP client."""
    from langchain_openai import ChatOpenAI

    from pr_agent.algo.ai_handlers.providers._openai_chat_completions import (
        AzureChatCompletionsClient,
        OpenAIChatCompletionsClient,
        OpenAIProbeCompletionsClient,
        OpenAIStreamingChatModel,
    )

    # Health probes retain the legacy SDK retries within one agent step.
    client_options = {
        "api_key": api_key, "admin_api_key": "", "organization": "", "project": "",
        "webhook_secret": "", "http_client": http_async_client, "timeout": timeout,
        "max_retries": 2 if probe else 0,
    }
    if azure_api_version is None or azure_api_version in _AZURE_V1_API_VERSIONS:
        client_class = OpenAIProbeCompletionsClient if probe else OpenAIChatCompletionsClient
        client = client_class(base_url=base_url, **client_options)
    else:
        from openai.lib.azure import API_KEY_SENTINEL

        # Match Azure's direct deployment URLs as well as resource endpoints.
        endpoint = {"base_url" if "/openai/deployments" in base_url else "azure_endpoint": base_url}
        client_options["api_key"] = api_key if azure_ad_token is None else None
        client = AzureChatCompletionsClient(
            **endpoint, **client_options, api_version=azure_api_version, azure_ad_token=azure_ad_token,
        )
        # Older SDKs can fill the unused credential from the environment.
        # Restore only the selected credential on this request-owned client.
        client._azure_ad_token = azure_ad_token
        client.api_key = api_key if azure_ad_token is None else API_KEY_SENTINEL
    # Classic Azure adds auth per call. Azure v1 also needs explicit auth
    # omissions in this layer for the SDK to recognize them.
    layers = (default_headers or {},) if azure_api_version is not None else (default_headers or {}, extra_headers or {})
    sdk_names = _set_request_headers(client, organization, project, *layers)
    if use_responses_api:
        from pr_agent.algo.ai_handlers.providers.openai_responses import OpenAIResponsesChatModel as ChatOpenAI

    model_kwargs = {"user": user} if user is not None else {}
    if azure_api_version is not None and extra_headers:
        model_kwargs["extra_headers"] = {
            sdk_names.get(name.lower(), name.lower()): value for name, value in extra_headers.items()
        }

    # An async credential keeps ChatOpenAI from creating a separate sync client.
    async def request_api_key() -> str:
        return api_key

    chat_class = OpenAIStreamingChatModel if streaming else ChatOpenAI
    return chat_class(
        model=model,
        base_url=base_url,
        api_key=request_api_key,
        openai_proxy=None,
        http_async_client=http_async_client,
        async_client=client.chat.completions,
        root_async_client=client,
        timeout=timeout,
        max_retries=0,
        use_responses_api=use_responses_api,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        max_completion_tokens=max_completion_tokens,
        seed=seed,
        service_tier=service_tier,
        model_kwargs=model_kwargs,
        extra_body=extra_body,
        **({"streaming": True, "stream_usage": True} if streaming else {}),
    )


def _set_request_headers(
    client: AsyncOpenAI, organization: str | None, project: str | None,
    *header_layers: Mapping[str, str | Omit],
) -> dict[str, str]:
    from openai import Omit

    # Even explicit default_headers are merged with OPENAI_CUSTOM_HEADERS by
    # the SDK constructor. Replace that layer on this request-owned instance.
    if not hasattr(client, "_custom_headers"):
        raise RuntimeError("The installed OpenAI SDK cannot isolate request headers")
    client._custom_headers = {}
    sdk_names = {name.lower(): name for name in client.default_headers}
    sdk_names["authorization"] = "Authorization"
    sdk_names["api-key"] = "api-key"
    headers: dict[str, str | Omit] = {
        "openai-organization": organization if organization is not None else Omit(),
        "openai-project": project if project is not None else Omit(),
    }
    for layer in header_layers:
        headers.update((name.lower(), value) for name, value in layer.items())
    client._custom_headers = {sdk_names.get(name, name): value for name, value in headers.items()}
    return sdk_names


async def count_openai_input_tokens(
    model: str, patch: str, *, base_url: str, api_key: str, timeout: float,
    http_client_factory: Callable[[], AsyncClient],
) -> int:
    """Use the Responses input count without invoking a generation API."""
    import httpx
    import openai
    from pydantic import TypeAdapter

    async def count_once() -> int:
        async with http_client_factory() as http_client:
            client = openai.AsyncOpenAI(
                base_url=base_url, api_key=api_key, admin_api_key="", organization="", project="", webhook_secret="",
                http_client=http_client, timeout=timeout, max_retries=0,
            )
            _set_request_headers(client, None, None)
            response = await client.responses.input_tokens.with_raw_response.count(
                model=model, input=[{"role": "user", "content": patch}], instructions="system",
            )
            if response.status_code != 200:
                return 0
            return TypeAdapter(int).validate_python(response.http_response.json().get("input_tokens", 0))

    try:
        return await count_once()
    except openai.APIConnectionError as error:
        # The legacy HTTP client opens a fresh connection on this error alone.
        if not isinstance(error.__cause__, httpx.ConnectError):
            raise
    return await count_once()
