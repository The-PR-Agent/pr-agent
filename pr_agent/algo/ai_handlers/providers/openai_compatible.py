"""Build chat models for OpenAI-compatible endpoints."""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pr_agent.algo import GROK_REASONING_EFFORT_LEVELS
from pr_agent.algo.run_details import read_positive_response_cost

if TYPE_CHECKING:
    from httpx import AsyncClient, Response
    from langchain_core.language_models import BaseChatModel
    from langchain_openai import ChatOpenAI
    from openai import AsyncOpenAI, Omit

    from pr_agent.algo.ai_handlers.providers._openai_chat_completions import ChatStatusProvider
    from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange
    from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute

_AZURE_DEFAULT_API_VERSION = "2025-02-01-preview"
_AZURE_V1_API_VERSIONS = {"preview", "latest", "v1"}
TEXT_COMPLETION_TRANSPORTS = ("text-completion-openai", "azure_text")
_MANTLE_CHAT_MODEL = "bedrock_mantle/openai.gpt-oss-120b"
_EFFORT_LEVELS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
STANDARD_CHAT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "sambanova": "https://api.sambanova.ai/v1",
    "deepinfra": "https://api.deepinfra.com/v1/openai",
    "databricks": "",
}
COMPATIBLE_CHAT_BASE_URLS = {
    **STANDARD_CHAT_BASE_URLS,
    "mistral": "https://api.mistral.ai/v1",
    "deepseek": "https://api.deepseek.com/beta",
    "together_ai": "https://api.together.ai/v1",
    "fireworks_ai": "https://api.fireworks.ai/inference/v1",
    "xai": "https://api.x.ai/v1",
    "perplexity": "https://api.perplexity.ai",
    "cerebras": "https://api.cerebras.ai/v1",
    "volcengine": "https://ark.cn-beijing.volces.com/api/v3",
    "custom_openai": "",
    # Hosted and Studio routes need explicit endpoints. Local engines have fixed loopback defaults.
    "hosted_vllm": "",
    "lm_studio": "",
    "llamafile": "http://127.0.0.1:8080/v1",
    "docker_model_runner": "http://localhost:22088/engines/llama.cpp",
}
DIRECT_OPENAI_CHAT_MODELS = ("gpt-6.1-sol", "gpt-6-luna", "gpt-6.3-astra")
DIRECT_OPENAI_CHAT_BASE_URL = "https://api.openai.com/v1"
MISTRAL_CHAT_MODELS = ("mistral-small-latest", "mistral-medium-latest")
DEEPSEEK_CHAT_MODELS = ("deepseek-v4-pro", "deepseek-v4-flash")
XAI_CHAT_MODELS = ("grok-4.6", "grok-4.5", "grok-4.5-latest", "grok-build-latest")
TOGETHER_CHAT_MODELS = ("meta-models/Muse-Glimmer-30B",)
FIREWORKS_CHAT_MODELS = ("accounts/fireworks/models/gpt-oss-120b",)
CEREBRAS_CHAT_MODELS = ("gpt-oss-120b",)
# Reasoning efforts LiteLLM sends to DeepSeek beside thinking enabled. "none" sends only thinking disabled.
_DEEPSEEK_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
# Direct Responses reasoning models whose legacy request is reproduced exactly.
_OPENAI_RESPONSES_REASONING_MODELS = ("gpt-6.1-sol", "gpt-6-sol", "gpt-6-luna", "o3", "o4-mini")
# Legacy keyless Authorization values: the captured-endpoint guard placeholder or LiteLLM's per-provider default.
_KEYLESS_API_KEYS = {
    "hosted_vllm": "dummy_key", "lm_studio": "dummy_key", "llamafile": "fake-api-key",
    "docker_model_runner": "dummy-key",
}


def read_xai_chat_cost(usage: object) -> Decimal | None:
    """Read finalized xAI billing in USD, preserving the common positive-cost policy."""
    if isinstance(usage, dict):
        ticks = usage.get("cost_in_usd_ticks")
        if type(ticks) is int and ticks >= 0:
            # One USD is 10 billion ticks. https://docs.grok.com/developers/cost-tracking
            usage = {**usage, "cost": Decimal(f"{ticks}e-10")}
    return read_positive_response_cost(None, usage)


def _build_named_compatible_chat(
    request: CompletionRequest, route: CompletionRoute, *, base_url: str, api_key: str,
    http_async_client: AsyncClient, extra_headers: Mapping[str, str | Omit] | None,
    organization: str | None = None, project: str | None = None, default_headers: Mapping[str, str] | None = None,
    probe: bool = False,
) -> ChatOpenAI:
    from openai import Omit

    provider = route.transport
    model = request.transport_model.removeprefix(f"{provider}/")
    api_key = api_key or _KEYLESS_API_KEYS.get(provider, api_key)
    fireworks = provider == "fireworks_ai" and model in FIREWORKS_CHAT_MODELS
    cerebras = provider == "cerebras" and model in CEREBRAS_CHAT_MODELS
    if (
        provider != route.provider or route.transport_model != request.transport_model
        or (provider != "custom_openai" and model == request.transport_model)
        or request.transport_model == "custom_openai"
        or not model.strip() or model.startswith(("responses/", "messages/", "text-completion/", "text/"))
        or (provider == "fireworks_ai" and not model.startswith("accounts/"))
        or (provider == "mistral" and "magistral" in model.lower())
        or not api_key.strip()
        or (api_key == "dummy_key" and provider not in _KEYLESS_API_KEYS)  # Legacy missing-key sentinel.
    ):
        raise ValueError("Expected a resolved OpenAI-compatible Chat Completions route and API key")
    if request.streaming or not request.messages or any(
        set(message) != {"role", "content"} or message["role"] not in ("system", "user")
        or not isinstance(message["content"], str) for message in request.messages
    ):
        raise ValueError("OpenAI-compatible Chat Completions requires a prepared non-streaming text request")
    if (
        request.bedrock_nontext_options
        or any(
            name.lower() in ("authorization", "api-key", "x-api-key")
            for headers in (default_headers, extra_headers) for name in headers or {}
        )
        or (request.user is not None and not (fireworks or cerebras))
        or any(value is not None for value in (
            request.max_completion_tokens, request.seed, request.service_tier, request.extra_body_reasoning_effort,
            request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
            request.thinking_token_budget, request.output_config,
            request.cache_control_injection_points, request.bedrock_model_id, request.openrouter_reasoning,
            request.openrouter_provider,
        ))
    ):
        raise ValueError("Unsupported prepared OpenAI-compatible Chat Completions options")

    reasoning_effort, thinking = request.reasoning_effort, request.thinking
    deepseek = provider == "deepseek" and model in DEEPSEEK_CHAT_MODELS
    xai = provider == "xai" and model in XAI_CHAT_MODELS
    together = provider == "together_ai" and model in TOGETHER_CHAT_MODELS
    if thinking is not None or deepseek:
        # DeepSeek thinking is enabled with an effort or disabled without one. A health probe sends neither.
        if not deepseek or (thinking, reasoning_effort) not in (
            (None, None), ({"type": "disabled"}, None),
            *(({"type": "enabled"}, effort) for effort in _DEEPSEEK_EFFORTS),
        ):
            raise ValueError("Unsupported prepared OpenAI-compatible thinking options")
    elif reasoning_effort is not None:
        if reasoning_effort not in _EFFORT_LEVELS or (
            provider != "bedrock_mantle"
            and not (provider == "mistral" and model in MISTRAL_CHAT_MODELS)
            and not (xai and reasoning_effort in GROK_REASONING_EFFORT_LEVELS[model])
            and not (fireworks or cerebras)
        ):
            raise ValueError("Unsupported prepared OpenAI-compatible reasoning effort")
        if provider == "mistral" and reasoning_effort != "none":
            # Verified Mistral models accept only none and high.
            reasoning_effort = "high"

    base_url = base_url or COMPATIBLE_CHAT_BASE_URLS[provider]
    if provider not in ("lm_studio", "llamafile", "docker_model_runner", "custom_openai"):
        base_url = base_url.rstrip("/")
    try:
        endpoint = urlsplit(base_url)
    except ValueError:
        raise ValueError("Invalid endpoint for OpenAI-compatible Chat Completions") from None
    if (
        endpoint.scheme not in ("https", "http") or not endpoint.hostname or endpoint.username is not None
        or endpoint.query or endpoint.fragment
    ):
        raise ValueError("Expected an HTTP endpoint for OpenAI-compatible Chat Completions")
    chat_path = "/chat/completions"
    if provider == "mistral":
        if chat_path in endpoint.path:
            raise ValueError("Mistral Chat Completions requires a base endpoint")
        if not endpoint.path.endswith("/v1"):
            base_url += "/v1"
    elif provider in ("deepseek", "together_ai", "fireworks_ai", "xai", "hosted_vllm", "bedrock_mantle"):
        # These legacy transports also recognize chat/completions embedded in the path.
        terminal_path = endpoint.path.endswith(chat_path)
        if provider != "deepseek" and chat_path.removeprefix("/") in endpoint.path and not terminal_path:
            raise ValueError("Unsupported OpenAI-compatible Chat Completions endpoint path")
        base_url = base_url.removesuffix(chat_path)

    # These legacy Chat Completions routes omit stream for a non-streaming request.
    extra_body: dict[str, object] = {"stream": Omit()}
    if request.max_tokens is not None:
        extra_body["max_tokens"] = request.max_tokens
    if thinking is not None:
        extra_body["thinking"] = thinking
    return build_openai_compatible_model(
        model=model, base_url=base_url, api_key=api_key, http_async_client=http_async_client,
        timeout=request.timeout, temperature=request.temperature, reasoning_effort=reasoning_effort,
        organization=organization, project=project, default_headers=default_headers,
        extra_headers=extra_headers, extra_body=extra_body, mantle=provider == "bedrock_mantle", probe=probe,
        user=request.user, isolated_transport=provider in STANDARD_CHAT_BASE_URLS,
        chat_status_provider="openai" if provider in STANDARD_CHAT_BASE_URLS else provider if (
            (
                (provider == "mistral" and model in MISTRAL_CHAT_MODELS)
                or deepseek or xai or together or fireworks or cerebras
            )
            and base_url == COMPATIBLE_CHAT_BASE_URLS[provider]
        ) else None,
        verify_mistral_usage=(
            provider == "mistral" and model in MISTRAL_CHAT_MODELS
            and base_url == COMPATIBLE_CHAT_BASE_URLS["mistral"]
        ),
    )


def verified_azure_responses_endpoint(base_url: str, api_version: str | None) -> bool:
    """Whether the API version and direct endpoint form are the verified Azure Responses routes."""
    endpoint = urlsplit(base_url)
    expected_paths = ("", "/openai/v1", "/openai/v1/responses") if api_version == "v1" else ("",)
    return (
        api_version in ("2025-04-01-preview", "v1") and endpoint.scheme == "https" and bool(endpoint.hostname)
        and endpoint.username is None and not endpoint.query and not endpoint.fragment
        and endpoint.path.rstrip("/") in expected_paths
        and not f".{endpoint.hostname.rstrip('.')}".endswith(".gateway.ai.cloudflare.com")
    )


def is_direct_openai_chat_stream(request: CompletionRequest, route: CompletionRoute, base_url: str) -> bool:
    """Identify the configured first-party text stream that has verified parsing and usage parity."""
    return (
        request.streaming and route.provider == route.transport == "openai"
        and request.transport_model == route.transport_model
        and request.transport_model in DIRECT_OPENAI_CHAT_MODELS
        and base_url.rstrip("/") == DIRECT_OPENAI_CHAT_BASE_URL
        and bool(request.messages)
        and all(
            message.get("role") in ("system", "user") and isinstance(message.get("content"), str)
            for message in request.messages
        )
    )


def verified_azure_chat_stream_endpoint(base_url: str, api_version: str | None) -> bool:
    """Check the canonical Azure resource origin and the path for the selected Chat API version."""
    if not base_url.isascii() or re.search(r"[\x00-\x20\x7f\\]", base_url):
        return False
    try:
        endpoint = urlsplit(base_url)
        port = endpoint.port
    except ValueError:
        return False
    host = endpoint.hostname or ""
    resource = re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.openai\.azure\.com", host)
    if (
        endpoint.scheme != "https" or resource is None or port not in (None, 443)
        or endpoint.netloc.lower() not in (host, f"{host}:443") or endpoint.query or endpoint.fragment
    ):
        return False
    path = endpoint.path.rstrip("/")
    if api_version == "v1":
        return path in ("", "/openai/v1")
    if api_version is not None and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:-preview)?", api_version) is None:
        return False
    if not path:
        return True
    deployment = path.removeprefix("/openai/deployments/")
    return (
        path.startswith("/openai/deployments/") and deployment not in (".", "..")
        and re.fullmatch(r"[A-Za-z0-9._-]+", deployment) is not None
    )



def is_azure_chat_stream(
    request: CompletionRequest, route: CompletionRoute, base_url: str, api_version: str | None,
) -> bool:
    """Identify the verified Azure GPT-4o text stream without changing other prepared stream routes."""
    return (
        request.streaming and route.provider == route.transport == "azure"
        and request.transport_model == "azure/gpt-4o"
        and (re.fullmatch(r"[A-Za-z0-9._-]+", route.transport_model) is not None
             or route.transport_model == "azure/gpt-4o")
        and route.transport_model not in (".", "..")
        and verified_azure_chat_stream_endpoint(base_url, api_version)
        and bool(request.messages)
        and all(
            message.get("role") in ("system", "user") and isinstance(message.get("content"), str)
            for message in request.messages
        )
    )


def is_azure_chat_isolated(
    request: CompletionRequest, route: CompletionRoute, base_url: str, api_version: str | None,
) -> bool:
    """Identify the verified first-party Azure GPT-4o non-stream Chat route whose SDK owns auth and redirects."""
    return (
        not request.streaming and route.provider == route.transport == "azure"
        and request.transport_model == "azure/gpt-4o"
        and verified_azure_chat_stream_endpoint(base_url, api_version)
    )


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
    mantle_region: str | None = None,
    probe: bool = False,
) -> BaseChatModel:
    """Build a native Chat Completions model from a prepared request and owned credentials."""
    oidc_selector = (azure_ad_token or "").startswith("oidc/")
    # An OIDC selector streams only with its captured exchange. An exchange without a selector never applies.
    has_oidc_exchange = azure_oidc is not None
    azure_stream = is_azure_chat_stream(request, route, base_url, api_version) and oidc_selector == has_oidc_exchange
    azure_isolated = is_azure_chat_isolated(request, route, base_url, api_version)
    if route.transport in TEXT_COMPLETION_TRANSPORTS:
        from pr_agent.algo.ai_handlers.providers.openai_text_completions import build_openai_text_completions_model

        if probe:
            raise ValueError("Health probes do not support text completions")
        return build_openai_text_completions_model(
            request, route, base_url=base_url, api_key=api_key, http_async_client=http_async_client,
            organization=organization, project=project, default_headers=default_headers,
            extra_headers=extra_headers, api_version=api_version, azure_ad_token=azure_ad_token,
            azure_oidc=azure_oidc,
        )
    if route.transport == "bedrock_mantle":
        if request.transport_model != _MANTLE_CHAT_MODEL or not re.fullmatch(r"[a-z0-9-]{1,63}", mantle_region or ""):
            raise ValueError("Expected the prepared Bedrock Mantle Chat Completions model and captured region")
        regional_base = f"https://bedrock-mantle.{mantle_region}.api.aws/v1"
        base_url = base_url or regional_base
        if probe and base_url.rstrip("/") != regional_base:
            raise ValueError("Bedrock Mantle probes require the captured AWS regional endpoint")
    if route.transport == "bedrock_mantle" or (
        route.transport in COMPATIBLE_CHAT_BASE_URLS
        and (not probe or route.transport in (
            "mistral", "deepseek", "xai", "together_ai", "fireworks_ai", "cerebras", *STANDARD_CHAT_BASE_URLS,
        ))
    ):
        account = dict(organization=organization, project=project, default_headers=default_headers) if (
            route.transport == "custom_openai"
        ) else {}
        return _build_named_compatible_chat(
            request, route, base_url=base_url, api_key=api_key,
            http_async_client=http_async_client, extra_headers=extra_headers, probe=probe, **account,
        )
    azure_api_version = None
    if route.transport == "azure":
        if route.provider != "azure" or not route.transport_model or not base_url:
            raise ValueError("Expected a resolved native Azure chat route")
        if route.transport_model == request.transport_model == "azure/responses/gpt-4o":
            v1 = api_version == "v1"
            if request.streaming or not verified_azure_responses_endpoint(base_url, api_version):
                raise ValueError("Expected a verified non-streaming Azure Responses endpoint")
            endpoint = urlsplit(base_url)
            oidc = not api_key and (azure_ad_token or "").startswith("oidc/")
            if not (api_key or azure_ad_token) or (oidc and azure_oidc is None):
                raise ValueError("Azure Responses requires a captured API key or Entra token")
            if any(value is not None for value in (
                request.reasoning_effort, request.extra_body_reasoning_effort, request.service_tier,
                request.repetition_penalty, request.processing_mode, request.chat_template_kwargs,
                request.thinking_token_budget, request.thinking, request.output_config,
                request.cache_control_injection_points, request.bedrock_model_id, request.openrouter_reasoning,
                request.openrouter_provider,
            )) or request.bedrock_nontext_options:
                raise ValueError("Unsupported prepared Azure Responses options")
            if oidc:
                # LiteLLM resolves this on every call, without the Chat SDK client's token cache, in an executor
                # thread that a cancelled caller leaves running.
                azure_ad_token = await azure_oidc.resolve(azure_ad_token, defer_cancellation=False)
            return build_openai_compatible_model(
                model="gpt-4o", base_url=endpoint._replace(path="/openai/v1" if v1 else "/openai").geturl(),
                api_key=api_key, azure_ad_token=None if api_key else azure_ad_token, azure_api_version=api_version,
                http_async_client=http_async_client, timeout=request.timeout, temperature=request.temperature,
                max_completion_tokens=(
                    request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
                ),
                user=request.user[:64] if request.user is not None else None,
                organization=organization, project=project, default_headers=default_headers,
                extra_headers=extra_headers, use_responses_api=True, probe=probe,
            )
        azure_api_version = api_version or _AZURE_DEFAULT_API_VERSION
        if request.streaming and (probe or oidc_selector) and not azure_stream:
            # Refuse before any Entra exchange.
            raise ValueError("Expected a verified Azure Chat text stream with a captured key, token or OIDC exchange")
        if oidc_selector:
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
        if route.provider == route.transport == "openai" and request.transport_model.startswith("openai/responses/"):
            model = request.transport_model.removeprefix("openai/responses/")
            if model != "gpt-4o" and (
                # LiteLLM drops or rejects other temperatures and some efforts for these reasoning models.
                model not in _OPENAI_RESPONSES_REASONING_MODELS or request.temperature not in (None, 1)
                or request.reasoning_effort not in (
                    (None,) if probe else ("low", "medium", "high", "xhigh", "max")
                )
                or any(value is not None for value in (
                    request.extra_body_reasoning_effort, request.thinking, request.output_config,
                    request.cache_control_injection_points, request.bedrock_model_id,
                    request.openrouter_reasoning, request.openrouter_provider,
                )) or request.bedrock_nontext_options
            ):
                raise ValueError("Unsupported prepared OpenAI Responses model or options")
            if request.streaming:
                raise ValueError("Expected a non-streaming OpenAI Responses request")
            return build_openai_compatible_model(
                model=model, base_url=base_url, api_key=api_key, http_async_client=http_async_client,
                timeout=request.timeout, temperature=request.temperature, service_tier=request.service_tier,
                reasoning_effort=None if model == "gpt-4o" else request.reasoning_effort,
                max_completion_tokens=(
                    request.max_completion_tokens if request.max_completion_tokens is not None else request.max_tokens
                ),
                user=request.user[:64] if request.user is not None else None,
                organization=organization, project=project, default_headers=default_headers,
                extra_headers=extra_headers, use_responses_api=True, probe=probe,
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
        direct_streaming=azure_stream or is_direct_openai_chat_stream(request, route, base_url),
        isolated_transport=azure_isolated or (
            route.provider == route.transport == "openai" and base_url.rstrip("/") != DIRECT_OPENAI_CHAT_BASE_URL
        ),
        chat_status_provider=(
            route.transport if not request.streaming and route.provider == route.transport
            and (not probe or route.transport == "vercel_ai_gateway") else None
        ),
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
    direct_streaming: bool = False,
    isolated_transport: bool = False,
    azure_api_version: str | None = None,
    azure_ad_token: str | None = None,
    use_responses_api: bool = False,
    mantle: bool = False,
    verify_mistral_usage: bool = False,
    chat_status_provider: ChatStatusProvider | None = None,
) -> ChatOpenAI:
    """Use Chat Completions with the caller's request-scoped HTTP client."""
    from langchain_openai import ChatOpenAI

    from pr_agent.algo.ai_handlers.providers._openai_chat_completions import (
        AzureChatCompletionsClient,
        AzureProbeCompletionsClient,
        AzureStreamingChatModel,
        AzureStreamingProbeChatModel,
        BedrockMantleChatCompletionsClient,
        BedrockMantleProbeCompletionsClient,
        CerebrasChatCompletionsClient,
        CerebrasProbeCompletionsClient,
        DeepSeekChatCompletionsClient,
        DeepSeekProbeCompletionsClient,
        FireworksChatCompletionsClient,
        FireworksProbeCompletionsClient,
        MistralChatCompletionsClient,
        OpenAIChatCompletionsClient,
        OpenAIDirectStreamingChatModel,
        OpenAIProbeCompletionsClient,
        OpenAIStreamingChatModel,
        TogetherChatCompletionsClient,
        TogetherProbeCompletionsClient,
        VercelProbeCompletionsClient,
        XAIChatCompletionsClient,
        XAIProbeCompletionsClient,
    )

    if isolated_transport or direct_streaming:
        # The SDK supplies the captured headers and query. HTTPX must not merge in another identity.
        http_async_client.headers = {}
        http_async_client.params = {}
        http_async_client.cookies = {}

    # Health probes retain the legacy SDK retries within one agent step, except on routes whose legacy probe has none.
    client_options = {
        "api_key": api_key, "admin_api_key": "", "organization": "", "project": "",
        "webhook_secret": "", "http_client": http_async_client, "timeout": timeout,
        "max_retries": (
            2 if probe and not (
                use_responses_api or mantle
                or chat_status_provider in ("mistral", "deepseek", "xai", "together_ai", "fireworks_ai")
            ) else 0
        ),
    }
    azure_responses = azure_api_version is not None and use_responses_api
    if not azure_responses and (azure_api_version is None or azure_api_version in _AZURE_V1_API_VERSIONS):
        if use_responses_api:
            from pr_agent.algo.ai_handlers.providers.openai_responses import OpenAIResponsesClient

            client_class = OpenAIResponsesClient
        elif mantle:
            client_class = BedrockMantleProbeCompletionsClient if probe else BedrockMantleChatCompletionsClient
        elif probe:
            client_class = {
                "vercel_ai_gateway": VercelProbeCompletionsClient, "deepseek": DeepSeekProbeCompletionsClient,
                "xai": XAIProbeCompletionsClient, "together_ai": TogetherProbeCompletionsClient,
                "fireworks_ai": FireworksProbeCompletionsClient, "cerebras": CerebrasProbeCompletionsClient,
            }.get(chat_status_provider, OpenAIProbeCompletionsClient)
        elif chat_status_provider == "deepseek":
            client_class = DeepSeekChatCompletionsClient
        elif chat_status_provider == "xai":
            client_class = XAIChatCompletionsClient
        elif chat_status_provider == "together_ai":
            client_class = TogetherChatCompletionsClient
        elif chat_status_provider == "fireworks_ai":
            client_class = FireworksChatCompletionsClient
        elif chat_status_provider == "cerebras":
            client_class = CerebrasChatCompletionsClient
        elif verify_mistral_usage:
            client_class = MistralChatCompletionsClient
        else:
            client_class = OpenAIChatCompletionsClient
        client = client_class(base_url=base_url, **client_options)
        if use_responses_api:
            client.response_probe = probe
    else:
        from openai.lib.azure import API_KEY_SENTINEL

        if azure_responses:
            from pr_agent.algo.ai_handlers.providers.openai_responses import AzureResponsesClient

            client_class = AzureResponsesClient
        else:
            client_class = AzureProbeCompletionsClient if probe else AzureChatCompletionsClient
        # Match Azure's direct URLs as well as resource endpoints.
        direct_url = azure_responses or "/openai/deployments" in base_url
        endpoint = {"base_url" if direct_url else "azure_endpoint": base_url}
        client_options["api_key"] = api_key if azure_ad_token is None else None
        client = client_class(
            **endpoint, **client_options, api_version=azure_api_version, azure_ad_token=azure_ad_token,
        )
        # Older SDKs can fill the unused credential from the environment.
        # Restore only the selected credential on this request-owned client.
        client._azure_ad_token = azure_ad_token
        if azure_responses:
            client.response_probe = probe
        client.api_key = api_key if azure_ad_token is None else API_KEY_SENTINEL
    if chat_status_provider is not None and (
        not probe or chat_status_provider in ("mistral", "deepseek", "xai", "together_ai", "fireworks_ai", "cerebras")
    ):
        client._chat_status_provider = chat_status_provider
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

    if isolated_transport:
        client._isolated_transport = True
    if direct_streaming:
        client._direct_streaming = True
        if not probe:
            client._chat_status_provider = "azure" if azure_api_version is not None else "openai"

    # An async credential keeps ChatOpenAI from creating a separate sync client.
    async def request_api_key() -> str:
        return api_key

    if direct_streaming and azure_api_version is not None:
        chat_class = AzureStreamingProbeChatModel if probe else AzureStreamingChatModel
    elif direct_streaming and not probe:
        chat_class = OpenAIDirectStreamingChatModel
    else:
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
        **({"response_probe": True} if use_responses_api and probe else {}),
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


async def request_openai_input_count(
    model: str, patch: str, *, base_url: str, api_key: str, timeout: float, http_client: AsyncClient,
) -> Response:
    """Send one Responses input count without invoking a generation API."""
    import openai

    client = openai.AsyncOpenAI(
        base_url=base_url, api_key=api_key, admin_api_key="", organization="", project="", webhook_secret="",
        http_client=http_client, timeout=timeout, max_retries=0,
    )
    _set_request_headers(client, None, None)
    response = await client.responses.input_tokens.with_raw_response.count(
        model=model, input=[{"role": "user", "content": patch}], instructions="system",
    )
    return response.http_response
