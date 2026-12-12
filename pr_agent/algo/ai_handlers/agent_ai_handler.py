"""Run text chat through a LangChain agent."""

from __future__ import annotations

import os
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
import openai

from pr_agent.algo import run_details
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.completion_errors import EmptyTruncatedResponseError
from pr_agent.algo.ai_handlers.completion_results import CompletionResult
from pr_agent.algo.ai_handlers.completion_retry import retry_sdk_completion
from pr_agent.algo.ai_handlers.provider_settings import (
    PROVIDER_API_KEY_ENV_VARS,
    PROVIDER_SETTING_ALIASES,
    capture_azure_request_options,
    capture_openai_header_defaults,
    capture_openai_request_options,
    capture_request_headers,
    coerce_request_tokens,
    configured_request_output_cap,
    configured_request_seed,
    experimental_openai_raw_http_enabled,
)
from pr_agent.algo.ai_handlers.providers.bedrock_mantle_cost import estimate_mantle_chat_cost
from pr_agent.algo.ai_handlers.providers.mistral_chat_cost import estimate_mistral_chat_cost
from pr_agent.algo.ai_handlers.providers.openai_chat_cost import estimate_openai_chat_cost
from pr_agent.algo.ai_handlers.providers.openai_compatible import (
    COMPATIBLE_CHAT_BASE_URLS,
    build_openai_chat_model,
    read_xai_chat_cost,
    request_openai_input_count,
)
from pr_agent.algo.ai_handlers.request_attribution import attach_session_header, request_user_field
from pr_agent.algo.ai_handlers.request_plan import (
    CompletionRequest,
    CompletionRoute,
    build_message_payload,
    merge_extra_body_options,
    output_token_limit_param,
    route_azure_model,
)
from pr_agent.algo.instruction_context import append_protected_system_instructions
from pr_agent.algo.run_details import read_positive_response_cost, record_ai_call
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.url_safety import image_url_error
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger
from pr_agent.telemetry.model_attempt import model_attempt

if TYPE_CHECKING:
    from decimal import Decimal

    from httpx2 import AsyncClient as AsyncClient2
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AnyMessage, UsageMetadata

    from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange
    from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import BedrockSigV4Credentials
    from pr_agent.algo.ai_handlers.providers.vertex_adc import VertexAuthorizedUserADC
    from pr_agent.telemetry.langfuse_attempt import LangfuseBinding

_PROGRAMMATIC_OPENAI_REASONING_MODELS = ("gpt-6.1-sol", "gpt-6-luna")
_DIRECT_OPENAI_CHAT_BASE_URL = "https://api.openai.com/v1"
_ORGANIZATION = "openai-organization"
_AZURE_ROUTE_MODEL = "azure/gpt-4o"
# Azure GPT-4o versions share a 128,000-token input limit.
# https://learn.microsoft.com/en-us/azure/ai-foundry/model-inference/concepts/models
_AZURE_GPT4O_MODEL_INFO = dict.fromkeys(
    ("gpt-4o", "openai/gpt-4o", _AZURE_ROUTE_MODEL), {"max_input_tokens": 128_000},
)
_AZURE_API_VERSION = re.compile(r"v1|\d{4}-\d{2}-\d{2}(?:-preview)?")
_AZURE_DEPLOYMENT = re.compile(r"[A-Za-z0-9._-]+")
# Settings that Azure mode reproduces for the verified GPT-4o Chat Completions route.
_AZURE_SETTINGS = ("OPENAI.API_TYPE", "OPENAI.API_VERSION", "OPENAI.DEPLOYMENT_ID", "OPENAI.FALLBACK_DEPLOYMENTS")
# Settings whose LiteLLM request or routing effects this route does not reproduce.
_UNSUPPORTED_SETTINGS = (
    *_AZURE_SETTINGS,
    "AZURE_AD.CLIENT_ID",
    "LITELLM.CUSTOM_LLM_PROVIDER", "CONFIG.CUSTOM_REASONING_MODEL", "HUGGINGFACE.REPETITION_PENALTY",
    "MODEL_ROUTING.ENABLE",
)


def _capture_service_tier(extra_body: object) -> str | None:
    """Capture the one LITELLM.EXTRA_BODY control this route reproduces, using the shared body-option policy."""
    try:
        options = merge_extra_body_options({}, extra_body)
    except (TypeError, ValueError, RecursionError):
        options = None
    if options is None:
        raise ValueError("Invalid or unsupported configured LITELLM.EXTRA_BODY")
    tier = options.pop("service_tier", None)
    if options or not (tier is None or isinstance(tier, str)):
        raise ValueError("AgentAIHandler supports only a string LITELLM.EXTRA_BODY service_tier")
    return tier


def _request_seed(setting: object, temperature: float, model: str) -> int | None:
    """Return the configured fixed seed, failing like the LiteLLM path when the caller temperature is above zero."""
    seed = configured_request_seed(setting, warn=lambda message: get_logger().warning(message))
    if seed < 0:
        return None
    try:
        if temperature > 0:
            raise ValueError(f"Seed ({seed}) is not supported with temperature ({temperature}) > 0")
    except (TypeError, ValueError) as error:
        get_logger().warning(f"Unknown error during LLM inference: {error}")
        raise openai.APIError(str(error), request=httpx.Request("POST", model), body=None) from error
    get_logger().info(f"Using fixed seed of {seed}")
    return seed


def _capture_azure_route(settings, models: tuple[str, ...]) -> dict:
    """Capture the Azure Chat Completions route verified for GPT-4o with a captured key or literal Entra token."""
    if any(
        not isinstance(model, str)
        or route_azure_model(model, None, provider_aliases=PROVIDER_SETTING_ALIASES) != _AZURE_ROUTE_MODEL
        for model in models
    ):
        raise ValueError("Configured Azure AgentAIHandler requires gpt-4o models")
    primary = settings.get("OPENAI.DEPLOYMENT_ID", None)
    fallbacks = settings.get("OPENAI.FALLBACK_DEPLOYMENTS", None)
    if fallbacks is not None and not isinstance(fallbacks, (list, str)):
        raise ValueError("Azure AgentAIHandler requires a list or comma-separated fallback deployments")
    deployments = [primary, *normalize_setting_list(fallbacks, split_commas=True)]
    if any(name not in (None, "") and not _plain_azure_deployment(name) for name in deployments):
        raise ValueError("Azure AgentAIHandler requires plain deployment names")
    options, _ = capture_azure_request_options(settings, os.environ, azure_ad=False, openai_api_base_is_azure=True)
    api_base, api_version, token = (options.get(name) for name in ("api_base", "api_version", "azure_ad_token"))
    endpoint = urlsplit(api_base if isinstance(api_base, str) else "")
    path = endpoint.path.rstrip("/")
    deployment_path = path.removeprefix("/openai/deployments/")
    if (
        endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
        or endpoint.query or endpoint.fragment
        or f".{endpoint.hostname.rstrip('.')}".endswith(".gateway.ai.cloudflare.com")
        or (path not in ("", "/openai/v1") and not (
            path.startswith("/openai/deployments/") and _plain_azure_deployment(deployment_path)
        ))
    ):
        raise ValueError("Configured Azure AgentAIHandler requires a direct https Azure Chat endpoint")
    if api_version is not None and not (isinstance(api_version, str) and _AZURE_API_VERSION.fullmatch(api_version)):
        raise ValueError("Configured Azure AgentAIHandler requires a v1 or dated Azure API version")
    key = options.get("api_key") or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["azure"] if (value := os.environ.get(name))), None,
    )
    if not (key or token) or (token or "").startswith("oidc/"):
        raise ValueError("Configured Azure AgentAIHandler requires a captured API key or literal Entra token")
    return {"api_base": api_base, "api_key": key or "", "api_version": api_version, "azure_ad_token": token}


def _plain_azure_deployment(value: object) -> bool:
    return isinstance(value, str) and value not in (".", "..") and _AZURE_DEPLOYMENT.fullmatch(value) is not None


async def run_agent_attempt(
    model: BaseChatModel, messages: list[dict], *, max_model_iterations: int = 1,
) -> list[AnyMessage]:
    """Run a tool-free agent with an explicit per-attempt model-call limit."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langsmith import tracing_context

    with tracing_context(enabled=False):
        agent = create_agent(
            model,
            tools=[],
            middleware=[ModelCallLimitMiddleware(run_limit=max_model_iterations, exit_behavior="error")],
        )
        state = await agent.ainvoke({"messages": messages})
    return state["messages"]


def _completion_result(model: str, response: AnyMessage) -> CompletionResult:
    """Validate one answered model attempt and capture its reported cache usage."""
    result = CompletionResult.from_message(response)
    # Preserve the explicit cache counters recorded by the legacy Chat Completions path.
    reported_usage = response.response_metadata.get("token_usage")
    if isinstance(reported_usage, dict):
        result.reported_cache_tokens = {
            field: count for field in ("cache_read_input_tokens", "cache_creation_input_tokens")
            if (count := run_details._read_token_field(reported_usage, field)) > 0
        }
    if not result.text or result.text.isspace():
        error_type = EmptyTruncatedResponseError if result.finish_reason == "length" else openai.APIError
        raise error_type(
            f"Empty content in model response (finish_reason: {result.finish_reason})",
            request=httpx.Request("POST", model),
            body=None,
        )
    return result


def _response_cost(
    metadata: dict, estimate_cost: Callable[[dict], Decimal | None] | None,
    read_reported_cost: Callable[[object], Decimal | None] | None,
) -> Decimal | None:
    try:
        usage = metadata.get("token_usage")
        cost = read_positive_response_cost(None, usage) if read_reported_cost is None else read_reported_cost(usage)
        return estimate_cost(metadata) if cost is None and estimate_cost is not None else cost
    except Exception:
        # Optional cost metadata must not replace the model outcome.
        return None


async def complete_agent_attempt[ClientT: "httpx.AsyncClient | AsyncClient2"](
    model: str,
    messages: list[dict],
    *,
    http_client_factory: Callable[[], ClientT],
    build_model: Callable[[ClientT], Awaitable[BaseChatModel]],
    estimate_cost: Callable[[dict], Decimal | None] | None = None,
    read_reported_cost: Callable[[object], Decimal | None] | None = None,
    provider: str | None = None,
    tracing: LangfuseBinding | None = None,
    temperature: float | None = None,
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run one attempt and return its validated result and reported usage.

    A provider name allows an explicitly configured model-attempt span for the verified route. A host-owned binding
    also records one Langfuse generation for the answer or failure of the model call; the validation and cost of an
    answered attempt follow the provider outcome and never change it.
    """
    if tracing is not None and provider is None:
        raise ValueError("Langfuse model attempts require a provider")
    max_model_iterations = get_settings(use_context=False).config.get("max_model_iterations", 1)
    if isinstance(max_model_iterations, str) and max_model_iterations.strip().isdecimal():
        max_model_iterations = int(max_model_iterations)
    if isinstance(max_model_iterations, bool) or not isinstance(max_model_iterations, int) or max_model_iterations <= 0:
        raise ValueError("config.max_model_iterations must be a positive integer")

    with ExitStack() as trace_scope:
        async with http_client_factory() as http_client:
            chat_model = await build_model(http_client)
            observation = None
            if tracing is not None:
                observation = trace_scope.enter_context(
                    tracing.model_attempt(provider, model.removeprefix("openai/"), messages, temperature=temperature)
                )
            with model_attempt(provider, chat_model, messages) as attempt:
                states = await run_agent_attempt(chat_model, messages, max_model_iterations=max_model_iterations)
                response = attempt.response = states[-1]
                if observation is not None:
                    observation.response = response

        metadata = response.response_metadata
        trace_cost = observation is not None and tracing.record_success
        try:
            result = _completion_result(model, response)
        except openai.APIError:
            if trace_cost:
                observation.cost_usd = _response_cost(metadata, estimate_cost, read_reported_cost)
            raise
        else:
            report_cost = ("token_usage" in metadata or estimate_cost is not None) and get_settings().get(
                "config.output_run_cost", False,
            )
            if trace_cost or report_cost:
                cost = _response_cost(metadata, estimate_cost, read_reported_cost)
                if trace_cost:
                    observation.cost_usd = cost
                if report_cost:
                    result.cost_usd = cost
        finally:
            # The provider answered. Local response validation cannot make that generation fail.
            trace_scope.close()
    return result, response.usage_metadata


async def complete_prepared_chat(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    http_client_factory: Callable[[], httpx.AsyncClient | AsyncClient2],
    auth_token: str | None = None,
    vertex_project: str | None = None,
    vertex_location: str | None = None,
    vertex_adc_snapshot: Mapping[str, object] | None = None,
    vertex_adc: VertexAuthorizedUserADC | None = None,
    mantle_region: str | None = None,
    extra_headers: Mapping[str, str | openai.Omit] | None = None,
    bedrock_credentials: BedrockSigV4Credentials | None = None,
    api_version: str | None = None,
    azure_ad_token: str | None = None,
    azure_oidc: AzureOIDCExchange | None = None,
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    tracing: LangfuseBinding | None = None,
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run the prepared route with request-owned endpoint and authentication."""
    if tracing is not None and not (
        route.provider == route.transport == "openai" and not request.streaming
        and base_url.rstrip("/") == _DIRECT_OPENAI_CHAT_BASE_URL
        and request.transport_model.removeprefix("openai/") in _PROGRAMMATIC_OPENAI_REASONING_MODELS
    ):
        raise ValueError("Langfuse model attempts require a non-streaming first-party OpenAI Chat Completions route")
    if (vertex_adc_snapshot is not None or vertex_adc is not None) and route.transport != "vertex_ai":
        raise ValueError("A captured Vertex ADC source requires a Vertex AI route")
    if request.bedrock_guardrail_config is not None and route.transport != "bedrock":
        raise ValueError("A prepared Bedrock guardrail requires a Converse route")
    if mantle_region is not None and route.transport != "bedrock_mantle":
        raise ValueError("A captured Mantle region requires a Bedrock Mantle route")
    if route.transport in ("azure", "azure_text"):
        foreign = (auth_token, vertex_project, vertex_location, bedrock_credentials)
        if route.provider != "azure" or any(value is not None for value in foreign):
            raise ValueError("Azure Chat Completions requires an Azure route and Azure credentials only")
    elif any(value is not None for value in (api_version, azure_ad_token, azure_oidc)):
        raise ValueError("Azure credentials require an Azure route")
    if route.transport not in (
        "azure", "azure_text", "openai", "text-completion-openai", "vercel_ai_gateway", "custom_openai",
    ) and any(
        value is not None for value in (organization, project, default_headers)
    ):
        raise ValueError("OpenAI account options require an OpenAI-compatible route")
    if route.transport == "anthropic":
        from pr_agent.algo.ai_handlers.providers.anthropic_messages import complete_anthropic_messages

        return await complete_anthropic_messages(
            request, route, base_url=base_url, api_key=api_key, auth_token=auth_token,
            extra_headers=extra_headers, http_client_factory=http_client_factory,
        )
    if route.transport in ("gemini", "vertex_ai"):
        from pr_agent.algo.ai_handlers.providers.gemini_developer import complete_gemini

        if route.transport == "gemini" and auth_token is not None:
            raise ValueError("Gemini Developer API uses API-key authentication")
        return await complete_gemini(
            request, route, base_url=base_url, api_key=api_key, auth_token=auth_token,
            vertex_project=vertex_project, vertex_location=vertex_location,
            vertex_adc_snapshot=vertex_adc_snapshot, vertex_adc=vertex_adc,
            extra_headers=extra_headers, http_client_factory=http_client_factory,
        )
    if route.transport == "bedrock":
        from pr_agent.algo.ai_handlers.providers.bedrock_converse import complete_bedrock_converse

        if bedrock_credentials is None or api_key or auth_token or extra_headers:
            raise ValueError("Bedrock Converse requires explicit SigV4 credentials and no extra headers")
        return await complete_bedrock_converse(
            request, route, base_url=base_url, credentials=bedrock_credentials, http_client_factory=http_client_factory,
        )
    if route.transport == "openrouter":
        from pr_agent.algo.ai_handlers.providers.openrouter_chat import complete_openrouter_chat

        if auth_token is not None:
            raise ValueError("OpenRouter Chat Completions uses API-key authentication")
        return await complete_openrouter_chat(
            request, route, base_url=base_url, api_key=api_key, extra_headers=extra_headers,
            http_client_factory=http_client_factory,
        )
    if route.transport == "bedrock_mantle":
        if not auth_token or api_key or any(
            value is not None for value in (bedrock_credentials, vertex_project, vertex_location)
        ):
            raise ValueError("Bedrock Mantle Chat Completions requires a captured bearer token")
        api_key = auth_token
    elif route.transport in COMPATIBLE_CHAT_BASE_URLS or route.transport == "text-completion-openai":
        if auth_token is not None or bedrock_credentials is not None or vertex_project or vertex_location:
            raise ValueError("OpenAI-compatible Chat Completions uses API-key authentication")
    elif route.transport not in ("azure", "azure_text", "openai", "vercel_ai_gateway"):
        raise ValueError(
            "Expected a prepared OpenAI, Azure, Vercel, Anthropic, Gemini, Bedrock Converse, or OpenRouter route"
        )

    async def build_model(http_client):
        return await build_openai_chat_model(
            request, route, base_url=base_url, api_key=api_key, http_async_client=http_client,
            organization=organization, project=project, default_headers=default_headers, extra_headers=extra_headers,
            api_version=api_version, azure_ad_token=azure_ad_token, azure_oidc=azure_oidc, mantle_region=mantle_region,
        )

    if route.transport == "bedrock_mantle":
        estimate_cost = partial(estimate_mantle_chat_cost, request, route, base_url, mantle_region)
    else:
        price_chat = estimate_mistral_chat_cost if route.transport == "mistral" else estimate_openai_chat_cost
        estimate_cost = partial(price_chat, request, route, base_url)
    xai_base = COMPATIBLE_CHAT_BASE_URLS["xai"]
    direct_xai = (
        route.transport == "xai"
        and (base_url or xai_base).rstrip("/").removesuffix("/chat/completions") == xai_base
    )
    return await complete_agent_attempt(
        request.model, request.messages or [], http_client_factory=http_client_factory, build_model=build_model,
        estimate_cost=estimate_cost, read_reported_cost=read_xai_chat_cost if direct_xai else None,
        provider=route.provider if route.transport in ("openai", "vercel_ai_gateway") else None,
        tracing=tracing, temperature=request.temperature,
    )


async def probe_prepared_chat(
    request: CompletionRequest,
    route: CompletionRoute,
    *,
    base_url: str,
    api_key: str,
    http_client_factory: Callable[[], httpx.AsyncClient],
    organization: str | None = None,
    project: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str | openai.Omit] | None = None,
    api_version: str | None = None,
    azure_ad_token: str | None = None,
) -> None:
    """Check a prepared non-streaming route with one agent step."""
    if request.bedrock_guardrail_config is not None:
        raise ValueError("Prepared probes do not support Bedrock guardrails")
    if request.streaming or route.transport not in ("azure", "openai", "vercel_ai_gateway"):
        raise ValueError("Expected a non-streaming OpenAI, Azure, or Vercel probe route")
    if route.transport != "azure":
        if api_version is not None or azure_ad_token is not None:
            raise ValueError("Azure credentials require an Azure route")
    elif (
        route.provider != "azure" or request.transport_model.startswith("azure/responses/")
        or f".{urlsplit(base_url).hostname}".endswith(".gateway.ai.cloudflare.com")
        or (azure_ad_token or "").startswith("oidc/")
    ):
        raise ValueError("Azure probes require a chat route on a direct Azure endpoint and literal credentials")
    async with http_client_factory() as http_client:
        chat_model = await build_openai_chat_model(
            request, route, base_url=base_url, api_key=api_key, http_async_client=http_client,
            organization=organization, project=project, default_headers=default_headers,
            extra_headers=extra_headers, api_version=api_version, azure_ad_token=azure_ad_token, probe=True,
        )
        await run_agent_attempt(chat_model, request.messages or [])


async def count_prepared_input_tokens(
    route: CompletionRoute,
    patch: str,
    *,
    base_url: str,
    api_key: str,
    timeout: float,
    http_client_factory: Callable[[], httpx.AsyncClient | AsyncClient2],
    auth_token: str | None = None,
    vertex_project: str | None = None,
    vertex_location: str | None = None,
    bedrock_region: str | None = None,
    bedrock_credentials: BedrockSigV4Credentials | None = None,
) -> int:
    """Count a prepared direct input with one provider request and an optional reconnect."""
    from pydantic import TypeAdapter

    if (
        route.provider != route.transport or not route.transport_model
        or route.transport not in ("openai", "anthropic", "gemini", "vertex_ai", "azure_ai", "bedrock")
    ):
        raise ValueError(
            "Expected a resolved OpenAI, Anthropic, Gemini, Vertex, Azure AI, or Bedrock input count route"
        )
    model = route.transport_model.removeprefix(f"{route.transport}/")
    if route.transport == "bedrock":
        from pr_agent.algo.ai_handlers.providers.bedrock_token_count import count_bedrock_input_tokens

        if base_url or api_key or vertex_project is not None or vertex_location is not None:
            raise ValueError("Bedrock CountTokens uses a first-party endpoint and bearer or SigV4 authentication")
        return await count_bedrock_input_tokens(
            model, patch, region=bedrock_region, auth_token=auth_token, credentials=bedrock_credentials,
            http_client_factory=http_client_factory,
        )
    if bedrock_region is not None or bedrock_credentials is not None:
        raise ValueError("Bedrock region and credentials require a Bedrock input count route")
    if route.transport == "vertex_ai":
        from pr_agent.algo.ai_handlers.providers.gemini_token_count import count_vertex_input_tokens

        if base_url or api_key:
            raise ValueError("Vertex CountTokens uses a first-party endpoint and bearer authentication")
        return await count_vertex_input_tokens(
            model, patch, project=vertex_project, location=vertex_location, auth_token=auth_token,
            timeout=timeout, http_client_factory=http_client_factory,
        )
    if vertex_project is not None or vertex_location is not None:
        raise ValueError("Vertex routing parameters require a Vertex input count route")
    if route.transport == "gemini":
        from pr_agent.algo.ai_handlers.providers.gemini_token_count import count_gemini_input_tokens

        if auth_token is not None:
            raise ValueError("Gemini CountTokens uses API-key authentication")
        return await count_gemini_input_tokens(
            model, patch, base_url=base_url, api_key=api_key, timeout=timeout, http_client_factory=http_client_factory,
        )

    def read_count(response):
        if response is None or response.status_code != 200:
            return 0
        return TypeAdapter(int).validate_python(response.json().get("input_tokens", 0))

    if route.transport == "azure_ai":
        from pr_agent.algo.ai_handlers.providers.anthropic_messages import request_foundry_input_count

        response = await request_foundry_input_count(
            model, patch, base_url=base_url, api_key=api_key, auth_token=auth_token,
            timeout=timeout, http_client_factory=http_client_factory,
        )
        try:
            return read_count(response)
        except (AttributeError, ValueError):
            return 0
    if route.transport == "anthropic":
        from anthropic import APIConnectionError
        from httpx2 import ConnectError

        from pr_agent.algo.ai_handlers.providers.anthropic_messages import request_anthropic_input_count

        send = partial(request_anthropic_input_count, auth_token=auth_token)
        sdk_connection_error, transport_connect_error = APIConnectionError, ConnectError
    else:
        send = request_openai_input_count
        sdk_connection_error, transport_connect_error = openai.APIConnectionError, httpx.ConnectError

    async def count_once() -> int:
        async with http_client_factory() as http_client:
            response = await send(
                model, patch, base_url=base_url, api_key=api_key, timeout=timeout, http_client=http_client,
            )
            return read_count(response)

    try:
        return await count_once()
    except sdk_connection_error as error:
        # The legacy HTTP client opens a fresh connection on this error alone.
        if not isinstance(error.__cause__, transport_connect_error):
            raise
    return await count_once()


class AgentAIHandler(BaseAiHandler):
    """Programmatic API-key Chat Completions for GPT-4o and the direct GPT-6 defaults, or configured Azure GPT-4o."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout: float,
        http_client_factory: Callable[[], httpx.AsyncClient] = httpx.AsyncClient,
    ):
        model_name = model.removeprefix("openai/") if isinstance(model, str) else None
        reasoning_model = model_name in _PROGRAMMATIC_OPENAI_REASONING_MODELS
        if model_name != "gpt-4o" and not reasoning_model:
            raise ValueError("AgentAIHandler requires gpt-4o, gpt-6.1-sol, or gpt-6-luna, with optional openai/ prefix")
        if not base_url or not base_url.strip() or not api_key or not api_key.strip():
            raise ValueError("AgentAIHandler requires an explicit base URL and API key")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
            raise ValueError("AgentAIHandler timeout must be a positive finite number of seconds")
        if reasoning_model:
            if base_url.rstrip("/") != _DIRECT_OPENAI_CHAT_BASE_URL:
                raise ValueError("AgentAIHandler requires the direct OpenAI API base for GPT-6 models")
            base_url = _DIRECT_OPENAI_CHAT_BASE_URL
        self._models = (model,)
        self._reasoning_effort = "medium" if reasoning_model else None
        self._max_output_tokens = 0
        self._service_tier = None
        self._send_request_user = False
        self._send_request_session = False
        self._seed_setting = -1
        self._image_input = False
        self._account = {}
        self._azure = None
        self._tracing = None
        self._base_url = base_url
        self._api_key = api_key
        self._timeout = timeout
        self._http_client_factory = http_client_factory

    @classmethod
    def from_settings(
        cls, http_client_factory: Callable[[], httpx.AsyncClient] = httpx.AsyncClient,
        *, tracing: LangfuseBinding | None = None,
    ):
        """Capture the configured direct OpenAI route once, so one handler serves every configured fallback.

        A host-owned Langfuse binding records model attempts using the host's private tracer.
        """
        from pr_agent.algo.pr_processing import _get_all_models
        from pr_agent.algo.utils import ModelType

        settings = get_settings()
        is_azure = settings.get("OPENAI.API_TYPE", None) == "azure"
        unsupported = [
            name for name in _UNSUPPORTED_SETTINGS
            if settings.get(name, None) and not (is_azure and name in _AZURE_SETTINGS)
        ]
        if is_azure and settings.get("CONFIG.ADDITIONAL_REASONING_EFFORT_MODELS", None):
            unsupported.append("CONFIG.ADDITIONAL_REASONING_EFFORT_MODELS")
        if experimental_openai_raw_http_enabled(os.environ):
            unsupported.append("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER")
        if unsupported:
            raise ValueError(f"AgentAIHandler does not support the configured {', '.join(unsupported)}")
        service_tier = _capture_service_tier(settings.get("LITELLM.EXTRA_BODY", None))
        if is_azure and service_tier is not None:
            raise ValueError("Azure AgentAIHandler does not support service_tier")
        options = capture_openai_request_options(settings, os.environ)
        request_headers = capture_request_headers(settings)
        defaults = capture_openai_header_defaults(os.environ, request_headers)
        if (organization := options.get("organization")) and not is_azure:
            request_headers = {name: value for name, value in request_headers.items() if name.lower() != _ORGANIZATION}
            request_headers["OpenAI-Organization"] = organization
        models = tuple(dict.fromkeys(name for kind in ModelType for name in _get_all_models(kind)))
        azure = _capture_azure_route(settings, models) if is_azure else None
        if azure is not None:
            no_temperature = settings.get("CONFIG.NO_TEMPERATURE_MODELS", None) or []
            if not isinstance(no_temperature, list | tuple) or any(
                not isinstance(entry, str) or candidate == entry.strip() or candidate.endswith("/" + entry.strip())
                for entry in no_temperature for candidate in (*models, "gpt-4o", _AZURE_ROUTE_MODEL)
            ):
                raise ValueError("Azure AgentAIHandler does not support no_temperature_models naming its model")
            if tracing is not None:
                raise ValueError(
                    "Langfuse model attempts require a non-streaming first-party OpenAI Chat Completions route"
                )
        elif any(
            not isinstance(model, str) or model.removeprefix("openai/") not in _PROGRAMMATIC_OPENAI_REASONING_MODELS
            for model in models
        ):
            raise ValueError("Configured AgentAIHandler requires direct GPT-6.1 Sol or GPT-6 Luna models")
        if (service_tier or "").lower() == "ultrafast" and any(
            model.removeprefix("openai/") != "gpt-6.1-sol" for model in models
        ):
            raise ValueError("AgentAIHandler supports the ultrafast service_tier only for GPT-6.1 Sol models")
        effort = getattr(settings.config, "reasoning_effort", None)
        handler = cls(
            model="gpt-4o" if azure else models[0],
            base_url=azure["api_base"] if azure else options.get("api_base") or _DIRECT_OPENAI_CHAT_BASE_URL,
            api_key=(azure["api_key"] or azure["azure_ad_token"]) if azure else (
                options.get("api_key") or os.environ.get("OPENAI_API_KEY") or ""
            ),
            timeout=settings.config.ai_timeout,
            http_client_factory=http_client_factory,
        )
        handler._models = models
        handler._tracing = tracing
        if azure:
            handler._api_key, handler._azure = azure["api_key"], azure
        handler._reasoning_effort = None if azure else "medium" if effort is None else effort
        handler._service_tier = service_tier
        handler._send_request_user = _as_bool_setting(
            settings.config.get("add_user_to_requests", False), setting_name="CONFIG.ADD_USER_TO_REQUESTS",
        )
        handler._send_request_session = _as_bool_setting(
            settings.litellm.get("add_session_id_to_requests", False),
            setting_name="LITELLM.ADD_SESSION_ID_TO_REQUESTS",
        )
        handler._seed_setting = settings.config.get("seed", -1)
        handler._image_input = not azure
        handler._max_output_tokens = configured_request_output_cap(
            settings.config.get("max_output_tokens", 0), warn=lambda message: get_logger().warning(message),
        )
        handler._account = {
            "organization": defaults["organization"], "project": defaults["project"],
            "default_headers": defaults["custom_headers"], "extra_headers": request_headers,
        }
        handler.get_output_token_reserve = handler._get_configured_output_token_reserve
        return handler

    def get_model_token_limits(self, model: str, *, ignore_max_model_tokens: bool = False) -> tuple[int, int | None]:
        """Resolve the model window with the same override and clamp policy as the legacy handler."""
        from pr_agent.algo.token_budget import get_max_input_tokens, get_max_tokens

        options = (
            {"model_info_lookup": _AZURE_GPT4O_MODEL_INFO.get}
            if self._azure and model in _AZURE_GPT4O_MODEL_INFO else {}
        )
        window = get_max_tokens(model, ignore_max_model_tokens=ignore_max_model_tokens, **options)
        return window, get_max_input_tokens(model)

    def _get_configured_output_token_reserve(self, model: str, default_output_tokens: int) -> int:
        return self._max_output_tokens or coerce_request_tokens(default_output_tokens)

    @property
    def deployment_id(self) -> str | None:
        return get_settings().get("OPENAI.DEPLOYMENT_ID", None) if self._azure else None

    def _route(self, model: str) -> tuple[str, CompletionRoute, dict]:
        """Return the transport model, route, and request-owned endpoint inputs for one attempt."""
        if not self._azure:
            return model, CompletionRoute("openai", "openai", model), {}
        deployment_id = self.deployment_id or None
        routed = route_azure_model(model, deployment_id, provider_aliases=PROVIDER_SETTING_ALIASES)
        if routed != _AZURE_ROUTE_MODEL or (deployment_id is not None and not _plain_azure_deployment(deployment_id)):
            raise ValueError("Azure AgentAIHandler requires gpt-4o and a plain deployment name")
        credentials = {key: self._azure[key] for key in ("api_version", "azure_ad_token")}
        return routed, CompletionRoute("azure", "azure", deployment_id or routed), credentials

    def _request_account(self) -> dict:
        """Return the account options with the configured per-request session header."""
        if not self._send_request_session:
            return self._account
        _, headers = attach_session_header(self._account["extra_headers"])
        return {**self._account, "extra_headers": headers}

    async def chat_completion(
        self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str | None = None,
    ) -> tuple[str, str | None]:
        if model not in self._models:
            raise ValueError("AgentAIHandler requires the model selected at construction")
        if img_path:
            if not self._image_input:
                raise ValueError("AgentAIHandler supports text prompts")
            messages = self.build_request_messages(model, system, user, image_path=img_path)
            return await self._chat_completion_with_retry(model, messages, temperature, img_path)
        messages = self.build_request_messages(model, system, user)
        return await self._chat_completion_with_retry(model, messages, temperature)

    def build_request_messages(
        self, model: str, system_prompt: str, user_prompt: str, *, image_path: str | None = None,
    ) -> list[dict]:
        if not image_path or not self._image_input:
            return super().build_request_messages(model, system_prompt, user_prompt)
        return build_message_payload(
            append_protected_system_instructions(system_prompt), user_prompt,
            combine_prompts=False, image_path=image_path,
        )

    async def count_input_tokens(self, model: str, patch: str) -> int | None:
        """Count input for a model selected at construction."""
        if self._azure:
            return 0  # Azure GPT-4o uses the local TokenHandler estimate.
        if model not in self._models:
            return None
        return await count_prepared_input_tokens(
            CompletionRoute("openai", "openai", model), patch, base_url=self._base_url, api_key=self._api_key,
            timeout=self._timeout, http_client_factory=self._http_client_factory,
        )

    async def probe_completion(self, model: str, *, max_tokens: int = 10, timeout: float = 10) -> None:
        """Check a configured model using the handler's request-owned client."""
        if model not in self._models:
            raise ValueError("AgentAIHandler requires the model selected at construction")
        routed, route, credentials = self._route(model)
        request = CompletionRequest(
            model=routed, transport_model=routed, messages=[{"role": "system", "content": "Say ping"}],
            timeout=timeout, streaming=False,
            **{output_token_limit_param(routed, route.provider): max_tokens},
        )
        await probe_prepared_chat(
            request, route, base_url=self._base_url, api_key=self._api_key,
            http_client_factory=self._http_client_factory, **self._request_account(), **credentials,
        )

    @retry_sdk_completion(lambda: get_settings())
    async def _chat_completion_with_retry(
        self, model: str, messages: list[dict], temperature: float, img_path: str | None = None,
    ) -> tuple[str, str | None]:
        from pr_agent.algo.utils import clamp_gpt6_reasoning_effort, normalize_configured_reasoning_effort

        if img_path and (image_error := await image_url_error(img_path)) is not None:
            get_logger().error(image_error)
            return image_error, "error"
        effort = self._reasoning_effort
        if effort is not None:
            effort = clamp_gpt6_reasoning_effort(
                model.removeprefix("openai/"),
                normalize_configured_reasoning_effort(effort, warn=lambda message: get_logger().warning(message)),
            )
        routed, route, credentials = self._route(model)
        seed = _request_seed(self._seed_setting, temperature, routed)
        request_user = None
        if self._send_request_user:
            from pr_agent.git_providers.git_provider import redact_credentials

            request_user = request_user_field(redact_url=redact_credentials) or None
        request = CompletionRequest(
            model=routed, transport_model=routed, messages=messages, timeout=self._timeout,
            streaming=False, reasoning_effort=effort, temperature=temperature if effort is None else None,
            service_tier=self._service_tier, seed=seed,
            user=request_user,
            **(
                {output_token_limit_param(routed, route.provider): self._max_output_tokens}
                if self._max_output_tokens else {}
            ),
        )

        result, usage = await complete_prepared_chat(
            request, route, base_url=self._base_url, api_key=self._api_key,
            http_client_factory=self._http_client_factory, tracing=self._tracing, **self._request_account(),
            **credentials,
        )
        record_ai_call(
            {
                "prompt_tokens": usage["input_tokens"],
                "completion_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
                **result.reported_cache_tokens,
            } if usage is not None else None,
            model=model, cost_usd=result.cost_usd,
        )
        return result.text, result.finish_reason
