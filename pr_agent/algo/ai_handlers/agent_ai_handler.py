"""Run text chat through a LangChain agent."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import ExitStack
from functools import cache, partial
from math import isfinite
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx
import openai
from starlette_context import context

from pr_agent.algo import run_details
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.completion_errors import EmptyTruncatedResponseError, MissingCredentialError
from pr_agent.algo.ai_handlers.completion_results import CompletionResult
from pr_agent.algo.ai_handlers.completion_retry import retry_sdk_completion
from pr_agent.algo.ai_handlers.model_metadata import prompt_cache_min_tokens
from pr_agent.algo.ai_handlers.provider_settings import (
    DUMMY_LITELLM_API_KEY,
    PROVIDER_API_BASE_ENV_VARS,
    PROVIDER_API_KEY_ENV_VARS,
    PROVIDER_SETTING_ALIASES,
    PROVIDER_SETTING_PATHS,
    capture_azure_request_options,
    capture_cache_control_injection_points,
    capture_openai_header_defaults,
    capture_openai_request_options,
    capture_request_headers,
    capture_streaming_settings,
    coerce_request_tokens,
    coerce_string_list_config,
    configured_request_output_cap,
    configured_request_seed,
    experimental_openai_raw_http_enabled,
)
from pr_agent.algo.ai_handlers.providers.azure_client_secret import (
    AZURE_OPENAI_SCOPE,
    create_azure_ad_credential,
    create_azure_password_credential,
    resolve_azure_ad_token,
)
from pr_agent.algo.ai_handlers.providers.bedrock_mantle_cost import estimate_mantle_chat_cost
from pr_agent.algo.ai_handlers.providers.cerebras_chat_cost import estimate_cerebras_chat_cost
from pr_agent.algo.ai_handlers.providers.databricks_auth import DatabricksOAuth
from pr_agent.algo.ai_handlers.providers.deepseek_chat_cost import estimate_deepseek_chat_cost
from pr_agent.algo.ai_handlers.providers.mistral_chat_cost import estimate_mistral_chat_cost
from pr_agent.algo.ai_handlers.providers.openai_chat_cost import estimate_openai_chat_cost
from pr_agent.algo.ai_handlers.providers.openai_compatible import (
    _AZURE_V1_API_VERSIONS,
    CEREBRAS_CHAT_MODELS,
    COMPATIBLE_CHAT_BASE_URLS,
    DEEPSEEK_CHAT_MODELS,
    DIRECT_OPENAI_CHAT_BASE_URL,
    DIRECT_OPENAI_CHAT_MODELS,
    FIREWORKS_CHAT_MODELS,
    MISTRAL_CHAT_MODELS,
    STANDARD_CHAT_BASE_URLS,
    TOGETHER_CHAT_MODELS,
    XAI_CHAT_MODELS,
    build_openai_chat_model,
    is_azure_chat_stream,
    is_direct_openai_chat_stream,
    read_xai_chat_cost,
    request_openai_input_count,
    verified_azure_chat_stream_endpoint,
    verified_azure_responses_endpoint,
)
from pr_agent.algo.ai_handlers.providers.together_chat_cost import estimate_together_chat_cost
from pr_agent.algo.ai_handlers.request_attribution import attach_session_header, request_user_field
from pr_agent.algo.ai_handlers.request_plan import (
    CompletionRequest,
    CompletionRoute,
    build_message_payload,
    merge_extra_body_options,
    output_token_limit_param,
    route_azure_model,
    split_system_prompt_for_skills_cache,
)
from pr_agent.algo.instruction_context import append_protected_system_instructions
from pr_agent.algo.model_routing import configured_model_routing_rules
from pr_agent.algo.run_details import read_positive_response_cost, record_ai_call
from pr_agent.algo.setting_utils import _as_bool, _as_bool_setting, _as_list, normalize_setting_list
from pr_agent.algo.url_safety import image_url_error
from pr_agent.config_loader import get_settings, get_verbosity_level, global_settings
from pr_agent.log import get_logger
from pr_agent.telemetry.message_logging import message_logging_disabled
from pr_agent.telemetry.model_attempt import model_attempt, record_attempt_metrics

if TYPE_CHECKING:
    from decimal import Decimal

    from httpx2 import AsyncClient as AsyncClient2
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AnyMessage, UsageMetadata

    from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange
    from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import BedrockSigV4Credentials
    from pr_agent.algo.ai_handlers.providers.vertex_adc import VertexAuthorizedUserADC
    from pr_agent.telemetry.attempt_tracing import AttemptTracing

_OPENAI_RESPONSES_PREFIX = "openai/responses/"
_ORGANIZATION = "openai-organization"
_AZURE_ROUTE_MODEL = "azure/gpt-4o"
_AZURE_RESPONSES_MODEL = "azure/responses/gpt-4o"
# Azure GPT-4o versions share a 128,000-token input limit.
# https://learn.microsoft.com/en-us/azure/ai-foundry/model-inference/concepts/models
_AZURE_GPT4O_MODEL_INFO = dict.fromkeys(
    ("gpt-4o", "openai/gpt-4o", _AZURE_ROUTE_MODEL), {"max_input_tokens": 128_000},
)
# The pinned Entra exchange uses LiteLLM's request timeout, read once at import: REQUEST_TIMEOUT or 6000 seconds.
try:
    _AZURE_OIDC_EXCHANGE_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "").strip())
except ValueError:
    _AZURE_OIDC_EXCHANGE_TIMEOUT = 6000.0
_AZURE_OIDC_SELECTOR = "oidc/env/"
_AZURE_OIDC_ENVIRONMENT = ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_AUTHORITY_HOST", "AZURE_SCOPE")
_AZURE_API_VERSION = re.compile(r"v1|\d{4}-\d{2}-\d{2}(?:-preview)?")
_AZURE_DEPLOYMENT = re.compile(r"[A-Za-z0-9._-]+")
# The direct Messages route verified for these models, with each one's standard-tariff pricing and cache floor.
_ANTHROPIC_MODELS = ("claude-sonnet-5", "claude-opus-4-6", "claude-opus-4-8")
_ANTHROPIC_ADAPTIVE_MODELS = ("claude-sonnet-5", "claude-opus-4-8")
_ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_CREDENTIAL = re.compile(r"[!-~]+")
# The direct Gemini Developer API models verified for this route, with each one's default API version.
_GEMINI_VERSIONS = {
    "gemini-2.5-pro": "v1beta", "gemini-3-flash-preview": "v1alpha", "gemini-3.7-flash": "v1alpha",
    "gemini-3.8-flash": "v1alpha",
}
_GEMINI_ORIGIN = "https://generativelanguage.googleapis.com"
_GEMINI_API_BASE = re.compile(re.escape(_GEMINI_ORIGIN) + r"/(v1|v1alpha|v1beta)/?")
# The Vertex AI model verified for this route, with the ADC file types it accepts.
_VERTEX_MODEL = "vertex_ai/gemini-2.5-pro"
_VERTEX_ADC_TYPES = ("service_account", "authorized_user")
_RETIRED_CONFIGURED_MODELS = (
    _VERTEX_MODEL,
    "fireworks_ai/accounts/fireworks/models/gpt-oss-120b",
)
# The Bedrock Runtime Converse model verified for this route, as a plain id or a same-region inference profile.
_BEDROCK_PREFIX = "bedrock/converse/"
_BEDROCK_MODEL = "anthropic.claude-3-5-sonnet-20240620-v1:0"
_BEDROCK_REGION = r"(?:us|eu|ap|ca|sa|me|af|il|mx)-[a-z]+-\d"
_BEDROCK_PROFILE = re.compile(
    rf"arn:aws:bedrock:({_BEDROCK_REGION}):\d{{12}}:inference-profile/{re.escape(_BEDROCK_MODEL)}"
)
# The Bedrock Mantle Chat Completions model verified for this route, on the AWS regional endpoint of its region.
_MANTLE_MODEL = "bedrock_mantle/openai.gpt-oss-120b"
_MANTLE_BASE = re.compile(rf"https://bedrock-mantle\.({_BEDROCK_REGION})\.api\.aws/v1/?")
_MANTLE_MODEL_INFO = {_MANTLE_MODEL: {"max_input_tokens": 131_072}}
_AWS_ENDPOINT_ENVIRONMENT = (
    "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "AWS_ENDPOINT_URL_SAGEMAKER_RUNTIME",
)
# The input window the pinned LiteLLM metadata reports for each model, so budgeting needs no LiteLLM import.
_GEMINI_MODEL_INFO = dict.fromkeys(
    (*(f"gemini/{name}" for name in _GEMINI_VERSIONS), _VERTEX_MODEL), {"max_input_tokens": 1_048_576},
)
# The requested effort each model's prepared request carries. The 2.5 budget and 3.x level tables allow no others.
_GEMINI_EFFORTS = {
    "gemini-2.5-pro": {"medium": "medium"},
    "gemini-3-flash-preview": {level: level for level in ("none", "minimal", "low", "medium", "high")},
    **dict.fromkeys(("gemini-3.7-flash", "gemini-3.8-flash"), {
        "none": "none", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high",
        "max": "high",
    }),
}
_GEMINI_TEMPERATURE_MODELS = ("gemini-2.5-pro", "gemini-3-flash-preview")
# The first-party OpenRouter slugs verified for this route, each with a built-in context budget. Adaptive Claude
# models never receive a sampling temperature.
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_OPENROUTER_ROUTERS = ("auto", "free", "fusion", "pareto-code")
_OPENROUTER_SAMPLED = (
    *_OPENROUTER_ROUTERS, "deepseek/deepseek-chat", "anthropic/claude-opus-4.6", "anthropic/claude-sonnet-4.5",
    "anthropic/claude-sonnet-4.6",
)
_OPENROUTER_ADAPTIVE = tuple(f"anthropic/claude-{name}" for name in (
    "fable-5", "fable-5.1", "fable-5.2", "haiku-5.5", "opus-4.7", "opus-4.8", "opus-5", "opus-5.5", "sonnet-5",
    "sonnet-5.5",
))
_OPENROUTER_FINISH = ("stop", "length", "tool_calls", "content_filter", "function_call")
_OPENROUTER_TAILS = (":nitro", ":floor", ":online", ":exacto")
_OPENROUTER_ATTRIBUTION = (("OR_SITE_URL", "https://github.com/the-pr-agent/pr-agent"), ("OR_APP_NAME", "PR-Agent"))
# The canonical Vercel AI Gateway Chat Completions endpoint and the two GPT-4o spellings verified for this route.
# The openai/gpt-4o spelling has pinned metadata. The bare spelling needs a custom context limit.
_VERCEL_BASE_URL = "https://ai-gateway.vercel.sh/v1"
_VERCEL_MODEL_INFO = {"vercel_ai_gateway/openai/gpt-4o": {"max_input_tokens": 128_000}}
_VERCEL_MODELS = ("vercel_ai_gateway/gpt-4o", *_VERCEL_MODEL_INFO)
_MISTRAL_MODEL_INFO = {f"mistral/{model}": {"max_input_tokens": 262_144} for model in MISTRAL_CHAT_MODELS}
_DEEPSEEK_MODEL_INFO = {f"deepseek/{model}": {"max_input_tokens": 1_000_000} for model in DEEPSEEK_CHAT_MODELS}
_XAI_MODEL_INFO = {f"xai/{model}": {"max_input_tokens": 500_000} for model in XAI_CHAT_MODELS}
_TOGETHER_MODEL_INFO = {f"together_ai/{model}": {"max_input_tokens": 131_072} for model in TOGETHER_CHAT_MODELS}
_FIREWORKS_MODEL_INFO = {f"fireworks_ai/{model}": {"max_input_tokens": 131_072} for model in FIREWORKS_CHAT_MODELS}
_CEREBRAS_MODEL_INFO = {f"cerebras/{model}": {"max_input_tokens": 131_072} for model in CEREBRAS_CHAT_MODELS}
# Headers the Messages request owns. LiteLLM sends an explicit value beside its own instead of replacing it.
_ANTHROPIC_OWNED_HEADERS = ("anthropic-beta", "anthropic-version", "authorization", "x-api-key")
# Settings that Azure mode reproduces for the verified GPT-4o Chat Completions and Responses routes.
_AZURE_SETTINGS = (
    "OPENAI.API_TYPE", "OPENAI.API_VERSION", "OPENAI.DEPLOYMENT_ID", "OPENAI.FALLBACK_DEPLOYMENTS",
    "AZURE_AD.CLIENT_ID",
)
# Settings whose LiteLLM request or routing effects this route does not reproduce.
_UNSUPPORTED_SETTINGS = (
    *_AZURE_SETTINGS,
    "AI.CUSTOM_LLM_PROVIDER", "CONFIG.CUSTOM_REASONING_MODEL", "HUGGINGFACE.REPETITION_PENALTY",
    "AI.BASE_MODELS", "AI.SERVICE_CALLBACK",
)


def _api_key_sources(provider: str, setting: str | None = None) -> tuple[str, ...]:
    """The constant setting path and environment variables a provider's API key is captured from."""
    path = setting or PROVIDER_SETTING_PATHS.get(provider, {}).get("api_key")
    return (*((path,) if path else ()), *PROVIDER_API_KEY_ENV_VARS.get(provider, ()))


def _require_credential(value: object, provider: str, sources: tuple[str, ...]):
    """Raise the structured status for an absent or placeholder credential; other malformed values stay unsupported."""
    placeholder = value == DUMMY_LITELLM_API_KEY
    if placeholder or value is None or (isinstance(value, str) and not value.strip()):
        raise MissingCredentialError(provider, sources, placeholder)


def _capture_openai_body_options(extra_body: object, *, gateway: bool) -> tuple[str | None, dict]:
    """Validate structured gateway options without permitting request-owned field overrides."""
    try:
        options = merge_extra_body_options({}, extra_body)
    except (TypeError, ValueError, RecursionError):
        options = None
    if options is None:
        raise ValueError("Invalid or unsupported configured AI.EXTRA_BODY")
    tier = options.pop("service_tier", None)
    if (options and not gateway) or not (tier is None or isinstance(tier, str)):
        raise ValueError("AgentAIHandler supports only a string AI.EXTRA_BODY service_tier")
    budget = options.get("thinking_token_budget")
    if (
        ("processing_mode" in options and not isinstance(options["processing_mode"], str))
        or ("chat_template_kwargs" in options and not isinstance(options["chat_template_kwargs"], dict))
        or ("thinking_token_budget" in options and (type(budget) is not int or budget < 0))
    ):
        raise ValueError("AgentAIHandler received invalid gateway options in AI.EXTRA_BODY")
    return tier, options


def _openai_gateway_endpoint(base_url: object) -> bool:
    if not isinstance(base_url, str) or base_url.rstrip("/") == DIRECT_OPENAI_CHAT_BASE_URL:
        return False
    endpoint = urlsplit(base_url)
    return bool(
        endpoint.hostname and endpoint.username is None and not (endpoint.query or endpoint.fragment)
        and (endpoint.scheme == "https" or (
            endpoint.scheme == "http" and endpoint.hostname in ("localhost", "127.0.0.1", "::1")
        ))
    )


def _capture_standard_chat(settings, provider: str) -> tuple[str, str, DatabricksOAuth | None]:
    paths = PROVIDER_SETTING_PATHS[provider]
    options = (
        settings.get(f"{provider}.API_BASE", None),
        *(os.environ.get(name) for name in PROVIDER_API_BASE_ENV_VARS[provider]),
        STANDARD_CHAT_BASE_URLS[provider],
    )
    base = next((value for value in options if value), "")
    if not _openai_gateway_endpoint(base):
        raise ValueError(f"Configured {provider} Chat Completions requires a valid provider API base")
    key = settings.get(paths["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS[provider] if (value := os.environ.get(name))), None,
    )
    oauth = None
    if provider == "databricks":
        endpoint = urlsplit(base)
        if endpoint.scheme != "https" or endpoint.path.rstrip("/") != "/serving-endpoints":
            raise ValueError("Databricks requires an HTTPS workspace /serving-endpoints base")
        client_id, client_secret = os.environ.get("DATABRICKS_CLIENT_ID"), os.environ.get("DATABRICKS_CLIENT_SECRET")
        if client_id and client_secret:
            if not all(_CREDENTIAL.fullmatch(value) for value in (client_id, client_secret)):
                raise ValueError("Databricks requires printable OAuth credentials")
            oauth = DatabricksOAuth(client_id, client_secret)
    if oauth is None or key:
        _require_credential(key, provider, _api_key_sources(provider))
    if key and (not isinstance(key, str) or not _CREDENTIAL.fullmatch(key)):
        raise ValueError(f"Configured {provider} Chat Completions requires a captured printable API key")
    return base.rstrip("/"), key or "", oauth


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


def _capture_azure_route(settings, models: tuple[str, ...], attempts: int = 1) -> dict:
    """Capture the Azure GPT-4o route with a key, literal Entra token, OIDC selector or Azure AD client secret."""
    routes = {
        route_azure_model(model, None, provider_aliases=PROVIDER_SETTING_ALIASES) if isinstance(model, str) else None
        for model in models
    }
    if routes not in ({_AZURE_ROUTE_MODEL}, {_AZURE_RESPONSES_MODEL}):
        raise ValueError("Configured Azure AgentAIHandler requires gpt-4o models")
    responses = routes == {_AZURE_RESPONSES_MODEL}
    azure_ad = bool(settings.get("AZURE_AD.CLIENT_ID", None))
    if azure_ad and not settings.get("AZURE_AD.API_BASE", None):
        raise ValueError("Azure AD AgentAIHandler requires an azure_ad.api_base")
    primary = settings.get("OPENAI.DEPLOYMENT_ID", None)
    fallbacks = settings.get("OPENAI.FALLBACK_DEPLOYMENTS", None)
    if fallbacks is not None and not isinstance(fallbacks, (list, str)):
        raise ValueError("Azure AgentAIHandler requires a list or comma-separated fallback deployments")
    deployments = [primary, *normalize_setting_list(fallbacks, split_commas=True)]
    if any(name not in (None, "") and not _plain_azure_deployment(name) for name in deployments):
        raise ValueError("Azure AgentAIHandler requires plain deployment names")
    if responses and any(deployments[:attempts]):
        # A configured deployment sends the legacy request to Chat Completions instead.
        raise ValueError("Azure Responses AgentAIHandler does not support deployment names")
    options, _ = capture_azure_request_options(settings, os.environ, azure_ad=azure_ad, openai_api_base_is_azure=True)
    api_base, api_version, token = (options.get(name) for name in ("api_base", "api_version", "azure_ad_token"))
    endpoint = urlsplit(api_base if isinstance(api_base, str) else "")
    path = endpoint.path.rstrip("/")
    deployment_path = path.removeprefix("/openai/deployments/")
    if responses:
        if not verified_azure_responses_endpoint(api_base if isinstance(api_base, str) else "", api_version):
            raise ValueError("Configured Azure AgentAIHandler requires a direct 2025-04-01-preview or v1 endpoint")
    elif (
        endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
        or endpoint.query or endpoint.fragment
        or f".{endpoint.hostname.rstrip('.')}".endswith(".gateway.ai.cloudflare.com")
        or (path not in ("", "/openai/v1") and not (
            path.startswith("/openai/deployments/") and _plain_azure_deployment(deployment_path)
        ))
    ):
        raise ValueError("Configured Azure AgentAIHandler requires a direct https Azure Chat endpoint")
    if not responses and api_version is not None and not (
        isinstance(api_version, str) and _AZURE_API_VERSION.fullmatch(api_version)
    ):
        raise ValueError("Configured Azure AgentAIHandler requires a v1 or dated Azure API version")
    key = options.get("api_key") or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["azure"] if (value := os.environ.get(name))), None,
    )
    if azure_ad:
        # The legacy request replaces any key, literal token or OIDC selector with the client-secret token.
        key = token = None
    oidc = (token or "").startswith("oidc/")
    if oidc and (not token.startswith(_AZURE_OIDC_SELECTOR) or token == _AZURE_OIDC_SELECTOR):
        raise ValueError("Configured Azure AgentAIHandler supports only an oidc/env/ selector")
    environment = os.environ.get
    client = environment("AZURE_CLIENT_ID")
    tenant, secret = environment("AZURE_TENANT_ID"), environment("AZURE_CLIENT_SECRET")
    username, password = environment("AZURE_USERNAME"), environment("AZURE_PASSWORD")
    automatic_entra = (azure_ad or oidc or not key) and client and ((tenant and secret) or (username and password))
    if not (azure_ad or automatic_entra):
        sources = (*_api_key_sources("azure", "OPENAI.KEY"), "AZURE_AD_TOKEN", "AZURE_OPENAI_AD_TOKEN")
        selected = (key or token) if responses or api_version in _AZURE_V1_API_VERSIONS else (token or key)
        _require_credential(selected, "azure", sources)
    entra = None
    scope = AZURE_OPENAI_SCOPE
    if automatic_entra:
        resource_base = api_base.rstrip("/").removesuffix("/responses") if responses else api_base
        if not verified_azure_chat_stream_endpoint(resource_base, api_version):
            raise ValueError("Automatic Entra credentials require a verified Azure OpenAI endpoint")
        authority = environment("AZURE_AUTHORITY_HOST")
        if authority == "":
            raise ValueError("Automatic Entra credentials require a nonempty authority")
        scope = environment("AZURE_SCOPE") or AZURE_OPENAI_SCOPE
        entra = (
            create_azure_ad_credential(tenant, client, secret, authority=authority)
            if tenant and secret else create_azure_password_credential(client, username, password, authority=authority)
        )
        key = token = None
        oidc = False
    elif azure_ad:
        identity = [settings.get(f"AZURE_AD.{name}", None) for name in ("TENANT_ID", "CLIENT_ID", "CLIENT_SECRET")]
        if not all(isinstance(value, str) and value for value in identity):
            raise ValueError("Azure AD AgentAIHandler requires string azure_ad tenant_id, client_id and client_secret")
        entra = create_azure_ad_credential(*identity)
    return {
        "api_base": api_base, "api_key": key or "", "api_version": api_version, "azure_ad_token": token,
        "responses": responses, "entra": entra, "entra_scope": scope,
        "oidc": {name: environment(name) for name in _AZURE_OIDC_ENVIRONMENT} if oidc else None,
    }


def _openai_responses_name(model: object) -> str | None:
    name = model.removeprefix(_OPENAI_RESPONSES_PREFIX) if isinstance(model, str) else ""
    return name if model != name and name in ("gpt-6.1-sol", "gpt-6-luna") else None


def _capture_openai_responses_route(settings, models: tuple[str, ...], request_headers: Mapping) -> dict:
    """Capture the first-party Responses route verified for GPT-6.1 Sol and GPT-6 Luna, with each model's sampling."""
    if any(_openai_responses_name(model) is None for model in models):
        raise ValueError("Configured OpenAI Responses AgentAIHandler requires only openai/responses/ Sol or Luna")
    names = [name.lower() for name in request_headers]
    # LiteLLM sends explicit authorization spellings beside its own, not instead of it.
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or {"authorization", "api-key", "x-api-key"} & set(names)
    ):
        raise ValueError("OpenAI Responses AgentAIHandler requires unique string request headers without credentials")
    seed = configured_request_seed(settings.config.get("seed", -1), warn=lambda message: get_logger().warning(message))
    if seed >= 0:
        raise ValueError("OpenAI Responses AgentAIHandler does not support a fixed seed")
    no_temperature = _capture_no_temperature_models(settings.config)
    # The legacy request sends temperature 1 to these reasoning models unless config.no_temperature_models lists them.
    return {"sampled": {model: not _listed(model, no_temperature) for model in models}}


def _plain_azure_deployment(value: object) -> bool:
    return isinstance(value, str) and value not in (".", "..") and _AZURE_DEPLOYMENT.fullmatch(value) is not None


def _anthropic_model_name(model: object) -> str | None:
    name = model.removeprefix("anthropic/") if isinstance(model, str) else None
    return name if name in _ANTHROPIC_MODELS else None


def _capture_anthropic_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the first-party Messages route verified for the supported Claude models with a captured key or bearer."""
    if any(_anthropic_model_name(model) is None for model in models):
        raise ValueError(f"Configured Anthropic AgentAIHandler requires {', '.join(_ANTHROPIC_MODELS)} models")
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["anthropic"] if (value := os.environ.get(name))), None)
    if base is not None and base.rstrip("/") != _ANTHROPIC_BASE_URL:
        raise ValueError(f"Configured Anthropic AgentAIHandler requires the {_ANTHROPIC_BASE_URL} endpoint")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or set(names) & set(_ANTHROPIC_OWNED_HEADERS)
    ):
        raise ValueError("Configured Anthropic AgentAIHandler requires unique string request headers it does not own")
    key = settings.get(PROVIDER_SETTING_PATHS["anthropic"]["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["anthropic"] if (value := os.environ.get(name))), None,
    )
    # A captured key takes precedence; the bearer applies only without one.
    token = None if key else os.environ.get("ANTHROPIC_AUTH_TOKEN") or None
    credential = key or token
    _require_credential(credential, "anthropic", (*_api_key_sources("anthropic"), "ANTHROPIC_AUTH_TOKEN"))
    if (
        not isinstance(credential, str) or not _CREDENTIAL.fullmatch(credential)
        or credential.startswith(("oidc/", "sk-ant-oat"))
    ):
        raise ValueError("Configured Anthropic AgentAIHandler requires a captured API key or literal bearer")
    return {"api_key": key or "", "auth_token": token, "api_base": base or ""}


def _gemini_model_name(model: object) -> str | None:
    name = model.removeprefix("gemini/") if isinstance(model, str) and model.startswith("gemini/") else None
    return name if name in _GEMINI_VERSIONS else None


def _capture_gemini_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the first-party Developer API route verified for the supported Gemini models with a captured key."""
    if any(_gemini_model_name(model) is None for model in models):
        raise ValueError(f"Configured Gemini AgentAIHandler requires gemini/ {', '.join(_GEMINI_VERSIONS)} models")
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["gemini"] if (value := os.environ.get(name))), None)
    match = _GEMINI_API_BASE.fullmatch(base) if base is not None else None
    if base is not None and match is None:
        raise ValueError(f"Configured Gemini AgentAIHandler requires a {_GEMINI_ORIGIN}/v1, /v1alpha or /v1beta base")
    names = [name.lower() for name in request_headers]
    # Only the lowercase x-goog-api-key header replaces the captured key; LiteLLM sends other spellings beside it.
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or "authorization" in names or names.count("x-goog-api-key") != int("x-goog-api-key" in request_headers)
        or not _CREDENTIAL.fullmatch(request_headers.get("x-goog-api-key", "-"))
    ):
        raise ValueError("Configured Gemini AgentAIHandler requires unique string headers and no authorization header")
    key = settings.get(PROVIDER_SETTING_PATHS["gemini"]["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["gemini"] if (value := os.environ.get(name))), None,
    )
    _require_credential(key, "gemini", _api_key_sources("gemini"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Gemini AgentAIHandler requires a captured API key")
    controls = _capture_gemini_controls(settings, {
        model: (name, f"{_GEMINI_ORIGIN}/{match[1] if match else _GEMINI_VERSIONS[name]}")
        for model, name in ((model, _gemini_model_name(model)) for model in models)
    })
    return {"api_key": key, "controls": controls, "api_base": base or ""}


def _capture_gemini_controls(settings, routes: Mapping[str, tuple[str, str]]) -> dict[str, dict]:
    """Capture each model's thinking effort and sampling temperature from its Gemini name and base URL."""
    from pr_agent.algo.utils import normalize_configured_reasoning_effort

    config = settings.config
    no_temperature = _capture_no_temperature_models(config)
    effort = normalize_configured_reasoning_effort(
        getattr(config, "reasoning_effort", None), warn=lambda message: get_logger().warning(message),
    )
    controls = {}
    for model, (name, base_url) in routes.items():
        if effort not in _GEMINI_EFFORTS[name]:
            raise ValueError(f"Gemini AgentAIHandler does not support reasoning_effort {effort} for {name}")
        controls[model] = {
            "base_url": base_url, "effort": _GEMINI_EFFORTS[name][effort],
            "temperature": name in _GEMINI_TEMPERATURE_MODELS and not _listed(model, no_temperature),
            "streaming": False,
        }
    return controls


def _capture_vertex_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the Vertex AI route verified for Gemini 2.5 Pro with one explicit ADC file and a captured location."""
    from google.auth.exceptions import GoogleAuthError

    from pr_agent.algo.ai_handlers.providers.vertex_adc import VertexAuthorizedUserADC

    if any(model != _VERTEX_MODEL for model in models):
        raise ValueError(f"Configured Vertex AgentAIHandler requires {_VERTEX_MODEL} models")
    path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    unsupported = (*PROVIDER_API_BASE_ENV_VARS["vertex_ai"], "VERTEXAI_CREDENTIALS")
    if not path or any(os.environ.get(name) for name in unsupported):
        raise ValueError("Configured Vertex AgentAIHandler requires the canonical endpoint and an ADC file path")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or {"authorization", "x-goog-api-key"} & set(names)
    ):
        raise ValueError("Configured Vertex AgentAIHandler requires unique string headers without credentials")
    # Settings take precedence, as in the legacy handler. An empty GOOGLE_CLOUD_PROJECT masks GCLOUD_PROJECT.
    project = (
        settings.get("VERTEXAI.VERTEX_PROJECT", None) or os.environ.get("VERTEXAI_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT", os.environ.get("GCLOUD_PROJECT")) or None
    )
    location = (
        settings.get("VERTEXAI.VERTEX_LOCATION", None) or os.environ.get("VERTEXAI_LOCATION")
        or os.environ.get("VERTEX_LOCATION")
    )
    if not (project is None or isinstance(project, str)) or not (
        isinstance(location, str) and re.fullmatch(r"[a-z][a-z0-9-]*", location)
    ):
        raise ValueError("Configured Vertex AgentAIHandler requires a captured string project and location")
    try:
        if not os.path.isfile(path):
            raise ValueError
        with open(path, encoding="utf-8") as adc_file:
            info = json.load(adc_file)
        if not isinstance(info, dict) or info.get("type") not in _VERTEX_ADC_TYPES:
            raise ValueError
        snapshot = {
            "info": info, "error": None, "sdk_project": None, "sdk_project_error": None,
            "quota_project": os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT"),
        }
        adc = VertexAuthorizedUserADC(snapshot, project)
    except (OSError, ValueError, TypeError, GoogleAuthError) as error:
        # Never echo the credential file's content.
        raise ValueError(f"Vertex AgentAIHandler requires a valid ADC file: {type(error).__name__}") from None
    controls = _capture_gemini_controls(settings, {_VERTEX_MODEL: ("gemini-2.5-pro", "")})
    return {"api_key": "", "controls": controls, "adc": adc, "location": location}


def _openrouter_slug(model: object) -> tuple[str, str] | None:
    """Split a configured model into its verified slug and routing tail, or None when this route does not verify it."""
    if not isinstance(model, str) or not model.startswith("openrouter/"):
        return None
    slug = model.removeprefix("openrouter/")
    base = slug.removesuffix(next((tail for tail in _OPENROUTER_TAILS if slug.endswith(tail)), ""))
    tail = slug[len(base):]
    verified = base in (*_OPENROUTER_SAMPLED, *_OPENROUTER_ADAPTIVE) and not (tail and base in _OPENROUTER_ROUTERS)
    return (base, tail) if verified else None


def _openrouter_attribution_headers(request_headers: Mapping[str, str]) -> dict[str, str]:
    """Add the HTTP-Referer, X-OpenRouter-Title and X-Title attribution headers without replacing explicit values."""
    named = {name.lower(): value for name, value in request_headers.items()}
    values = []
    for variable, default in _OPENROUTER_ATTRIBUTION:
        value = os.environ.get(variable) or ""
        # LiteLLM reads these as secrets: a "true" would become a boolean header and a "false" the default.
        if value.strip().lower() == "true" or not (value.isascii() and value.isprintable()):
            raise ValueError(f"Configured OpenRouter AgentAIHandler requires a plain-text {variable}")
        values.append(default if value.strip().lower() == "false" else value or default)
    site = named["http-referer"] if "http-referer" in named else values[0]
    title = named.get("x-openrouter-title", named.get("x-title", values[1]))
    others = {name: value for name, value in request_headers.items() if name.lower() not in (
        "http-referer", "x-openrouter-title", "x-title",
    )}
    return {**others, "HTTP-Referer": site, "X-OpenRouter-Title": title, "X-Title": title}


def _capture_openrouter_controls(settings) -> dict:
    """Capture OpenRouter provider routing, reasoning and the output cap with the legacy handler's precedence."""
    from pr_agent.algo.utils import ReasoningEffort

    section = settings.get("openrouter", {}) or {}
    only, order = _as_list(section.get("provider_only", [])), _as_list(section.get("provider_order", []))
    provider = {"only": only} if only else (
        {"order": order, "allow_fallbacks": _as_bool(section.get("allow_fallbacks", True), default=True)}
        if order else None
    )
    effort = str(section.get("reasoning_effort", "") or "").strip().lower()
    try:
        ReasoningEffort(effort) if effort else None
    except ValueError:
        get_logger().warning(f"Ignoring invalid openrouter.reasoning_effort '{effort}'.")
        effort = ""
    tokens = coerce_request_tokens(section.get("reasoning_max_tokens", 0))
    if effort == "none":
        reasoning = {"enabled": False}
    elif tokens > 0:
        reasoning = {"max_tokens": tokens}
    else:
        reasoning = {"effort": "xhigh" if effort == "max" else effort} if effort else None
    cap = max(0, coerce_request_tokens(section.get("max_tokens", 0)))
    return {"provider": provider, "reasoning": reasoning, "max_tokens": cap}


def _capture_openrouter_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the first-party OpenRouter route verified for the supported models with a captured API key."""
    from pr_agent.algo.token_budget import _resolve_max_tokens

    slugs = [_openrouter_slug(model) for model in models]
    if None in slugs:
        raise ValueError("Configured OpenRouter AgentAIHandler requires verified openrouter/ models")
    base = settings.get("OPENROUTER.API_BASE", None) or next(
        (value for name in PROVIDER_API_BASE_ENV_VARS["openrouter"] if (value := os.environ.get(name))), None,
    )
    if base is not None and base.rstrip("/") != _OPENROUTER_BASE_URL:
        raise ValueError(f"Configured OpenRouter AgentAIHandler requires the {_OPENROUTER_BASE_URL} endpoint")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or "authorization" in names
    ):
        raise ValueError("Configured OpenRouter AgentAIHandler requires unique string headers and no authorization")
    key = settings.get(PROVIDER_SETTING_PATHS["openrouter"]["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["openrouter"] if (value := os.environ.get(name))), None,
    )
    _require_credential(key, "openrouter", _api_key_sources("openrouter"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured OpenRouter AgentAIHandler requires a captured OpenRouter API key")
    config = settings.config
    no_temperature = _capture_no_temperature_models(config)
    additional = coerce_string_list_config(config.get("additional_reasoning_effort_models", None))
    if additional is None or not all(isinstance(entry, str) and entry.strip() for entry in additional):
        raise ValueError("OpenRouter AgentAIHandler requires a list of additional_reasoning_effort_models names")
    thinking = config.get("enable_claude_adaptive_thinking", False) or config.get(
        "enable_claude_extended_thinking", False,
    )
    overrides = config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    )
    if overrides or thinking and any(slug.startswith("anthropic/") for slug, _ in slugs):
        raise ValueError("OpenRouter AgentAIHandler does not support Claude thinking settings")
    if capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None)) and any(
        slug.startswith("anthropic/") for slug, _ in slugs
    ):
        raise ValueError("OpenRouter AgentAIHandler does not support prompt cache injection points for Claude")
    controls = {}
    for model, (slug, tail) in zip(models, slugs, strict=True):
        family = model.removesuffix(tail) if tail in (":nitro", ":floor") else model
        if _listed(model.removesuffix(tail), additional):
            raise ValueError("OpenRouter AgentAIHandler does not support additional_reasoning_effort_models")
        if _resolve_max_tokens(
            model, True, custom_llm_provider="openrouter", model_info_lookup=lambda _: None,
            route_api_base=_OPENROUTER_BASE_URL,
        ) is None:
            raise ValueError("OpenRouter AgentAIHandler requires a built-in or custom_model_max_tokens context limit")
        controls[model] = {
            "transport_model": f"openrouter/{model}" if slug in _OPENROUTER_ROUTERS else model,
            "temperature": slug in _OPENROUTER_SAMPLED and not any(_listed(c, no_temperature) for c in (model, family)),
        }
    provider, substrings = capture_streaming_settings(
        lambda: settings, warn=lambda message: get_logger().warning(message),
    )
    custom_provider = str(settings.get("AI.CUSTOM_LLM_PROVIDER", None) or "").strip().lower()
    streaming = custom_provider == provider == "openrouter" and any(
        substring in (base or _OPENROUTER_BASE_URL) for substring in substrings
    )
    headers = _openrouter_attribution_headers(request_headers)
    if custom_provider == "openrouter" and "accept" not in names:
        headers["Accept"] = "*/*"
    return {"api_key": key, "headers": headers, "models": controls,
            "streaming": streaming, **_capture_openrouter_controls(settings)}


def _bedrock_target(model: object) -> tuple[str, str | None] | None:
    """Split a verified bedrock/converse/ model into its id and the region its inference profile carries."""
    name = model.removeprefix(_BEDROCK_PREFIX) if isinstance(model, str) and model.startswith(_BEDROCK_PREFIX) else ""
    match = _BEDROCK_PROFILE.fullmatch(name)
    return (name, match[1] if match else None) if match or name == _BEDROCK_MODEL else None


def _bedrock_model_info(model: str) -> dict[str, int] | None:
    return {"max_input_tokens": 200_000} if _bedrock_target(model) else None


def _capture_bedrock_guardrail(settings) -> dict[str, str] | None:
    """Capture the Bedrock guardrail with the legacy handler's validation."""
    identifier, version = (
        str(settings.get(f"BEDROCK.GUARDRAIL_{name}", "") or "").strip() for name in ("IDENTIFIER", "VERSION")
    )
    trace = str(settings.get("BEDROCK.GUARDRAIL_TRACE", "") or "disabled").strip().lower()
    if not identifier and not version:
        return None
    if not identifier or not version:
        raise ValueError("BEDROCK.GUARDRAIL_IDENTIFIER and BEDROCK.GUARDRAIL_VERSION must be set together")
    if trace not in ("enabled", "enabled_full", "disabled"):
        raise ValueError("BEDROCK.GUARDRAIL_TRACE must be one of: enabled, enabled_full, disabled")
    return {"guardrailIdentifier": identifier, "guardrailVersion": version, "trace": trace}


def _capture_bedrock_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the Bedrock Converse route with static SigV4 or an EC2 instance role."""
    from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import (
        BEDROCK_ROLE_ENVIRONMENT,
        BedrockSigV4Credentials,
        capture_bedrock_role,
    )

    if any(_bedrock_target(model) is None for model in models):
        raise ValueError(f"Configured Bedrock AgentAIHandler requires {_BEDROCK_PREFIX}{_BEDROCK_MODEL} models")
    selectors = (*PROVIDER_API_KEY_ENV_VARS["bedrock"], "AWS_PROFILE_NAME", "AWS_ROLE_NAME")
    use_imds = os.environ.get("AWS_USE_IMDS", "").strip().lower() in ("1", "true", "yes")
    if any(os.environ.get(name) for name in selectors) or request_headers:
        raise ValueError("Configured Bedrock AgentAIHandler requires SigV4 credentials and no extra request headers")
    configured_access = settings.get("AWS.AWS_ACCESS_KEY_ID", None)
    configured_secret = settings.get("AWS.AWS_SECRET_ACCESS_KEY", None)
    configured_token = settings.get("AWS.AWS_SESSION_TOKEN", None) or None
    env_access, env_secret = (os.environ.get(f"AWS_{name}") for name in ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY"))
    prefer_env = use_imds and bool(env_access and env_secret)
    if configured_access and not prefer_env:
        access = configured_access
        secret, region = (settings.get(f"AWS.AWS_{name}", None) for name in ("SECRET_ACCESS_KEY", "REGION_NAME"))
        token = settings.get("AWS.AWS_SESSION_TOKEN", None) or None
        complete = bool(secret and region)
    else:
        access, secret = env_access, env_secret
        token = (os.environ.get("AWS_SECURITY_TOKEN") if prefer_env else None) or os.environ.get("AWS_SESSION_TOKEN")
        region = (
            os.environ.get("AWS_REGION_NAME") or settings.get("AWS.AWS_REGION_NAME", None)
            or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        )
        complete = bool(access and secret)
    if not use_imds or access or secret:
        _require_credential(access, "bedrock", ("AWS.AWS_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"))
        secret_source = "AWS.AWS_SECRET_ACCESS_KEY" if configured_access and not prefer_env else "AWS_SECRET_ACCESS_KEY"
        _require_credential(secret, "bedrock", (secret_source,))
    identity = (access or "-", secret or "-", token or "-")
    if (not complete and (not use_imds or access or secret)) or not all(
        isinstance(value, str) and _CREDENTIAL.fullmatch(value) for value in identity
    ):
        raise ValueError("Configured Bedrock AgentAIHandler requires complete printable static AWS credentials")
    role_environment = None
    if use_imds and not prefer_env and not (configured_access and bool(env_access) != bool(env_secret)):
        if any(os.environ.get(name) for name in (
            "AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_EC2_METADATA_SERVICE_ENDPOINT",
        )):
            raise ValueError("Native Bedrock workload authentication requires a standard AWS credential source")
        role_environment = {name: os.environ[name] for name in BEDROCK_ROLE_ENVIRONMENT if name in os.environ}
    model_id = settings.get("AI.MODEL_ID", None)
    model_ids = settings.get("AI.MODEL_IDS", None) or {}
    if not isinstance(model_ids, Mapping) or any(
        not isinstance(name, str) or _bedrock_target(name) is None
        or not isinstance(profile, str) or _BEDROCK_PROFILE.fullmatch(profile) is None
        for name, profile in model_ids.items()
    ) or (model_id and not (
        isinstance(model_id, str) and _BEDROCK_PROFILE.fullmatch(model_id)
    )):
        raise ValueError(
            "Bedrock AgentAIHandler accepts only supported inference profiles in AI.MODEL_IDS or AI.MODEL_ID"
        )
    endpoint = settings.get("AWS.AWS_BEDROCK_RUNTIME_ENDPOINT", None) or os.environ.get("AWS_BEDROCK_RUNTIME_ENDPOINT")
    config = settings.config
    no_temperature = _capture_no_temperature_models(config)
    additional = coerce_string_list_config(config.get("additional_reasoning_effort_models", None))
    thinking_overrides = config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    )
    if additional is None or not all(isinstance(entry, str) and entry.strip() for entry in additional) or (
        thinking_overrides or any(_listed(model, additional) for model in models)
        or capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    ):
        raise ValueError("Bedrock AgentAIHandler does not support Claude thinking, reasoning or prompt cache settings")
    controls = {}
    roles = {}
    for model in models:
        # A profile's own region takes precedence over the credentials' region, as in the legacy handler.
        profile = model_ids.get(model) or (model_id if model == config.model else None)
        model_region = (_BEDROCK_PROFILE.fullmatch(profile) if profile else None) or _BEDROCK_PROFILE.fullmatch(
            _bedrock_target(model)[0],
        )
        request_region = model_region[1] if model_region else region
        base_url = f"https://bedrock-runtime.{request_region}.amazonaws.com"
        if not (isinstance(request_region, str) and re.fullmatch(_BEDROCK_REGION, request_region)) or (
            endpoint and (not isinstance(endpoint, str) or endpoint.rstrip("/") != base_url)
        ):
            raise ValueError("Configured Bedrock AgentAIHandler requires a verified AWS region and canonical endpoint")
        if role_environment is not None and request_region not in roles:
            roles[request_region] = capture_bedrock_role(request_region, role_environment)
        static_fallback = None
        if prefer_env and all(
            isinstance(value, str) and value != DUMMY_LITELLM_API_KEY and _CREDENTIAL.fullmatch(value)
            for value in (configured_access, configured_secret, configured_token or "-")
        ):
            static_fallback = BedrockSigV4Credentials(
                request_region, configured_access, configured_secret, configured_token,
            )
        controls[model] = {
            "base_url": base_url, "model_id": profile, "temperature": not _listed(model, no_temperature),
            "credentials": BedrockSigV4Credentials(
                request_region, access or "", secret or "", token, roles.get(request_region), static_fallback,
            ),
        }
    return {"models": controls, "guardrail": _capture_bedrock_guardrail(settings)}


def _capture_mantle_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the Bedrock Mantle Chat Completions route verified for GPT-OSS-120B with a captured bearer token."""
    if any(model != _MANTLE_MODEL for model in models):
        raise ValueError(f"Configured Bedrock Mantle AgentAIHandler requires {_MANTLE_MODEL} models")
    if os.environ.get("AWS_USE_IMDS", "").strip().lower() in ("1", "true", "yes") or any(
        os.environ.get(name) for name in ("AWS_PROFILE_NAME", "AWS_ROLE_NAME")
    ):
        raise ValueError("Configured Bedrock Mantle AgentAIHandler does not support IMDS, profile or role credentials")
    key = next((value for name in PROVIDER_API_KEY_ENV_VARS["bedrock_mantle"] if (value := os.environ.get(name))), None)
    _require_credential(key, "bedrock_mantle", _api_key_sources("bedrock_mantle"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Bedrock Mantle AgentAIHandler requires a captured printable bearer token")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured Bedrock Mantle AgentAIHandler requires unique string headers and no credentials")
    if _capture_bedrock_guardrail(settings) is not None:
        raise ValueError("Bedrock guardrails require the Converse route; use a 'bedrock/converse/' model")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    config = settings.config
    # LiteLLM ignores AWS_DEFAULT_REGION for Mantle and takes the region of a regional host before any variable.
    base = os.environ.get("BEDROCK_MANTLE_API_BASE")
    region = (
        os.environ.get("BEDROCK_MANTLE_REGION") or os.environ.get("AWS_REGION_NAME")
        or settings.get("AWS.AWS_REGION_NAME", None) or os.environ.get("AWS_REGION") or "us-east-1"
    )
    if base:
        match = _MANTLE_BASE.fullmatch(base)
        if match is None:
            raise ValueError("Configured Bedrock Mantle AgentAIHandler requires the AWS regional Mantle endpoint")
        region = match[1]
    if not (isinstance(region, str) and re.fullmatch(_BEDROCK_REGION, region)):
        raise ValueError("Configured Bedrock Mantle AgentAIHandler requires a verified AWS region")
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "region": region, "base_url": f"https://bedrock-mantle.{region}.api.aws/v1",
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
        "captured": {
            "BEDROCK_MANTLE_API_BASE": base,
            "AWS_BEDROCK_RUNTIME_ENDPOINT": settings.get("AWS.AWS_BEDROCK_RUNTIME_ENDPOINT", None)
            or os.environ.get("AWS_BEDROCK_RUNTIME_ENDPOINT"),
        },
        "endpoints": {name: os.environ.get(name) for name in _AWS_ENDPOINT_ENVIRONMENT},
    }


def _capture_vercel_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the canonical Vercel AI Gateway Chat Completions route verified for GPT-4o with a captured bearer."""
    if any(model not in _VERCEL_MODELS for model in models):
        raise ValueError("Configured Vercel AI Gateway AgentAIHandler requires verified GPT-4o models")
    base = next(
        (value for name in PROVIDER_API_BASE_ENV_VARS["vercel_ai_gateway"] if (value := os.environ.get(name))), None,
    )
    if base is not None and base not in (_VERCEL_BASE_URL, _VERCEL_BASE_URL + "/"):
        raise ValueError(f"Configured Vercel AI Gateway AgentAIHandler requires the {_VERCEL_BASE_URL} endpoint")
    key = next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["vercel_ai_gateway"] if (value := os.environ.get(name))), None,
    )
    _require_credential(key, "vercel_ai_gateway", _api_key_sources("vercel_ai_gateway"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Vercel AI Gateway AgentAIHandler requires a captured printable bearer token")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured Vercel AgentAIHandler requires unique string headers and no credentials")
    config = settings.config
    additional = coerce_string_list_config(config.get("additional_reasoning_effort_models", None))
    if additional is None or not all(isinstance(entry, str) and entry.strip() for entry in additional):
        raise ValueError("Vercel AI Gateway AgentAIHandler requires a list of additional_reasoning_effort_models names")
    if capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None)):
        raise ValueError("Vercel AI Gateway AgentAIHandler does not support prompt cache injection points")
    no_temperature = _capture_no_temperature_models(config)
    if any(_listed(model, additional) for model in models):
        raise ValueError("Vercel AI Gateway AgentAIHandler does not support additional_reasoning_effort_models")
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _capture_mistral_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the canonical Mistral Chat Completions route for a verified Small or Medium chain."""
    if any(not isinstance(model, str) or model not in _MISTRAL_MODEL_INFO for model in models):
        raise ValueError("Configured Mistral AgentAIHandler requires Mistral Small or Medium models")
    origin = COMPATIBLE_CHAT_BASE_URLS["mistral"]
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["mistral"] if (value := os.environ.get(name))), None)
    if base is not None and base not in (origin, origin + "/"):
        raise ValueError(f"Configured Mistral AgentAIHandler requires the {origin} endpoint")
    key = settings.get(PROVIDER_SETTING_PATHS["mistral"]["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["mistral"] if (value := os.environ.get(name))), None,
    )
    _require_credential(key, "mistral", _api_key_sources("mistral"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Mistral AgentAIHandler requires a captured printable API key")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured Mistral AgentAIHandler requires unique string headers and no credentials")
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("Mistral AgentAIHandler does not support Claude thinking model overrides")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _capture_deepseek_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the canonical DeepSeek beta Chat Completions route for a verified V4 Pro or Flash chain."""
    if any(not isinstance(model, str) or model not in _DEEPSEEK_MODEL_INFO for model in models):
        raise ValueError("Configured DeepSeek AgentAIHandler requires DeepSeek V4 Pro or Flash models")
    origin = COMPATIBLE_CHAT_BASE_URLS["deepseek"]
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["deepseek"] if (value := os.environ.get(name))), None)
    if base is not None and base not in (origin, origin + "/"):
        raise ValueError(f"Configured DeepSeek AgentAIHandler requires the {origin} endpoint")
    key = settings.get(PROVIDER_SETTING_PATHS["deepseek"]["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["deepseek"] if (value := os.environ.get(name))), None,
    )
    _require_credential(key, "deepseek", _api_key_sources("deepseek"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured DeepSeek AgentAIHandler requires a captured printable API key")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured DeepSeek AgentAIHandler requires unique string headers and no credentials")
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("DeepSeek AgentAIHandler does not support Claude thinking model overrides")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _capture_xai_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the canonical xAI Chat Completions route for a verified Grok 4.6 or 4.5 chain."""
    if any(not isinstance(model, str) or model not in _XAI_MODEL_INFO for model in models):
        raise ValueError("Configured xAI AgentAIHandler requires Grok 4.6, 4.5, 4.5-latest or build-latest models")
    origin = COMPATIBLE_CHAT_BASE_URLS["xai"]
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["xai"] if (value := os.environ.get(name))), None)
    if base is not None and base not in (origin, origin + "/"):
        raise ValueError(f"Configured xAI AgentAIHandler requires the {origin} endpoint")
    key = settings.get(PROVIDER_SETTING_PATHS["xai"]["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["xai"] if (value := os.environ.get(name))), None,
    )
    _require_credential(key, "xai", _api_key_sources("xai"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured xAI AgentAIHandler requires a captured printable API key")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured xAI AgentAIHandler requires unique string headers and no credentials")
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("xAI AgentAIHandler does not support Claude thinking model overrides")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _capture_together_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the canonical Together AI Chat Completions route for the verified serverless Muse Glimmer model."""
    if any(not isinstance(model, str) or model not in _TOGETHER_MODEL_INFO for model in models):
        raise ValueError("Configured Together AI AgentAIHandler requires the Muse Glimmer 30B model")
    origin = COMPATIBLE_CHAT_BASE_URLS["together_ai"]
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["together_ai"] if (value := os.environ.get(name))), None)
    if base is not None and base not in (origin, origin + "/"):
        raise ValueError(f"Configured Together AI AgentAIHandler requires the {origin} endpoint")
    key = next((value for name in PROVIDER_API_KEY_ENV_VARS["together_ai"] if (value := os.environ.get(name))), None)
    _require_credential(key, "together_ai", _api_key_sources("together_ai"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Together AI AgentAIHandler requires a captured printable API key")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured Together AI AgentAIHandler requires unique string headers and no credentials")
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("Together AI AgentAIHandler does not support Claude thinking model overrides")
    # The legacy handler ignores an invalid list but sends reasoning_effort to a listed model.
    additional = coerce_string_list_config(config.get("additional_reasoning_effort_models", None))
    if (
        additional and all(isinstance(entry, str) and entry.strip() for entry in additional)
        and any(_listed(model, additional) for model in models)
    ):
        raise ValueError("Together AI AgentAIHandler does not support additional_reasoning_effort_models")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _capture_fireworks_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the canonical Fireworks AI Chat Completions route for the verified serverless GPT-OSS 120B model."""
    if any(not isinstance(model, str) or model not in _FIREWORKS_MODEL_INFO for model in models):
        raise ValueError("Configured Fireworks AI AgentAIHandler requires the GPT-OSS 120B model")
    origin = COMPATIBLE_CHAT_BASE_URLS["fireworks_ai"]
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["fireworks_ai"] if (value := os.environ.get(name))), None)
    if base is not None and base not in (origin, origin + "/"):
        raise ValueError(f"Configured Fireworks AI AgentAIHandler requires the {origin} endpoint")
    key = next((value for name in PROVIDER_API_KEY_ENV_VARS["fireworks_ai"] if (value := os.environ.get(name))), None)
    _require_credential(key, "fireworks_ai", _api_key_sources("fireworks_ai"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Fireworks AI AgentAIHandler requires a captured printable API key")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured Fireworks AI AgentAIHandler requires unique string headers and no credentials")
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("Fireworks AI AgentAIHandler does not support Claude thinking model overrides")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _capture_cerebras_route(
    settings, models: tuple[str, ...], request_headers: Mapping[str, object], defaults: Mapping[str, object],
) -> dict:
    """Capture the canonical Cerebras Chat Completions route for the verified direct GPT-OSS 120B model."""
    if any(not isinstance(model, str) or model not in _CEREBRAS_MODEL_INFO for model in models):
        raise ValueError("Configured Cerebras AgentAIHandler requires the GPT-OSS 120B model")
    origin = COMPATIBLE_CHAT_BASE_URLS["cerebras"]
    base = next((value for name in PROVIDER_API_BASE_ENV_VARS["cerebras"] if (value := os.environ.get(name))), None)
    if base is not None and base not in (origin, origin + "/"):
        raise ValueError(f"Configured Cerebras AgentAIHandler requires the {origin} endpoint")
    key = next((value for name in PROVIDER_API_KEY_ENV_VARS["cerebras"] if (value := os.environ.get(name))), None)
    _require_credential(key, "cerebras", _api_key_sources("cerebras"))
    if not isinstance(key, str) or not _CREDENTIAL.fullmatch(key):
        raise ValueError("Configured Cerebras AgentAIHandler requires a captured printable API key")
    names = [name.lower() for name in request_headers]
    if (
        len(set(names)) != len(names) or not all(isinstance(value, str) for value in request_headers.values())
        or any(name in ("authorization", "api-key", "x-api-key") for name in names)
    ):
        raise ValueError("Configured Cerebras AgentAIHandler requires unique string headers and no credentials")
    if any(defaults.values()):
        # The legacy SDK transport forwards these OpenAI values, and a custom Authorization header replaces the key.
        raise ValueError("Cerebras AgentAIHandler does not support OpenAI organization, project or custom headers")
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("Cerebras AgentAIHandler does not support Claude thinking model overrides")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _capture_no_temperature_models(config)
    return {
        "api_key": key, "captured_base": base,
        "models": {model: {"temperature": not _listed(model, no_temperature)} for model in models},
    }


def _configured_model_names(config, name: str) -> list[str]:
    """Read a model-name list setting the way the legacy handler does: an unusable value names no model."""
    names = coerce_string_list_config(config.get(name, []))
    if not names or not all(isinstance(entry, str) and entry.strip() for entry in names):
        return []
    return [entry.strip() for entry in names]


def _capture_ollama_route(settings, models: tuple[str, ...], request_headers: Mapping[str, object]) -> dict:
    """Capture the loopback Ollama /api/generate route for the documented qwen3.8:27b model."""
    from pr_agent.algo.ai_handlers.providers.ollama_generate import (
        OLLAMA_DEFAULT_BASE,
        OLLAMA_MODEL,
        capture_ollama_headers,
        loopback_origin,
    )

    if any(model != OLLAMA_MODEL for model in models):
        raise ValueError(f"Configured Ollama AgentAIHandler requires the {OLLAMA_MODEL} model")
    paths = PROVIDER_SETTING_PATHS["ollama"]
    base = settings.get(paths["api_base"], None) or next(
        (value for name in PROVIDER_API_BASE_ENV_VARS["ollama"] if (value := os.environ.get(name))), None,
    )
    key = settings.get(paths["api_key"], None) or next(
        (value for name in PROVIDER_API_KEY_ENV_VARS["ollama"] if (value := os.environ.get(name))), None,
    )
    if key is not None and (not isinstance(key, str) or not _CREDENTIAL.fullmatch(key)):
        raise ValueError("Configured Ollama AgentAIHandler requires a printable API key")
    headers = capture_ollama_headers(request_headers)
    config = settings.config
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("Ollama AgentAIHandler does not support Claude thinking model overrides")
    if _as_bool_setting(config.get("custom_reasoning_model", False), setting_name="CONFIG.CUSTOM_REASONING_MODEL"):
        raise ValueError("Ollama AgentAIHandler does not support custom_reasoning_model")
    if settings.get("HUGGINGFACE.REPETITION_PENALTY", None) is not None:
        raise ValueError("Ollama AgentAIHandler does not support huggingface.repetition_penalty")
    capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
    no_temperature = _configured_model_names(config, "no_temperature_models")
    reasoning = _configured_model_names(config, "additional_reasoning_effort_models")
    return {
        "api_key": key, "base_url": loopback_origin(base or OLLAMA_DEFAULT_BASE), "captured_base": bool(base),
        "headers": headers,
        "models": {
            model: {"temperature": not _listed(model, no_temperature), "think": _listed(model, reasoning)}
            for model in models
        },
    }


def _listed(model: str, names) -> bool:
    """Whether a configured model name or its provider-suffixed form is named by a model-list setting."""
    if isinstance(names, str):
        names = [names]
    return any(
        isinstance(entry, str) and entry.strip() and (model == entry.strip() or model.endswith("/" + entry.strip()))
        for entry in names or ()
    )


def _capture_no_temperature_models(config) -> list[str]:
    names = config.get("no_temperature_models", None) or []
    if not isinstance(names, list | tuple) or not all(isinstance(entry, str) and entry.strip() for entry in names):
        raise ValueError("AgentAIHandler requires a list of no_temperature_models names")
    return names


def _capture_anthropic_controls(settings, models: tuple[str, ...], cap: int) -> dict[str, dict]:
    """Capture each model's thinking, temperature and output-cap request controls."""
    config = settings.config
    switches = {}
    for name in ("enable_claude_adaptive_thinking", "enable_claude_extended_thinking"):
        value = config.get(name, False)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"Anthropic AgentAIHandler requires a boolean config.{name}")
        switches[name] = bool(value)
    if config.get("claude_adaptive_thinking_models_override", []) or config.get(
        "claude_extended_thinking_models_override", [],
    ):
        raise ValueError("Anthropic AgentAIHandler does not support Claude thinking model overrides")
    no_temperature = _capture_no_temperature_models(config)
    additional_reasoning = coerce_string_list_config(config.get("additional_reasoning_effort_models", None))
    if additional_reasoning is None or not all(
        isinstance(entry, str) and entry.strip() for entry in additional_reasoning
    ):
        raise ValueError("Anthropic AgentAIHandler requires a list of additional_reasoning_effort_models names")
    effort = getattr(config, "reasoning_effort", None)
    budget = config.get("extended_thinking_budget_tokens", 2048)
    limit = config.get("extended_thinking_max_output_tokens", 4096)
    controls = {}
    for model in models:
        name = _anthropic_model_name(model)
        adaptive = name in _ANTHROPIC_ADAPTIVE_MODELS
        if (not adaptive or not switches["enable_claude_adaptive_thinking"]) and _listed(
            f"anthropic/{name}", additional_reasoning,
        ):
            raise ValueError("Anthropic AgentAIHandler does not support additional_reasoning_effort_models")
        control = {"thinking": None, "output_config": None, "temperature": "caller", "max_tokens": cap or None}
        if adaptive:
            # Adaptive-thinking models never receive a sampling temperature.
            control["temperature"] = None
            if switches["enable_claude_adaptive_thinking"]:
                control["thinking"] = {"type": "adaptive"}
                if effort in _ANTHROPIC_EFFORTS:
                    control["output_config"] = {"effort": effort}
        elif switches["enable_claude_extended_thinking"]:
            if not all(isinstance(value, int) and value > 0 for value in (budget, limit)) or limit < budget:
                raise ValueError("Anthropic extended thinking requires positive integer budget and output limits")
            control.update(thinking={"type": "enabled", "budget_tokens": budget}, temperature=1, max_tokens=limit)
        elif _listed(model, no_temperature):
            control["temperature"] = None
        controls[model] = control
    return controls


async def run_agent_attempt(
    model: BaseChatModel, messages: list[dict], *, max_model_iterations: int = 1, middleware: list | None = None,
) -> list[AnyMessage]:
    """Run a tool-free agent with an explicit per-attempt model-call limit."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import ModelCallLimitMiddleware
    from langsmith import tracing_context

    with tracing_context(enabled=False):
        agent = create_agent(
            model,
            tools=[],
            middleware=[
                ModelCallLimitMiddleware(run_limit=max_model_iterations, exit_behavior="error"), *(middleware or ()),
            ],
        )
        state = await agent.ainvoke({"messages": messages})
    return state["messages"]


def _completion_result(model: str, response: AnyMessage, cache_usage_key: str) -> CompletionResult:
    """Validate one answered model attempt and capture its reported cache usage."""
    result = CompletionResult.from_message(response)
    # Preserve the explicit cache counters recorded by the legacy Chat Completions path.
    reported_usage = response.response_metadata.get(cache_usage_key)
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
        usage = metadata.get("token_usage", metadata.get("openai_responses_cost_usage"))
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
    tracing: AttemptTracing | None = None,
    temperature: float | None = None,
    cache_usage_key: str = "token_usage",
    metrics: bool = False,
    streaming: bool = False,
    trusted_response_metadata: bool = False,
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run one attempt and return its validated result and reported usage.

    A provider name allows an explicitly configured model-attempt span for the verified route. A host-owned binding
    also records one Langfuse generation or LangSmith run for the answer or failure of the call; the validation and
    cost of an answered attempt follow the provider outcome and never change it. A verified route records metrics too.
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
                observation = trace_scope.enter_context(tracing.model_attempt(
                    provider, model.removeprefix("openai/"), messages, temperature=temperature, streaming=streaming,
                ))
            with model_attempt(
                provider, chat_model, messages, metrics=metrics,
                time_stream=streaming and observation is not None and tracing.time_stream,
            ) as attempt:
                states = await run_agent_attempt(
                    chat_model, messages, max_model_iterations=max_model_iterations, **attempt.run_options,
                )
                response = states[-1]
                attempt.response = response
                if not trusted_response_metadata and provider is not None:
                    # An endpoint can reflect credentials in model, response ID or finish reason fields.
                    reason = response.response_metadata.get("finish_reason")
                    public_metadata = {"finish_reason": reason} if reason in (
                        "stop", "length", "tool_calls", "function_call", "content_filter",
                    ) else {}
                    attempt.response = response.model_copy(update={"response_metadata": public_metadata})
                if observation is not None:
                    observation.response, observation.first_chunk_ns = attempt.response, attempt.first_chunk_ns

        metadata = response.response_metadata
        trace_cost = observation is not None and tracing.record_success
        cost = cache(partial(_response_cost, metadata, estimate_cost, read_reported_cost))
        try:
            result = _completion_result(model, response, cache_usage_key)
        except openai.APIError:
            if trace_cost:
                observation.cost_usd = cost()
            raise
        else:
            report_cost = ("token_usage" in metadata or estimate_cost is not None) and get_settings().get(
                "config.output_run_cost", False,
            )
            if trace_cost:
                observation.cost_usd = cost()
            if report_cost:
                result.cost_usd = cost()
        finally:
            # The provider answered. Local response validation cannot make that generation fail.
            record_attempt_metrics(provider, chat_model, attempt, cost)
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
    tracing: AttemptTracing | None = None,
    trace_configured_route: bool = False,
) -> tuple[CompletionResult, UsageMetadata | None]:
    """Run the prepared route with request-owned endpoint and authentication."""
    direct_openai_chat = (
        route.provider == route.transport == "openai" and not request.streaming
        and base_url.rstrip("/") == DIRECT_OPENAI_CHAT_BASE_URL
        and request.transport_model.removeprefix("openai/") in DIRECT_OPENAI_CHAT_MODELS
    )
    direct_stream = is_direct_openai_chat_stream(request, route, base_url)
    if tracing is not None and not (trace_configured_route or direct_openai_chat or direct_stream):
        raise ValueError("Langfuse model attempts require a verified first-party OpenAI Chat Completions route")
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
            extra_headers=extra_headers, http_client_factory=http_client_factory, tracing=tracing,
        )
    if route.transport in ("gemini", "vertex_ai"):
        from pr_agent.algo.ai_handlers.providers.gemini_developer import complete_gemini

        if route.transport == "gemini" and auth_token is not None:
            raise ValueError("Gemini Developer API uses API-key authentication")
        result = await complete_gemini(
            request, route, base_url=base_url, api_key=api_key, auth_token=auth_token,
            vertex_project=vertex_project, vertex_location=vertex_location,
            vertex_adc_snapshot=vertex_adc_snapshot, vertex_adc=vertex_adc,
            extra_headers=extra_headers, http_client_factory=http_client_factory, tracing=tracing,
        )
        assert result is not None
        return result
    if route.transport == "ollama":
        from pr_agent.algo.ai_handlers.providers.ollama_generate import complete_ollama_generate

        if auth_token is not None or bedrock_credentials is not None or vertex_project or vertex_location:
            raise ValueError("Ollama generate uses an API key or no credential")
        result = await complete_ollama_generate(
            request, route, base_url=base_url, api_key=api_key, extra_headers=extra_headers,
            http_client_factory=http_client_factory, tracing=tracing,
        )
        assert result is not None
        return result
    if route.transport == "bedrock":
        from pr_agent.algo.ai_handlers.providers.bedrock_converse import complete_bedrock_converse

        if bedrock_credentials is None or api_key or auth_token or extra_headers:
            raise ValueError("Bedrock Converse requires explicit SigV4 credentials and no extra headers")
        return await complete_bedrock_converse(
            request, route, base_url=base_url, credentials=bedrock_credentials,
            http_client_factory=http_client_factory, tracing=tracing,
        )
    if route.transport == "openrouter":
        from pr_agent.algo.ai_handlers.providers.openrouter_chat import complete_openrouter_chat

        if auth_token is not None:
            raise ValueError("OpenRouter Chat Completions uses API-key authentication")
        result = await complete_openrouter_chat(
            request, route, base_url=base_url, api_key=api_key, extra_headers=extra_headers,
            http_client_factory=http_client_factory, tracing=tracing,
        )
        assert result is not None
        return result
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
        price_chat = {
            "mistral": estimate_mistral_chat_cost, "cerebras": estimate_cerebras_chat_cost,
            "together_ai": estimate_together_chat_cost, "deepseek": estimate_deepseek_chat_cost,
        }.get(route.transport, estimate_openai_chat_cost)
        estimate_cost = partial(price_chat, request, route, base_url)
    xai_base = COMPATIBLE_CHAT_BASE_URLS["xai"]
    direct_xai = (
        route.transport == "xai"
        and (base_url or xai_base).rstrip("/").removesuffix("/chat/completions") == xai_base
    )
    return await complete_agent_attempt(
        request.model, request.messages or [], http_client_factory=http_client_factory, build_model=build_model,
        estimate_cost=estimate_cost, read_reported_cost=read_xai_chat_cost if direct_xai else None,
        provider=route.provider if tracing is not None or route.transport in ("openai", "vercel_ai_gateway") else None,
        tracing=tracing, temperature=request.temperature, metrics=direct_openai_chat or direct_stream,
        streaming=request.streaming, trusted_response_metadata=direct_openai_chat or direct_stream,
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
    azure_oidc: AzureOIDCExchange | None = None,
    auth_token: str | None = None,
    mantle_region: str | None = None,
) -> None:
    """Check a prepared route with one agent step, streaming only on the verified OpenAI and Azure text routes."""
    if request.bedrock_guardrail_config is not None:
        raise ValueError("Prepared probes do not support Bedrock guardrails")
    if request.streaming and not (
        is_direct_openai_chat_stream(request, route, base_url)
        or is_azure_chat_stream(request, route, base_url, api_version)
    ):
        raise ValueError("Expected a verified first-party OpenAI or Azure Chat streaming probe")
    if route.transport not in (
        "azure", "openai", "vercel_ai_gateway", "mistral", "deepseek", "xai", "together_ai", "fireworks_ai",
        "cerebras", "bedrock_mantle", *STANDARD_CHAT_BASE_URLS,
    ):
        raise ValueError(
            "Expected a non-streaming OpenAI, Azure, Vercel, Mistral, DeepSeek, xAI, Together AI, "
            "Fireworks AI, Cerebras, Bedrock Mantle, or a supported OpenAI-compatible probe route"
        )
    if (auth_token is not None or mantle_region is not None) and route.transport != "bedrock_mantle":
        raise ValueError("A captured Mantle bearer token and region require a Bedrock Mantle route")
    if route.transport == "mistral" and (
        request.transport_model not in _MISTRAL_MODEL_INFO or base_url != COMPATIBLE_CHAT_BASE_URLS["mistral"]
    ):
        raise ValueError("Expected a verified Mistral model and canonical endpoint")
    if route.transport == "deepseek" and (
        request.transport_model not in _DEEPSEEK_MODEL_INFO or base_url != COMPATIBLE_CHAT_BASE_URLS["deepseek"]
    ):
        raise ValueError("Expected a verified DeepSeek model and canonical endpoint")
    if route.transport == "xai" and (
        request.transport_model not in _XAI_MODEL_INFO or base_url != COMPATIBLE_CHAT_BASE_URLS["xai"]
    ):
        raise ValueError("Expected a verified xAI model and canonical endpoint")
    if route.transport == "together_ai" and (
        request.transport_model not in _TOGETHER_MODEL_INFO or base_url != COMPATIBLE_CHAT_BASE_URLS["together_ai"]
    ):
        raise ValueError("Expected a verified Together AI model and canonical endpoint")
    if route.transport == "fireworks_ai" and (
        request.transport_model not in _FIREWORKS_MODEL_INFO or base_url != COMPATIBLE_CHAT_BASE_URLS["fireworks_ai"]
    ):
        raise ValueError("Expected a verified Fireworks AI model and canonical endpoint")
    if route.transport == "cerebras" and (
        request.transport_model not in _CEREBRAS_MODEL_INFO or base_url != COMPATIBLE_CHAT_BASE_URLS["cerebras"]
    ):
        raise ValueError("Expected a verified Cerebras model and canonical endpoint")
    if route.transport == "bedrock_mantle":
        if not auth_token or api_key or any(value is not None for value in (api_version, azure_ad_token, azure_oidc)):
            raise ValueError("Bedrock Mantle probes require a captured bearer token")
        api_key = auth_token
    elif route.transport != "azure":
        if any(value is not None for value in (api_version, azure_ad_token, azure_oidc)):
            raise ValueError("Azure credentials require an Azure route")
    elif (
        route.provider != "azure"
        or (
            request.transport_model.startswith("azure/responses/")
            and request.transport_model != _AZURE_RESPONSES_MODEL
        )
        or f".{urlsplit(base_url).hostname}".endswith(".gateway.ai.cloudflare.com")
        or ((azure_ad_token or "").startswith("oidc/") and azure_oidc is None)
    ):
        raise ValueError("Azure probes require a chat route on a direct Azure endpoint and a literal token or exchange")
    async with http_client_factory() as http_client:
        chat_model = await build_openai_chat_model(
            request, route, base_url=base_url, api_key=api_key, http_async_client=http_client,
            organization=organization, project=project, default_headers=default_headers,
            extra_headers=extra_headers, api_version=api_version, azure_ad_token=azure_ad_token,
            azure_oidc=azure_oidc, mantle_region=mantle_region, probe=True,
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
    if route.transport == "openai":
        model = model.removeprefix("responses/")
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


def _normalize_claude_prompts(model: str, system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Return the prompt strings the request sends, as the legacy handler does for Claude."""
    return system_prompt or "No system prompt provided", user_prompt


def _normalize_openrouter_prompts(model: str, system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Return the prompt strings the request sends: only a Claude slug replaces an empty system prompt."""
    return _normalize_claude_prompts(model, system_prompt, user_prompt) if "claude" in model else (
        system_prompt, user_prompt,
    )


def _configured_route_family(model: str, azure_mode: bool) -> str:
    if azure_mode:
        routed = route_azure_model(model, None, provider_aliases=PROVIDER_SETTING_ALIASES)
        if routed.startswith("azure/"):
            return "azure_responses" if routed.startswith("azure/responses/") else "azure"
        if routed.startswith("azure_text/"):
            return "azure"
    if model.startswith(_OPENAI_RESPONSES_PREFIX):
        return "openai_responses"
    if model.removeprefix("anthropic/").startswith("claude"):
        return "anthropic"
    prefix, _, _ = model.partition("/")
    if prefix in (
        "gemini", "vertex_ai", "openrouter", "vercel_ai_gateway", "mistral", "deepseek", "xai",
        "together_ai", "fireworks_ai", "cerebras", "ollama", "bedrock", "bedrock_mantle", *STANDARD_CHAT_BASE_URLS,
    ):
        return prefix
    return "openai"


class AgentAIHandler(BaseAiHandler):
    """Run text chat for explicit GPT models or a supported route captured from settings."""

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
        reasoning_model = model_name in DIRECT_OPENAI_CHAT_MODELS
        if model_name != "gpt-4o" and not reasoning_model:
            raise ValueError(f"AgentAIHandler requires one of {('gpt-4o', *DIRECT_OPENAI_CHAT_MODELS)}, "
                             "with optional openai/ prefix")
        if not base_url or not base_url.strip() or not api_key or not api_key.strip():
            raise ValueError("AgentAIHandler requires an explicit base URL and API key")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0:
            raise ValueError("AgentAIHandler timeout must be a positive finite number of seconds")
        if reasoning_model:
            if base_url.rstrip("/") != DIRECT_OPENAI_CHAT_BASE_URL:
                raise ValueError("AgentAIHandler requires the direct OpenAI API base for GPT-6 models")
            base_url = DIRECT_OPENAI_CHAT_BASE_URL
        self._models = (model,)
        self._reasoning_effort = "medium" if reasoning_model else None
        self._max_output_tokens = 0
        self._service_tier = None
        self._gateway_options = None
        self._gateway_reasoning_models: frozenset[str] = frozenset()
        self._send_request_user = False
        self._send_request_session = False
        self._seed_setting = -1
        self._image_input = False
        self._account = {}
        self._azure = None
        self._openai_responses = None
        self._force_streaming = False
        self._anthropic = None
        self._gemini = None
        self._vertex = None
        self._openrouter = None
        self._vercel = None
        self._mistral = None
        self._deepseek = None
        self._xai = None
        self._together = None
        self._fireworks = None
        self._cerebras = None
        self._ollama = None
        self._bedrock = None
        self._mantle = None
        self._standard_chat = None
        self._databricks_oauth = None
        self._cache_points = None
        self._auth_token = None
        self._tracing = None
        self._configured_route = False
        self._base_url = base_url
        self._api_key = api_key
        self._timeout = timeout
        self._http_client_factory = http_client_factory

    @classmethod
    def from_settings(
        cls, http_client_factory: Callable[[], httpx.AsyncClient] = httpx.AsyncClient,
        *, tracing: AttemptTracing | None = None, _static_credential_check: bool = False,
    ):
        """Capture one handler per provider route before the command selects a model."""
        from pr_agent.algo.pr_processing import _get_all_models
        from pr_agent.algo.utils import ModelType

        settings = get_settings()
        azure_mode = settings.get("OPENAI.API_TYPE", None) == "azure" or bool(settings.get("AZURE_AD.CLIENT_ID", None))
        chains = {kind: _get_all_models(kind) for kind in ModelType}
        model_names = (
            *(name for chain in chains.values() for name in chain),
            *(rule[0] for rule in configured_model_routing_rules(settings)),
        )
        groups: dict[str, list[str]] = {}
        for model in dict.fromkeys(model_names):
            if not isinstance(model, str) or not model.strip():
                raise ValueError("AgentAIHandler requires a configured model name")
            if model in _RETIRED_CONFIGURED_MODELS:
                raise ValueError(f"No configured native route for retired models: {model}")
            family = _configured_route_family(model, azure_mode)
            groups.setdefault(family, []).append(model)

        primary = chains[ModelType.REGULAR][0]
        primary_family = _configured_route_family(primary, azure_mode)
        handlers = {}
        for family, models in groups.items():
            if _static_credential_check and family != primary_family:
                continue
            try:
                handler = cls._from_route_settings(
                    settings, family, tuple(models), azure_mode=azure_mode, http_client_factory=http_client_factory,
                    tracing=tracing, static_credential_check=_static_credential_check,
                    azure_attempts=max(map(len, chains.values())),
                )
            except MissingCredentialError as error:
                if family == primary_family:
                    raise
                # Keep the captured failure with the route. An unused rule or fallback must not block the primary.
                handler = str(error)
            if handler is not None:
                handlers.update(dict.fromkeys(models, handler))
        if _static_credential_check:
            return None
        if len(groups) == 1:
            return next(iter(handlers.values()))
        return _ConfiguredModelRoutes(handlers, primary)

    @classmethod
    def _from_route_settings(
        cls, settings, family: str, models: tuple[str, ...], *, azure_mode: bool,
        http_client_factory: Callable[[], httpx.AsyncClient], tracing: AttemptTracing | None,
        static_credential_check: bool, azure_attempts: int,
    ):
        is_azure = family in ("azure", "azure_responses")
        is_standard_chat = family in STANDARD_CHAT_BASE_URLS
        custom_provider = str(settings.get("AI.CUSTOM_LLM_PROVIDER", None) or "").strip().lower()
        unsupported = [
            name for name in _UNSUPPORTED_SETTINGS
            if settings.get(name, None) and not (azure_mode and name in _AZURE_SETTINGS)
            and not (
                name == "AI.CUSTOM_LLM_PROVIDER"
                and (
                    custom_provider in ("openrouter", "openai", "azure", "anthropic", "gemini")
                    or (is_standard_chat and custom_provider == family)
                )
            )
        ]
        if is_azure and settings.get("CONFIG.ADDITIONAL_REASONING_EFFORT_MODELS", None):
            unsupported.append("CONFIG.ADDITIONAL_REASONING_EFFORT_MODELS")
        if experimental_openai_raw_http_enabled(os.environ):
            unsupported.append("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER")
        if unsupported:
            raise ValueError(f"AgentAIHandler does not support the configured {', '.join(unsupported)}")
        options = capture_openai_request_options(settings, os.environ)
        gateway = family == "openai" and _openai_gateway_endpoint(options.get("api_base"))
        service_tier, extra_body = _capture_openai_body_options(settings.get("AI.EXTRA_BODY", None), gateway=gateway)
        if is_azure and service_tier is not None:
            raise ValueError("Azure AgentAIHandler does not support service_tier")
        is_anthropic = family == "anthropic"
        is_gemini = family == "gemini"
        is_vertex = family == "vertex_ai"
        # A static-key check cannot establish whether managed authentication will succeed.
        if static_credential_check and (is_vertex or (is_azure and settings.get("AZURE_AD.CLIENT_ID", None))):
            return None
        is_openrouter = family == "openrouter"
        direct_openai_models = family == "openai" and all(
            model.removeprefix("openai/") in DIRECT_OPENAI_CHAT_MODELS for model in models
        )
        if (custom_provider == "openrouter" and not is_openrouter) or (
            custom_provider == "openai" and (is_azure or not (direct_openai_models or gateway))
        ) or (custom_provider == "azure" and not (is_azure and set(models) == {_AZURE_ROUTE_MODEL})) or (
            custom_provider == "anthropic" and not is_anthropic
        ) or (custom_provider == "gemini" and not is_gemini):
            raise ValueError("AgentAIHandler does not support the configured AI.CUSTOM_LLM_PROVIDER")
        is_vercel = family == "vercel_ai_gateway"
        is_mistral = family == "mistral"
        is_deepseek = family == "deepseek"
        is_xai = family == "xai"
        is_together = family == "together_ai"
        is_fireworks = family == "fireworks_ai"
        is_cerebras = family == "cerebras"
        is_ollama = family == "ollama"
        is_bedrock = family == "bedrock"
        is_mantle = family == "bedrock_mantle"
        is_responses = family == "openai_responses"
        request_headers = capture_request_headers(settings)
        defaults = capture_openai_header_defaults(os.environ, request_headers)
        if (
            (organization := options.get("organization"))
            and not (
                is_azure or is_anthropic or is_gemini or is_vertex or is_openrouter or is_vercel or is_mistral
                or is_deepseek or is_xai or is_together or is_fireworks or is_cerebras or is_ollama or is_bedrock
                or is_mantle or gateway or is_standard_chat
            )
        ):
            request_headers = {name: value for name, value in request_headers.items() if name.lower() != _ORGANIZATION}
            request_headers["OpenAI-Organization"] = organization
        azure = (
            _capture_azure_route(settings, models, azure_attempts)
            if is_azure else None
        )
        anthropic = _capture_anthropic_route(settings, models, request_headers) if is_anthropic else None
        vertex = _capture_vertex_route(settings, models, request_headers) if is_vertex else None
        # The Vertex route shares the Gemini controls and request path, so it travels as that route's captured form.
        gemini = _capture_gemini_route(settings, models, request_headers) if is_gemini else vertex
        openrouter = _capture_openrouter_route(settings, models, request_headers) if is_openrouter else None
        vercel = _capture_vercel_route(settings, models, request_headers) if is_vercel else None
        mistral = _capture_mistral_route(settings, models, request_headers) if is_mistral else None
        deepseek = _capture_deepseek_route(settings, models, request_headers) if is_deepseek else None
        xai = _capture_xai_route(settings, models, request_headers) if is_xai else None
        together = _capture_together_route(settings, models, request_headers) if is_together else None
        fireworks = _capture_fireworks_route(settings, models, request_headers) if is_fireworks else None
        cerebras = _capture_cerebras_route(settings, models, request_headers, defaults) if is_cerebras else None
        ollama = _capture_ollama_route(settings, models, request_headers) if is_ollama else None
        bedrock = _capture_bedrock_route(settings, models, request_headers) if is_bedrock else None
        mantle = _capture_mantle_route(settings, models, request_headers) if is_mantle else None
        responses = _capture_openai_responses_route(settings, models, request_headers) if is_responses else None
        if azure is not None:
            no_temperature = settings.get("CONFIG.NO_TEMPERATURE_MODELS", None) or []
            if not isinstance(no_temperature, list | tuple) or any(
                not isinstance(entry, str) or candidate == entry.strip() or candidate.endswith("/" + entry.strip())
                for entry in no_temperature
                for candidate in (
                    *models, "gpt-4o", _AZURE_RESPONSES_MODEL if azure["responses"] else _AZURE_ROUTE_MODEL,
                )
            ):
                raise ValueError("Azure AgentAIHandler does not support no_temperature_models naming its model")
            if custom_provider == "azure" and azure["responses"]:
                raise ValueError("Azure Chat streaming requires a Chat Completions route")
            if custom_provider == "azure" and not verified_azure_chat_stream_endpoint(
                azure["api_base"], azure["api_version"],
            ):
                raise ValueError("The configured azure provider requires a verified first-party Azure Chat endpoint")
            if azure["responses"] and (
                len({name.lower() for name in request_headers}) != len(request_headers)
                or any(name.lower() == "api-key" for name in request_headers)
            ):
                # LiteLLM sends these beside, not instead of, the SDK's own values.
                raise ValueError("Azure Responses AgentAIHandler does not support api-key or duplicate extra headers")
        elif is_standard_chat or any(
            route is not None
            for route in (
                anthropic, gemini, openrouter, vercel, mistral, deepseek, xai, together, fireworks, cerebras, ollama,
                bedrock, mantle,
            )
        ):
            seed = configured_request_seed(
                settings.config.get("seed", -1), warn=lambda message: get_logger().warning(message),
            )
            if service_tier is not None or seed >= 0:
                raise ValueError("This AgentAIHandler route does not support service_tier or a fixed seed")
        elif not (responses or direct_openai_models or (
            gateway and all("/" not in model or model.startswith("openai/") for model in models)
        )):
            raise ValueError(
                f"Configured AgentAIHandler requires direct OpenAI Chat models: {DIRECT_OPENAI_CHAT_MODELS}"
            )
        if (service_tier or "").lower() == "ultrafast" and any(
            model.removeprefix("openai/").removeprefix("responses/") != "gpt-6.1-sol" for model in models
        ):
            raise ValueError("AgentAIHandler supports the ultrafast service_tier only for GPT-6.1 Sol models")
        effort = getattr(settings.config, "reasoning_effort", None)
        if azure:
            # A client-secret token is resolved per attempt, but the constructor requires a nonempty credential.
            secret = azure["api_key"] or azure["azure_ad_token"] or "azure-ad-client-secret"
            base_url = azure["api_base"]
        elif anthropic:
            base_url, secret = _ANTHROPIC_BASE_URL, anthropic["api_key"] or anthropic["auth_token"]
            if http_client_factory is httpx.AsyncClient:
                import httpx2

                http_client_factory = httpx2.AsyncClient  # The Anthropic SDK accepts only its own HTTPX client.
        elif gemini:
            # Vertex authenticates with its captured ADC, but the constructor requires a nonempty credential.
            base_url, secret = _GEMINI_ORIGIN, gemini["api_key"] or "application-default-credentials"
        elif openrouter:
            base_url, secret = _OPENROUTER_BASE_URL, openrouter["api_key"]
        elif vercel:
            base_url, secret = _VERCEL_BASE_URL, vercel["api_key"]
        elif mistral:
            base_url, secret = COMPATIBLE_CHAT_BASE_URLS["mistral"], mistral["api_key"]
        elif deepseek:
            base_url, secret = COMPATIBLE_CHAT_BASE_URLS["deepseek"], deepseek["api_key"]
        elif xai:
            base_url, secret = COMPATIBLE_CHAT_BASE_URLS["xai"], xai["api_key"]
        elif together:
            base_url, secret = COMPATIBLE_CHAT_BASE_URLS["together_ai"], together["api_key"]
        elif fireworks:
            base_url, secret = COMPATIBLE_CHAT_BASE_URLS["fireworks_ai"], fireworks["api_key"]
        elif cerebras:
            base_url, secret = COMPATIBLE_CHAT_BASE_URLS["cerebras"], cerebras["api_key"]
        elif ollama:
            # A local server may take no credential, but the constructor requires a nonempty one.
            base_url, secret = ollama["base_url"], ollama["api_key"] or "ollama-no-credential"
            if http_client_factory is httpx.AsyncClient:
                http_client_factory = partial(httpx.AsyncClient, trust_env=False)
        elif bedrock:
            # SigV4 credentials travel with each model, but the constructor requires a nonempty credential.
            base_url, secret = next(iter(bedrock["models"].values()))["base_url"], "static-sigv4-credentials"
        elif mantle:
            base_url, secret = mantle["base_url"], mantle["api_key"]
        elif is_standard_chat:
            base_url, secret, databricks_oauth = _capture_standard_chat(settings, family)
        else:
            base_url = options.get("api_base") or DIRECT_OPENAI_CHAT_BASE_URL
            secret = options.get("api_key") or os.environ.get("OPENAI_API_KEY") or ""
            if not gateway and base_url.rstrip("/") != DIRECT_OPENAI_CHAT_BASE_URL:
                if responses:
                    raise ValueError("OpenAI Responses AgentAIHandler requires the direct OpenAI API base")
                raise ValueError("AgentAIHandler requires the direct OpenAI API base for GPT-6 models")
            _require_credential(secret, "openai", _api_key_sources("openai", "OPENAI.KEY"))
            if responses:
                base_url = DIRECT_OPENAI_CHAT_BASE_URL
        # Match the base LiteLLM uses for an explicit OpenAI, Azure, Anthropic or Gemini transport.
        stream_provider, stream_substrings = (
            capture_streaming_settings(lambda: settings, warn=lambda message: get_logger().warning(message))
            if custom_provider in ("openai", "azure", "anthropic", "gemini") else ("", [])
        )
        api_base = (
            azure["api_base"] if azure else anthropic["api_base"] if anthropic
            else options.get("api_base") or DIRECT_OPENAI_CHAT_BASE_URL
        )
        api_base = api_base.strip().lower() if isinstance(api_base, str) else ""
        streaming = custom_provider == stream_provider and custom_provider in ("openai", "azure", "anthropic") and any(
            substring in api_base for substring in stream_substrings
        )
        if is_gemini and custom_provider == stream_provider == "gemini":
            for control in gemini["controls"].values():
                # The legacy request matches the configured endpoint, or LiteLLM's default for the model.
                base = (gemini["api_base"] or control["base_url"]).strip().lower()
                control["streaming"] = any(substring in base for substring in stream_substrings)
        handler = cls(
            model=(
                "gpt-4o"
                if (
                    azure or anthropic or gemini or openrouter or vercel or mistral or deepseek or xai or together
                    or fireworks or cerebras or ollama or bedrock or mantle or responses or gateway or is_standard_chat
                )
                else models[0]
            ),
            base_url=base_url,
            api_key=secret or "captured-databricks-oauth",
            timeout=settings.config.ai_timeout, http_client_factory=http_client_factory,
        )
        handler._models = models
        handler._tracing = tracing
        handler._configured_route = True
        handler._force_streaming = streaming
        if azure:
            handler._api_key, handler._azure = azure["api_key"], azure
        handler._reasoning_effort = (
            None if azure or anthropic or gemini or openrouter or vercel or together or bedrock
            else "medium" if effort is None else effort
        )
        handler._service_tier = service_tier
        if gateway:
            handler._gateway_options = extra_body
            additional = coerce_string_list_config(settings.config.get("additional_reasoning_effort_models", []))
            if additional is None:
                raise ValueError("CONFIG.ADDITIONAL_REASONING_EFFORT_MODELS must be a list of model IDs")
            handler._gateway_reasoning_models = frozenset(
                model for model in models if _listed(model, additional)
            )
        handler._send_request_user = _as_bool_setting(
            settings.config.get("add_user_to_requests", False), setting_name="CONFIG.ADD_USER_TO_REQUESTS",
        )
        handler._send_request_session = _as_bool_setting(
            settings.ai.get("add_session_id_to_requests", False),
            setting_name="AI.ADD_SESSION_ID_TO_REQUESTS",
        )
        handler._seed_setting = settings.config.get("seed", -1)
        handler._image_input = not (
            azure or anthropic or gemini or openrouter or vercel or mistral or deepseek or xai or together
            or fireworks or cerebras or ollama or bedrock or mantle or responses or streaming or is_standard_chat
        )
        handler._max_output_tokens = configured_request_output_cap(
            settings.config.get("max_output_tokens", 0), warn=lambda message: get_logger().warning(message),
        )
        handler._account = {
            "organization": defaults["organization"], "project": defaults["project"],
            "default_headers": defaults["custom_headers"], "extra_headers": request_headers,
        }
        if gateway:
            handler._account = {"extra_headers": request_headers}
        if is_standard_chat:
            no_temperature = _capture_no_temperature_models(settings.config)
            handler._standard_chat = family, frozenset(
                model for model in models if _listed(model, no_temperature)
            )
            handler._account = {"extra_headers": request_headers}
            handler._api_key, handler._databricks_oauth = secret, databricks_oauth
        if responses:
            handler._openai_responses = responses
        if responses or (azure and azure["responses"]):
            # LiteLLM's Responses transport ignores the OpenAI organization, project and custom-header environment.
            handler._account = {"extra_headers": request_headers}
        if anthropic:
            if handler._send_request_user:
                raise ValueError("Anthropic AgentAIHandler does not support user attribution")
            handler._api_key, handler._auth_token = anthropic["api_key"], anthropic["auth_token"]
            handler._anthropic = _capture_anthropic_controls(settings, models, handler._max_output_tokens)
            handler._cache_points = capture_cache_control_injection_points(
                settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None),
            )
            handler._account = {"extra_headers": request_headers}
            handler.get_output_token_limit = handler._anthropic_output_limit
            handler.normalize_request_prompts = _normalize_claude_prompts
        if gemini:
            handler._api_key, handler._gemini = gemini["api_key"], gemini["controls"]
            handler._account = {"extra_headers": request_headers}
            # LiteLLM validates these points for Gemini but never sends them.
            capture_cache_control_injection_points(settings.get("AI.CACHE_CONTROL_INJECTION_POINTS", None))
        if vertex:
            handler._base_url, handler._vertex = "", vertex
        if openrouter:
            handler._api_key, handler._openrouter = openrouter["api_key"], openrouter
            handler._account = {"extra_headers": openrouter["headers"]}
            handler.get_output_token_limit = handler._openrouter_output_limit
            handler.normalize_request_prompts = _normalize_openrouter_prompts
        if vercel:
            handler._api_key, handler._vercel = vercel["api_key"], vercel
        if mistral:
            handler._api_key, handler._mistral = mistral["api_key"], mistral
            handler._account = {"extra_headers": request_headers}
        if deepseek:
            handler._api_key, handler._deepseek = deepseek["api_key"], deepseek
            handler._account = {"extra_headers": request_headers}
        if xai:
            handler._api_key, handler._xai = xai["api_key"], xai
            handler._account = {"extra_headers": request_headers}
        if together:
            handler._api_key, handler._together = together["api_key"], together
            handler._account = {"extra_headers": request_headers}
        if fireworks:
            handler._api_key, handler._fireworks = fireworks["api_key"], fireworks
            handler._account = {"extra_headers": request_headers}
        if cerebras:
            handler._api_key, handler._cerebras = cerebras["api_key"], cerebras
            handler._account = {"extra_headers": request_headers}
        if ollama:
            if handler._send_request_session:
                raise ValueError("Ollama AgentAIHandler does not support session attribution")
            handler._api_key, handler._ollama = ollama["api_key"] or "", ollama
            handler._account = {"extra_headers": ollama["headers"]}
        if bedrock:
            if handler._send_request_session:
                raise ValueError("Bedrock AgentAIHandler does not support session attribution")
            handler._api_key, handler._bedrock = "", bedrock
            handler._account = {"extra_headers": {}}
            handler.normalize_request_prompts = _normalize_claude_prompts
        if mantle:
            handler._api_key, handler._mantle = "", mantle
            handler._account = {"extra_headers": request_headers}
        handler.get_output_token_reserve = handler._get_configured_output_token_reserve
        return handler

    def get_model_token_limits(self, model: str, *, ignore_max_model_tokens: bool = False) -> tuple[int, int | None]:
        """Resolve the model window with the same override and clamp policy as the legacy handler."""
        from pr_agent.algo.token_budget import get_max_input_tokens, get_max_tokens

        info = _AZURE_GPT4O_MODEL_INFO if self._azure else _GEMINI_MODEL_INFO if self._gemini else {}
        options = {"model_info_lookup": info.get} if model in info else {}
        if self._openai_responses or (self._azure and self._azure["responses"]):
            # LiteLLM metadata maps none of these Responses spellings, so only built-in and custom limits apply.
            options = {"model_info_lookup": lambda _: None}
        if self._bedrock:
            options = {"model_info_lookup": _bedrock_model_info}
        if self._vercel:
            options = {"model_info_lookup": _VERCEL_MODEL_INFO.get}
        if self._mistral:
            options = {"model_info_lookup": _MISTRAL_MODEL_INFO.get}
        if self._deepseek:
            options = {"model_info_lookup": _DEEPSEEK_MODEL_INFO.get}
        if self._xai:
            options = {"model_info_lookup": _XAI_MODEL_INFO.get}
        if self._together:
            options = {"model_info_lookup": _TOGETHER_MODEL_INFO.get}
        if self._fireworks:
            options = {"model_info_lookup": _FIREWORKS_MODEL_INFO.get}
        if self._cerebras:
            options = {"model_info_lookup": _CEREBRAS_MODEL_INFO.get}
        if self._mantle:
            options = {"model_info_lookup": _MANTLE_MODEL_INFO.get}
        if self._ollama:
            # Only the built-in and custom limits apply: the legacy lookup asked the server, and this route never does.
            options = {"model_info_lookup": lambda _: None}
        route = {}
        if self._gateway_options is not None:
            route = {"route_api_base": self._base_url, "native_route_override": False}
            options = route
        if self._openrouter:
            # The built-in and custom limits are the only ones available without LiteLLM or an OpenRouter lookup.
            route = {"custom_llm_provider": "openrouter", "route_api_base": _OPENROUTER_BASE_URL}
            options = {**route, "model_info_lookup": lambda _: None}
        window = get_max_tokens(model, ignore_max_model_tokens=ignore_max_model_tokens, **options)
        return window, get_max_input_tokens(model, **route)

    def _anthropic_output_limit(self, model: str) -> int:
        """Return the output cap this handler sends for the model, or 0 for the provider default."""
        return (self._anthropic.get(model) or {}).get("max_tokens") or 0

    def _openrouter_output_limit(self, model: str) -> int:
        """Return the lower of config.max_output_tokens and openrouter.max_tokens, or 0 for the provider default."""
        return min((cap for cap in (self._max_output_tokens, self._openrouter["max_tokens"]) if cap > 0), default=0)

    def _get_configured_output_token_reserve(self, model: str, default_output_tokens: int) -> int:
        limit = self._anthropic_output_limit(model) if self._anthropic else self._max_output_tokens
        if self._openrouter:
            if limit := self._openrouter_output_limit(model):
                return limit
            # Without a cap the answer shares the window with the reasoning token budget.
            return coerce_request_tokens(default_output_tokens) + (self._openrouter["reasoning"] or {}).get(
                "max_tokens", 0,
            )
        return limit or coerce_request_tokens(default_output_tokens)

    def prompt_cache_active(self, model: str, *, prompt_tokens: int | None = None) -> bool:
        """Whether the shared system prefix is cached, so sibling chunk calls should read the first one's entry."""
        if _anthropic_model_name(model) is None or not any(
            isinstance(point, dict) and point.get("role") == "system" for point in self._cache_points or ()
        ):
            return False
        if prompt_tokens is not None:
            try:
                minimum = prompt_cache_min_tokens(model)
            except Exception:
                return True
            if isinstance(minimum, int) and not isinstance(minimum, bool) and 0 < minimum and prompt_tokens < minimum:
                return False
        return True

    @property
    def deployment_id(self) -> str | None:
        return get_settings().get("OPENAI.DEPLOYMENT_ID", None) if self._azure else None

    def _route(self, model: str) -> tuple[str, CompletionRoute, dict]:
        """Return the transport model, route, and request-owned endpoint inputs for one attempt."""
        if self._anthropic:
            name = _anthropic_model_name(model)
            return name, CompletionRoute("anthropic", "anthropic", name), {"auth_token": self._auth_token}
        if self._bedrock:
            return model, CompletionRoute("bedrock", "bedrock", model), {
                "bedrock_credentials": self._bedrock["models"][model]["credentials"],
            }
        if self._mantle:
            self._check_mantle_environment()
            return model, CompletionRoute("bedrock_mantle", "bedrock_mantle", model), {
                "auth_token": self._mantle["api_key"], "mantle_region": self._mantle["region"],
            }
        if self._vertex:
            adc = self._vertex["adc"]
            return model, CompletionRoute("vertex_ai", "vertex_ai", model), {
                "vertex_project": adc.project, "vertex_location": self._vertex["location"], "vertex_adc": adc,
            }
        if self._gemini:
            return model, CompletionRoute("gemini", "gemini", model), {}
        if self._openrouter:
            routed = self._openrouter["models"][model]["transport_model"]
            return routed, CompletionRoute("openrouter", "openrouter", routed), {}
        if self._vercel:
            if not self._vercel["captured_base"] and os.environ.get("VERCEL_AI_GATEWAY_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider vercel_ai_gateway")
            return model, CompletionRoute("vercel_ai_gateway", "vercel_ai_gateway", model), {}
        if self._mistral:
            if not self._mistral["captured_base"] and os.environ.get("MISTRAL_AZURE_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider mistral")
            return model, CompletionRoute("mistral", "mistral", model), {}
        if self._deepseek:
            if not self._deepseek["captured_base"] and os.environ.get("DEEPSEEK_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider deepseek")
            return model, CompletionRoute("deepseek", "deepseek", model), {}
        if self._xai:
            if not self._xai["captured_base"] and os.environ.get("XAI_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider xai")
            return model, CompletionRoute("xai", "xai", model), {}
        if self._together:
            if not self._together["captured_base"] and os.environ.get("TOGETHER_AI_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider together_ai")
            return model, CompletionRoute("together_ai", "together_ai", model), {}
        if self._fireworks:
            if not self._fireworks["captured_base"] and os.environ.get("FIREWORKS_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider fireworks_ai")
            return model, CompletionRoute("fireworks_ai", "fireworks_ai", model), {}
        if self._cerebras:
            if not self._cerebras["captured_base"] and os.environ.get("CEREBRAS_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider cerebras")
            return model, CompletionRoute("cerebras", "cerebras", model), {}
        if self._ollama:
            if not self._ollama["captured_base"] and os.environ.get("OLLAMA_API_BASE"):
                raise ValueError("Refusing live api_base environment fallback for provider ollama")
            if self._ollama["api_key"] is None and any(
                os.environ.get(name) for name in PROVIDER_API_KEY_ENV_VARS["ollama"]
            ):
                raise ValueError("Refusing live api_key environment fallback for provider ollama")
            return model, CompletionRoute("ollama", "ollama", model), {}
        if self._standard_chat:
            provider, _ = self._standard_chat
            return model, CompletionRoute(provider, provider, model), {}
        if not self._azure:
            routed = model.removeprefix("openai/") if self._force_streaming else model
            return routed, CompletionRoute("openai", "openai", routed), {}
        deployment_id = self.deployment_id or None
        routed = route_azure_model(model, deployment_id, provider_aliases=PROVIDER_SETTING_ALIASES)
        responses = self._azure["responses"]
        if routed != (_AZURE_RESPONSES_MODEL if responses else _AZURE_ROUTE_MODEL) or (
            deployment_id is not None and (responses or not _plain_azure_deployment(deployment_id))
        ):
            raise ValueError("Azure AgentAIHandler requires gpt-4o and a plain deployment name")
        credentials = {key: self._azure[key] for key in ("api_version", "azure_ad_token")}
        return routed, CompletionRoute("azure", "azure", routed if responses else deployment_id or routed), credentials

    def _check_mantle_environment(self) -> None:
        """Refuse endpoint variables that changed or appeared after capture, as the legacy handler does."""
        captured = self._mantle["captured"]
        if any(
            not captured[name] and os.environ.get(name)
            for name in ("BEDROCK_MANTLE_API_BASE", "AWS_BEDROCK_RUNTIME_ENDPOINT")
        ):
            raise ValueError("Refusing live endpoint environment fallback for provider bedrock_mantle")
        if any(os.environ.get(name) != value for name, value in self._mantle["endpoints"].items()):
            raise ValueError("Refusing changed AWS request endpoint environment")

    def _with_azure_oidc(self, credentials: dict) -> dict:
        """Build the request-owned exchange from the captured Entra identity."""
        identity = self._azure["oidc"] if self._azure else None
        if identity is None:
            return credentials
        from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange

        def exchange_client() -> httpx.AsyncClient:
            client = self._http_client_factory()
            client.timeout = httpx.Timeout(_AZURE_OIDC_EXCHANGE_TIMEOUT)
            return client

        exchange = AzureOIDCExchange(*(identity[name] for name in _AZURE_OIDC_ENVIRONMENT), exchange_client)
        return {**credentials, "azure_oidc": exchange}

    async def _with_azure_client_secret(
        self, credentials: dict, request: CompletionRequest, route: CompletionRoute,
    ) -> dict:
        """Resolve the configured Azure AD client-secret token for one attempt, after the stream guard."""
        credential = self._azure["entra"] if self._azure else None
        if credential is None:
            return credentials
        if request.streaming and not is_azure_chat_stream(request, route, self._base_url, credentials["api_version"]):
            # Refuse before any Entra exchange.
            raise ValueError("Expected a verified Azure Chat text stream with a captured Azure AD client secret")
        scope = self._azure["entra_scope"]
        return {**credentials, "azure_ad_token": await resolve_azure_ad_token(credential, scope)}

    def _request_account(self) -> dict:
        """Return the account options with the configured per-request session header."""
        if not self._send_request_session:
            return self._account
        session_id, headers = attach_session_header(self._account["extra_headers"])
        if self._fireworks and not any(name.lower() == "x-session-affinity" for name in headers):
            # LiteLLM also sends the session id as the Fireworks node affinity unless the operator set one.
            headers = {**headers, "x-session-affinity": session_id}
        return {**self._account, "extra_headers": headers}

    async def _request_api_key(self) -> str:
        if self._databricks_oauth is None:
            return self._api_key
        # The legacy workspace validates configured OAuth even when a captured PAT signs inference.
        token = await self._databricks_oauth.bearer_token(self._base_url, self._http_client_factory)
        return self._api_key or token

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
        if self._anthropic or self._openrouter or self._bedrock:
            system, _ = self.normalize_request_prompts(model, system, user)
        messages = self.build_request_messages(model, system, user)
        if self._cache_points:
            from pr_agent.algo.prompt_fragments import render_skills_prefix
            from pr_agent.algo.skills_loader import get_skills_context

            split_system_prompt_for_skills_cache(
                messages, self._cache_points, lambda: render_skills_prefix(skills_context=get_skills_context()),
                omit_empty_suffix=True,
            )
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
        if (
            self._azure or self._openrouter or self._vercel or self._mistral or self._deepseek or self._xai
            or self._together or self._fireworks or self._cerebras or self._ollama or self._bedrock or self._mantle
            or self._gateway_options is not None
            or self._standard_chat
        ):
            return 0  # These routes use the local TokenHandler estimate.
        if model not in self._models:
            return None
        if self._vertex:
            adc = self._vertex["adc"]
            return await count_prepared_input_tokens(
                CompletionRoute("vertex_ai", "vertex_ai", model), patch, base_url="", api_key="",
                timeout=self._timeout, http_client_factory=self._http_client_factory,
                auth_token=await adc.bearer_token(), vertex_project=adc.project,
                vertex_location=self._vertex["location"],
            )
        if self._anthropic or self._gemini:
            route = (
                CompletionRoute("anthropic", "anthropic", _anthropic_model_name(model)) if self._anthropic
                else CompletionRoute("gemini", "gemini", model)
            )
            return await count_prepared_input_tokens(
                route, patch, base_url=self._base_url, api_key=self._api_key, timeout=self._timeout,
                http_client_factory=self._http_client_factory, auth_token=self._auth_token,
            )
        return await count_prepared_input_tokens(
            CompletionRoute("openai", "openai", model), patch, base_url=self._base_url, api_key=self._api_key,
            timeout=self._timeout, http_client_factory=self._http_client_factory,
        )

    async def probe_completion(self, model: str, *, max_tokens: int = 10, timeout: float = 10) -> None:
        """Check a configured model using the handler's request-owned client."""
        if model not in self._models:
            raise ValueError("AgentAIHandler requires the model selected at construction")
        if self._anthropic:
            raise ValueError("Anthropic AgentAIHandler does not support probes")
        if self._bedrock:
            raise ValueError("Bedrock AgentAIHandler does not support probes")
        if self._gemini:
            from pr_agent.algo.ai_handlers.providers.gemini_developer import complete_gemini

            routed, route, credentials = self._route(model)
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=timeout, streaming=self._gemini[model]["streaming"],
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": "Say ping"}, {"role": "user", "content": "."}],
            )
            await complete_gemini(
                request, route, base_url=self._gemini[model]["base_url"], api_key=self._api_key, auth_token=None,
                vertex_project=credentials.get("vertex_project"), vertex_location=credentials.get("vertex_location"),
                vertex_adc=credentials.get("vertex_adc"), vertex_adc_snapshot=None,
                extra_headers=self._request_account().get("extra_headers"),
                http_client_factory=self._http_client_factory, probe=True,
            )
            return
        if self._ollama:
            from pr_agent.algo.ai_handlers.providers.ollama_generate import complete_ollama_generate

            routed, route, _ = self._route(model)
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=[{"role": "system", "content": "Say ping"}],
                timeout=timeout, streaming=False, max_tokens=max_tokens,
            )
            await complete_ollama_generate(
                request, route, base_url=self._ollama["base_url"], api_key=self._api_key,
                extra_headers=self._request_account().get("extra_headers"),
                http_client_factory=self._http_client_factory, probe=True,
            )
            return
        routed, route, credentials = self._route(model)
        if self._mantle:
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=[{"role": "system", "content": "Say ping"}],
                timeout=timeout, streaming=False, max_tokens=max_tokens,
            )
            await probe_prepared_chat(
                request, route, base_url=self._mantle["base_url"], api_key="",
                http_client_factory=self._http_client_factory, **self._request_account(), **credentials,
            )
            return
        if self._openrouter:
            from pr_agent.algo.ai_handlers.providers.openrouter_chat import complete_openrouter_chat

            request = CompletionRequest(
                model=routed, transport_model=routed, messages=[{"role": "system", "content": "Say ping"}],
                timeout=timeout, streaming=self._openrouter["streaming"], max_tokens=max_tokens,
            )
            await complete_openrouter_chat(
                request, route, base_url=self._base_url, api_key=self._api_key,
                extra_headers=self._request_account().get("extra_headers"),
                http_client_factory=self._http_client_factory, probe=True,
            )
            return
        request = CompletionRequest(
            model=routed, transport_model=routed, messages=[{"role": "system", "content": "Say ping"}],
            timeout=timeout, streaming=self._force_streaming,
            **{output_token_limit_param(routed, route.provider): max_tokens},
        )
        credentials = await self._with_azure_client_secret(credentials, request, route)
        await probe_prepared_chat(
            request, route, base_url=self._base_url, api_key=await self._request_api_key(),
            http_client_factory=self._http_client_factory, **self._request_account(),
            **self._with_azure_oidc(credentials),
        )

    @retry_sdk_completion(lambda: get_settings())
    async def _chat_completion_with_retry(
        self, model: str, messages: list[dict], temperature: float, img_path: str | None = None,
    ) -> tuple[str, str | None]:
        from pr_agent.algo.utils import (
            clamp_gpt6_reasoning_effort,
            clamp_grok_reasoning_effort,
            grok_reasoning_levels,
            normalize_configured_reasoning_effort,
        )

        if img_path and (image_error := await image_url_error(img_path)) is not None:
            get_logger().error(image_error)
            return image_error, "error"
        if self._anthropic:
            routed, route, credentials = self._route(model)
            control = self._anthropic[model]
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=get_settings().config.ai_timeout,
                streaming=self._force_streaming,
                temperature=temperature if control["temperature"] == "caller" else control["temperature"],
                max_tokens=control["max_tokens"], thinking=control["thinking"], output_config=control["output_config"],
                cache_control_injection_points=self._cache_points,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._standard_chat:
            routed, route, credentials = self._route(model)
            _, omit_temperature = self._standard_chat
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=self._timeout,
                streaming=False, temperature=None if model in omit_temperature else temperature,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._gemini:
            routed, route, credentials = self._route(model)
            control = self._gemini[model]
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=self._timeout,
                streaming=control["streaming"],
                reasoning_effort=control["effort"], temperature=temperature if control["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials, base_url=control["base_url"])
        if self._openrouter:
            from pr_agent.git_providers.git_provider import redact_credentials

            routed, route, credentials = self._route(model)
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=self._timeout,
                streaming=self._openrouter["streaming"],
                temperature=temperature if self._openrouter["models"][model]["temperature"] else None,
                max_tokens=self._openrouter_output_limit(model) or None,
                user=(request_user_field(redact_url=redact_credentials) or None) if self._send_request_user else None,
                openrouter_reasoning=self._openrouter["reasoning"], openrouter_provider=self._openrouter["provider"],
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._vercel:
            from pr_agent.git_providers.git_provider import redact_credentials

            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=self._timeout, streaming=False,
                temperature=temperature if self._vercel["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
                # LiteLLM drops "user" for the openai/ spelling, so only the bare one carries it.
                user=(request_user_field(redact_url=redact_credentials) or None)
                if self._send_request_user and model == _VERCEL_MODELS[0] else None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._mistral:
            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=[m for m in messages if m.get("role") != "system" or m.get("content")],
                streaming=False, reasoning_effort=effort,
                temperature=temperature if self._mistral["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._deepseek:
            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=messages, streaming=False, reasoning_effort=None if effort == "none" else effort,
                thinking={"type": "disabled" if effort == "none" else "enabled"},
                temperature=temperature if self._deepseek["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._xai:
            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            effort = clamp_grok_reasoning_effort(effort, grok_reasoning_levels(routed))
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=messages, streaming=False, reasoning_effort=effort,
                temperature=temperature if self._xai["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._together:
            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=messages, streaming=False,
                temperature=temperature if self._together["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._fireworks:
            from pr_agent.git_providers.git_provider import redact_credentials

            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=messages, streaming=False, reasoning_effort=effort,
                temperature=temperature if self._fireworks["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
                user=(request_user_field(redact_url=redact_credentials) or None) if self._send_request_user else None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._cerebras:
            from pr_agent.git_providers.git_provider import redact_credentials

            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/chat/completions"), body=None,
                )
            routed, route, credentials = self._route(model)
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=messages, streaming=False, reasoning_effort=effort,
                temperature=temperature if self._cerebras["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
                user=(request_user_field(redact_url=redact_credentials) or None) if self._send_request_user else None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._ollama:
            if not isinstance(temperature, (int, float)):
                raise openai.APIError(
                    "Temperature must be numeric", request=httpx.Request("POST", "/api/generate"), body=None,
                )
            routed, route, credentials = self._route(model)
            control = self._ollama["models"][model]
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            request = CompletionRequest(
                model=routed, transport_model=routed, timeout=get_settings().config.ai_timeout,
                messages=[m for m in messages if m.get("role") != "system" or m.get("content")],
                streaming=False, reasoning_effort=effort if control["think"] else None,
                temperature=temperature if control["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(model, request, route, credentials)
        if self._bedrock:
            routed, route, credentials = self._route(model)
            control = self._bedrock["models"][model]
            guardrail = self._bedrock["guardrail"]
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=get_settings().config.ai_timeout,
                streaming=False, temperature=temperature if control["temperature"] else None,
                max_tokens=self._max_output_tokens or None, bedrock_model_id=control["model_id"],
                bedrock_guardrail_config=guardrail, bedrock_nontext_options=("guardrailConfig",) if guardrail else (),
            )
            return await self._complete_and_record(model, request, route, credentials, base_url=control["base_url"])
        if self._mantle:
            routed, route, credentials = self._route(model)
            effort = normalize_configured_reasoning_effort(
                self._reasoning_effort, warn=lambda message: get_logger().warning(message),
            )
            request = CompletionRequest(
                model=routed, transport_model=routed, messages=messages, timeout=get_settings().config.ai_timeout,
                streaming=False, reasoning_effort=effort,
                temperature=temperature if self._mantle["models"][model]["temperature"] else None,
                max_tokens=self._max_output_tokens or None,
            )
            return await self._complete_and_record(
                model, request, route, credentials, base_url=self._mantle["base_url"],
            )
        effort = self._reasoning_effort
        if self._gateway_options is not None and model not in self._gateway_reasoning_models:
            effort = None
        if effort is not None:
            effort = normalize_configured_reasoning_effort(effort, warn=lambda message: get_logger().warning(message))
            if not self._openai_responses:  # LiteLLM rejects unsupported Responses efforts instead of clamping them.
                effort = clamp_gpt6_reasoning_effort(model.removeprefix("openai/"), effort)
        routed, route, credentials = self._route(model)
        seed = _request_seed(self._seed_setting, temperature, routed)
        request_user = None
        if self._send_request_user:
            from pr_agent.git_providers.git_provider import redact_credentials

            request_user = request_user_field(redact_url=redact_credentials) or None
        request_temperature = temperature if effort is None else None
        if self._openai_responses and self._openai_responses["sampled"][model]:
            if isinstance(temperature, bool) or not isinstance(temperature, int | float) or temperature != 1:
                # LiteLLM rejects any other temperature while reasoning is active.
                raise ValueError("OpenAI Responses AgentAIHandler supports only temperature 1 for unlisted models")
            request_temperature = temperature
        request = CompletionRequest(
            model=routed, transport_model=routed, messages=messages, timeout=self._timeout,
            streaming=self._force_streaming, reasoning_effort=effort, temperature=request_temperature,
            service_tier=self._service_tier, seed=seed,
            user=request_user,
            **(self._gateway_options or {}),
            **(
                {output_token_limit_param(routed, route.provider): self._max_output_tokens}
                if self._max_output_tokens else {}
            ),
        )

        credentials = await self._with_azure_client_secret(credentials, request, route)
        return await self._complete_and_record(model, request, route, credentials)

    async def _complete_and_record(
        self, model: str, request: CompletionRequest, route: CompletionRoute, credentials: dict,
        base_url: str | None = None,
    ) -> tuple[str, str | None]:
        result, usage = await complete_prepared_chat(
            request, route, base_url=base_url or self._base_url, api_key=await self._request_api_key(),
            http_client_factory=self._http_client_factory, tracing=self._tracing,
            trace_configured_route=self._configured_route, **self._request_account(),
            **self._with_azure_oidc(credentials),
        )
        cache_tokens = dict(result.reported_cache_tokens)
        if (self._gemini or self._bedrock) and usage is not None:
            # These routes report their cache counts in the usage details, not in the response metadata.
            details = usage.get("input_token_details")
            if cache_read := run_details._read_token_field(details, "cache_read"):
                cache_tokens["cache_read_input_tokens"] = cache_read
            if self._bedrock and (cache_write := run_details._read_token_field(details, "cache_creation")):
                cache_tokens["cache_creation_input_tokens"] = cache_write
        record_ai_call(
            {
                "prompt_tokens": usage["input_tokens"],
                "completion_tokens": usage["output_tokens"],
                "total_tokens": usage["total_tokens"],
                **cache_tokens,
            } if usage is not None else None,
            model=model, cost_usd=result.cost_usd,
        )
        if (
            context.exists() and context.get("_pr_agent_cli_invocation", False)
            and get_verbosity_level() >= 2
            and not _as_bool_setting(get_settings().config.get("publish_output", True), default=True)
            and message_logging_disabled(get_settings(), host_settings=global_settings)
        ):
            # Keep explicitly requested local output separate from diagnostic logs.
            print(f"\nAI response:\n{result.text}")
        finish_reason = result.finish_reason
        if self._openrouter and finish_reason is not None and finish_reason not in _OPENROUTER_FINISH:
            finish_reason = "stop"
        return result.text, finish_reason


class _ConfiguredModelRoutes(BaseAiHandler):
    """Dispatch every model-specific operation through the same captured route."""

    def __init__(self, handlers: dict[str, AgentAIHandler | str], primary_model: str):
        self._handlers = handlers
        self._primary_model = primary_model

    def _handler(self, model: str) -> AgentAIHandler:
        if model not in self._handlers:
            raise ValueError("AgentAIHandler requires the model selected at construction")
        handler = self._handlers[model]
        if isinstance(handler, str):
            from pr_agent.algo.token_budget import FallbackEligibleError

            raise FallbackEligibleError(handler)
        return handler

    @property
    def deployment_id(self) -> str | None:
        return self._handler(self._primary_model).deployment_id

    async def chat_completion(
        self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str | None = None,
    ) -> tuple[str, str | None]:
        return await self._handler(model).chat_completion(model, system, user, temperature, img_path)

    async def probe_completion(self, model: str, *, max_tokens: int = 10, timeout: float = 10) -> None:
        await self._handler(model).probe_completion(model, max_tokens=max_tokens, timeout=timeout)

    async def count_input_tokens(self, model: str, patch: str) -> int | None:
        return await self._handler(model).count_input_tokens(model, patch)

    def get_model_token_limits(self, model: str, *, ignore_max_model_tokens: bool = False) -> tuple[int, int | None]:
        return self._handler(model).get_model_token_limits(model, ignore_max_model_tokens=ignore_max_model_tokens)

    def get_output_token_reserve(self, model: str, default_output_tokens: int) -> int:
        return self._handler(model).get_output_token_reserve(model, default_output_tokens)

    def get_output_token_limit(self, model: str) -> int:
        limit = getattr(self._handler(model), "get_output_token_limit", None)
        return limit(model) if limit else 0

    def prompt_cache_active(self, model: str, *, prompt_tokens: int | None = None) -> bool:
        return self._handler(model).prompt_cache_active(model, prompt_tokens=prompt_tokens)

    def normalize_request_prompts(self, model: str, system: str, user: str) -> tuple[str, str]:
        normalize = getattr(self._handler(model), "normalize_request_prompts", None)
        return normalize(model, system, user) if normalize else (system, user)

    def build_request_messages(
        self, model: str, system_prompt: str, user_prompt: str, *, image_path: str | None = None,
    ) -> list[dict]:
        return self._handler(model).build_request_messages(model, system_prompt, user_prompt, image_path=image_path)


def missing_credential() -> MissingCredentialError | None:
    """The structured status of a required credential the configured route lacks, from its capture alone.

    No model client is built and no credential is exchanged; any other capture failure is the run's to report.
    """
    try:
        AgentAIHandler.from_settings(_static_credential_check=True)
    except MissingCredentialError as error:
        return error.with_traceback(None)
    except Exception:
        pass
    return None
