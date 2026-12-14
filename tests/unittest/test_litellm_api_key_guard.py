"""Tests for request-local LiteLLM provider credentials and endpoints."""

import asyncio
import atexit
import inspect
import json
import os
from binascii import crc32
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import partial
from itertools import product
from struct import pack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
import litellm
import openai
import pytest
from anyio import BrokenResourceError, EndOfStream
from dynaconf import Dynaconf
from google.auth.transport.requests import Request
from google.oauth2 import credentials as user_credentials
from litellm.exceptions import MidStreamFallbackError
from litellm.litellm_core_utils.core_helpers import _FINISH_REASON_MAP

import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_handler
from pr_agent.algo.ai_handlers import agent_ai_handler, completion_retry, litellm_helpers
from pr_agent.algo.ai_handlers.agent_ai_handler import (
    AgentAIHandler,
    CompletionResult,
    complete_agent_attempt,
    complete_prepared_chat,
    probe_prepared_chat,
    run_agent_attempt,
)
from pr_agent.algo.ai_handlers.cloud_auth import _CapturedSDKHeader
from pr_agent.algo.ai_handlers.completion_errors import EmptyTruncatedResponseError, InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_results import normalize_finish_reason
from pr_agent.algo.ai_handlers.litellm_ai_handler import DUMMY_LITELLM_API_KEY, LiteLLMAIHandler
from pr_agent.algo.ai_handlers.providers import azure_oidc, gemini_developer_cost
from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange
from pr_agent.algo.ai_handlers.providers.openai_compatible import build_openai_chat_model
from pr_agent.algo.ai_handlers.providers.vertex_adc import VertexAuthorizedUserADC
from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
from pr_agent.algo.run_details import init_run_details
from pr_agent.telemetry import model_attempt
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from tests.unittest._telemetry_helpers import build_in_memory_tracer


def _make_settings(overrides=None):
    overrides = overrides or {}
    return type("Settings", (), {
        "config": type("Config", (), {
            "reasoning_effort": None,
            "ai_timeout": 30,
            "custom_reasoning_model": False,
            "max_model_tokens": 32000,
            "verbosity_level": 0,
            "model": overrides.get("config.model"),
            "seed": -1,
            "get": lambda self, key, default=None: default,
        })(),
        "litellm": type("LiteLLM", (), {
            "extra_headers": overrides.get("LITELLM.EXTRA_HEADERS"),
            "get": lambda self, key, default=None: default,
        })(),
        "get": lambda self, key, default=None: overrides.get(key, default),
    })()


def _mock_response():
    mock = MagicMock()
    mock.__getitem__ = lambda self, key: {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
    }[key]
    mock.dict.return_value = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    return mock


def _sdk_chat_response(request, *, model="gpt-4o", content="ok", finish_reason="stop", completion_tokens=1, **usage):
    return httpx.Response(200, request=request, json={
        "id": "test", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 1, "completion_tokens": completion_tokens,
                  "total_tokens": 1 + completion_tokens, **usage},
    })


def _sdk_responses_response(request, *, content="ok", reason=None, output_tokens=1):
    status = "incomplete" if reason else "completed"
    return httpx.Response(200, request=request, json={
        "id": "resp_test", "object": "response", "created_at": 0, "model": "gpt-4o", "error": None,
        "status": status, "incomplete_details": {"reason": reason} if reason else None,
        "output": [{"id": "msg_test", "type": "message", "role": "assistant", "status": status,
                    "content": [{"type": "output_text", "text": content, "annotations": []}]}],
        "usage": {"input_tokens": 1, "output_tokens": output_tokens, "total_tokens": 1 + output_tokens},
    })


def _sdk_chat_event(delta=None, finish=None, counts=None, *, model="gpt-4o", cost=None, chunk_id="fixture"):
    data = {"id": chunk_id, "object": "chat.completion.chunk", "created": 0, "model": model, "choices": []}
    if delta is not None:
        data["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    if counts is not None:
        data["usage"] = dict(zip(("prompt_tokens", "completion_tokens", "total_tokens"), counts, strict=True))
    if cost is not None:
        data["usage"].update(cost=cost, prompt_tokens_details={"cached_tokens": 1},
                             completion_tokens_details={"reasoning_tokens": 1})
    return f"data: {json.dumps(data)}\n\n".encode()


def _sdk_anthropic_stream(http, request, mode, body, reading, closed, disconnected):
    def event(kind, **payload):
        return f"event: {kind}\ndata: {json.dumps(dict(payload, type=kind))}\n\n".encode()

    class Stream(http.AsyncByteStream):
        async def __aiter__(self):
            initial = {"input_tokens": 5, "output_tokens": 1, "cache_creation_input_tokens": 3,
                       "cache_read_input_tokens": 7}
            yield event("message_start", message=dict(body, content=[], stop_reason=None, usage=initial))
            for index, block in enumerate(body["content"]):
                key = block["type"]
                yield event("content_block_start", index=index, content_block={**block, key: ""})
                yield event("content_block_delta", index=index, delta={"type": f"{key}_delta", key: block[key]})
                if mode == "cancel":
                    reading.set()
                    await asyncio.Future()
                yield event("content_block_stop", index=index)
            if mode == "repeated":
                yield event("message_delta", delta={"stop_reason": None, "stop_sequence": None},
                            usage={"input_tokens": 9, "output_tokens": 2})
                yield event("content_block_start", index=1, content_block={"type": "text", "text": ""})
                yield event("content_block_delta", index=1, delta={"type": "text_delta", "text": "late text"})
                yield event("content_block_stop", index=1)
            if mode != "eof":
                usage = {} if mode == "no_usage" else {"usage": {"output_tokens": 4}}
                reason = "max_tokens" if mode == "repeated" else body["stop_reason"]
                yield event("message_delta", delta={"stop_reason": reason, "stop_sequence": None}, **usage)
            if mode != "adaptive":
                yield event("message_stop")

        async def aclose(self):
            closed.append(self)
            disconnected.set()

    return http.Response(200, request=request, headers={"content-type": "text/event-stream"}, stream=Stream())


@pytest.fixture(autouse=True)
def isolate_provider_state(monkeypatch):
    from google.auth import pluggable
    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
    from litellm.llms.ragflow.chat.transformation import RAGFlowConfig
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
    from litellm.llms.xai.chat.transformation import XAIChatConfig

    for config in (OpenAIGPTConfig, AzureAIStudioConfig, RAGFlowConfig, XAIChatConfig):
        monkeypatch.setattr(config, "validate_environment", config.validate_environment)
    executable_descriptors = {
        name: pluggable.Credentials.__dict__.get(name)
        for name in ("from_info", "refresh", "expired", "token_state")
    }
    monkeypatch.setattr(VertexBase, "load_auth", VertexBase.load_auth)
    monkeypatch.setattr(VertexBase, "_credentials_from_service_account", VertexBase._credentials_from_service_account)
    anthropic_get_api_key = inspect.getattr_static(litellm_handler.AnthropicModelInfo, "get_api_key")
    anthropic_get_auth_token = inspect.getattr_static(litellm_handler.AnthropicModelInfo, "get_auth_token")
    module_get_api_key = litellm_handler._anthropic_get_api_key
    module_get_auth_token = litellm_handler._anthropic_get_auth_token
    bedrock_mantle_auth_mixin = litellm_handler.BedrockMantleAuthMixin
    module_bedrock_mantle_sign_request = litellm_handler._bedrock_mantle_sign_request
    module_bedrock_mantle_resolve_bearer_token = litellm_handler._bedrock_mantle_resolve_bearer_token
    if bedrock_mantle_auth_mixin is not None:
        bedrock_mantle_sign_request = inspect.getattr_static(
            bedrock_mantle_auth_mixin,
            "sign_request",
        )
        bedrock_mantle_resolve_bearer_token = inspect.getattr_static(
            bedrock_mantle_auth_mixin,
            "_resolve_bearer_token",
        )
    provider_env_vars = {
        variable
        for variables in litellm_handler.PROVIDER_API_KEY_ENV_VARS.values()
        for variable in variables
    } | {
        config.api_key_env
        for provider in litellm_handler.JSONProviderRegistry.list_providers()
        if (
            (config := litellm_handler.JSONProviderRegistry.get(provider)) is not None
            and config.api_key_env
        )
    } | {
        variable
        for variables in litellm_handler.PROVIDER_API_BASE_ENV_VARS.values()
        for variable in variables
    } | {
        variable
        for provider_variables in litellm_handler.PROVIDER_ROUTING_ENV_VARS.values()
        for variables in provider_variables.values()
        for variable in variables
    } | {
        config.api_base_env
        for provider in litellm_handler.JSONProviderRegistry.list_providers()
        if (
            (config := litellm_handler.JSONProviderRegistry.get(provider)) is not None
            and config.api_base_env
        )
    } | set(litellm_handler.AWS_CREDENTIAL_CHAIN_ENV_VARS) | {
        "AWS_USE_IMDS",
        "ARK_API_KEY",
        "SNOWFLAKE_ACCOUNT_ID",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION_NAME",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_BEDROCK_RUNTIME_ENDPOINT",
        "BEDROCK_MANTLE_REGION",
        "ANTHROPIC_AUTH_TOKEN",
        "PALM_API_KEY",
        "MOONSHOT_API_BASE",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "AZURE_API_BASE",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_API_VERSION",
        "AZURE_AD_TOKEN",
        "AZURE_OPENAI_AD_TOKEN",
        "OPENROUTER_API_BASE",
        "VERTEXAI_PROJECT",
        "VERTEXAI_LOCATION",
        "VERTEXAI_CREDENTIALS",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CLOUDSDK_CONFIG",
        "CLOUDSDK_CORE_PROJECT",
        "CLOUDSDK_ACTIVE_CONFIG_NAME",
        "GOOGLE_CLOUD_QUOTA_PROJECT",
        "APPENGINE_RUNTIME",
        "OPENAI_PROJECT_ID",
        "OPENAI_ORG_ID",
        "OPENAI_CUSTOM_HEADERS",
        "EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER",
    }
    for variable in provider_env_vars:
        monkeypatch.delenv(variable, raising=False)
    provider_global_names = {
        name
        for names in litellm_handler.PROVIDER_API_KEY_GLOBALS.values()
        for name in names
    }
    for name in provider_global_names | {
        "api_key",
        "openai_key",
        "api_base",
        "api_version",
        "headers",
        "organization",
        "vertex_project",
        "vertex_location",
    }:
        monkeypatch.setattr(litellm, name, None, raising=False)
    monkeypatch.setattr(openai, "api_key", None)
    monkeypatch.setattr(litellm_handler, "get_settings", _make_settings)
    yield
    for name, descriptor in executable_descriptors.items():
        if descriptor is not None:
            setattr(pluggable.Credentials, name, descriptor)
        elif name in pluggable.Credentials.__dict__:
            delattr(pluggable.Credentials, name)
    litellm_handler.AnthropicModelInfo.get_api_key = anthropic_get_api_key
    litellm_handler.AnthropicModelInfo.get_auth_token = anthropic_get_auth_token
    litellm_handler._anthropic_get_api_key = module_get_api_key
    litellm_handler._anthropic_get_auth_token = module_get_auth_token
    if bedrock_mantle_auth_mixin is not None:
        bedrock_mantle_auth_mixin.sign_request = bedrock_mantle_sign_request
        bedrock_mantle_auth_mixin._resolve_bearer_token = bedrock_mantle_resolve_bearer_token
    litellm_handler._bedrock_mantle_sign_request = module_bedrock_mantle_sign_request
    litellm_handler._bedrock_mantle_resolve_bearer_token = module_bedrock_mantle_resolve_bearer_token


async def _assert_native_azure_ad_auth(
    monkeypatch, transport, entrypoint, source, token_variable, *, captured_key=None, auth_headers=None,
    expected_authorization="Bearer request-ad-token", expected_api_key=None, sdk_alias=None, alias_mutation="replace",
    request_count=1, refresh_tokens=False, concurrent_handlers=False,
):
    from litellm.caching.caching import DualCache
    from litellm.caching.llm_caching_handler import LLMClientCache
    from litellm.llms.azure import common_utils as azure_common

    endpoint = "https://request.openai.azure.com"
    if transport == "cloudflare":
        endpoint = "https://gateway.ai.cloudflare.com/v1/account/gateway/azure-openai/resource"
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure",
        "OPENAI.KEY": captured_key,
        "OPENAI.API_BASE": endpoint,
        "OPENAI.API_VERSION": "v1" if transport == "v1" else "2024-06-01",
        "AZURE_AD.CLIENT_ID": "request-client" if source == "client_credential" else None,
        "LITELLM.EXTRA_HEADERS": json.dumps({"x-request-header": "owned", **(auth_headers or {})}),
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", lambda settings: object())
    tokens = iter(f"request-ad-token-{index}" for index in range(request_count))
    monkeypatch.setattr(
        litellm_handler, "_get_azure_ad_token",
        lambda credential: next(tokens) if refresh_tokens else "request-ad-token",
    )
    if token_variable:
        monkeypatch.setenv(token_variable, "oidc/request" if source == "oidc" else "request-ad-token")
    if sdk_alias is not None:
        monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", sdk_alias)
    monkeypatch.setenv("AZURE_CLIENT_ID", "request-client")
    monkeypatch.setenv("AZURE_TENANT_ID", "request-tenant")
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com")
    monkeypatch.setenv("AZURE_SCOPE", "https://cognitiveservices.azure.com/.default")
    monkeypatch.setattr(azure_common, "azure_ad_cache", DualCache())
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    exchanged = []
    assertions = []

    def assertion(selector):
        assert selector == "oidc/request"
        assertions.append(selector)
        return "request-assertion"

    def exchange(url, *, data):
        assert url == "https://login.microsoftonline.com/request-tenant/oauth2/v2.0/token"
        assert data["client_id"] == "request-client"
        assert data["client_assertion"] == "request-assertion"
        assert data["scope"] == "https://cognitiveservices.azure.com/.default"
        exchanged.append(data)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "access_token": "request-ad-token", "expires_in": 3600,
        })

    monkeypatch.setattr(azure_common, "get_secret_str", assertion)
    monkeypatch.setattr(azure_common.HTTPHandler, "post", staticmethod(exchange))
    handler = LiteLLMAIHandler()
    second_handler = None
    if concurrent_handlers:
        monkeypatch.setenv(token_variable, "request-ad-token-second")
        second_handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "api_key", "foreign-global-key")
    monkeypatch.setenv("AZURE_AD_TOKEN", "later-ad-token")
    if alias_mutation == "remove":
        monkeypatch.delenv("AZURE_OPENAI_AD_TOKEN", raising=False)
    else:
        monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "later-alias-token")
    captured = []
    both_started = asyncio.Event()

    async def send(client, request, **kwargs):
        captured.append(request)
        if concurrent_handlers:
            if len(captured) == 2:
                both_started.set()
            await both_started.wait()
        return _sdk_chat_response(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        async def invoke(selected):
            await _invoke_chat_or_probe(selected, "azure/gpt-4o", entrypoint)

        if concurrent_handlers:
            async with asyncio.TaskGroup() as group:
                group.create_task(invoke(handler))
                group.create_task(invoke(second_handler))
        else:
            for _ in range(request_count):
                await invoke(handler)
    assert len(captured) == request_count
    if transport == "v1":
        expected_url = f"{endpoint}/openai/v1/chat/completions"
    elif transport == "cloudflare":
        expected_url = f"{endpoint}/gpt-4o/chat/completions?api-version=2024-06-01"
    else:
        expected_url = f"{endpoint}/openai/deployments/gpt-4o/chat/completions?api-version=2024-06-01"
    for index, request in enumerate(captured):
        assert str(request.url) == expected_url
        authorization = f"Bearer request-ad-token-{index}" if refresh_tokens else expected_authorization
        if concurrent_handlers:
            assert request.headers.get("Authorization") in {"Bearer request-ad-token", "Bearer request-ad-token-second"}
        else:
            assert request.headers.get("Authorization") == authorization
        assert request.headers.get("api-key") == expected_api_key
        assert request.headers["x-request-header"] == "owned"
        assert b"request-ad-token" not in request.content
        assert b"oidc/request" not in request.content
    assert len(exchanged) == (1 if source == "oidc" else 0)
    # Native SDK reuse bypasses exchange; the Cloudflare header path resolves
    # the assertion per call while retaining the native token exchange cache.
    assertion_count = request_count if transport == "cloudflare" else 1
    assert len(assertions) == (assertion_count if source == "oidc" else 0)
    if concurrent_handlers:
        assert {request.headers.get("Authorization") for request in captured} == {
            "Bearer request-ad-token", "Bearer request-ad-token-second",
        }
    assert litellm.api_key == "foreign-global-key"


@pytest.mark.parametrize("transport", ("classic", "v1", "cloudflare"))
@pytest.mark.parametrize(("entrypoint", "source", "token_variable", "options"), (
    *((entrypoint, *auth, {}) for entrypoint, auth in product(("chat", "probe"), (
        ("token", "AZURE_AD_TOKEN"), ("token", "AZURE_OPENAI_AD_TOKEN"), ("oidc", "AZURE_AD_TOKEN"),
        ("oidc", "AZURE_OPENAI_AD_TOKEN"), ("client_credential", None),
    ))),
    ("probe", "client_credential", None, {"request_count": 2, "refresh_tokens": True}),
    ("probe", "oidc", "AZURE_AD_TOKEN", {"request_count": 2}),
    *((entrypoint, "token", "AZURE_AD_TOKEN", {"request_count": 2, "concurrent_handlers": True})
      for entrypoint in ("chat", "probe")),
))
async def test_native_azure_ad_auth(monkeypatch, transport, entrypoint, source, token_variable, options):
    await _assert_native_azure_ad_auth(monkeypatch, transport, entrypoint, source, token_variable, **options)


@pytest.mark.parametrize("transport", ("classic", "v1", "cloudflare"))
@pytest.mark.parametrize("captured_key", ("request-api-key", DUMMY_LITELLM_API_KEY))
@pytest.mark.parametrize("token_variable", ("AZURE_AD_TOKEN", "AZURE_OPENAI_AD_TOKEN"))
async def test_native_azure_real_api_key_is_not_a_guard(monkeypatch, transport, captured_key, token_variable):
    authorization, api_key = "Bearer request-ad-token", None
    if transport == "v1":
        authorization = f"Bearer {captured_key}"
    elif transport == "cloudflare" and token_variable == "AZURE_AD_TOKEN":
        authorization, api_key = None, captured_key
    await _assert_native_azure_ad_auth(
        monkeypatch, transport, "chat", "token", token_variable, captured_key=captured_key,
        expected_authorization=authorization, expected_api_key=api_key,
    )


@pytest.mark.parametrize("token_variable", ("AZURE_AD_TOKEN", "AZURE_OPENAI_AD_TOKEN"))
@pytest.mark.parametrize("transport", ("classic", "v1", "cloudflare"))
@pytest.mark.parametrize("auth_headers", (
    {"authorization": "Bearer explicit-token"},
    {"API-Key": "explicit-key"},
    {"authorization": "Bearer explicit-token", "API-Key": "explicit-key"},
))
async def test_native_azure_explicit_auth_headers(monkeypatch, token_variable, transport, auth_headers):
    authorization = auth_headers.get("authorization")
    api_key = auth_headers.get("API-Key")
    if authorization is None and (transport != "cloudflare" or token_variable == "AZURE_OPENAI_AD_TOKEN"):
        authorization = "Bearer request-ad-token"
    await _assert_native_azure_ad_auth(
        monkeypatch, transport, "chat", "token", token_variable, auth_headers=auth_headers,
        expected_authorization=authorization, expected_api_key=api_key,
    )


@pytest.mark.parametrize("captured_key", (None, "request-api-key"))
@pytest.mark.parametrize("sdk_alias", (None, "initial-sdk-token"))
@pytest.mark.parametrize("alias_mutation", ("replace", "remove"))
@pytest.mark.parametrize("auth_headers", (
    {},
    {"authorization": "Bearer explicit-token"},
    {"API-Key": "explicit-key"},
    {"authorization": "Bearer explicit-token", "API-Key": "explicit-key"},
))
async def test_native_cloudflare_initial_auth_choice(
    monkeypatch, captured_key, sdk_alias, alias_mutation, auth_headers,
):
    authorization = auth_headers.get("authorization")
    api_key = auth_headers.get("API-Key")
    if captured_key is None and api_key is None:
        authorization = authorization or "Bearer request-ad-token"
    else:
        authorization = authorization or (f"Bearer {sdk_alias}" if sdk_alias else None)
        api_key = api_key or (None if sdk_alias else captured_key)
    await _assert_native_azure_ad_auth(
        monkeypatch, "cloudflare", "probe", "token", "AZURE_AD_TOKEN", captured_key=captured_key,
        auth_headers=auth_headers, expected_authorization=authorization, expected_api_key=api_key,
        sdk_alias=sdk_alias, alias_mutation=alias_mutation,
    )


@pytest.mark.parametrize("model", ("azure_text/gpt-4o", "azure/responses/gpt-4o", "openai/gpt-4o"))
async def test_azure_header_adapter_does_not_touch_other_transports(model):
    handler = LiteLLMAIHandler()
    completion = AsyncMock(return_value=_mock_response())
    kwargs = {"model": model, "api_key": DUMMY_LITELLM_API_KEY, "azure_ad_token": "request-token"}
    await handler._acompletion(_completion=completion, **kwargs)
    assert completion.call_args.kwargs == kwargs


@pytest.fixture
async def native_azure_oidc(monkeypatch):
    from litellm.caching.caching import DualCache
    from litellm.caching.llm_caching_handler import LLMClientCache
    from litellm.llms.azure import common_utils as azure_common

    litellm_handler._azure_oidc_entra_provider.cache_clear()
    inputs = {
        "AZURE_CLIENT_ID": "owned-client",
        "AZURE_TENANT_ID": "owned-tenant",
        "AZURE_AUTHORITY_HOST": "https://owned-authority.example",
        "AZURE_SCOPE": "https://cognitiveservices.azure.com/.default",
    }
    for name in ("AZURE_CLIENT_SECRET", "AZURE_USERNAME", "AZURE_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    for name, value in inputs.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("AZURE_AD_TOKEN", "oidc/env/PR_AGENT_TEST_OIDC_ASSERTION")
    monkeypatch.setenv("PR_AGENT_TEST_OIDC_ASSERTION", "owned-assertion")
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
        "OPENAI.API_VERSION": "2024-06-01",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    cache = DualCache()
    monkeypatch.setattr(azure_common, "azure_ad_cache", cache)
    # Preserve warm reuse within a case without inheriting another test's SDK client.
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    native = azure_common.get_azure_ad_token_from_oidc
    cache_methods = (cache.get_cache.__func__, cache.set_cache.__func__)
    state = SimpleNamespace(inputs=inputs, cache=cache, exchanged=[], sent=[], status=200, ttl=3600, ambient=None)
    state.expected_api_key = None
    state.expected_url = (
        "https://owned.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-06-01"
    )
    state.response_kind = "chat"
    state.stream = False
    state.native_post, state.native_send = azure_common.HTTPHandler.post, httpx.AsyncClient.send

    def exchange(url, *, data):
        if state.ambient is not None:
            assert dict(os.environ) == state.ambient
        assert azure_common.azure_ad_cache is cache
        assert (cache.get_cache.__func__, cache.set_cache.__func__) == cache_methods
        state.exchanged.append((url, dict(data)))
        return httpx.Response(state.status, request=httpx.Request("POST", url), json={
            "access_token": f"exchanged-token-{len(state.exchanged)}", "expires_in": state.ttl,
        })

    async def send(client, request, **kwargs):
        state.sent.append(request)
        expected_keys = [] if state.expected_api_key is None else [state.expected_api_key]
        assert request.headers.get_list("api-key") == expected_keys
        assert str(request.url) == state.expected_url
        assert "oidc/" not in str(request.headers)
        assert "assertion" not in str(request.headers)
        assert b"oidc/" not in request.content
        assert b"assertion" not in request.content
        assert b"exchanged-token" not in request.content
        if state.response_kind == "responses":
            return _sdk_responses_response(request)
        if state.response_kind == "text":
            payload = {
                "id": "test", "object": "text_completion", "created": 0, "model": "gpt-3.5-turbo-instruct",
                "choices": [{"index": 0, "text": "ok", "logprobs": None, "finish_reason": "stop"}],
            }
            if state.stream:
                return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                                      content=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode())
            return httpx.Response(200, request=request, json=payload)
        return _sdk_chat_response(request)

    async def invoke(handler, entrypoint="probe", guard_key=True, model="azure/gpt-4o"):
        # Cover native keyless dispatch as well as the request-local guard used
        # to prevent a process-wide API key from replacing OIDC authentication.
        ambient_key = "foreign-global-key" if guard_key else None
        monkeypatch.setattr(litellm, "api_key", ambient_key)
        environment = dict(os.environ)
        state.ambient = environment
        try:
            await _invoke_chat_or_probe(handler, model, entrypoint)
        finally:
            assert dict(os.environ) == environment
            assert azure_common.azure_ad_cache is cache
            assert (cache.get_cache.__func__, cache.set_cache.__func__) == cache_methods
            assert litellm.api_key == ambient_key
            assert litellm_handler._azure_oidc_request.get() is None
            assert litellm_handler._azure_ad_responses_request.get() is None
        return state.sent[-1].headers.get("Authorization")

    def use_responses():
        state.response_kind = "responses"
        state.expected_url = "https://owned.openai.azure.com/openai/v1/responses?api-version=preview"

    state.invoke, state.send, state.use_responses = invoke, send, use_responses
    monkeypatch.setattr(azure_common.HTTPHandler, "post", staticmethod(exchange))
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        try:
            yield state
        finally:
            litellm_handler._azure_oidc_entra_provider.cache_clear()
            assert native.__globals__["os"] is os


def _record_prepared_chat(monkeypatch, handler):
    plans, routes = [], []

    def record(method, results):
        def observe(*args):
            result = method(*args)
            results.append(result)
            return result
        return observe

    for name, results in (("_prepare_chat_dispatch", plans), ("_resolve_completion_route", routes)):
        monkeypatch.setattr(handler, name, record(getattr(handler, name), results))
    return plans, routes


def _prepared_sdk_headers(prepared):
    headers = litellm_handler._merge_sdk_headers(prepared.get("headers", {}), prepared.get("extra_headers", {}))
    return {name: value for name, value in headers.items() if not isinstance(value, _CapturedSDKHeader)}


@pytest.mark.parametrize(("separate_loops", "case", "post_count"), (
    (False, "cancel", 1), (False, "first", 2), (True, "first", 2), (False, "all", 3), (True, "all", 2),
))
async def test_pending_azure_oidc_exchange(monkeypatch, separate_loops, case, post_count):
    monkeypatch.setenv("PR_AGENT_TEST_OIDC_ASSERTION", "owned-assertion")
    monkeypatch.setattr(azure_oidc, "_exchange_tokens", azure_oidc._AzureTokenCache())
    monkeypatch.setattr(azure_oidc, "_exchange_flights", azure_oidc._ExchangeFlights())
    entered, joined, release = (asyncio.Event() for _ in range(3))
    loop, send_count, futures = asyncio.get_running_loop(), 0, []

    def observe_waiter(future):
        futures.append(future)
        if len(futures) >= 3:
            loop.call_soon_threadsafe(joined.set)
        return asyncio.wrap_future(future)

    monkeypatch.setattr(azure_oidc, "wrap_future", observe_waiter)

    async def send(request):
        nonlocal send_count
        assert str(request.url) == "https://entra.invalid/tenant/oauth2/v2.0/token"
        send_count += 1
        first = send_count == 1
        if first:
            entered.set()
            await release.wait()
        if case == "all" or (case == "first" and first):
            return httpx.Response(401, request=request)
        return httpx.Response(200, request=request, json={"access_token": "owned-token", "expires_in": 30})

    transport = httpx.MockTransport(send)
    exchange = AzureOIDCExchange("client", "tenant", "https://entra.invalid", None,
                                lambda: httpx.AsyncClient(transport=transport))
    selector = "oidc/env/PR_AGENT_TEST_OIDC_ASSERTION"

    async def join():
        if separate_loops:
            return await asyncio.to_thread(lambda: asyncio.run(exchange.resolve(selector)))
        return await exchange.resolve(selector)

    leader = asyncio.create_task(exchange.resolve(selector))
    await asyncio.wait_for(entered.wait(), timeout=5)
    waiters = [asyncio.create_task(join()) for _ in range(2)]
    try:
        await asyncio.wait_for(joined.wait(), timeout=5)
        if case == "cancel":
            leader.cancel()
            await asyncio.sleep(0)
            assert not leader.done() and not any(waiter.done() for waiter in waiters)
    finally:
        release.set()
    results = await asyncio.wait_for(asyncio.gather(leader, *waiters, return_exceptions=True), timeout=5)
    if case == "all":
        assert all(isinstance(result, openai.AuthenticationError) for result in results)
    else:
        error_type = asyncio.CancelledError if case == "cancel" else openai.AuthenticationError
        assert isinstance(results[0], error_type)
        assert results[1:] == ["owned-token", "owned-token"]
    assert send_count == post_count


@pytest.mark.parametrize("version", ("2024-06-01", "v1"))
@pytest.mark.parametrize(("case", "scope"), (
    ("token", None), ("key", ""), ("header", "owned-scope"),
    ("401", None), ("missing_token", None), ("missing_expiry", None),
))
async def test_paired_native_azure_oidc_exchange_and_reuse(monkeypatch, native_azure_oidc, version, case, scope):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    now = 0.0
    monkeypatch.setattr(azure_oidc, "monotonic", lambda: now)
    monkeypatch.setattr(azure_oidc, "_sdk_auth", azure_oidc._AzureTokenCache())
    monkeypatch.setattr(azure_oidc, "_exchange_tokens", azure_oidc._AzureTokenCache())
    for cache in (litellm.in_memory_llm_clients_cache, state.cache.in_memory_cache):
        monkeypatch.setattr(cache, "_clock", lambda: now)
    endpoint, authority = "https://azure-oidc.invalid", "https://entra.invalid"
    path = ("/openai/v1/chat/completions" if version == "v1"
            else f"/openai/deployments/deployed-blue/chat/completions?api-version={version}")
    state.expected_url = endpoint + path
    explicit_headers = {"authorization": "Bearer explicit-token"} if case == "header" else {}
    settings = _make_settings({"OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": endpoint, "OPENAI.API_VERSION": version,
                               "OPENAI.DEPLOYMENT_ID": "deployed-blue", "OPENAI.KEY": "" if case == "token" else "key",
                               "LITELLM.EXTRA_HEADERS": json.dumps(explicit_headers)})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(litellm, "request_timeout", 11.0)
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", authority)
    if scope is None:
        monkeypatch.delenv("AZURE_SCOPE")
    else:
        monkeypatch.setenv("AZURE_SCOPE", scope)
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "oidc/env/PR_AGENT_TEST_FOREIGN_ASSERTION")
    handler = LiteLLMAIHandler()
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    prepared, exchanged = {}, []
    dispatch = handler._acompletion

    async def capture(**kwargs):
        prepared.update(kwargs)
        return await dispatch(**kwargs)

    monkeypatch.setattr(handler, "_acompletion", capture)
    monkeypatch.setenv("AZURE_AD_TOKEN", "oidc/env/PR_AGENT_TEST_FOREIGN_ASSERTION")
    monkeypatch.setenv("PR_AGENT_TEST_OIDC_ASSERTION", "rotated-assertion")
    for name in state.inputs:
        monkeypatch.setenv(name, "https://foreign.invalid" if name.endswith("_HOST") else "foreign")

    def exchange(request):
        assert request.method == "POST" and request.url == httpx.URL(f"{authority}/owned-tenant/oauth2/v2.0/token")
        assert len(state.sent) == (0 if error else len(exchanged))
        assert set(request.extensions["timeout"].values()) == {11.0}
        exchanged.append(request.content)
        assert parse_qs(request.content.decode(), keep_blank_values=True) == {
            "client_id": ["owned-client"], "grant_type": ["client_credentials"],
            "scope": ["https://cognitiveservices.azure.com/.default" if scope is None else scope],
            "client_assertion_type": ["urn:ietf:params:oauth:client-assertion-type:jwt-bearer"],
            "client_assertion": ["rotated-assertion"],
        }
        assert "authorization" not in request.headers and "api-key" not in request.headers
        if error == 401:
            return httpx.Response(401, request=request, json={"error": "invalid_client"})
        data = {"expires_in": 2, "access_token": "exchanged-token-1"}
        data.pop({"missing_token": "access_token", "missing_expiry": "expires_in"}.get(case), None)
        return httpx.Response(200, request=request, json=data)

    error = {"401": 401, "missing_token": 422, "missing_expiry": 422}.get(case)
    error_type = openai.AuthenticationError if error == 401 else openai.BadRequestError
    token_transport = httpx.MockTransport(exchange)
    monkeypatch.setattr(azure_common.HTTPHandler, "post", state.native_post)
    monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda *_: token_transport)
    if error:
        with pytest.raises(error_type) as legacy_error:
            await state.invoke(handler, "chat")
        assert legacy_error.value.status_code == error and not state.sent
        assert not litellm_handler._should_retry_same_model(legacy_error.value)
    else:
        await state.invoke(handler, "chat")
    assert len(exchanged) == len(plans) == len(routes) == 1
    if not error:
        pytest.importorskip("langchain.agents")
        pytest.importorskip("langchain_openai")
    monkeypatch.setattr(httpx.AsyncClient, "send", state.native_send)
    snapshot = handler._azure_oidc_environment
    token_exchange = AzureOIDCExchange(
        snapshot["AZURE_CLIENT_ID"], snapshot["AZURE_TENANT_ID"], snapshot["AZURE_AUTHORITY_HOST"],
        snapshot["AZURE_SCOPE"], lambda: httpx.AsyncClient(transport=token_transport, timeout=11.0),
    )

    async def send(request):
        assert len(exchanged) == 2
        return await state.send(None, request)

    model_transport = httpx.MockTransport(send)
    def attempt():
        return complete_prepared_chat(
            plans[0], routes[0], base_url=prepared["api_base"], api_version=prepared["api_version"],
            api_key="" if prepared.get("_azure_oidc_guard") else prepared["api_key"],
            azure_ad_token=prepared["azure_ad_token"], extra_headers=_prepared_sdk_headers(prepared),
            azure_oidc=token_exchange, http_client_factory=lambda: httpx.AsyncClient(transport=model_transport),
        )

    if error:
        with pytest.raises(error_type) as raised:
            await attempt()
        assert (raised.value.status_code, raised.value.body, raised.value.request.content) == (error, None, b"")
        assert not completion_retry.should_retry_same_model(raised.value, get_settings=lambda: settings)
        assert not state.sent
    else:
        result, usage = await attempt()
        baseline, candidate = state.sent
        assert (result.text, result.finish_reason, usage["total_tokens"]) == ("ok", "stop", 2)
        assert baseline.extensions["timeout"] == candidate.extensions["timeout"]
        assert set(candidate.extensions["timeout"].values()) == {prepared["timeout"]}
        expected = explicit_headers.get("authorization", "Bearer key" if version == "v1" and case == "key"
                                        else "Bearer exchanged-token-1")
        assert candidate.headers.get_list("authorization") == baseline.headers.get_list("authorization") == [expected]
        assert json.loads(candidate.content) == {"stream": False, **json.loads(baseline.content)}
        now = 3.0
        if case == "token":
            monkeypatch.delenv("PR_AGENT_TEST_OIDC_ASSERTION")
        else:
            monkeypatch.setenv("PR_AGENT_TEST_OIDC_ASSERTION", "next-assertion")
        with monkeypatch.context() as legacy_http:
            legacy_http.setattr(httpx.AsyncClient, "send", state.send)
            assert await state.invoke(handler, "chat") == expected
        assert await attempt() == (result, usage)
        assert state.sent[-1].headers.get_list("authorization") == [expected]
        assert len(state.sent) == 4
    assert exchanged[0] == exchanged[1]


@pytest.mark.parametrize("field", ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_AUTHORITY_HOST", "AZURE_SCOPE"))
@pytest.mark.parametrize("mutation", ("changed", "removed", "absent", "empty"))
@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_azure_oidc_outer_snapshot(monkeypatch, native_azure_oidc, field, mutation, guard_key):
    state = native_azure_oidc
    captured = dict(state.inputs)
    if field == "AZURE_SCOPE":
        captured[field] = "owned-scope"
        monkeypatch.setenv(field, captured[field])
    if mutation == "absent":
        monkeypatch.delenv(field)
        captured[field] = None
    elif mutation == "empty":
        monkeypatch.setenv(field, "")
        captured[field] = ""
    handler = LiteLLMAIHandler()
    if mutation == "removed":
        monkeypatch.delenv(field)
    else:
        monkeypatch.setenv(field, "https://foreign.example" if "HOST" in field else "foreign-value")
    if mutation == "absent" and field in {"AZURE_CLIENT_ID", "AZURE_TENANT_ID"}:
        with pytest.raises(litellm.BadRequestError, match="AZURE_CLIENT_ID and AZURE_TENANT_ID must be set"):
            await state.invoke(handler, guard_key=guard_key)
        assert state.exchanged == state.sent == []
        return
    assert await state.invoke(handler, guard_key=guard_key) == "Bearer exchanged-token-1"
    authority = captured["AZURE_AUTHORITY_HOST"]
    if authority is None:
        authority = "https://login.microsoftonline.com"
    scope = captured["AZURE_SCOPE"]
    if scope is None:
        scope = "https://cognitiveservices.azure.com/.default"
    assert state.exchanged == [(f"{authority}/{captured['AZURE_TENANT_ID']}/oauth2/v2.0/token", {
        "client_id": captured["AZURE_CLIENT_ID"], "grant_type": "client_credentials", "scope": scope,
        "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
        "client_assertion": "owned-assertion",
    })]


async def test_native_azure_oidc_thread_boundary_snapshot(monkeypatch, native_azure_oidc):
    state = native_azure_oidc
    handler = LiteLLMAIHandler()
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor
    boundaries = []

    def mutate_then_dispatch(executor, func, *args):
        # LiteLLM dispatches native completion through this executor boundary.
        if not boundaries:
            boundaries.append(func)
            for name in state.inputs:
                monkeypatch.setenv(name, "https://foreign.example" if "HOST" in name else "foreign-value")
            state.ambient = dict(os.environ)
        return run_in_executor(executor, func, *args)

    monkeypatch.setattr(loop, "run_in_executor", mutate_then_dispatch)
    monkeypatch.setattr(litellm, "api_key", "foreign-global-key")
    # This test deliberately changes the environment at dispatch, outside the adapter.
    await handler.chat_completion("azure/gpt-4o", "sys", "usr")
    assert len(boundaries) == 1
    url, data = state.exchanged[0]
    assert url == "https://owned-authority.example/owned-tenant/oauth2/v2.0/token"
    assert data["client_id"] == "owned-client"
    assert data["scope"] == state.inputs["AZURE_SCOPE"]
    assert state.sent[0].headers["Authorization"] == "Bearer exchanged-token-1"
    assert all("foreign" in os.environ[name] for name in state.inputs)


@pytest.mark.parametrize("transport", ("classic", "v1", "responses", "text", "cloudflare", "cloudflare_text"))
@pytest.mark.parametrize("token_kind", ("ordinary", "oidc"))
@pytest.mark.parametrize("key", (None, "owned-key", "dummy_key"))
@pytest.mark.parametrize("late_key", (None, "api_key", "azure_key", "AZURE_API_KEY", "AZURE_OPENAI_API_KEY"))
async def test_native_azure_token_executor_boundary(
    monkeypatch, native_azure_oidc, transport, token_kind, key, late_key,
):
    state = native_azure_oidc
    if token_kind == "ordinary":
        monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    endpoint = "https://owned.openai.azure.com"
    if transport.startswith("cloudflare"):
        endpoint = "https://gateway.ai.cloudflare.com/v1/account/gateway/azure-openai/resource"
    version = "v1" if transport == "v1" else "2024-06-01"
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": endpoint,
        "OPENAI.API_VERSION": version, "OPENAI.KEY": key,
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    model = "azure/gpt-4o"
    if transport in ("text", "cloudflare_text"):
        model = "azure_text/gpt-3.5-turbo-instruct"
        state.response_kind = "text"
    elif transport == "responses":
        model = "azure/responses/gpt-4o"
        state.response_kind = "responses"
    if transport == "v1":
        state.expected_url = f"{endpoint}/openai/v1/chat/completions"
    elif transport == "responses":
        state.expected_url = f"{endpoint}/openai/v1/responses?api-version=preview"
    elif transport.startswith("cloudflare"):
        suffix = "gpt-3.5-turbo-instruct/completions" if transport.endswith("text") else "gpt-4o/chat/completions"
        state.expected_url = f"{endpoint}/{suffix}?api-version={version}"
    elif transport == "text":
        state.expected_url = f"{endpoint}/openai/deployments/gpt-3.5-turbo-instruct/completions?api-version={version}"
    expected = "Bearer owned-ad-token" if token_kind == "ordinary" else "Bearer exchanged-token-1"
    if key and (transport == "responses" or transport.startswith("cloudflare")):
        expected, state.expected_api_key = None, key
    elif key and transport == "v1":
        expected = f"Bearer {key}"
    handler = LiteLLMAIHandler()
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor
    boundaries = []

    def mutate_then_dispatch(executor, function, *args):
        if not boundaries:
            boundaries.append(function)
            if late_key in ("api_key", "azure_key"):
                monkeypatch.setattr(litellm, late_key, "foreign-key")
            elif late_key:
                monkeypatch.setenv(late_key, "foreign-key")
            state.ambient = dict(os.environ)
        return run_in_executor(executor, function, *args)

    monkeypatch.setattr(loop, "run_in_executor", mutate_then_dispatch)
    await handler.probe_completion(model)
    assert boundaries
    assert len(state.sent) == 1
    assert state.sent[0].headers.get("Authorization") == expected
    assert litellm_handler._azure_oidc_request.get() is None
    assert litellm_handler._azure_ad_responses_request.get() is None


@pytest.mark.parametrize("identity", ("same", "client", "tenant", "authority", "scope", "default", "empty", "legacy"))
async def test_native_azure_oidc_scope_cache(monkeypatch, native_azure_oidc, identity):
    state = native_azure_oidc
    if identity == "default":
        monkeypatch.delenv("AZURE_SCOPE")
    native_key = json.dumps({
        "azure_client_id": "owned-client", "azure_tenant_id": "owned-tenant",
        "azure_authority_host": "https://owned-authority.example", "scope": state.inputs["AZURE_SCOPE"],
        "oidc_token": "owned-assertion",
    })
    if identity == "legacy":
        state.cache.set_cache(native_key, "old-unnamespaced-token", ttl=3600)
    first = LiteLLMAIHandler()
    assert await state.invoke(first) == "Bearer exchanged-token-1"
    fields = {"client": "AZURE_CLIENT_ID", "tenant": "AZURE_TENANT_ID", "authority": "AZURE_AUTHORITY_HOST"}
    if identity in fields:
        monkeypatch.setenv(fields[identity], "https://second.example" if identity == "authority" else "second")
    elif identity in {"scope", "empty", "default"}:
        monkeypatch.setenv("AZURE_SCOPE", {
            "scope": "second-scope", "empty": "", "default": state.inputs["AZURE_SCOPE"],
        }[identity])
    second = LiteLLMAIHandler()
    count = 1 if identity in {"same", "default", "legacy"} else 2
    assert await state.invoke(second) == f"Bearer exchanged-token-{count}"
    assert len(state.exchanged) == count
    # An older handler keeps its identity even after a second handler is captured.
    assert await state.invoke(first) == "Bearer exchanged-token-1"
    assert len(state.exchanged) == count
    namespaced_key = json.dumps(["pr-agent.azure-oidc.v1", state.inputs["AZURE_SCOPE"], native_key])
    assert state.cache.get_cache(namespaced_key) == "exchanged-token-1"
    assert state.cache.get_cache(native_key) == ("old-unnamespaced-token" if identity == "legacy" else None)


@pytest.mark.parametrize("refresh", ("unchanged", "assertion", "expiry"))
async def test_native_azure_oidc_assertion_rotation(monkeypatch, native_azure_oidc, refresh):
    state = native_azure_oidc
    # Responses executes token selection per request, so this exercises the
    # token cache independently of native SDK client reuse (covered below).
    state.use_responses()
    model = "azure/responses/gpt-4o"
    if refresh == "expiry":
        state.ttl = -1
    handler = LiteLLMAIHandler()
    assert await state.invoke(handler, "chat", model=model) == "Bearer exchanged-token-1"
    monkeypatch.setenv("AZURE_AD_TOKEN", "oidc/env/PR_AGENT_TEST_FOREIGN_ASSERTION")
    monkeypatch.setenv("PR_AGENT_TEST_FOREIGN_ASSERTION", "foreign-assertion")
    if refresh == "assertion":
        monkeypatch.setenv("PR_AGENT_TEST_OIDC_ASSERTION", "rotated-assertion")
    count = 1 if refresh == "unchanged" else 2
    assert await state.invoke(handler, "chat", model=model) == f"Bearer exchanged-token-{count}"
    expected = ["owned-assertion"]
    if count == 2:
        expected.append("rotated-assertion" if refresh == "assertion" else "owned-assertion")
    assert [data["client_assertion"] for _, data in state.exchanged] == expected


@pytest.mark.parametrize("failure", (
    "assertion", "exchange", "network", "interface", "interface_kind", "interface_default", "snapshot",
))
async def test_native_azure_oidc_fail_closed(monkeypatch, native_azure_oidc, failure):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    handler = LiteLLMAIHandler()
    if failure == "assertion":
        monkeypatch.delenv("PR_AGENT_TEST_OIDC_ASSERTION")
        error, message = litellm.APIError, "PR_AGENT_TEST_OIDC_ASSERTION not found"
    elif failure == "exchange":
        state.status = 401
        error, message = litellm.AuthenticationError, "exchanged-token"
    elif failure == "network":
        exchange = MagicMock(side_effect=RuntimeError("exchange failed"))
        monkeypatch.setattr(azure_common.HTTPHandler, "post", staticmethod(exchange))
        error, message = litellm.APIError, "exchange failed"
    elif failure == "snapshot":
        del handler._azure_oidc_environment["AZURE_SCOPE"]
        error, message = RuntimeError, "Azure OIDC exchange snapshot is incomplete"
    elif failure in {"interface_kind", "interface_default"}:
        # Mutate the native interface, not a previously installed bridge wrapper.
        native = inspect.unwrap(azure_common.get_azure_ad_token_from_oidc)
        signature = inspect.signature(native)
        parameters = list(signature.parameters.values())
        parameter = parameters[-1]
        parameters[-1] = (
            parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY)
            if failure == "interface_kind" else parameter.replace(default="changed-default")
        )
        monkeypatch.setattr(native, "__signature__", signature.replace(parameters=parameters), raising=False)
        error, message = litellm.APIError, "Azure OIDC exchange interface is incompatible"
    else:
        # A callable with an incompatible native signature must never be invoked.
        monkeypatch.setattr(azure_common, "get_azure_ad_token_from_oidc", lambda selector: "unsafe-token")
        error, message = RuntimeError, "(?i)azure|oidc|incompatible"
    with pytest.raises(error, match=message):
        await state.invoke(handler)
    assert len(state.exchanged) == (1 if failure == "exchange" else 0) and not state.sent
    if failure == "network":
        exchange.assert_called_once()
        client = httpx.AsyncClient()
        request = httpx.Request("POST", "https://entra.invalid", content=b"owned-assertion")
        monkeypatch.setattr(client, "send", AsyncMock(side_effect=httpx.ConnectError("network", request=request)))
        with pytest.raises(openai.APIError) as raised:
            await AzureOIDCExchange("test", "tenant", None, None, lambda: client).resolve(os.environ["AZURE_AD_TOKEN"])
        assert raised.value.__context__ is None and raised.value.request.content == b""


@pytest.mark.parametrize("mutation", ("changed", "removed"))
@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_azure_oidc_bridge_responses(monkeypatch, native_azure_oidc, mutation, guard_key):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    state.use_responses()
    handler = LiteLLMAIHandler()
    for field in ("AZURE_CLIENT_ID", "AZURE_TENANT_ID"):
        if mutation == "removed":
            monkeypatch.delenv(field)
        else:
            monkeypatch.setenv(field, "foreign-identity")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    provider = MagicMock(side_effect=AssertionError("OIDC must not create an additional credential provider"))
    monkeypatch.setattr(azure_common, "get_azure_ad_token_provider", provider)
    assert await state.invoke(
        handler, guard_key=guard_key, model="azure/responses/gpt-4o"
    ) == "Bearer exchanged-token-1"
    assert len(state.exchanged) == 1
    url, data = state.exchanged[0]
    assert url == "https://owned-authority.example/owned-tenant/oauth2/v2.0/token"
    assert data["client_id"] == "owned-client"
    provider.assert_not_called()


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("key", (None, "owned-key", "dummy_key"))
@pytest.mark.parametrize("ambient", ("none", "global", "azure", "environment"))
async def test_native_azure_ad_responses_guard(monkeypatch, native_azure_oidc, entrypoint, key, ambient):
    state = native_azure_oidc
    state.use_responses()
    state.expected_api_key = key
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
        "OPENAI.API_VERSION": "2024-06-01", "OPENAI.KEY": key,
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    if ambient == "azure":
        monkeypatch.setattr(litellm, "azure_key", "foreign-key")
    elif ambient == "environment":
        monkeypatch.setenv("AZURE_API_KEY", "foreign-key")
    token = await state.invoke(handler, entrypoint=entrypoint, guard_key=ambient == "global",
                               model="azure/responses/gpt-4o")
    assert token == (None if key else "Bearer owned-ad-token")
    assert len(state.sent) == 1
    assert state.exchanged == []


@pytest.mark.parametrize("source", ("client_secret", "password"))
@pytest.mark.parametrize("timing", ("initial", "late"))
@pytest.mark.parametrize("guard_key", (False, True))
@pytest.mark.parametrize("refresh", (False, True))
async def test_native_azure_ad_responses_companion(monkeypatch, native_azure_oidc, source, timing, guard_key, refresh):
    import azure.identity

    state = native_azure_oidc
    state.use_responses()
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", refresh)
    fields = {"AZURE_CLIENT_SECRET": "owned-secret"} if source == "client_secret" else {
        "AZURE_USERNAME": "owned-user", "AZURE_PASSWORD": "owned-password",
    }
    if timing == "initial":
        for name, value in fields.items():
            monkeypatch.setenv(name, value)
    handler = LiteLLMAIHandler()
    for name in fields:
        monkeypatch.setenv(name, "foreign-value")
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign-authority.example")
    credential_name = "ClientSecretCredential" if source == "client_secret" else "UsernamePasswordCredential"
    constructor = MagicMock(wraps=getattr(azure.identity, credential_name))
    monkeypatch.setattr(azure.identity, credential_name, constructor)
    provider = MagicMock(return_value=lambda: "provider-token")
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", provider)
    if refresh and timing == "late":
        with pytest.raises(litellm.APIConnectionError, match="implicit Azure AD credential discovery"):
            await state.invoke(handler, model="azure/responses/gpt-4o", guard_key=guard_key)
        constructor.assert_not_called()
        provider.assert_not_called()
        assert state.sent == state.exchanged == []
        return
    expected = "provider-token" if timing == "initial" else "owned-ad-token"
    assert await state.invoke(handler, model="azure/responses/gpt-4o", guard_key=guard_key) == f"Bearer {expected}"
    assert state.exchanged == []
    if timing == "initial":
        constructor.assert_called_once()
        provider.assert_called_once()
        assert constructor.call_args.kwargs["authority"] == "https://owned-authority.example"
        if source == "client_secret":
            assert constructor.call_args.args == ("owned-tenant", "owned-client", "owned-secret")
        else:
            assert constructor.call_args.kwargs["username"] == "owned-user"
            assert constructor.call_args.kwargs["password"] == "owned-password"
    else:
        constructor.assert_not_called()
        provider.assert_not_called()


async def test_native_azure_ad_responses_scopes_companion_client_cache(monkeypatch, native_azure_oidc):
    import azure.identity

    state = native_azure_oidc
    state.use_responses()
    monkeypatch.setenv("AZURE_AD_TOKEN", "shared-ad-token")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "first-secret")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    first = LiteLLMAIHandler()
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "second-secret")
    second = LiteLLMAIHandler()
    constructor = MagicMock(wraps=azure.identity.ClientSecretCredential)
    monkeypatch.setattr(azure.identity, "ClientSecretCredential", constructor)
    tokens = iter(("first-provider-token", "second-provider-token"))
    provider = MagicMock(side_effect=lambda *args, **kwargs: lambda: next(tokens))
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", provider)

    assert await state.invoke(first, model="azure/responses/gpt-4o") == "Bearer first-provider-token"
    assert await state.invoke(second, model="azure/responses/gpt-4o") == "Bearer second-provider-token"
    assert constructor.call_count == 2
    assert provider.call_count == 2


@pytest.mark.parametrize("transport", ("classic", "v1"))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("source", ("client_secret", "password", "both", "incomplete", "password_without_tenant"))
@pytest.mark.parametrize("timing", ("initial", "late"))
@pytest.mark.parametrize("guard_key", (False, True))
@pytest.mark.parametrize("key", (None, "owned-key", "dummy_key"))
@pytest.mark.parametrize("refresh", (False, True))
async def test_native_azure_ad_sdk_companion(
    monkeypatch, native_azure_oidc, transport, entrypoint, source, timing, guard_key, key, refresh,
):
    import azure.identity

    state = native_azure_oidc
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", refresh)
    version = "v1" if transport == "v1" else "2024-06-01"
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
        "OPENAI.API_VERSION": version, "OPENAI.KEY": key,
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    if transport == "v1":
        state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    fields = {}
    if source in ("client_secret", "both", "incomplete", "password_without_tenant"):
        fields["AZURE_CLIENT_SECRET"] = "owned-secret"
    if source in ("password", "both", "password_without_tenant"):
        fields.update(AZURE_USERNAME="owned-user", AZURE_PASSWORD="owned-password")
    if source in ("incomplete", "password_without_tenant"):
        monkeypatch.delenv("AZURE_TENANT_ID")
    if timing == "initial":
        for name, value in fields.items():
            monkeypatch.setenv(name, value)
    handler = LiteLLMAIHandler()
    for name in fields:
        monkeypatch.setenv(name, "foreign-value")
    monkeypatch.setenv("AZURE_TENANT_ID", "foreign-tenant")
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign-authority.example")
    constructors = {}
    for name in ("ClientSecretCredential", "UsernamePasswordCredential"):
        constructors[name] = MagicMock(wraps=getattr(azure.identity, name))
        monkeypatch.setattr(azure.identity, name, constructors[name])
    token_provider = MagicMock(return_value="companion-token")
    provider_factory = MagicMock(return_value=token_provider)
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", provider_factory)
    if refresh and not key and (timing == "late" or source == "incomplete"):
        with pytest.raises(Exception, match="implicit Azure AD credential discovery"):
            await state.invoke(handler, entrypoint, guard_key=guard_key)
        for constructor in constructors.values():
            constructor.assert_not_called()
        provider_factory.assert_not_called()
        assert state.sent == []
        assert state.exchanged == []
        return
    expected = "owned-ad-token"
    if transport == "v1":
        expected = key or ("companion-token" if timing == "initial" and source != "incomplete" else expected)
    assert await state.invoke(handler, entrypoint, guard_key=guard_key) == f"Bearer {expected}"
    if expected == "companion-token":
        token_provider.assert_called()
    selected = None
    if timing == "initial":
        if source in ("client_secret", "both") and not key:
            selected = "ClientSecretCredential"
        elif source in ("password", "both", "password_without_tenant"):
            selected = "UsernamePasswordCredential"
    for name, constructor in constructors.items():
        if name != selected:
            constructor.assert_not_called()
            continue
        constructor.assert_called_once()
        assert constructor.call_args.kwargs["authority"] == "https://owned-authority.example"
        if name == "ClientSecretCredential":
            assert constructor.call_args.args == ("owned-tenant", "owned-client", "owned-secret")
        else:
            assert constructor.call_args.kwargs["username"] == "owned-user"
            assert constructor.call_args.kwargs["password"] == "owned-password"
    assert state.exchanged == []


@pytest.mark.parametrize("transport", ("classic", "v1"))
@pytest.mark.parametrize("guard_key", (False, True))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
async def test_native_azure_ad_sdk_rejects_implicit_refresh(
    monkeypatch, native_azure_oidc, transport, guard_key, entrypoint
):
    import azure.identity

    state = native_azure_oidc
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
        "OPENAI.API_VERSION": "v1" if transport == "v1" else "2024-06-01",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    if transport == "v1":
        state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    handler = LiteLLMAIHandler()
    for name in ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_CLIENT_SECRET"):
        monkeypatch.setenv(name, "foreign-identity")
    constructor = MagicMock()
    provider_factory = MagicMock(return_value=lambda: "foreign-token")
    monkeypatch.setattr(azure.identity, "ClientSecretCredential", constructor)
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", provider_factory)
    with pytest.raises(Exception, match="implicit Azure AD credential discovery"):
        await state.invoke(handler, entrypoint, guard_key=guard_key)
    constructor.assert_not_called()
    provider_factory.assert_not_called()
    assert state.sent == []
    assert state.exchanged == []


@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_azure_ad_sdk_reuses_safe_client_when_refresh_enabled(monkeypatch, native_azure_oidc, guard_key):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com", "OPENAI.API_VERSION": "v1",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    handler = LiteLLMAIHandler()
    assert await state.invoke(handler, guard_key=guard_key) == "Bearer owned-ad-token"
    factory = MagicMock(side_effect=AssertionError("Implicit discovery must not run for a cached client"))
    monkeypatch.setattr(azure_common, "get_azure_ad_token_provider", factory)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "foreign-secret")
    assert await state.invoke(handler, guard_key=guard_key) == "Bearer owned-ad-token"
    factory.assert_not_called()
    assert len(state.sent) == 2


@pytest.fixture
async def native_companion_auth(monkeypatch, native_azure_oidc):
    from azure.core.pipeline.transport import RequestsTransport
    from litellm.llms.azure import common_utils

    caches = [litellm.in_memory_llm_clients_cache]
    common_utils._cached_entra_id_token_provider.cache_clear()
    common_utils._cached_username_password_token_provider.cache_clear()

    def deny_auth_http(*args, **kwargs):
        raise AssertionError("Unexpected authentication HTTP")

    monkeypatch.setattr(RequestsTransport, "send", deny_auth_http)
    monkeypatch.setattr(httpx.Client, "send", deny_auth_http)
    try:
        yield caches
    finally:
        common_utils._cached_entra_id_token_provider.cache_clear()
        common_utils._cached_username_password_token_provider.cache_clear()
        clients = {id(value): value for cache in caches for value in cache.cache_dict.values()}
        for client in clients.values():
            result = client.close()
            if inspect.isawaitable(result):
                await result


@pytest.mark.parametrize("transport", (
    "classic", "v1", "responses", "text", "raw", "raw_key_host", "sdk_alias", "responses_alias",
))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("source", ("client_secret", "password"))
@pytest.mark.parametrize("key", (None, "owned-key", "dummy_key"))
@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_tokenless_azure_companion(
    monkeypatch, native_azure_oidc, native_companion_auth, transport, entrypoint, source, key, guard_key,
):
    import azure.identity
    from litellm.caching.llm_caching_handler import LLMClientCache

    state = native_azure_oidc
    monkeypatch.delenv("AZURE_AD_TOKEN")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    if source == "client_secret":
        monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    else:
        monkeypatch.setenv("AZURE_USERNAME", "owned-user")
        monkeypatch.setenv("AZURE_PASSWORD", "owned-password")
    version = "v1" if transport == "v1" else "2024-06-01"
    endpoint = "https://owned.openai.azure.com"
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": endpoint,
        "OPENAI.API_VERSION": version, "OPENAI.KEY": key,
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    model = "azure/gpt-4o"
    if transport == "v1":
        state.expected_url = f"{endpoint}/openai/v1/chat/completions"
    elif transport == "responses":
        model = "azure/responses/gpt-4o"
        state.response_kind = "responses"
        state.expected_url = f"{endpoint}/openai/v1/responses?api-version=preview"
    elif transport == "text":
        model = "azure_text/gpt-3.5-turbo-instruct"
        state.response_kind = "text"
        state.expected_url = f"{endpoint}/openai/deployments/gpt-3.5-turbo-instruct/completions?api-version={version}"
    elif transport.startswith("raw"):
        # OpenAI model names on azure_ai normalize to the Azure SDK instead.
        model = "azure_ai/test-model"
        endpoint = "https://owned.services.ai.azure.com" if transport == "raw_key_host" else "https://owned.example"
        monkeypatch.setenv("AZURE_AI_API_BASE", endpoint)
        if key:
            monkeypatch.setenv("AZURE_AI_API_KEY", key)
        settings = _make_settings()
        suffix = "/models/chat/completions" if transport == "raw_key_host" else "/chat/completions"
        state.expected_url = endpoint + suffix
    elif transport.endswith("_alias"):
        model = "azure_ai/responses/gpt-4o" if transport == "responses_alias" else "azure_ai/gpt-4o"
        if transport == "responses_alias":
            state.response_kind = "responses"
            state.expected_url = f"{endpoint}/openai/v1/responses?api-version=preview"
        monkeypatch.setenv("AZURE_AI_API_BASE", endpoint)
        monkeypatch.setenv("AZURE_API_VERSION", version)
        if key:
            monkeypatch.setenv("AZURE_AI_API_KEY", key)
        settings = _make_settings()
    state.expected_api_key = key if transport not in ("v1", "raw") else None
    factory = MagicMock(return_value=lambda: "companion-token")
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", factory)
    # Compare native auth selection, not a reimplementation of its precedence.
    monkeypatch.setattr(litellm, "api_key", None)
    await litellm.acompletion(
        model=model, messages=[{"role": "user", "content": "usr"}], api_base=endpoint, api_key=key,
        **({} if transport.startswith("raw") or transport == "responses_alias" else {"api_version": version}),
    )
    if key is None:
        assert state.sent[-1].headers["Authorization"] == "Bearer companion-token"
        factory.assert_called()
    cache = LLMClientCache()
    native_companion_auth.append(cache)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", cache)
    monkeypatch.setattr(litellm, "api_key", "foreign-global-key" if guard_key else None)
    handler = LiteLLMAIHandler()
    await state.invoke(handler, entrypoint, model=model, guard_key=guard_key)
    assert len(state.sent) == 2
    for name in ("Authorization", "api-key"):
        assert state.sent[1].headers.get_list(name) == state.sent[0].headers.get_list(name)


@pytest.mark.parametrize("transport", ("sdk", "responses", "raw"))
@pytest.mark.parametrize("failure", (False, True))
async def test_tokenless_azure_nested_contexts(monkeypatch, native_azure_oidc, transport, failure):
    monkeypatch.delenv("AZURE_AD_TOKEN")
    handlers = []
    for secret in ("first-secret", "second-secret"):
        monkeypatch.setenv("AZURE_CLIENT_SECRET", secret)
        handlers.append((LiteLLMAIHandler(), secret))
    monkeypatch.delenv("AZURE_CLIENT_SECRET")
    inner = LiteLLMAIHandler()
    model = {"sdk": "azure/gpt-4o", "responses": "azure/responses/gpt-4o", "raw": "azure_ai/test-model"}[transport]
    inner_model = "azure/responses/gpt-4o" if transport == "sdk" else "azure/gpt-4o"
    context_var = (litellm_handler._azure_oidc_request if transport == "sdk"
                   else litellm_handler._azure_ad_responses_request)
    barrier = asyncio.Event()
    arrived = 0

    async def run(handler, secret):
        async def nested(**kwargs):
            assert litellm_handler._azure_oidc_request.get() is None
            assert litellm_handler._azure_ad_responses_request.get() is None

        async def completion(**kwargs):
            nonlocal arrived
            context = context_var.get()
            assert context["dispatch_token"] is None
            assert context["auth_environment"]["AZURE_CLIENT_SECRET"] == secret
            arrived += 1
            if arrived == 2:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=5)
            await inner._acompletion(_completion=nested, model=inner_model)
            assert context_var.get() is context
            if failure:
                raise RuntimeError("synthetic companion failure")

        try:
            await handler._acompletion(
                _completion=completion, model=model, api_key=DUMMY_LITELLM_API_KEY,
                _azure_ad_guard=True, _raw_api_key_guard=True,
            )
        except RuntimeError as error:
            assert failure and str(error) == "synthetic companion failure"
        else:
            assert not failure
        assert litellm_handler._azure_oidc_request.get() is None
        assert litellm_handler._azure_ad_responses_request.get() is None

    await asyncio.gather(*(run(handler, secret) for handler, secret in handlers))


@pytest.mark.parametrize("host", ("https://owned.example", "https://owned.services.ai.azure.com"))
@pytest.mark.parametrize("headers", ({}, {"api-key": "gateway-key"}, {"Authorization": "Basic explicit"}))
async def test_native_raw_azure_companion_snapshot(
    monkeypatch, native_azure_oidc, native_companion_auth, host, headers
):
    import azure.identity

    state = native_azure_oidc
    monkeypatch.delenv("AZURE_AD_TOKEN")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    monkeypatch.setenv("AZURE_AI_API_BASE", host)
    settings = _make_settings({"LITELLM.EXTRA_HEADERS": json.dumps(headers)})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    handler = LiteLLMAIHandler()
    for name in ("AZURE_CLIENT_SECRET", "AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_AI_API_KEY"):
        monkeypatch.setenv(name, "foreign-value")
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign.example")
    monkeypatch.setenv("AZURE_AD_TOKEN", "oidc/env/FOREIGN_ASSERTION")
    constructor = MagicMock(wraps=azure.identity.ClientSecretCredential)
    monkeypatch.setattr(azure.identity, "ClientSecretCredential", constructor)
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", lambda *args: lambda: "owned-companion-token")
    state.expected_api_key = headers.get("api-key")
    hostname = urlparse(host).hostname or ""
    suffix = "/models/chat/completions" if hostname.endswith(".services.ai.azure.com") else "/chat/completions"
    state.expected_url = host + suffix
    expected = None if "api-key" in headers else "Bearer owned-companion-token"
    assert await state.invoke(handler, model="azure_ai/test-model") == expected
    if "api-key" in headers:
        constructor.assert_not_called()
    else:
        assert constructor.call_args.args == ("owned-tenant", "owned-client", "owned-secret")
        assert constructor.call_args.kwargs["authority"] == "https://owned-authority.example"
    assert state.exchanged == []
    assert handler._request_headers == headers


@pytest.mark.parametrize("source", ("azure_key", "AZURE_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_AD_TOKEN"))
async def test_native_raw_azure_companion_preserves_initial_auth(
    monkeypatch, native_azure_oidc, native_companion_auth, source,
):
    import azure.identity

    state = native_azure_oidc
    monkeypatch.delenv("AZURE_AD_TOKEN")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://owned.example")
    monkeypatch.setattr(litellm_handler, "get_settings", _make_settings)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    if source == "azure_key":
        monkeypatch.setattr(litellm, source, "initial-key")
    else:
        monkeypatch.setenv(source, "initial-token" if source == "AZURE_AD_TOKEN" else "initial-key")
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", lambda *args: lambda: "companion-token")
    state.expected_url = "https://owned.example/chat/completions"
    state.expected_api_key = None if source == "AZURE_AD_TOKEN" else "initial-key"
    handler = LiteLLMAIHandler()
    assert not handler._uses_captured_azure_companion_auth("azure_ai")
    assert await state.invoke(handler, model="azure_ai/test-model", guard_key=False) == (
        "Bearer companion-token" if source == "AZURE_AD_TOKEN" else None
    )


@pytest.mark.parametrize("field", ("AZURE_CLIENT_SECRET", "AZURE_AUTHORITY_HOST", "AZURE_SCOPE"))
@pytest.mark.parametrize("token", (None, "owned-ad-token"))
@pytest.mark.parametrize("guard_key", (False, True))
@pytest.mark.parametrize("refresh", (False, True))
async def test_native_azure_ad_sdk_cache_and_refresh(monkeypatch, native_azure_oidc, field, token, guard_key, refresh):
    import azure.identity

    state = native_azure_oidc
    if token is None:
        monkeypatch.delenv("AZURE_AD_TOKEN")
    else:
        monkeypatch.setenv("AZURE_AD_TOKEN", token)
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", refresh)
    settings = _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com", "OPENAI.API_VERSION": "v1",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    identities, calls = [], []

    def credential(tenant, client, secret, *, authority):
        assert (tenant, client) == ("owned-tenant", "owned-client")
        return SimpleNamespace(secret=secret, authority=authority)

    def provider(credential, scope):
        index = len(identities)
        identities.append((credential.secret, credential.authority, scope))
        calls.append(0)

        def token():
            calls[index] += 1
            return f"identity-{index}-token-{calls[index]}"

        return token

    monkeypatch.setattr(azure.identity, "ClientSecretCredential", credential)
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", provider)
    first = LiteLLMAIHandler()
    assert (await state.invoke(first, guard_key=guard_key)).startswith("Bearer identity-0-token-")
    first_identity = identities[0]
    changed = "second-secret" if field == "AZURE_CLIENT_SECRET" else "https://second.example"
    monkeypatch.setenv(field, changed)
    second = LiteLLMAIHandler()
    for variable in ("AZURE_CLIENT_SECRET", "AZURE_AUTHORITY_HOST", "AZURE_SCOPE"):
        monkeypatch.setenv(variable, "foreign-value")
    assert (await state.invoke(second, guard_key=guard_key)).startswith("Bearer identity-1-token-")
    assert (await state.invoke(first, guard_key=guard_key)).startswith("Bearer identity-0-token-")
    expected_identity = list(first_identity)
    expected_identity[("AZURE_CLIENT_SECRET", "AZURE_AUTHORITY_HOST", "AZURE_SCOPE").index(field)] = changed
    assert identities == [first_identity, tuple(expected_identity)]
    before = list(calls)
    await asyncio.gather(state.invoke(first, guard_key=guard_key), state.invoke(second, guard_key=guard_key))
    assert {request.headers["Authorization"].split("-token-")[0] for request in state.sent[-2:]} == {
        "Bearer identity-0", "Bearer identity-1",
    }
    assert all(after > previous for after, previous in zip(calls, before, strict=True))
    clients = [value for value in litellm.in_memory_llm_clients_cache.cache_dict.values()
               if isinstance(value, openai.AsyncOpenAI)]
    assert len(clients) == 2
    assert state.exchanged == []


async def test_ordinary_azure_sdk_context_does_not_select_oidc(monkeypatch, native_azure_oidc):
    from litellm.llms.azure import common_utils as azure_common

    litellm_handler._install_azure_oidc_bridge()
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    monkeypatch.setattr(
        azure_common, "get_secret_str", lambda name: "outside-token" if name == "AZURE_AD_TOKEN" else None
    )
    context = litellm_handler._azure_oidc_request.set({
        "selector": None, "dispatch_token": "owned-token", "generated_guard": True,
    })
    try:
        assert azure_common.get_azure_ad_token({}) == "outside-token"
        params = azure_common.GenericLiteLLMParams(api_key=DUMMY_LITELLM_API_KEY, azure_ad_token="owned-token")
        assert azure_common.BaseAzureLLM._base_validate_azure_environment({}, params) == {
            "api-key": DUMMY_LITELLM_API_KEY,
        }
    finally:
        litellm_handler._azure_oidc_request.reset(context)


@pytest.mark.parametrize("concurrent", (False, True))
async def test_native_azure_ad_responses_context(monkeypatch, native_azure_oidc, concurrent):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    state.use_responses()
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    handlers = []
    for token in ("first-token", "second-token"):
        monkeypatch.setenv("AZURE_AD_TOKEN", token)
        handlers.append(LiteLLMAIHandler())
    monkeypatch.setattr(litellm, "api_key", "foreign-key")
    barrier = asyncio.Event()
    arrived = 0
    native_send = httpx.AsyncClient.send

    async def send(client, request, **kwargs):
        nonlocal arrived
        arrived += 1
        if arrived == 2:
            barrier.set()
        if concurrent:
            await barrier.wait()
        return await native_send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    if concurrent:
        await asyncio.gather(*(handler.probe_completion("azure/responses/gpt-4o") for handler in handlers))
    else:
        for handler in handlers:
            await handler.probe_completion("azure/responses/gpt-4o")
    assert sorted(request.headers["authorization"] for request in state.sent) == [
        "Bearer first-token", "Bearer second-token",
    ]
    assert litellm_handler._azure_ad_responses_request.get() is None
    params = azure_common.GenericLiteLLMParams(azure_ad_token="outside-token")
    assert azure_common.BaseAzureLLM._base_validate_azure_environment({}, params) == {"api-key": "foreign-key"}


@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_azure_ad_responses_rejects_implicit_discovery(monkeypatch, native_azure_oidc, guard_key):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    provider = MagicMock(side_effect=AssertionError("Implicit discovery must not run"))
    monkeypatch.setattr(azure_common, "get_azure_ad_token_provider", provider)
    with pytest.raises(litellm.APIConnectionError, match="implicit Azure AD credential discovery"):
        await state.invoke(handler, model="azure/responses/gpt-4o", guard_key=guard_key)
    provider.assert_not_called()
    assert state.sent == []
    assert litellm_handler._azure_ad_responses_request.get() is None


@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_azure_ad_responses_propagates_companion_failure(monkeypatch, native_azure_oidc, guard_key):
    import azure.identity

    state = native_azure_oidc
    monkeypatch.setenv("AZURE_AD_TOKEN", "owned-ad-token")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    handler = LiteLLMAIHandler()
    provider = MagicMock(side_effect=RuntimeError("synthetic captured provider failure"))
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", lambda *args: provider)
    with pytest.raises(litellm.APIConnectionError, match="synthetic captured provider failure"):
        await state.invoke(handler, model="azure/responses/gpt-4o", guard_key=guard_key)
    provider.assert_called_once()
    assert state.sent == state.exchanged == []
    assert litellm_handler._azure_ad_responses_request.get() is None


@pytest.mark.parametrize("transport", ("chat", "v1", "responses"))
@pytest.mark.parametrize("source", ("client_secret", "password"))
@pytest.mark.parametrize("timing", ("late", "initial"))
@pytest.mark.parametrize("guard_key", (False, True))
async def test_native_azure_oidc_auth_sources(monkeypatch, native_azure_oidc, transport, source, timing, guard_key):
    import azure.identity

    state = native_azure_oidc
    if transport == "v1":
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
            "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
            "OPENAI.API_VERSION": "v1",
        }))
        state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    if timing == "initial":
        if source == "client_secret":
            monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
        else:
            monkeypatch.setenv("AZURE_USERNAME", "owned-user")
            monkeypatch.setenv("AZURE_PASSWORD", "owned-password")
    handler = LiteLLMAIHandler()
    if source == "client_secret":
        monkeypatch.setenv("AZURE_CLIENT_SECRET", "foreign-secret")
        credential_name = "ClientSecretCredential"
    else:
        monkeypatch.setenv("AZURE_USERNAME", "foreign-user")
        monkeypatch.setenv("AZURE_PASSWORD", "foreign-password")
        credential_name = "UsernamePasswordCredential"
    constructor = MagicMock(wraps=getattr(azure.identity, credential_name))
    monkeypatch.setattr(azure.identity, credential_name, constructor)
    provider = MagicMock(return_value=lambda: "provider-token")
    monkeypatch.setattr(azure.identity, "get_bearer_token_provider", provider)
    model = "azure/gpt-4o"
    if transport == "responses":
        state.use_responses()
        model = "azure/responses/gpt-4o"
    expected = "provider-token" if timing == "initial" and transport in {"v1", "responses"} else "exchanged-token-1"
    assert await state.invoke(handler, guard_key=guard_key, model=model) == f"Bearer {expected}"
    if timing == "late":
        provider.assert_not_called()
        constructor.assert_not_called()
    else:
        provider.assert_called_once()
        constructor.assert_called_once()
        if source == "client_secret":
            assert constructor.call_args.args == ("owned-tenant", "owned-client", "owned-secret")
        else:
            assert constructor.call_args.kwargs["username"] == "owned-user"
            assert constructor.call_args.kwargs["password"] == "owned-password"


@pytest.mark.parametrize("transport", ("v1", "responses"))
@pytest.mark.parametrize("source", ("client_secret", "password"))
@pytest.mark.parametrize("warm", (False, True))
async def test_native_azure_oidc_companion_authority(monkeypatch, native_azure_oidc, transport, source, warm):
    from azure.core.credentials import AccessTokenInfo
    from azure.identity import ClientSecretCredential, UsernamePasswordCredential
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    client_id = f"owned-client-{transport}-{source}-{warm}"
    monkeypatch.setenv("AZURE_CLIENT_ID", client_id)
    if source == "client_secret":
        monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    else:
        monkeypatch.setenv("AZURE_USERNAME", "owned-user")
        monkeypatch.setenv("AZURE_PASSWORD", "owned-password")
    selected_authorities = []

    def acquire_token(credential, *scopes, **kwargs):
        # Keep native factories, credential construction and bearer-token policy;
        # intercept acquisition only after Azure Identity has selected authority.
        selected_authorities.append(credential._authority)
        # Force policy refresh so a reused provider must retain its authority.
        return AccessTokenInfo(f"provider-{credential._authority.split('//')[-1]}", 0)

    monkeypatch.setattr(ClientSecretCredential, "get_token_info", acquire_token)
    monkeypatch.setattr(UsernamePasswordCredential, "get_token_info", acquire_token)
    if warm and source == "client_secret":
        monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign-authority.example")
        # Seed the real native provider cache outside the request bridge.
        outside_provider = azure_common.get_azure_ad_token_from_entra_id(
            "owned-tenant", client_id, "owned-secret", state.inputs["AZURE_SCOPE"],
        )
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", state.inputs["AZURE_AUTHORITY_HOST"])
    model = "azure/gpt-4o"
    if transport == "v1":
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
            "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
            "OPENAI.API_VERSION": "v1",
        }))
        state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    else:
        state.use_responses()
        model = "azure/responses/gpt-4o"
    first = LiteLLMAIHandler()
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign-authority.example")
    assert await state.invoke(first, model=model) == "Bearer provider-owned-authority.example"
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://second-authority.example")
    second = LiteLLMAIHandler()
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign-authority.example")
    assert await state.invoke(second, model=model) == "Bearer provider-second-authority.example"
    assert await state.invoke(first, model=model) == "Bearer provider-owned-authority.example"
    assert set(selected_authorities) == {"https://owned-authority.example", "https://second-authority.example"}
    if warm and source == "client_secret":
        assert azure_common.get_azure_ad_token_from_entra_id(
            "owned-tenant", client_id, "owned-secret", state.inputs["AZURE_SCOPE"],
        ) is outside_provider


@pytest.mark.parametrize("source", ("client_secret", "password"))
@pytest.mark.parametrize("captured", (None, ""))
async def test_native_azure_oidc_companion_authority_default(monkeypatch, native_azure_oidc, source, captured):
    from azure.core.credentials import AccessTokenInfo
    from azure.identity import ClientSecretCredential, UsernamePasswordCredential

    state = native_azure_oidc
    if captured is None:
        monkeypatch.delenv("AZURE_AUTHORITY_HOST")
    else:
        monkeypatch.setenv("AZURE_AUTHORITY_HOST", captured)
    if source == "client_secret":
        monkeypatch.setenv("AZURE_CLIENT_SECRET", "owned-secret")
    else:
        monkeypatch.setenv("AZURE_USERNAME", "owned-user")
        monkeypatch.setenv("AZURE_PASSWORD", "owned-password")
    authorities = []

    def acquire_token(credential, *scopes, **kwargs):
        authorities.append(credential._authority)
        return AccessTokenInfo("public-cloud-provider", 4102444800)

    monkeypatch.setattr(ClientSecretCredential, "get_token_info", acquire_token)
    monkeypatch.setattr(UsernamePasswordCredential, "get_token_info", acquire_token)
    state.use_responses()
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("AZURE_AUTHORITY_HOST", "https://foreign-authority.example")
    if captured == "":
        with pytest.raises(litellm.APIConnectionError, match="nonempty captured authority"):
            await state.invoke(handler, model="azure/responses/gpt-4o")
        assert authorities == state.sent == state.exchanged == []
    else:
        assert await state.invoke(handler, model="azure/responses/gpt-4o") == "Bearer public-cloud-provider"
        assert authorities == ["https://login.microsoftonline.com"]


@pytest.mark.parametrize("identity", ("same", "authority", "scope"))
@pytest.mark.parametrize("version", ("2024-06-01", "v1"))
async def test_native_azure_oidc_bridge_sdk_cache(monkeypatch, native_azure_oidc, identity, version):
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", True)
    provider = MagicMock(side_effect=AssertionError("OIDC must not create an additional credential provider"))
    monkeypatch.setattr(azure_common, "get_azure_ad_token_provider", provider)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": "https://owned.openai.azure.com",
        "OPENAI.API_VERSION": version,
    }))
    if version == "v1":
        state.expected_url = "https://owned.openai.azure.com/openai/v1/chat/completions"
    first = LiteLLMAIHandler()
    assert await state.invoke(first, guard_key=False) == "Bearer exchanged-token-1"
    client_types = (openai.AsyncAzureOpenAI, openai.AsyncOpenAI)
    clients = [value for value in litellm.in_memory_llm_clients_cache.cache_dict.values()
               if isinstance(value, client_types)]
    assert len(clients) == 1
    if identity == "same":
        monkeypatch.delenv("PR_AGENT_TEST_OIDC_ASSERTION")
    else:
        field = "AZURE_AUTHORITY_HOST" if identity == "authority" else "AZURE_SCOPE"
        monkeypatch.setenv(field, "https://second.example")
    second = LiteLLMAIHandler()
    expected_count = 1 if identity == "same" else 2
    assert await state.invoke(second, guard_key=False) == f"Bearer exchanged-token-{expected_count}"
    assert await state.invoke(first, guard_key=False) == "Bearer exchanged-token-1"
    cached = [value for value in litellm.in_memory_llm_clients_cache.cache_dict.values()
              if isinstance(value, client_types)]
    assert len(cached) == expected_count
    assert any(value is clients[0] for value in cached)
    assert len(state.exchanged) == expected_count
    if identity == "authority":
        assert state.exchanged[1][0] == "https://second.example/owned-tenant/oauth2/v2.0/token"
    elif identity == "scope":
        assert state.exchanged[1][1]["scope"] == "https://second.example"
    provider.assert_not_called()


@pytest.mark.parametrize("stream", (False, True))
async def test_native_azure_oidc_bridge_text(monkeypatch, native_azure_oidc, stream):
    state = native_azure_oidc
    state.response_kind, state.stream = "text", stream
    model = "azure_text/gpt-3.5-turbo-instruct"
    state.expected_url = (
        "https://owned.openai.azure.com/openai/deployments/gpt-3.5-turbo-instruct/completions?api-version=2024-06-01"
    )
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("AZURE_TENANT_ID", "foreign-tenant")
    params = handler._get_provider_request_params(model)
    try:
        response = await handler._acompletion(
            model=params.pop("model", model), messages=[{"role": "user", "content": "test"}], stream=stream, **params,
        )
    finally:
        assert litellm_handler._azure_oidc_request.get() is None
        assert len(state.exchanged) == 1
        assert state.exchanged[0][0] == "https://owned-authority.example/owned-tenant/oauth2/v2.0/token"
        assert state.exchanged[0][1]["client_id"] == "owned-client"
    if stream:
        monkeypatch.setenv("AZURE_CLIENT_ID", "foreign-after-return")
        assert [chunk async for chunk in response]
    assert len(state.sent) == len(state.exchanged) == 1
    assert state.sent[0].headers.get_list("authorization") == ["Bearer exchanged-token-1"]
    assert litellm_handler._azure_oidc_request.get() is None


@pytest.mark.parametrize(("transport", "key_source"), (
    ("cloudflare", "setting"), ("cloudflare", "header"), ("responses", "setting"),
))
@pytest.mark.parametrize("api_key", ("owned-key", "dummy_key"))
async def test_native_azure_oidc_bridge_api_key_winner(monkeypatch, native_azure_oidc, transport, key_source, api_key):
    state = native_azure_oidc
    endpoint = "https://owned.openai.azure.com"
    model = "azure/responses/gpt-4o"
    if transport == "cloudflare":
        endpoint = "https://gateway.ai.cloudflare.com/v1/account/gateway/azure-openai/resource"
        model = "azure/gpt-4o"
        state.expected_url = f"{endpoint}/gpt-4o/chat/completions?api-version=2024-06-01"
    else:
        state.response_kind = "responses"
        state.expected_url = f"{endpoint}/openai/v1/responses?api-version=preview"
    settings = {
        "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": endpoint, "OPENAI.API_VERSION": "2024-06-01",
        "OPENAI.KEY": api_key if key_source == "setting" else None,
        "LITELLM.EXTRA_HEADERS": json.dumps({"api-key": api_key}) if key_source == "header" else None,
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(settings))
    handler = LiteLLMAIHandler()
    monkeypatch.delenv("PR_AGENT_TEST_OIDC_ASSERTION")
    state.expected_api_key = api_key
    assert await state.invoke(handler, guard_key=key_source == "header" and transport == "cloudflare",
                              model=model) is None
    assert len(state.sent) == 1
    assert state.sent[0].headers.get_list("authorization") == []
    assert state.exchanged == []


@pytest.mark.parametrize("action", ("outside", "alias", "error"))
async def test_native_azure_oidc_bridge_context(monkeypatch, native_azure_oidc, action):
    from litellm.llms.azure import azure as azure_module
    from litellm.llms.azure import common_utils as azure_common

    state = native_azure_oidc
    handler = LiteLLMAIHandler()
    assert await state.invoke(handler, guard_key=False) == "Bearer exchanged-token-1"
    assert litellm_handler._azure_oidc_request.get() is None
    if action == "outside":
        monkeypatch.setenv("AZURE_TENANT_ID", "outside-tenant")
        state.ambient = dict(os.environ)
        token = await asyncio.to_thread(
            azure_common.get_azure_ad_token_from_oidc, "oidc/env/PR_AGENT_TEST_OIDC_ASSERTION",
            "outside-client", None, "outside-scope",
        )
        assert token == "exchanged-token-2"
        assert state.exchanged[1][0] == "https://owned-authority.example/outside-tenant/oauth2/v2.0/token"
        assert state.exchanged[1][1]["client_id"] == "outside-client"
        assert state.exchanged[1][1]["scope"] == "outside-scope"
    elif action == "alias":
        monkeypatch.setattr(azure_module, "get_azure_ad_token_from_oidc", lambda *args, **kwargs: "unsafe")
        with pytest.raises(RuntimeError, match="(?i)replaced|incompatible"):
            await state.invoke(handler, guard_key=False)
        assert len(state.exchanged) == 1
    else:
        monkeypatch.setenv("AZURE_SCOPE", "second-scope")
        second = LiteLLMAIHandler()
        state.status = 401
        with pytest.raises(litellm.AuthenticationError):
            await state.invoke(second, guard_key=False)
        assert len(state.exchanged) == 2
    assert len(state.sent) == 1
    assert litellm_handler._azure_oidc_request.get() is None


async def _call(handler, model):
    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        await handler.chat_completion(model=model, system="sys", user="usr")
    return mock_call.call_args.kwargs


@pytest.mark.parametrize(("module_name", "symbol"), (
    ("litellm.llms.anthropic.common_utils", "AnthropicModelInfo"),
    ("litellm.llms.openai_like.json_loader", "JSONProviderRegistry"),
    ("litellm.utils", "_get_model_info_helper"),
))
async def test_missing_private_import_preserves_module_and_fails_closed(monkeypatch, module_name, symbol):
    import builtins
    import importlib.util

    spec = importlib.util.spec_from_file_location("_isolated_litellm_handler", litellm_handler.__file__)
    module = importlib.util.module_from_spec(spec)
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == module_name and symbol in fromlist and (globals or {}).get("__name__") == spec.name:
            raise ImportError("Unavailable private interface")
        return original_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as scoped:
        scoped.setattr(builtins, "__import__", guarded_import)
        spec.loader.exec_module(module)
    assert getattr(module, symbol) is None
    monkeypatch.setattr(module, "get_settings", lambda: _make_settings())
    if symbol == "JSONProviderRegistry":
        with pytest.raises(RuntimeError, match="JSONProviderRegistry.*request isolation"):
            module.LiteLLMAIHandler()
        return
    # The guarded interfaces moved to cloud_auth, which resolves the handler's slot
    # values at call time; point those lookups at the isolated module to prove its
    # fail-closed guards fire on the missing private interface.
    from pr_agent.algo.ai_handlers import cloud_auth

    with monkeypatch.context() as scoped:
        scoped.setattr(cloud_auth, "_handler_module", module)
        if symbol == "AnthropicModelInfo":
            with pytest.raises(RuntimeError, match="AnthropicModelInfo.*request isolation"):
                module._install_anthropic_auth_token_bridge()
        else:
            with pytest.raises(RuntimeError, match="_get_model_info_helper.*request isolation"):
                module._uses_openai_responses_transport("gpt-4o", "openai")
        handler = module.LiteLLMAIHandler()
        completion = AsyncMock(return_value=_mock_response())
        scoped.setattr(module, "acompletion", completion)
        if symbol == "AnthropicModelInfo":
            with pytest.raises(RuntimeError, match="AnthropicModelInfo.*request isolation"):
                await handler.probe_completion("anthropic/claude-sonnet-4")
            completion.assert_not_called()
            await handler.probe_completion("gpt-4o")
        else:
            with pytest.raises(RuntimeError, match="_get_model_info_helper.*request isolation"):
                await handler.probe_completion("gpt-4o")
            completion.assert_not_called()
            assert module._uses_openai_responses_transport("openai/responses/gpt-4o", "openai")
            assert not module._uses_openai_responses_transport("ft:babbage-002:example", "openai")
            await handler.probe_completion("anthropic/claude-sonnet-4")


@pytest.mark.parametrize("method", ("list_providers", "get", "exists"))
def test_incomplete_registry_fails_before_snapshot(monkeypatch, method):
    registry = type("Registry", (), {
        name: staticmethod(lambda *args: ()) for name in ("list_providers", "get", "exists")
    })
    setattr(registry, method, None)
    with monkeypatch.context() as scoped:
        scoped.setattr(litellm_handler, "JSONProviderRegistry", registry)
        settings = MagicMock(side_effect=AssertionError("Do not start constructing snapshots"))
        scoped.setattr(litellm_handler, "get_settings", settings)
        with pytest.raises(RuntimeError, match="JSONProviderRegistry"):
            LiteLLMAIHandler()
        settings.assert_not_called()


@pytest.mark.parametrize("method", ("get_api_key", "get_auth_token"))
def test_incomplete_anthropic_interface_does_not_install_partial_bridge(monkeypatch, method):
    info = type("ModelInfo", (), {
        name: staticmethod(lambda value=None: value) for name in ("get_api_key", "get_auth_token")
    })
    setattr(info, method, None)
    originals = (info.get_api_key, info.get_auth_token)
    with monkeypatch.context() as scoped:
        scoped.setattr(litellm_handler, "AnthropicModelInfo", info)
        with pytest.raises(RuntimeError, match="AnthropicModelInfo"):
            litellm_handler._install_anthropic_auth_token_bridge()
        assert (info.get_api_key, info.get_auth_token) == originals


def test_noncallable_model_info_helper_does_not_silently_choose_transport(monkeypatch):
    monkeypatch.setattr(litellm_handler, "_get_model_info_helper", object())
    with pytest.raises(RuntimeError, match="_get_model_info_helper"):
        litellm_handler._uses_openai_responses_transport("gpt-4o", "openai")


def test_provider_environment_tables_cover_known_or_legacy_transports():
    # LiteLLM retains explicit transports for these providers outside provider_list.
    legacy_transports = {"aleph_alpha", "anyscale"}
    known_providers = set(litellm.provider_list) | set(litellm_handler.JSONProviderRegistry.list_providers())
    for table in (litellm_handler.PROVIDER_API_KEY_ENV_VARS, litellm_handler.PROVIDER_API_BASE_ENV_VARS):
        assert set(table) <= known_providers | legacy_transports


def test_moved_provider_tables_remain_exposed_on_handler():
    from pr_agent.algo.ai_handlers import cloud_auth

    for name in (
        "OPENAI_COMPATIBLE_REQUEST_PROVIDERS",
        "OPENAI_RAW_HTTP_REQUEST_PROVIDERS",
        "MANAGED_AUTH_REQUEST_PROVIDERS",
    ):
        assert getattr(litellm_handler, name) is getattr(cloud_auth, name)


def test_moved_text_completion_transport_helper_remains_exposed_on_handler():
    from pr_agent.algo.ai_handlers import cloud_auth

    helper = litellm_handler._uses_openai_text_completion_transport
    assert helper is cloud_auth._uses_openai_text_completion_transport
    assert helper("gpt-3.5-turbo-instruct", "text-completion-openai")
    assert helper("ft:babbage-002:example", "openai")
    assert not helper("gpt-4o", "openai")


async def _invoke_chat_or_probe(handler, model, entrypoint, **options):
    if entrypoint == "chat":
        return await handler.chat_completion(model, "sys", "usr", **options)
    return await handler.probe_completion(model, **options)


def _observe_openai_sdk_clients(monkeypatch):
    from litellm.llms.openai.openai import OpenAIChatCompletion

    clients = []
    native_factory = OpenAIChatCompletion._get_openai_client

    def observe_client(self, *args, **kwargs):
        client = native_factory(self, *args, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(OpenAIChatCompletion, "_get_openai_client", observe_client)
    return clients


@asynccontextmanager
async def _native_chat_logging_worker(monkeypatch):
    from litellm.litellm_core_utils import logging_worker

    worker = logging_worker.LoggingWorker()
    atexit.unregister(worker._flush_on_exit)
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", worker)
    try:
        yield
    finally:
        try:
            # LiteLLM schedules the task that enqueues logging after completion.
            await asyncio.sleep(0)
            await worker.flush()
        finally:
            await worker.stop()


class _TransportReached(BaseException):
    """Stop a captured native request at the HTTP boundary."""


def _intercept_native_send(monkeypatch):
    requests = []

    async def send(client, request, **kwargs):
        requests.append(request)
        raise _TransportReached

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return requests


@pytest.mark.parametrize("provider", ("aleph_alpha", "anyscale"))
@pytest.mark.parametrize("initial_key", (None, "handler-key"))
async def test_legacy_provider_transport_uses_request_local_credentials(monkeypatch, provider, initial_key):
    monkeypatch.setattr(openai, "organization", None)
    settings = _make_settings()
    settings.litellm.custom_llm_provider = provider
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    key_variable = "ALEPH_ALPHA_API_KEY" if provider == "aleph_alpha" else "ANYSCALE_API_KEY"
    base_variable = "ALEPH_ALPHA_API_BASE" if provider == "aleph_alpha" else "ANYSCALE_API_BASE"
    api_base = "https://handler.example/v1"
    monkeypatch.setenv(base_variable, api_base)
    if initial_key:
        monkeypatch.setenv(key_variable, initial_key)
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(key_variable, "another-handler-key")
    monkeypatch.setenv(base_variable, "https://another-handler.example/v1")
    monkeypatch.setattr(litellm, "api_key", "another-global-key")
    monkeypatch.setattr(litellm, "aleph_alpha_key", "another-aleph-key")
    captured = []

    def respond(request):
        captured.append(request)
        if provider == "aleph_alpha":
            payload = {"completions": [{"completion": "ok", "finish_reason": "stop"}]}
        else:
            payload = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, request=request, json=payload)

    def post(url, *, headers, data, stream):
        return respond(httpx.Request("POST", url, headers=headers, content=data))

    async def send(client, request, **kwargs):
        return respond(request)

    # Keep PR-Agent and LiteLLM dispatch/authentication real; intercept only HTTP.
    monkeypatch.setattr(litellm.module_level_client, "post", post)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        content, finish_reason = await handler.chat_completion(model="model", system="sys", user="usr")

    assert (content, finish_reason) == ("ok", "stop")
    assert len(captured) == 1
    expected_url = api_base if provider == "aleph_alpha" else f"{api_base}/chat/completions"
    assert str(captured[0].url) == expected_url
    assert captured[0].headers["authorization"] == f"Bearer {initial_key or DUMMY_LITELLM_API_KEY}"


_TOGETHER_CHAT = ("together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo", "TOGETHERAI", "TOGETHER_AI_API_BASE")
_XAI_CHAT = ("xai/grok-3-mini", "XAI", "XAI_API_BASE")
_MISTRAL_CHAT = ("mistral/mistral-small-latest", "MISTRAL", "MISTRAL_AZURE_API_BASE")
_MISTRAL_SMALL_4 = "mistral-small-2603"
_MISTRAL_STANDARD = ".00000135"


@pytest.mark.parametrize(("model", "key_prefix", "base_env", "variant", "entrypoint", "with_headers",
                          "extra_usage", "costs", "served_model"), (
    *((*case, variant, "chat", True, {}, None, None) for case, variant in product((
        _MISTRAL_CHAT, _TOGETHER_CHAT, _XAI_CHAT,
        ("deepseek/deepseek-chat", "DEEPSEEK", "DEEPSEEK_API_BASE"),
        ("fireworks_ai/accounts/fireworks/models/llama-v3p3-70b-instruct", "FIREWORKS_AI", "FIREWORKS_API_BASE"),
        ("perplexity/sonar", "PERPLEXITYAI", "PERPLEXITY_API_BASE"),
        ("cerebras/llama-3.3-70b", "CEREBRAS", "CEREBRAS_API_BASE"),
        ("volcengine/doubao-pro-32k", "VOLCENGINE", "VOLCENGINE_API_BASE"),
    ), ("default", "override", "full")) if not (case[1] == "MISTRAL" and variant == "full")),
    *((*case, variant, "chat", True, reported, expected, None) for case, variant, reported, expected in (
        (_XAI_CHAT, "default", {"cost_in_usd_ticks": 37756000, "cost": .03}, (".0037756", ".0037756")),
        (_XAI_CHAT, "direct", {"cost_in_usd_ticks": 123456789012345678},
         ("12345678.901234567", "12345678.9012345678")),
        (_XAI_CHAT, "direct", {"cost_in_usd_ticks": 1}, (".0000000001", ".0000000001")),
        (_XAI_CHAT, "direct_terminal", {"cost_in_usd_ticks": 0, "cost": .03}, (None, None)),
        (_XAI_CHAT, "direct_terminal", {"cost_in_usd_ticks": 10000}, (".000001", ".000001")),
        (_XAI_CHAT, "default", {"cost_in_usd_ticks": 1, "response_cost": .02, "cost": .03}, (".02", ".02")),
        (_XAI_CHAT, "default", {"cost": .03}, (".03", ".03")),
        *((_XAI_CHAT, "default", {"cost_in_usd_ticks": tick, "cost": .03}, (".03", ".03"))
          for tick in (True, -1, "1", 1.25)),
        (_XAI_CHAT, "override", {"cost_in_usd_ticks": 10000}, (".000001", None)),
        (_XAI_CHAT, "override", {"cost_in_usd_ticks": 10000, "cost": .03}, (".000001", ".03")),
        (_XAI_CHAT, "cost_disabled", {"cost_in_usd_ticks": 10000}, (None, None)),
        (_TOGETHER_CHAT, "default", {"cost_in_usd_ticks": 10000, "cost": .03}, (".03", ".03")),
    )),
    *((*_MISTRAL_CHAT, location, "chat", True,
       {} if usage is None else {"service_tier": "standard", **usage}, costs, served)
      for location, usage, costs, served in (
        *((location, {}, (_MISTRAL_STANDARD, _MISTRAL_STANDARD), _MISTRAL_SMALL_4)
          for location in ("default", "mistral_origin", "mistral_versioned")),
        ("default", {}, (_MISTRAL_STANDARD, None), None),
        ("default", {}, (".0000165", None), "mistral-medium-2604"),
        *((location, {}, (_MISTRAL_STANDARD, None), _MISTRAL_SMALL_4)
          for location in ("mistral_foreign_reply", "mistral_tier_conflict", "override")),
        *(("default", usage, (_MISTRAL_STANDARD, None), _MISTRAL_SMALL_4) for usage in (
            {"service_tier": "priority", "_mistral_standard_text_counts": [1, 2]}, None,
            {"service_tier": "priority"}, {"total_tokens": 4}, {"prompt_tokens_details": {"audio_tokens": 1}},
            {"prompt_tokens_details": {"cached_tokens": False}},
        )),
        ("default", {"prompt_tokens_details": {"cached_tokens": 64}, "prompt_tokens": 100, "total_tokens": 102},
         (".0000075600000000000005", ".00000756"), _MISTRAL_SMALL_4),
        ("default", {"completion_tokens_details": {"reasoning_tokens": 1}},
         (_MISTRAL_STANDARD, _MISTRAL_STANDARD), _MISTRAL_SMALL_4),
        ("default", {"service_tier": "priority", "cost": .03}, (".03", ".03"), _MISTRAL_SMALL_4),
        ("cost_disabled", {"cost": .03}, (None, None), _MISTRAL_SMALL_4),
    )),
    *(("mistral/mistral-medium-latest", *_MISTRAL_CHAT[1:], "default", "chat", True,
       {"service_tier": "standard", "prompt_tokens": 100, "total_tokens": 102, **usage}, costs, served)
      for usage, costs, served in (
        *((usage, costs, served) for served, (usage, costs) in product(("mistral-medium-2604", "mistral-medium-3-5"), (
            ({}, (".00016500000000000003", ".000165")),
            ({"prompt_tokens_details": {"cached_tokens": 64}}, (".0000786", ".0000786")),
        ))),
        ({}, (".00016500000000000003", None), "mistral-medium-latest"),
        ({}, (".000016199999999999997", None), _MISTRAL_SMALL_4),
        ({"cache_read_input_tokens": 1}, (".00016365000000000002", None), "mistral-medium-2604"),
        ({"prompt_tokens_details": {"cached_tokens": 101}}, (".00003015", None), "mistral-medium-2604"),
    )),
    *((f"{name}/model", name.upper(), f"{name.upper()}_API_BASE", variant, "chat", True, {}, None, None)
      for name, variant in product(
        ("hosted_vllm", "lm_studio", "llamafile", "docker_model_runner"),
        ("override", "full", "keyless", "guarded", "default", "double_slash"),
    ) if (variant != "default" or name in ("llamafile", "docker_model_runner"))
       and (variant != "double_slash" or name != "hosted_vllm")),
    *((*_TOGETHER_CHAT, "together", entrypoint, with_headers, {}, None, None)
      for entrypoint, with_headers in product(("chat", "probe"), (False, True))),
    ("vendor/model", "OPENAI", "OPENAI_API_BASE", "full", "chat", True, {}, None, None),
    ("custom_openai/my-model", "OPENAI", "OPENAI_API_BASE", "double_slash", "chat", True, {}, None, None),
))
@pytest.mark.usefixtures("native_endpoint_runtime")
async def test_named_compatible_chat_wire(monkeypatch, model, key_prefix, base_env, variant, entrypoint, with_headers,
                                          extra_usage, costs, served_model):
    base_url = {**dict.fromkeys(("default", "cost_disabled", "mistral_foreign_reply", "mistral_tier_conflict")),
        "direct": "https://api.x.ai/v1", "direct_terminal": "https://api.x.ai/v1/chat/completions/",
        "mistral_origin": "https://api.mistral.ai", "mistral_versioned": "https://api.mistral.ai/v1/",
        "full": "https://owned.invalid/relay/chat/completions/", "together": "https://owned.invalid/v1",
        "double_slash": "https://owned.invalid/v1//",
    }.get(variant, "https://owned.invalid/gateway/v2")
    custom = key_prefix == "OPENAI"
    overrides = {"LITELLM.EXTRA_HEADERS": '{"X-Request":"handler-value"}' if with_headers else None,
                 "config.output_run_cost": costs is not None and variant != "cost_disabled"}
    if custom:
        overrides.update({"OPENAI.API_BASE": base_url, "OPENAI.KEY": "handler-key"})
        monkeypatch.setenv("OPENAI_ORG_ID", "captured-org")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "captured-project")
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Sdk: captured-sdk")
    settings = _make_settings(overrides)
    if custom and not model.startswith("custom_openai/"):
        settings.litellm.custom_llm_provider = "custom_openai"
    settings.config.reasoning_effort = "medium" if variant != "together" else None
    settings.config.get = {"max_output_tokens": 4096 if variant in ("override", "full") else 0}.get
    for module in (litellm_handler, litellm_helpers, agent_ai_handler):
        monkeypatch.setattr(module, "get_settings", lambda **_: settings)
    monkeypatch.setattr(litellm_handler, "fetch_model_context", AsyncMock(return_value=None))
    key_env = f"{key_prefix}_API_KEY"
    if variant not in ("keyless", "guarded"):
        monkeypatch.setenv(key_env, "handler-key")
    if base_url is not None:
        monkeypatch.setenv(base_env, base_url)
    handler = LiteLLMAIHandler()
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    if custom:
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Foreign: late")
    if variant != "keyless":
        monkeypatch.setenv(key_env, "another-handler-key")
    if base_url is not None:
        monkeypatch.setenv(base_env, "https://another-handler.invalid/v1")
    sent = []

    def respond(request):
        sent.append((str(request.url), request.method, json.loads(request.content), request.extensions["timeout"],
                     [request.headers.get_list(name) for name in (
                         "authorization", "x-request", "openai-organization", "openai-project", "x-sdk", "x-foreign",
                     )]))
        response = _sdk_chat_response(request, model=served_model or model.partition("/")[2],
                                      content=" visible result ", completion_tokens=2, **extra_usage)
        if variant == "mistral_foreign_reply" and len(sent) > 1:
            response.request = httpx.Request(request.method, request.url.copy_with(host="foreign.invalid"),
                                            headers=request.headers)
        if variant == "mistral_tier_conflict":
            return httpx.Response(200, request=request, json={**response.json(), "service_tier": "priority"})
        return response
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.AsyncClient, "send", lambda client, request, **_: transport.handle_async_request(request))
    monkeypatch.setattr(httpx.Client, "send", lambda client, request, **_: transport.handle_request(request))
    run = init_run_details()
    legacy = await _invoke_chat_or_probe(handler, model, entrypoint)
    assert len(sent) == 1
    bearer = {"keyless": {"llamafile": "fake-api-key", "docker_model_runner": "dummy-key"}.get(
        model.partition("/")[0], "dummy_key"), "guarded": "dummy_key"}.get(variant, "handler-key")
    account_headers = [["captured-org"], ["captured-project"], ["captured-sdk"]] if custom else [[], [], []]
    assert sent[0][-1] == [[f"Bearer {bearer}"], ["handler-value"] if with_headers else [], *account_headers, []]
    if variant in ("together", "mistral_origin", "mistral_versioned"):
        assert sent[0][0] == f"{base_url.rstrip('/').removesuffix('/v1')}/v1/chat/completions"
    if entrypoint == "probe":
        return
    assert legacy == (" visible result ", "stop")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign\nX-Foreign: unexpected")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://foreign.invalid")
    kwargs = handler._get_provider_request_params(model, provider=routes[0].provider)
    sdk = handler._sdk_header_defaults
    account = dict(organization=sdk["organization"], project=sdk["project"], default_headers=sdk["custom_headers"])
    result, usage = await complete_prepared_chat(
        plans[0], routes[0], base_url=kwargs.get("api_base") or "",
        api_key="" if variant == "keyless" else kwargs["api_key"], extra_headers=_prepared_sdk_headers(kwargs),
        http_client_factory=lambda: httpx.AsyncClient(transport=transport),
        **(account if custom else {}),
    )
    assert len(sent) == 2 and sent[0] == sent[1]
    assert (result.text, result.finish_reason) == legacy
    expected_usage = (extra_usage.get("prompt_tokens", 1), 2, extra_usage.get("total_tokens", 3))
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == expected_usage
    if costs is not None:
        legacy_cost, candidate_cost = (Decimal(cost) if cost is not None else None for cost in costs)
        assert (run.known_cost_call_count, run.total_cost_usd) == (bool(legacy_cost), legacy_cost or Decimal(0))
        assert result.cost_usd == candidate_cost


@pytest.mark.parametrize(("model", "base_url", "options"), (
    ("volcengine/responses/doubao-pro-32k", "", {}), ("volcengine/doubao-pro-32k", "", {"seed": 1}),
    ("volcengine/doubao-pro-32k", "", {"streaming": True}),
    *((f"{name}/model", "", {}) for name in ("hosted_vllm", "lm_studio")),
    ("hosted_vllm/model", "https://owned.invalid/chat/completions/v1", {}),
    ("custom_openai/my-model", "", {}),
    ("custom_openai/my-model", "https://owned.invalid/v1", {"streaming": True}),
    ("custom_openai/responses/my-model", "https://owned.invalid/v1", {}),
    ("custom_openai", "https://owned.invalid/v1", {}),
    ("custom_openai/my-model", "https://owned.invalid/v1", {"default_headers": {"API-Key": "foreign"}}),
    ("mistral-small-latest", "https://owned.invalid/v1", {"route_provider": "mistral"}),
    (_MISTRAL_CHAT[0], "", {"service_tier": "auto"}),
    (_MISTRAL_CHAT[0], "", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}]}),
    ("openai/responses/gpt-5.2", "", {"reasoning_effort": "medium"}),
    *(("openai/responses/gpt-6.1-sol", "", {"reasoning_effort": effort}) for effort in ("none", "minimal", None)),
    *(("openai/responses/o3", "", {"reasoning_effort": "low", **option}) for option in (
        {"streaming": True}, {"extra_body_reasoning_effort": "low"}, {"thinking": {"type": "enabled"}},
        {"temperature": 0.2},
    )),
))
async def test_named_compatible_chat_rejects_unverified_requests(model, base_url, options):
    options = options.copy()
    provider = options.pop("route_provider", model.partition("/")[0])
    default_headers = options.pop("default_headers", None)
    request = replace(CompletionRequest(model, model, [{"role": "user", "content": "usr"}], 30, False), **options)
    route = CompletionRoute(provider, provider, model)
    with pytest.raises(ValueError, match="OpenAI-compatible Chat Completions|OpenAI Responses"):
        await build_openai_chat_model(
            request, route, base_url=base_url, api_key="handler-key", default_headers=default_headers,
            http_async_client=MagicMock(),
        )


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("extra_headers", (None, {"X-Request": "handler-value"}, {
    "authorization": "Bearer explicit-handler-token", "editor-version": "request-editor",
}))
async def test_copilot_transport_preserves_native_headers(monkeypatch, tmp_path, entrypoint, extra_headers):
    from litellm.llms.github_copilot.authenticator import Authenticator
    from litellm.llms.github_copilot.common_utils import EDITOR_PLUGIN_VERSION

    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path / "copilot"))
    monkeypatch.setenv("GITHUB_COPILOT_API_BASE", "https://copilot-handler.example/v1")
    monkeypatch.setattr(Authenticator, "get_api_key", lambda self: "handler-copilot-token")
    monkeypatch.setattr(Authenticator, "get_api_base", lambda self: "https://copilot-handler.example/v1")
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    settings = _make_settings({"LITELLM.EXTRA_HEADERS": json.dumps(extra_headers) if extra_headers else None})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    captured = []

    async def send(client, request, **kwargs):
        captured.append(request)
        return _sdk_chat_response(request)

    # Keep native Copilot defaults and SDK assembly; stub token acquisition and HTTP only.
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        if entrypoint == "chat":
            assert await handler.chat_completion("github_copilot/gpt-4o", "sys", "usr") == ("ok", "stop")
        else:
            await handler.probe_completion("github_copilot/gpt-4o")

    assert len(captured) == 1
    request = captured[0]
    assert str(request.url) == "https://copilot-handler.example/v1/chat/completions"
    explicit = extra_headers or {}
    assert request.headers.get_list("authorization") == [
        explicit.get("authorization", "Bearer handler-copilot-token")
    ]
    assert request.headers["copilot-integration-id"] == "vscode-chat"
    assert request.headers["editor-version"] == explicit.get("editor-version", "vscode/1.95.0")
    assert request.headers["editor-plugin-version"] == EDITOR_PLUGIN_VERSION
    assert request.headers["openai-intent"] == "conversation-panel"
    assert request.headers.get("x-request") == explicit.get("X-Request")


@pytest.mark.parametrize(("provider", "entrypoint", "scenario", "selected_model"), (
    *((*case, "gpt-4o") for case in product(("openai", "vercel_ai_gateway"), ("chat", "probe"), (
        "initial_accounts", "late_accounts", "initial_headers", "late_headers", "warm", "warm_accounts", "retry",
        "custom_accounts", "custom_accounts_over_env", "explicit_headers", "langchain_shadow",
    ))),
    *(("openai", entrypoint, "langchain_shadow", "gpt-6.1-sol") for entrypoint in ("chat", "probe")),
    *((provider, "probe", f"langchain_probe_{case}", "gpt-4o") for provider, case in product(
        ("openai", "vercel_ai_gateway"), ("empty", "omitted", "null", "400", "429", "500", "timeout"),
    )),
    ("openai", "probe", "langchain_probe_programmatic", "openai/gpt-4o"),
    *(("openai", entrypoint, f"langchain_{entrypoint}_programmatic", f"{prefix}{model}")
      for entrypoint, prefix, model in product(("chat", "probe"), ("", "openai/"), ("gpt-6.1-sol", "gpt-6-luna"))),
    ("openai", "chat", "langchain_shadow", "gpt-6-luna"),
    ("vercel_ai_gateway", "chat", "langchain_stream", "gpt-4o"),
    *(("openai", "chat", "langchain_options", model) for model in ("gpt-4o", "gpt-6.1-sol", "gpt-6-luna")),
    ("vercel_ai_gateway", "chat", "langchain_stream_options", "gpt-4o"),
    ("openai", "chat", "langchain_body", "o1-mini"),
    ("vercel_ai_gateway", "chat", "langchain_stream_body", "openai/gpt-4o"),
    *(("openai", "chat", scenario, "gpt-4o") for scenario in ("invalid_seed", "invalid_extra_body")),
    ("vercel_ai_gateway", "chat", "invalid_attribution", "gpt-4o"),
    *(("azure", entrypoint, f"langchain_{version}_{auth}", "deployed-blue")
      for entrypoint, version, auth in product(("chat", "probe"), ("classic", "v1"),
                                               ("key", "token", "both", "explicit", "omit"))),
    *(("azure", "probe", f"langchain_{version}_key_{case}", "deployed-blue")
      for version, case in product(("classic", "v1"), ("empty", "omitted", "null", "400", "429", "500", "timeout"))),
))
async def test_native_sdk_header_snapshot(monkeypatch, provider, entrypoint, scenario, selected_model):
    is_azure = provider == "azure"
    programmatic = scenario.endswith("_programmatic")
    model_id = selected_model.removeprefix("openai/") if programmatic else selected_model
    direct_defaults = programmatic and model_id.startswith("gpt-6")
    version, _, azure_auth = scenario.removeprefix("langchain_").partition("_")
    azure_auth, _, probe_case = azure_auth.partition("_")
    classic = is_azure and version == "classic"
    origin = f"https://{provider.replace('_', '-')}-{entrypoint}-{scenario.replace('_', '-')}.invalid"
    endpoint = origin if is_azure else "https://api.openai.com/v1" if direct_defaults else f"{origin}/v1"
    if is_azure and azure_auth == "explicit":
        endpoint += "/openai/deployments/existing-slot/" if classic else "/openai/v1/"
    streaming = scenario.startswith("langchain_stream")
    options = scenario in ("langchain_options", "langchain_stream_options")
    shadow = scenario.startswith("langchain_")
    body_controls = (options and model_id == "gpt-4o") or scenario in ("langchain_body", "langchain_stream_body")
    body_fields = {"processing_mode": "deterministic", "chat_template_kwargs": {"enable_thinking": False},
                   "thinking_token_budget": 128}
    attribution = {"command": "review", "pr_url": "https://git.example/team/demo/pull/17"}
    invalid_body = {"invalid_extra_body": "temperature", "invalid_attribution": "user"}.get(scenario)
    validation_error = (f"unsupported keys: {invalid_body}" if invalid_body
                        else "not supported with temperature" if scenario == "invalid_seed" else None)
    explicit_headers = (scenario == "explicit_headers" or (scenario == "langchain_shadow" and entrypoint == "chat")
                        or (is_azure and azure_auth == "explicit"))
    uses_legacy_account_defaults = shadow and not programmatic and (provider == "openai" or streaming)
    initial_accounts = scenario == "initial_accounts" or uses_legacy_account_defaults
    overrides = {"config.output_run_cost": model_id == "gpt-4o" and not streaming}
    if body_controls:
        overrides.update({"HUGGINGFACE.REPETITION_PENALTY": 1.15, "LITELLM.DROP_PARAMS": True})
    if provider == "openai":
        overrides.update({"OPENAI.KEY": "handler-key", "OPENAI.API_BASE": endpoint})
    if provider == "vercel_ai_gateway":
        monkeypatch.setenv("VERCEL_AI_GATEWAY_API_KEY", "handler-key")
        monkeypatch.setenv("VERCEL_AI_GATEWAY_API_BASE", endpoint)
    if is_azure:
        overrides.update({
            "OPENAI.API_TYPE": "azure", "OPENAI.API_BASE": endpoint, "OPENAI.DEPLOYMENT_ID": model_id,
            "OPENAI.API_VERSION": date(2024, 6, 1) if classic else "v1",
            "OPENAI.KEY": None if azure_auth == "token" else "handler-key",
        })
        monkeypatch.setenv("AZURE_API_BASE", "https://environment.invalid")
        monkeypatch.setenv("AZURE_API_VERSION", "2023-01-01")
        if azure_auth != "key":
            monkeypatch.setenv("AZURE_AD_TOKEN", "handler-token")
    if explicit_headers:
        overrides["LITELLM.EXTRA_HEADERS"] = json.dumps({
            "authorization": "Bearer explicit-key", "openai-organization": "explicit-org",
            "openai-project": "explicit-project", "X-Owned": "explicit-value",
            **({"API-Key": "explicit-azure-key"} if is_azure else {}),
        })
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer native-key\nx-owned: native-value")
        monkeypatch.setenv("OPENAI_ORG_ID", "native-org")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "native-project")
    if shadow and not (explicit_headers or programmatic):
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Owned: value")
    settings = _make_settings(overrides)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    effort = "xhigh" if options and model_id == "gpt-6.1-sol" else "medium"
    if direct_defaults:
        settings.config.ai_timeout, settings.config.reasoning_effort = 120, effort
    if options or body_controls or validation_error:
        config = {"max_output_tokens": 8192, "seed": 71} if options else (
            {"seed": 71} if scenario == "invalid_seed" else {})
        config["add_user_to_requests"] = body_controls
        settings.config.get = config.get
        settings.litellm.get = {"add_session_id_to_requests": body_controls}.get
        settings.config.reasoning_effort = effort
        extra_body = {"service_tier": "flex"} if options else {}
        if body_controls:
            extra_body.update(body_fields)
        if invalid_body:
            extra_body[invalid_body] = 0 if invalid_body == "temperature" else "invalid"
        settings.litellm.extra_body = json.dumps(extra_body) if extra_body else None
        monkeypatch.setattr(litellm_helpers, "get_settings", lambda: settings)
    if initial_accounts or scenario == "custom_accounts_over_env":
        monkeypatch.setenv("OPENAI_ORG_ID", "handler-org")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "handler-project")
    if scenario == "initial_headers":
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "authorization: Bearer handler-header\nX-Owned: value")
    if scenario in ("custom_accounts", "custom_accounts_over_env"):
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "openai-organization: custom-org\nOpenAI-Project: custom-project")
    handler = LiteLLMAIHandler()
    if body_controls:
        assert handler._drop_params is True
    prepared, plans, routes = {}, [], []
    if shadow:
        native_dispatch = handler._acompletion

        async def capture_dispatch(**kwargs):
            if is_azure and azure_auth == "omit":
                kwargs["headers"] = dict(kwargs.get("headers") or {}, authorization=openai.Omit())
            prepared.update(deepcopy(kwargs))
            return await native_dispatch(**kwargs)

        monkeypatch.setattr(handler, "_acompletion", capture_dispatch)

        plans, routes = _record_prepared_chat(monkeypatch, handler)
        if body_controls:
            add_session = handler._add_request_session_id

            def observe_session(kwargs):
                add_session(kwargs)
                # Session headers are resolved after chat preparation.
                prepared["headers"] = deepcopy(kwargs["headers"])

            monkeypatch.setattr(handler, "_add_request_session_id", observe_session)
    if streaming:
        handler._custom_llm_provider = handler.force_streaming_provider = provider
        handler.force_streaming_api_base_substrings = [".invalid"]
    if scenario in ("late_headers", "warm", "retry") or shadow:
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer another-handler\nX-Foreign: value")
    if scenario in ("late_accounts", "warm_accounts") or shadow:
        monkeypatch.setenv("OPENAI_ORG_ID", "another-org")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "another-project")
    captured, clients = [], _observe_openai_sdk_clients(monkeypatch)
    details = init_run_details()
    content, finish_reason = ("  ok  ", "length") if entrypoint == "chat" else ("", "stop")
    failure = {"error": {"message": "fixture"}}
    status, probe_body, probe_error = {
        "empty": (200, {"choices": []}, None), "omitted": (200, {}, openai.InternalServerError),
        "null": (200, {"choices": None}, openai.InternalServerError), "timeout": (200, None, openai.APITimeoutError),
        "400": (400, failure, openai.BadRequestError), "429": (429, failure, openai.RateLimitError),
        "500": (500, failure, openai.InternalServerError),
    }.get(probe_case or scenario.removeprefix("langchain_probe_"), (200, None, None))

    if probe_error is openai.APITimeoutError:
        monkeypatch.setattr(openai.AsyncOpenAI, "_calculate_retry_timeout", lambda *args, **kwargs: 0)

    async def send(client, request, **kwargs):
        captured.append(request)
        if probe_error is openai.APITimeoutError:
            raise httpx.ReadTimeout("fixture probe timeout", request=request)
        if scenario == "retry" and len(captured) == 1:
            return httpx.Response(500, request=request, json={"error": {"message": "retry", "type": "server_error"}})
        if streaming:
            body = b"".join((
                _sdk_chat_event({"role": "assistant", "content": content}, model=model_id),
                _sdk_chat_event({}, finish_reason, model=model_id),
                _sdk_chat_event(counts=(1, 2, 3), model=model_id), b"data: [DONE]\n\n",
            ))
            return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, content=body)
        usage = dict(prompt_tokens=4, total_tokens=6, cache_read_input_tokens=1, cache_creation_input_tokens=2)
        response = _sdk_chat_response(request, model=model_id, content=content, finish_reason=finish_reason,
                                      completion_tokens=2, **(usage if programmatic and entrypoint == "probe" else {}))
        if probe_body is not None:
            body = response.json() if status == 200 else {}
            body.pop("choices", None)
            return httpx.Response(status, request=request, json=body | probe_body, headers={"retry-after": "0.01"})
        return response

    model = model_id if model_id.startswith("gpt-6") else f"{provider}/{model_id}"
    if is_azure or programmatic:
        model = "azure/gpt-4o" if is_azure else selected_model
    probe_options = {} if direct_defaults and model == model_id else {"max_tokens": 13, "timeout": 7}
    request_options = ({"temperature": 0 if options else 0.6 if direct_defaults else 0.2}
                       if entrypoint == "chat" else probe_options)
    expected_result = (content, finish_reason) if entrypoint == "chat" else None
    calls = 2 if scenario in ("warm", "warm_accounts") else 1
    with monkeypatch.context() as baseline_http, litellm_handler.get_logger().contextualize(**attribution):
        baseline_http.setattr(httpx.AsyncClient, "send", send)
        async with _native_chat_logging_worker(monkeypatch):
            if validation_error:
                with pytest.raises(openai.APIError, match=validation_error):
                    await handler.chat_completion(model, "sys", "usr")
                assert not captured and not clients and details.num_ai_calls == 0
                return
            # LiteLLM reports Azure server errors through its generic APIError.
            legacy = litellm.APIError if is_azure and probe_error is openai.InternalServerError else probe_error
            for _ in range(calls):
                with pytest.raises(legacy) if probe_error else nullcontext():
                    assert await _invoke_chat_or_probe(handler, model, entrypoint, **request_options) == expected_result
                for name in {"warm": ("OPENAI_CUSTOM_HEADERS",),
                             "warm_accounts": ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID")}.get(scenario, ()):
                    monkeypatch.delenv(name, raising=False)

    probe_retries = 2 if status in (429, 500) or probe_error is openai.APITimeoutError else 0
    before_candidate = calls + int(scenario == "retry") + probe_retries
    assert len(captured) == before_candidate
    completed = calls if entrypoint == "chat" else 0
    counts = completed, completed, 2 * completed, 3 * completed
    if provider == "openai" and overrides["config.output_run_cost"]:
        assert details.total_cost_usd == Decimal("0.0000225") * completed
        assert details.cost_status == ("complete" if completed else "unavailable")
    for request in captured:
        payload = json.loads(request.content)
        assert payload["model"] == model_id
        if model_id.startswith("gpt-6") and entrypoint == "chat":
            assert payload["reasoning_effort"] == effort and "temperature" not in payload
            if not options:
                assert {"max_tokens", "max_completion_tokens"}.isdisjoint(payload)
        if body_controls:
            assert {name: payload[name] for name in body_fields} == body_fields
            assert payload["repetition_penalty"] == 1.15 and "litellm_session_id" not in payload
        else:
            assert {"repetition_penalty", *body_fields}.isdisjoint(payload)
        if body_controls and model_id == "gpt-4o":
            assert payload["user"] == json.dumps(attribution, separators=(",", ":"))
        else:
            assert "user" not in payload
        if options:
            caps = {name: payload[name] for name in ("max_tokens", "max_completion_tokens") if name in payload}
            assert caps == {"max_tokens" if model_id == "gpt-4o" else "max_completion_tokens": 8192}
            assert payload["seed"] == 71 and payload["service_tier"] == "flex"
            if model_id == "gpt-4o":
                assert payload["temperature"] == 0
            if effort == "xhigh":
                assert prepared["extra_body"] == {"reasoning_effort": "xhigh"} and "reasoning_effort" not in prepared
        if streaming:
            assert payload["stream"] is True and payload["stream_options"] == {"include_usage": True}
        if entrypoint == "chat":
            assert payload["messages"] == (
                [{"role": "user", "content": "sys\n\n\nusr"}] if model_id == "o1-mini"
                else [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
            )
        else:
            assert payload["messages"] == [{"role": "system", "content": "Say ping"}]
            cap = "max_completion_tokens" if model_id.startswith("gpt-6") else "max_tokens"
            assert payload == {
                "model": model_id, "messages": payload["messages"], cap: probe_options.get("max_tokens", 10),
            }
            assert set(request.extensions["timeout"].values()) == {probe_options.get("timeout", 10)}
        if is_azure:
            path = (f"/openai/deployments/{'existing-slot' if explicit_headers else model_id}"
                    if classic else "/openai/v1")
            api_key = ("explicit-azure-key" if explicit_headers
                       else "handler-key" if classic and azure_auth == "key" else None)
            auth = ("Bearer explicit-key" if explicit_headers else None if api_key or azure_auth == "omit"
                    else "Bearer handler-token" if classic or azure_auth == "token" else "Bearer handler-key")
            query = "?api-version=2024-06-01" if classic else ""
            assert str(request.url) == f"{origin}{path}/chat/completions{query}"
            assert request.headers.get_list("api-key") == ([api_key] if api_key else [])
            assert request.headers.get_list("authorization") == ([auth] if auth else [])
        else:
            assert str(request.url) == f"{endpoint}/chat/completions"
            assert request.headers.get_list("authorization") == [
                "Bearer explicit-key" if explicit_headers
                else "Bearer handler-header" if scenario == "initial_headers" else "Bearer handler-key"
            ]
        custom_accounts = scenario in ("custom_accounts", "custom_accounts_over_env")
        account = ("explicit" if explicit_headers else "custom" if custom_accounts
                   else "handler" if initial_accounts else None)
        assert request.headers.get("openai-organization") == (f"{account}-org" if account else None)
        assert request.headers.get("openai-project") == (f"{account}-project" if account else None)
        assert request.headers.get("x-owned") == (
            "explicit-value" if explicit_headers else "value"
            if scenario == "initial_headers" or (shadow and not programmatic) else None
        )
        assert request.headers.get("x-litellm-session-id") == (
            "pr-agent-git-example-team-demo-pull-17-42c138bea1ca33e3" if body_controls else None
        )
        assert "x-foreign" not in request.headers
        assert litellm_handler._SDK_HEADER_MARKER not in request.headers
    if scenario == "warm":
        assert clients[0] is clients[1]
        # The cached client's foreign defaults stay untouched; only request headers are isolated.
        assert clients[0]._custom_headers["Authorization"] == "Bearer another-handler"
    if scenario == "warm_accounts":
        assert clients[0] is clients[1]
        assert clients[0].organization == "another-org"
        assert clients[0].project == "another-project"
    if shadow:
        pytest.importorskip("langchain.agents")
        pytest.importorskip("langchain_openai")
        defaults = handler._sdk_header_defaults
        if is_azure:
            for name, value in (("AZURE_OPENAI_API_KEY", "foreign-key"), ("AZURE_OPENAI_AD_TOKEN", "foreign-token"),
                                ("AZURE_OPENAI_ENDPOINT", "https://foreign.invalid"),
                                ("OPENAI_API_VERSION", "foreign")):
                monkeypatch.setenv(name, value)
        credentials = dict(
            base_url=prepared["api_base"], organization=defaults["organization"], project=defaults["project"],
            default_headers=defaults["custom_headers"], extra_headers=_prepared_sdk_headers(prepared),
            api_key="" if is_azure and prepared.get("_azure_ad_guard") else prepared["api_key"],
            api_version=prepared.get("api_version"), azure_ad_token=prepared.get("azure_ad_token"),
        )

        async def observe_agent(chat_model, messages, **kwargs):
            state = await run_agent_attempt(chat_model, messages, **kwargs)
            assert len(state) == len(messages) + 1 and state[-1].content == content
            return state

        def client():
            return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: send(None, request)))

        agent_steps = AsyncMock(wraps=observe_agent)
        monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", agent_steps)
        assert len(routes) == 1 and len(plans) == int(entrypoint == "chat")
        if programmatic:
            arguments = dict(model=model, api_key="handler-key", timeout=settings.config.ai_timeout,
                             http_client_factory=client)
            if direct_defaults:
                with pytest.raises(ValueError, match="direct OpenAI API base"):
                    AgentAIHandler(base_url="https://proxy.invalid/v1", **arguments)
            agent_handler = AgentAIHandler(base_url=endpoint + "//" if direct_defaults else endpoint, **arguments)
            run = init_run_details()
            if direct_defaults:
                assert await agent_handler.count_input_tokens("gpt-4o", "fixture") is None
            assert await _invoke_chat_or_probe(agent_handler, model, entrypoint, **request_options) == expected_result
            assert (run.num_ai_calls, run.prompt_tokens, run.completion_tokens, run.total_tokens) == counts
            baseline_cache = (details.cache_read_tokens, details.cache_creation_tokens)
            assert (run.cache_read_tokens, run.cache_creation_tokens) == baseline_cache == (0, 0)
        elif entrypoint == "chat":
            result, usage = await complete_prepared_chat(plans[0], routes[0], http_client_factory=client, **credentials)
            assert (result.text, result.finish_reason) == expected_result
            assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (1, 2, 3)
        else:
            request = handler._prepare_chat_dispatch(dict(prepared))
            with pytest.raises(probe_error) if probe_error else nullcontext():
                assert await probe_prepared_chat(request, routes[0], http_client_factory=client, **credentials) is None
        agent_steps.assert_awaited_once()
        assert len(captured) == 2 * before_candidate
        for baseline, candidate in zip(captured[:before_candidate], captured[before_candidate:], strict=True):
            assert (candidate.method, candidate.url) == (baseline.method, baseline.url)
            assert candidate.extensions["timeout"] == baseline.extensions["timeout"]
            for header in ("authorization", "api-key", "openai-organization", "openai-project", "x-owned", "x-foreign",
                           "x-litellm-session-id"):
                assert candidate.headers.get_list(header) == baseline.headers.get_list(header)
            # The baseline omits the stream flag, and ChatOpenAI sends the default explicitly.
            assert json.loads(candidate.content) == {"stream": False, **json.loads(baseline.content)}
    assert (details.num_ai_calls, details.prompt_tokens, details.completion_tokens, details.total_tokens) == counts


@pytest.mark.parametrize(("wire_reason", "finish_reason"), (
    ("STOP", "stop"), ("end_turn", "stop"), ("stop_sequence", "stop"),
    ("MAX_TOKENS", "length"), ("max_tokens", "length"), ("model_context_window_exceeded", "length"),
    ("pause_turn", "length"), ("CONTINUATION", "length"), ("compaction", "length"),
    ("guardrail_intervened", "content_filter"), ("SAFETY", "content_filter"), ("tool_use", "tool_calls"),
    ("refusal", "content_filter"), ("incomplete", "incomplete"), ("ProviderSpecific", "ProviderSpecific"),
    ("", ""), (None, None),
))
def test_agent_result_uses_visible_text_and_native_finish_reason(wire_reason, finish_reason):
    ai_message = pytest.importorskip("langchain_core.messages").AIMessage
    response = ai_message(content=[
        {"type": "text", "text": "  first\n"},
        {"type": "thinking", "thinking": "hidden reasoning"},
        {"type": "text", "text": "second  "},
    ], response_metadata={"finish_reason": wire_reason})
    result = CompletionResult.from_message(response)
    assert (result.text, result.finish_reason) == ("  first\nsecond  ", wire_reason)
    assert normalize_finish_reason(result.finish_reason) == finish_reason


@pytest.mark.parametrize("value", (False, True, None, 2.0, 0, -1, "0", "-2", "1.5", "1e2", "1_0", " ", []))
async def test_unusable_agent_model_call_limit_fails_before_client_creation(monkeypatch, value):
    host = SimpleNamespace(config={"max_model_iterations": value})
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda *, use_context: host)
    client = MagicMock()
    with pytest.raises(ValueError, match=r"config\.max_model_iterations must be a positive integer"):
        await complete_agent_attempt("gpt-4o", [], http_client_factory=client, build_model=AsyncMock())
    client.assert_not_called()


@pytest.mark.parametrize(("probe", "provider", "transport", "model", "inputs"), (
    *((False, provider, transport, "m", inputs) for provider, transport, inputs in (
        ("openai", "azure", {}), ("azure", "azure", {"auth_token": "t"}),
        ("openai", "openai", {"azure_ad_token": "t"}), ("gemini", "gemini", {"organization": "o"}),
        ("bedrock_mantle", "bedrock_mantle", {}), ("openai", "openai", {"mantle_region": "us-east-1"}),
        ("bedrock_mantle", "bedrock_mantle", {"api_key": "foreign-key", "auth_token": "owned-bearer"}),
    )),
    *((False, "openai", "openai", model, {"langfuse_role": role, "base_url": f"https://{host}/v1"})
      for model, role, host in (("gpt-6.1-sol", "user", "gateway.invalid"), ("gpt-4o", "user", "api.openai.com"),
                               ("openai/gpt-6.1-sol", "user", "api.openai.com"),
                               ("gpt-6-luna", "assistant", "api.openai.com"))),
    *((True, *case) for case in (
        ("azure", "azure", "azure/responses/m", {}), ("azure", "azure", "m", {"azure_ad_token": "oidc/env/X"}),
        *(("azure", "azure", "m", {"base_url": f"https://{sub}gateway.ai.cloudflare.com"}) for sub in ("", "a.")),
        ("openai", "azure", "m", {}), ("azure_ai", "azure_ai", "m", {}), ("azure", "azure_text", "m", {}),
        ("openai", "openai", "m", {"api_version": "v1"}),
    )),
))
async def test_prepared_route_rejects_inputs_before_client_creation(probe, provider, transport, model, inputs):
    kwargs = {"base_url": "", "api_key": "", "http_client_factory": MagicMock()} | inputs
    role = kwargs.pop("langfuse_role", None)
    expected = "Azure|OpenAI account|Mantle|requires a captured bearer token"
    if role:
        kwargs.update(api_key="fixture-key", tracing=LangfuseBinding(
            tracer=MagicMock(), environment=None, record_success=True, record_failure=True))
        expected = "Langfuse model attempts require a verified first-party"
    plan = CompletionRequest(model, model, [{"role": role, "content": "fixture"}] if role else [], 1, bool(role))
    complete = probe_prepared_chat if probe else complete_prepared_chat
    with pytest.raises(ValueError, match="Azure" if probe else expected):
        await complete(plan, CompletionRoute(provider, transport, model), **kwargs)
    kwargs["http_client_factory"].assert_not_called()


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("content", "reason", "error", "stream"), (
    *(("  answer  ", reason, None, None) for reason in (None, "", "ProviderSpecific", *_FINISH_REASON_MAP)),
    (None, "length", EmptyTruncatedResponseError, None),
    ("", "stop", openai.APIError, None),
    (" \t ", "content_filter", openai.APIError, None),
    ("  blocked  ", "content_filter", None, None),
    ({"choices": []}, None, openai.APIError, None),
    *((body, None, openai.InternalServerError, None) for body in (
        {}, {"choices": None}, {"choices": ["invalid"]}, {"choices": [{}]}, {"error": {"code": 500}},
    )),
    ({"choices": [], "error": {"message": "fixture"}}, None, openai.BadRequestError, None),
    (401, "7", openai.AuthenticationError, None), (500, "7", openai.InternalServerError, None),
    *((429, delay, openai.RateLimitError, None) for delay in ("7", "31")),
    *((None, retry, openai.APITimeoutError, None) for retry in (True, False)),
    *(("  answer  ", reason, None, mode) for reason, mode in (
        ("stop", "usage"), ("max_tokens", "usage"), ("max_tokens", "combined"), ("ProviderSpecific", "combined"),
    )),
    ("  \t   ", "max_tokens", openai.APIError, "combined"),
    ("  answer  ", "stop", None, "cumulative"),
    ("fixture", "ProviderSpecific", None, "no_usage"),
    ("partial", None, MidStreamFallbackError, "eof"),
    ("partial", "", MidStreamFallbackError, "usage"),
    *(("partial", None, MidStreamFallbackError, interruption)
      for interruption in (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError)),
    *(("  answer  ", "stop", None, interruption) for interruption in (httpx.ReadError, httpx.RemoteProtocolError)),
    ("partial", "stop", MidStreamFallbackError, httpx.ReadTimeout),
    ("", "length", EmptyTruncatedResponseError, "usage"),
    ("", "length", EmptyTruncatedResponseError, "retry_length"),
    ("partial", None, asyncio.CancelledError, "cancel"),
))
async def test_agent_chat_result_preserves_openai_finish_and_empty_cases(monkeypatch, content, reason, error, stream):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    from litellm.llms.openai.openai import OpenAIChatCompletion

    endpoint = "https://completion.invalid/v1"
    settings = _make_settings({"OPENAI.KEY": "test-key", "OPENAI.API_BASE": endpoint})
    settings.config.get = {"num_retries": 2, "retry_same_model_on_timeout": reason is True,
                           "retry_same_model_on_length": stream == "retry_length"}.get
    for module in (litellm_handler, agent_ai_handler):
        monkeypatch.setattr(module, "get_settings", lambda **_: settings)
    sleep = AsyncMock()
    for handler in (LiteLLMAIHandler, AgentAIHandler):
        monkeypatch.setattr(handler._chat_completion_with_retry.retry, "sleep", sleep)
    tracer, exporter = build_in_memory_tracer()
    monkeypatch.setattr(model_attempt, "get_tracer", lambda: tracer)
    callbacks = dict.fromkeys(("LITELLM.SUCCESS_CALLBACK", "LITELLM.FAILURE_CALLBACK"), ["otel"])
    monkeypatch.setattr(model_attempt, "global_settings", callbacks)
    http_status, marker = type(content) is int, "private fixture marker"
    rejected = http_status and content in (429, 500)
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **_: lambda _: 0.5)
    requests, closed = [], []
    reading, disconnected = asyncio.Event(), asyncio.Event()

    class SSE(httpx.AsyncByteStream):
        async def __aiter__(self):
            cumulative = stream == "cumulative"
            yield _sdk_chat_event({"role": "assistant", "content": content[:4]},
                                  counts=(1, 1, 2) if cumulative else None)
            if stream == "cancel":
                reading.set()
                await asyncio.Future()
            combined = stream in ("combined", "cumulative")
            yield _sdk_chat_event({"content": content[4:]}, reason if combined else None,
                                  (1, 2, 3) if cumulative else None)
            if reason is not None and not combined:
                yield _sdk_chat_event({}, reason)
            if stream in ("usage", "combined", "cumulative") or (isinstance(stream, type) and reason):
                yield _sdk_chat_event(counts=(2, 4, 6) if cumulative else (1, 2, 3))
            if isinstance(stream, type):
                raise stream(marker, request=requests[-1])
            if stream != "eof":
                yield b"data: [DONE]\n\n"

        async def aclose(self):
            closed.append(self)
            disconnected.set()

    def send(request):
        requests.append(request)
        assert request.url == httpx.URL(f"{endpoint}/chat/completions")
        if http_status:
            return httpx.Response(content, headers={"retry-after": reason, "x-private": marker},
                                  json={"error": {"message": marker, "param": marker}})
        if error is openai.APITimeoutError:
            raise httpx.ReadTimeout("fixture timeout", request=request)
        if stream:
            payload = json.loads(request.content)
            assert payload["stream"] is True and payload["stream_options"] == {"include_usage": True}
            return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, stream=SSE())
        body = content if isinstance(content, dict) else {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": reason}],
        }
        return httpx.Response(200, request=request, json={
            "id": "fixture", "object": "chat.completion", "created": 0, "model": "gpt-4o", **body,
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        })

    async def attempt(handler):
        run = init_run_details()
        candidate = isinstance(handler, AgentAIHandler)
        completion = handler.chat_completion("gpt-4o", "sys", "usr")
        if error is asyncio.CancelledError:
            disconnected.clear()
            task = asyncio.create_task(completion)
            try:
                await asyncio.wait_for(reading.wait(), 5)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            await asyncio.wait_for(disconnected.wait(), 5)
            reading.clear()
            assert run.num_ai_calls == 0
            return None
        if error is None:
            result = await completion
            counts = (run.prompt_tokens, run.completion_tokens, run.total_tokens)
            expected = {"cumulative": (2, 4, 6), "no_usage": (0, 0, 0) if candidate else (13, 1, 14)}
            assert run.num_ai_calls == 1 and counts == expected.get(stream, (1, 2, 3))
            assert result == (content, reason if stream == "combined" else _FINISH_REASON_MAP.get(reason, "stop"))
            return result
        expected_error = InterruptedStreamError if candidate and error is MidStreamFallbackError else error
        with pytest.raises(expected_error) as raised:
            await completion
        assert run.num_ai_calls == 0
        if not http_status and expected_error is not MidStreamFallbackError:
            assert raised.value.body is None
        if candidate and (http_status or isinstance(content, dict) or expected_error is InterruptedStreamError):
            failure = raised.value
            while failure is not None:
                assert set(failure.request.headers) <= {"content-length"} and not failure.request.content
                assert marker not in str(failure) and getattr(failure, "body", None) is None
                if isinstance(failure, openai.APIStatusError):
                    headers = {"retry-after": "7.0"} if http_status and reason == "7" else {}
                    assert not failure.response.content and dict(failure.response.headers) == headers
                if http_status:
                    assert str(failure.request.url) == "/chat/completions" and failure.__context__ is failure.__cause__
                failure = failure.__cause__ or failure.__context__
        classify = completion_retry.is_rejected_request if candidate else litellm_handler._is_rejected_request
        assert classify(raised.value) is rejected
        if not http_status and expected_error not in (openai.InternalServerError, openai.BadRequestError,
                                                   openai.APITimeoutError):
            assert type(raised.value) is expected_error
        if error is MidStreamFallbackError:
            assert litellm_handler._should_retry_same_model(raised.value)
        return None if error is MidStreamFallbackError else getattr(raised.value, "status_code", None)

    def client():
        return httpx.AsyncClient(transport=httpx.MockTransport(send))

    async with client() as legacy_client:
        monkeypatch.setattr(OpenAIChatCompletion, "_get_async_http_client", staticmethod(lambda **_: legacy_client))
        legacy = LiteLLMAIHandler()
        if stream:
            legacy.streaming_required_models = ["gpt-4o"]
            monkeypatch.setattr(agent_ai_handler, "build_openai_chat_model", lambda request, route, **kwargs:
                                build_openai_chat_model(replace(request, streaming=True), route, **kwargs))
        expected = await attempt(legacy)
        before_candidate, legacy_sleeps = len(requests), sleep.await_count
        candidate = AgentAIHandler(
            model="gpt-4o", base_url=endpoint, api_key="test-key", timeout=10, http_client_factory=client,
        )
        actual = await attempt(candidate)
        if http_status:
            assert (expected, actual) == (content, content)
        elif error is openai.APITimeoutError:
            assert (expected, actual) == (408, None)
        elif error in (openai.InternalServerError, openai.BadRequestError):
            assert (expected, actual) == (500 if error is openai.InternalServerError else 422, 200)
        else:
            assert actual == expected
        immediate = (error in (openai.APIError, openai.InternalServerError, MidStreamFallbackError)
                     or (error is openai.APITimeoutError and reason) or stream == "retry_length")
        attempts = 3 if rejected else 1 + int(bool(immediate))
        assert before_candidate == attempts and len(requests) == 2 * attempts
        spans = exporter.get_finished_spans()
        assert len(spans) == (0 if error is asyncio.CancelledError else attempts)  # one export per model attempt
        if error is None and not stream:
            assert {name: spans[-1].attributes[name] for name in ("gen_ai.system", "gen_ai.response.id")} == {
                "gen_ai.system": "openai", "gen_ai.response.id": "fixture"}
        assert legacy_sleeps == attempts - 1
        wait = (7.0 if reason == "7" else 0.5) if rejected else 0.0
        assert [call.args for call in sleep.await_args_list] == [(wait,)] * (2 * (attempts - 1))
        assert not stream or len(set(closed)) == len(requests)


@pytest.mark.parametrize(("version", "status", "detail", "marker", "sends"), (
    *((version, *case) for version, case in product((None, "2024-10-21", "v1"), (
        (400, "prompt is too long", "prompt is too long", 1),
        (400, "insufficient balance", "insufficient_quota", 1),
        (400, "maximum context length", "maximum context length exceeded", 1),
        *((status, "exceeds the context window", "exceeds the context window", 2) for status in (422, 429, 500)),
    ))),
    *((version, 200, field, f"{'Azure' if version else 'OpenAI'} Responses request failed", 2)
      for version, field in product(
          (None, "2025-04-01-preview", "v1"),
          ("error", "output", "content", "usage", "incomplete_details", "list", "text", "json"))),
    *((None, status, detail, "Chat Completions request failed", 5) for status, detail in product(
        (400, 409, 413), ("Rate limit reached", "Request too large", "Service tier capacity exceeded"),
    )),
    (None, 503, "invalid_request_error", "Chat Completions request failed", 1),
    (None, 503, "server_error", "Chat Completions request failed", 5),
    (None, 503, "gateway_invalid_request_error", "Chat Completions request failed", 5),
    (None, 409, "Request too large. A timeout occurred", "Chat Completions request failed", 2),
    (None, 413, "Request too large. Maximum context length is 10", "maximum context length exceeded", 1),
    (None, 200, "deep-json", "OpenAI Responses request failed", 2),
    (None, 200, "request", "Expected a text-only Responses request", 0),
    *((None, route, failure, "Connection error", 2) for route, failure in
      product(("chat", "responses"), (BrokenResourceError, EndOfStream))),
    (None, 307, "redirect", "OpenAI Responses request failed", 2),
    *((None, status, "timeout", "timed out", 2) for status in (408, 504)),
))
async def test_prepared_chat_status_preserves_safe_classification(monkeypatch, version, status, detail, marker, sends):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    responses = status in (200, 307, 408, 504, "responses")
    is_transport = isinstance(detail, type)
    body = _sdk_responses_response(None).json() if status == 200 else {"error": {"message": f"{detail} fixture-secret"}}
    if status == 200:
        target = body["output"][0] if detail == "content" else body
        target[detail] = {"code": "unknown", "message": "fixture-secret"} if detail == "error" else "fixture-secret"
    if status == 503:
        body["error"]["type"] = detail.removeprefix("gateway_")
    headers = {"Retry-After": "7", "X-Private": "fixture-secret"}
    headers |= {"Location": "https://other.invalid"} if detail == "redirect" else {}
    headers |= {"Content-Type": "application/json"} if detail in ("json", "deep-json") else {}
    raw_bodies = {"text": b"fixture-secret", "json": b"fixture-secret", "deep-json": b"[" * 100_000 + b"]" * 100_000}
    raw = {"content": raw_bodies[detail]} if detail in raw_bodies else {"json": [body] if detail == "list" else body}
    side_effect = detail("fixture-secret") if is_transport else lambda _: httpx.Response(status, headers=headers, **raw)
    respond = MagicMock(side_effect=side_effect)
    wait = AsyncMock()
    provider = "azure" if version else "openai"
    name = "gpt-6-luna" if detail == "deep-json" else "gpt-4o"
    model = f"{provider}/responses/{name}" if responses else name
    route = CompletionRoute(provider, provider, model)
    messages = [{"role": "user", "content": "fixture-prompt"}] * (1 if sends else 2)
    request = CompletionRequest(model, model, messages, 1, False,
                                reasoning_effort="high" if name == "gpt-6-luna" else None)
    complete = completion_retry.retry_sdk_completion(agent_ai_handler.get_settings)(complete_prepared_chat)
    monkeypatch.setattr(complete.retry, "sleep", wait)
    direct = detail in ("deep-json", "invalid_request_error", "server_error")
    endpoint = "https://api.openai.com/v1" if direct else "https://model.invalid"
    factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(respond), follow_redirects=True)
    with pytest.raises(openai.APIError if sends else ValueError, match=marker) as caught:
        await complete(request, route, base_url=endpoint, api_key="fixture-key", api_version=version,
                       http_client_factory=factory)
    assert [call.args[0].url.host for call in respond.call_args_list] == [httpx.URL(endpoint).host] * sends
    assert [call.args for call in wait.await_args_list] == [((7.0 if sends == 5 else 0.0),)] * (sends - 1)
    if not sends:
        return
    error = caught.value.__cause__ or caught.value
    if is_transport or detail == "timeout":
        assert isinstance(error, openai.APIConnectionError if is_transport else openai.APITimeoutError)
    else:
        assert error.status_code == (429 if sends == 5 and status != 503 else status) and not error.response.content
        assert dict(error.response.headers) == ({} if status == 200 else {"retry-after": "7.0"})
    assert error.__cause__ is error.__context__ is error.body is None
    assert str(error.request.url) == ("/responses" if responses else "/chat/completions") and not error.request.content
    assert set(error.request.headers) <= {"content-length"}
    assert "fixture-secret" not in repr(caught.value) + repr(error)


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("version", "responses"), ((None, False), (None, True), ("2024-10-21", False), ("v1", False)))
@pytest.mark.parametrize(("body", "direct_waits", "azure_waits", "marker", "recover"), (
    ({}, [0], [0], "", False), ({}, [0], [0], "", True),
    ({"type": "invalid_request_error"}, [], [0], "", False),
    ({"type": "invalid_request_error", "message": "Incorrect API key provided"}, [0], [0], "", False),
    ({"code": "content_policy_violation", "type": "invalid_request_error"}, [], [], "", False),
    ({"code": "content_policy_violation"}, [0], [], "", False),
    ({"code": "content_filter", "innererror": {"code": "ResponsibleAIPolicyViolation"}}, [0], [], "", False),
    ({"code": "content_filter"}, [0], [0], "", False),
    ({"code": "rate_limit_exceeded"}, [7, 7], [0], "", False),
    ({"message": "Echoed token id 429"}, [0], [0], "", False),
    ({"type": "authentication_error", "message": "Invalid API key"}, [0], [0], "authentication error", False),
    ({"code": "insufficient_quota"}, [0], [0], "insufficient_quota", False),
    ({"code": "context_length_exceeded", "message": "Input is too long"}, [0], [0], "maximum context length", False),
    ({"message": "Input exceeds the context window"}, [0], [0], "exceeds the context window", False),
    *(({"message": value}, [7, 7], [0], "", False) for value in
      ("Rate limit reached", "Request too large", "Service tier capacity exceeded",
       "The server had an error processing your request.", "Web server is returning an unknown error")),
    ({"param": "rate_limit"}, [7, 7], [0], "", False), ({"code": "cyber_policy"}, [], [0], "", False),
    ({"message": "This model's maximum context length is 128000 tokens"}, [], [0], "maximum context length", False),
    ({"message": "Internal server error"}, [0], [7, 7], "", False),
    ({"message": "Connection error"}, [0], [7, 7], "connection error", False),
    ({"code": "invalid_encrypted_content"}, [], [], "", False),
    ({"innererror": {"content_filter_result": {"reason": "content_policy_violation"}}}, [0], [], "", False),
))
async def test_chat_403_fallback(monkeypatch, version, responses, body, direct_waits, azure_waits, marker, recover):
    from pr_agent.algo import pr_processing

    pytest.importorskip("langchain_openai")
    models, deployments = ("gpt-4o", "gpt-4o-mini"), ("primary-slot", "fallback-slot")
    provider = "azure" if version else "openai"
    endpoint = "https://azure403.invalid" if version else "https://openai403.invalid/v1"
    opts = {"key": "fixture-key", "api_base": endpoint}
    if version:
        opts.update(api_type=provider, api_version=version,
                    deployment_id=deployments[0], fallback_deployments=[deployments[1]])
    config = {"model": models[0], "fallback_models": [models[1]], "num_retries": 2, "ai_timeout": 5,
              "verbosity_level": 0, "seed": -1, "max_model_iterations": 1, "reasoning_effort": None,
              "custom_reasoning_model": False, "max_model_tokens": 32000}
    settings = Dynaconf(settings_files=[], config=config, openai=opts, litellm={"turn_off_message_logging": True})
    for module in (agent_ai_handler, litellm_handler, litellm_helpers, pr_processing):
        monkeypatch.setattr(module, "get_settings", lambda **_: settings)
    monkeypatch.setattr(pr_processing, "route_primary_model", lambda *_: None)
    wait, sent, clients = AsyncMock(), [], []

    def respond(request):
        sku = json.loads(request.content)["model"]
        is_responses = responses and sku == models[0]
        assert request.url.host == httpx.URL(endpoint).host
        assert request.url.path.endswith("/responses" if is_responses else "/chat/completions")
        sent.append(sku)
        if sku in (models[1], deployments[1]) or (recover and len(sent) == 2):
            fixture = _sdk_responses_response if is_responses else _sdk_chat_response
            return fixture(request, content=f"success:{sku}")
        payload = {**body, "message": f"{body.get('message', 'Forbidden')} private-fixture"}
        headers = {"Retry-After": "7", "X-Private": "private-fixture"}
        return httpx.Response(403, headers=headers, json={"error": payload})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda *_: transport)
    monkeypatch.setattr(LiteLLMAIHandler._chat_completion_with_retry.retry, "sleep", wait)
    legacy = LiteLLMAIHandler()

    def factory():
        clients.append(httpx.AsyncClient(transport=transport))
        return clients[-1]

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def native(model):
        sku = settings.get("openai.deployment_id") or model
        if responses and model == models[0]:
            sku = f"openai/responses/{sku}"
        plan = CompletionRequest(model, sku, [{"role": "user", "content": "fixture-prompt"}], 5, False)
        route = CompletionRoute(provider, provider, sku)
        result, _ = await complete_prepared_chat(plan, route, base_url=endpoint, api_key="fixture-key",
                                                  api_version=version, http_client_factory=factory)
        return result.text, result.finish_reason

    native.retry.sleep = wait
    primary, fallback = deployments if version else models
    waits = azure_waits if version else direct_waits
    expected = [primary] * (1 + len(waits)) + ([] if recover else [fallback])
    for use_native in (False, True):
        async def complete(model, *, use_native=use_native):
            if not use_native:
                legacy_model = f"openai/responses/{model}" if responses and model == models[0] else model
                return await legacy.chat_completion(
                    legacy_model, "sys", "fixture-prompt", temperature=1 if legacy_model != model else 0.2,
                )
            try:
                return await native(model)
            except openai.APIError as error:
                failure = error.__cause__ or error
                assert failure.body is failure.__context__ is failure.__cause__ is None
                assert str(failure.request.url) == ("/responses" if responses else "/chat/completions")
                assert set(failure.request.headers) <= {"content-length"} and not failure.request.content
                assert dict(failure.response.headers) == {"retry-after": "7.0"} and not failure.response.content
                assert "private-fixture" not in repr(error) + repr(failure) and marker in str(error)
                raise

        result = await pr_processing.retry_with_fallback_models(complete)
        assert result == (f"success:{primary if recover else fallback}", "stop")
        assert sent == expected and [call.args[0] for call in wait.await_args_list] == waits
        sent.clear()
        wait.reset_mock()
    assert len(clients) == len(expected) and all(client.is_closed for client in clients)


@pytest.mark.parametrize(("content_type", "invalid_body"), (
    ("application/json", b'{"private provider response":'),
    ("application/json", b"\xff"),
    ("text/html", b"<html>private provider response</html>"),
    ("application/json", None), ("text/plain", None), (None, None),
))
async def test_agent_chat_raw_body_preserves_model_fallback(monkeypatch, content_type, invalid_body):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    from pr_agent.algo import pr_processing

    models = {"gpt-4o": "primary.invalid", "openai/gpt-4o": "fallback.invalid"}
    settings = Dynaconf(settings_files=[], config=dict(model="gpt-4o", fallback_models=list(models)[1:], num_retries=0))
    for module in (agent_ai_handler, pr_processing):
        monkeypatch.setattr(module, "get_settings", lambda **_: settings)
    monkeypatch.setattr(pr_processing, "route_primary_model", lambda *_: None)
    sleep = AsyncMock()
    monkeypatch.setattr(AgentAIHandler._chat_completion_with_retry.retry, "sleep", sleep)
    requests = []

    def send(request):
        assert request.url.host in models.values() and request.url.path == "/v1/chat/completions"
        requests.append(request)
        if invalid_body is not None and request.url.host == "primary.invalid":
            return httpx.Response(200, headers={"content-type": content_type}, content=invalid_body)
        body = _sdk_chat_response(request, content="  answer  ").json()
        body["usage"].update(prompt_tokens=6, total_tokens=7,
                             prompt_tokens_details={"cached_tokens": 4, "cache_write_tokens": 2})
        if content_type == "application/json":
            body["usage"].update(cache_read_input_tokens=1, cache_creation_input_tokens=2)
        elif content_type == "text/plain":
            body["usage"].update(cache_read_input_tokens=True, cache_creation_input_tokens="2")
        return httpx.Response(200, headers={"content-type": content_type} if content_type else {},
                              content=json.dumps(body).encode())

    async def invoke(model):
        handler = AgentAIHandler(
            model=model, base_url=f"https://{models[model]}/v1", api_key="test-key", timeout=10,
            http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)),
        )
        try:
            return await handler.chat_completion(model, "sys", "usr")
        except openai.APIError as error:
            assert type(error) is openai.APIError and error.body is None and not error.request.content
            assert (error.request.method, str(error.request.url)) == ("POST", "/chat/completions")
            assert str(error) == "Invalid Chat Completions response" and error.__cause__ is None
            assert not completion_retry.is_rejected_request(error)
            raise

    details = init_run_details()
    result = await pr_processing.retry_with_fallback_models(invoke)
    assert result == ("  answer  ", "stop") and details.num_ai_calls == 1
    assert (details.prompt_tokens, details.completion_tokens, details.total_tokens) == (6, 1, 7)
    expected_cache = (1, 2) if content_type == "application/json" else (0, 0)
    assert (details.cache_read_tokens, details.cache_creation_tokens) == expected_cache
    assert [request.url.host for request in requests] == (
        ["primary.invalid", "primary.invalid", "fallback.invalid"] if invalid_body else ["primary.invalid"]
    )
    assert [call.args for call in sleep.await_args_list] == ([(0.0,)] if invalid_body else [])


@pytest.mark.parametrize("azure", (False, True))
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("experimental", (False, True))
async def test_native_text_sdk_headers_survive_delayed_stream(monkeypatch, azure, stream, experimental):
    settings = _make_settings({
        "OPENAI.KEY": "handler-key", "OPENAI.API_BASE": "https://text-handler.example/v1",
        "OPENAI.API_TYPE": "azure" if azure else None, "OPENAI.API_VERSION": "2024-02-15-preview",
        "LITELLM.EXTRA_HEADERS": '{"X-Request": "handler-value"}',
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    if experimental:
        monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "true")
    monkeypatch.setenv("OPENAI_ORG_ID", "handler-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "handler-project")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign-token\nX-Foreign: value")
    monkeypatch.setenv("OPENAI_ORG_ID", "foreign-org")
    captured = []

    async def send(client, request, **kwargs):
        captured.append(request)
        payload = {
            "id": "test", "object": "text_completion", "created": 0, "model": "gpt-3.5-turbo-instruct",
            "choices": [{"index": 0, "text": "ok", "logprobs": None, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        if stream:
            # No stream_options.include_usage was requested for this text stream.
            payload.pop("usage")
            return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"},
                                  content=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode())
        return httpx.Response(200, request=request, json=payload)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    model = ("azure_text/" if azure else "text-completion-openai/") + "gpt-3.5-turbo-instruct"
    async with _native_chat_logging_worker(monkeypatch):
        params = handler._get_provider_request_params(model)
        request_model = params.pop("model", model)
        response = await handler._acompletion(
            model=request_model, messages=[{"role": "user", "content": "test"}], temperature=0.2, timeout=30,
            **({"stream": True} if stream else {}), **params,
        )
        assert litellm_handler._sdk_request_headers.get() is None
        if stream:
            monkeypatch.setenv("OPENAI_PROJECT_ID", "foreign-project-after-return")
            chunks = [chunk async for chunk in response]
            assert chunks

    assert len(captured) == 1
    request = captured[0]
    assert request.url.host == "text-handler.example"
    assert request.url.path.endswith("/completions")
    assert request.headers.get("api-key" if azure else "authorization") == (
        "handler-key" if azure else "Bearer handler-key"
    )
    assert request.headers["openai-organization"] == "handler-org"
    assert request.headers["openai-project"] == "handler-project"
    assert request.headers["x-request"] == "handler-value"
    assert "x-foreign" not in request.headers
    assert litellm_handler._SDK_HEADER_MARKER not in request.headers
    if not stream:
        pytest.importorskip("langchain.agents")
        pytest.importorskip("langchain_openai")
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign-late\nX-Foreign: late")
        defaults, route = handler._sdk_header_defaults, handler._resolve_completion_route(model, "", None)
        plan = CompletionRequest(model, request_model, [{"role": "user", "content": "test"}], 30, False,
                                 temperature=0.2)
        result, _ = await complete_prepared_chat(
            plan, route, base_url=params["api_base"], api_key=params["api_key"],
            api_version=params.get("api_version") if azure else None, organization=defaults["organization"],
            project=defaults["project"], default_headers=defaults["custom_headers"],
            extra_headers=_prepared_sdk_headers(params), http_client_factory=lambda: httpx.AsyncClient(),
        )
        assert (result.text, result.finish_reason) == ("ok", "stop") and len(captured) == 2
        old, new = ((r.method, str(r.url), sorted(r.headers.multi_items()), json.loads(r.content),
                     r.extensions["timeout"]) for r in captured)
        assert old == new and old[3]["prompt"] == "test"


def _text_completion_prepared(azure, plan_options=None):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    model = "azure_text/gpt-3.5-turbo-instruct" if azure else "text-completion-openai/gpt-3.5-turbo-instruct"
    route = CompletionRoute(*(("azure", "azure_text") if azure else ("openai", "text-completion-openai")), model)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    plan = CompletionRequest(model, model, messages, 9, False, temperature=0.2)
    kwargs = {"base_url": "https://text.invalid" + ("" if azure else "/v1"), "api_key": "owned-key",
              "api_version": "2024-06-01" if azure else None}
    return replace(plan, **(plan_options or {})), route, kwargs


@pytest.mark.parametrize("azure", (False, True))
@pytest.mark.parametrize(("response", "expected"), (
    *(({"choices": [{"text": " ok ", "finish_reason": reason}]}, (" ok ", _FINISH_REASON_MAP.get(reason, "stop"), 12))
      for reason in (*_FINISH_REASON_MAP, None, "", "unmapped")),
    ({"choices": [{"text": "first"}, {"text": "second", "finish_reason": "length"}]}, ("first", "stop", 12)),
    ({"usage": None}, (" ok ", "stop", None)),
    ({"usage": {"prompt_tokens": 5, "completion_tokens": 7}}, (" ok ", "stop", 12)),
    ({"usage": {}}, (" ok ", "stop", 0)),
    ({"choices": [{"text": " ", "finish_reason": "length"}]}, EmptyTruncatedResponseError),
    *(({"choices": choices}, openai.APIError) for choices in ([], None, "x", ["x"], [{"text": None}], [{"text": 5}])),
    ({"status": 429}, openai.RateLimitError), ({"status": 500}, openai.InternalServerError),
    ({"body": b"<"}, openai.APIError),
))
async def test_prepared_text_completion_response_contract(azure, response, expected):
    sent, body = [], {
        "id": "x", "object": "text_completion", "created": 0, "model": "gpt-3.5-turbo-instruct",
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        "choices": [{"index": 0, "text": " ok ", "finish_reason": "stop"}], **response,
    }

    def send(request):
        sent.append(request)
        if "status" in response:
            return httpx.Response(response["status"], headers={"Retry-After": "7"},
                                  json={"error": {"message": "PRIVATE-UPSTREAM"}})
        if "body" in response:
            return httpx.Response(200, content=response["body"], headers={"content-type": "application/json"})
        return httpx.Response(200, json=body)

    plan, route, kwargs = _text_completion_prepared(azure)
    attempt = complete_prepared_chat(
        plan, route, http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)), **kwargs,
    )
    if isinstance(expected, type):
        with pytest.raises(expected) as caught:
            await attempt
        assert "PRIVATE-UPSTREAM" not in str(caught.value)
        assert not caught.value.request.headers.get("authorization") and not caught.value.request.headers.get("api-key")
        assert not caught.value.request.content and caught.value.__context__ is None
        if isinstance(caught.value, openai.APIStatusError):
            assert dict(caught.value.response.headers) == {"retry-after": "7.0"}
    else:
        result, usage = await attempt
        assert (result.text, result.finish_reason, usage and usage["total_tokens"]) == expected
    assert len(sent) == 1 and json.loads(sent[0].content)["prompt"] == ("sysusr" if azure else ["sys", "usr"])


@pytest.mark.parametrize("azure", (False, True))
@pytest.mark.parametrize(("plan", "extra"), (
    *(({name: value}, {}) for name, value in (
        ("reasoning_effort", "low"), ("max_completion_tokens", 5), ("service_tier", "flex"), ("user", "u"),
        ("processing_mode", "d"), ("chat_template_kwargs", {"a": 1}), ("thinking_token_budget", 5),
        ("thinking", {"type": "enabled"}), ("output_config", {"effort": "low"}), ("repetition_penalty", 1.1),
        ("extra_body_reasoning_effort", "low"), ("cache_control_injection_points", [{}]), ("bedrock_model_id", "m"),
        ("bedrock_nontext_options", ("guardrailConfig",)), ("openrouter_reasoning", {}), ("openrouter_provider", {}),
        ("streaming", True), ("temperature", None), ("timeout", None), ("timeout", True), ("max_tokens", 0),
        ("seed", True), ("seed", 1.5), ("transport_model", "other"), ("messages", None),
        ("messages", [{"role": "assistant", "content": "x"}]),
        ("messages", [{"role": "user", "content": [{"type": "text", "text": "x"}]}]),
    )),
    *(({}, extra) for extra in (
        {"api_key": ""}, {"api_key": "dummy_key"}, {"api_key": "non-ascii-☃"},
        {"azure_ad_token": "t"}, {"azure_oidc": object()},
        {"api_version": "v1"}, {"base_url": "https://u:p@text.invalid/v1"}, {"base_url": "https://text.invalid/v1?x=1"},
        {"base_url": "https://a.gateway.ai.cloudflare.com/v1"}, {"auth_token": "t"}, {"mantle_region": "us-east-1"},
    )),
))
async def test_prepared_text_completion_rejects_unverified_requests(azure, plan, extra):
    plan, route, kwargs = _text_completion_prepared(azure, plan)
    transport = httpx.MockTransport(lambda request: pytest.fail("Unexpected text completion request"))
    with pytest.raises(ValueError):
        await complete_prepared_chat(plan, route, http_client_factory=lambda: httpx.AsyncClient(transport=transport),
                                     **(kwargs | extra))


async def test_concurrent_sdk_requests_isolate_cached_default_headers(monkeypatch):
    settings = _make_settings({
        "OPENAI.KEY": "shared-handler-key", "OPENAI.API_BASE": "https://concurrent-sdk.example/v1",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handlers = []
    for identity in ("one", "two"):
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"authorization: Bearer {identity}\nX-Owner: {identity}")
        handlers.append(LiteLLMAIHandler())
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign\nX-Owner: foreign")
    captured, clients = [], _observe_openai_sdk_clients(monkeypatch)
    entered = asyncio.Event()

    async def send(client, request, **kwargs):
        captured.append(request)
        if len(captured) == 2:
            entered.set()
        await asyncio.wait_for(entered.wait(), 5)
        return _sdk_chat_response(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        await asyncio.gather(*(handler.probe_completion("openai/gpt-4o") for handler in handlers))
    assert len(captured) == 2
    assert {tuple(request.headers.get_list("authorization")) for request in captured} == {
        ("Bearer one",), ("Bearer two",),
    }
    for request in captured:
        assert request.headers["authorization"] == f"Bearer {request.headers['x-owner']}"
        assert litellm_handler._SDK_HEADER_MARKER not in request.headers
    assert clients[0] is clients[1]
    assert litellm_handler._sdk_request_headers.get() is None


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("api_version", ("2024-02-15-preview", "v1"))
@pytest.mark.parametrize("ad_auth", (False, True))
async def test_azure_deployment_selects_sdk_header_boundary(monkeypatch, entrypoint, api_version, ad_auth):
    settings = _make_settings({
        "OPENAI.KEY": None if ad_auth else "handler-key", "OPENAI.API_TYPE": "azure",
        "OPENAI.API_BASE": "https://deployment-handler.example", "OPENAI.API_VERSION": api_version,
        "OPENAI.DEPLOYMENT_ID": "custom-deployment",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    if ad_auth:
        monkeypatch.setenv("AZURE_AD_TOKEN", "handler-ad-token")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign\nX-Foreign: value")
    captured = []

    async def send(client, request, **kwargs):
        captured.append(request)
        return _sdk_chat_response(request, model="custom-deployment")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        await _invoke_chat_or_probe(handler, "azure/gpt-5-pro", entrypoint)
    assert len(captured) == 1
    request = captured[0]
    assert request.url.host == "deployment-handler.example"
    assert request.url.path.endswith("/chat/completions")
    if ad_auth or api_version == "v1":
        assert request.headers.get_list("authorization") == [
            "Bearer handler-ad-token" if ad_auth else "Bearer handler-key"
        ]
    else:
        assert request.headers["api-key"] == "handler-key"
        assert "authorization" not in request.headers
    assert "x-foreign" not in request.headers
    assert litellm_handler._SDK_HEADER_MARKER not in request.headers


def _call_empty_sdk_chat(api_key="handler-key", *, response_id="test", extra_headers=None):
    captured = []

    def send(request):
        captured.append(request)
        return httpx.Response(200, request=request, json={
            "id": response_id, "object": "chat.completion", "created": 0, "model": "gpt-4o", "choices": [],
        })

    with httpx.Client(transport=httpx.MockTransport(send)) as http_client:
        with openai.OpenAI(api_key=api_key, http_client=http_client) as client:
            client.chat.completions.create(model="gpt-4o", messages=[], extra_headers=extra_headers)
    return captured


@pytest.mark.parametrize(("custom_value", "wire"), (("custom-account", False), ("", False), ("custom-account", True)))
@pytest.mark.parametrize("override", (None, "explicit-account", "omit"))
def test_sdk_account_defaults_preserve_explicit_override_and_omit(custom_value, wire, override):
    from pr_agent.algo.ai_handlers import cloud_auth

    litellm_handler._install_sdk_header_bridge()
    headers = {"OpenAI-Organization": custom_value, "OpenAI-Project": custom_value}
    explicit = {} if override is None else {
        name.lower(): openai.Omit() if override == "omit" else override for name in headers
    }
    snapshot = {
        "organization": "env-org", "project": "env-project", "custom_headers": headers,
        "explicit_headers": explicit,
    }
    if wire:
        # LiteLLM validates extra_headers as dict[str, str], so the bridge sends strings.
        token = cloud_auth._register_sdk_snapshot(snapshot)
        request_headers = {name: cloud_auth._CAPTURED_HEADER_VALUE for name in headers}
        request_headers["X-Dropped"] = cloud_auth._OMITTED_HEADER_VALUE
        request_headers[litellm_handler._SDK_HEADER_MARKER] = token
        assert all(isinstance(value, str) for value in request_headers.values())
        try:
            captured = _call_empty_sdk_chat(extra_headers=request_headers)
        finally:
            cloud_auth._sdk_header_snapshots.pop(token, None)
    else:
        request_headers = {name: litellm_handler._CapturedSDKHeader() for name in headers}
        request_headers[litellm_handler._SDK_HEADER_MARKER] = litellm_handler._SDKHeaderSnapshot(snapshot)
        captured = _call_empty_sdk_chat(extra_headers=request_headers)
    assert len(captured) == 1
    for name in headers:
        expected = [] if override == "omit" else [custom_value if override is None else override]
        assert captured[0].headers.get_list(name) == expected
    if wire:
        assert captured[0].headers.get_list("x-dropped") == []
        assert cloud_auth._CAPTURED_HEADER_VALUE not in str(captured[0].headers)
    assert litellm_handler._SDK_HEADER_MARKER not in captured[0].headers


def test_unmarked_sdk_request_keeps_native_headers_inside_handler_context(monkeypatch):
    litellm_handler._install_sdk_header_bridge()
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer callback-token")
    token = litellm_handler._sdk_request_headers.set({"custom_headers": {"Authorization": "Bearer handler-token"}})

    try:
        captured = _call_empty_sdk_chat("callback-key", response_id="callback")
    finally:
        litellm_handler._sdk_request_headers.reset(token)
    assert len(captured) == 1
    assert captured[0].headers.get_list("authorization") == ["Bearer callback-token"]


def test_sdk_header_logging_proxy_does_not_publish_or_mutate_marker():
    marker = litellm_handler._SDKHeaderSnapshot({"custom_headers": {"Authorization": "synthetic-secret"}})
    data = {"extra_headers": {litellm_handler._SDK_HEADER_MARKER: marker, "X-Request": "value"}}
    logger = MagicMock()
    proxy = litellm_handler._SDKHeaderLoggingProxy(logger)
    proxy.pre_call(input="test", additional_args={"complete_input_dict": data})
    logged = logger.pre_call.call_args.kwargs["additional_args"]["complete_input_dict"]
    assert logged == {"extra_headers": {"X-Request": "value"}}
    assert data["extra_headers"][litellm_handler._SDK_HEADER_MARKER] is marker
    proxy._deferred_stream_complete_args = ("response", False)
    assert logger._deferred_stream_complete_args == ("response", False)
    assert "synthetic-secret" not in repr(marker)
    assert "synthetic-secret" not in str(marker)


async def test_sdk_header_context_resets_after_cancellation():
    async def cancelled(**kwargs):
        assert litellm_handler._sdk_request_headers.get() is not None
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await LiteLLMAIHandler()._acompletion(_completion=cancelled, model="openai/gpt-4o")
    assert litellm_handler._sdk_request_headers.get() is None


@pytest.mark.parametrize(("stale", "error", "message"), (
    (False, TypeError, "Header value must be str or bytes"),
    (True, RuntimeError, "no longer available"),
))
def test_sdk_header_marker_fails_before_http(monkeypatch, stale, error, message):
    from openai._base_client import BaseClient

    litellm_handler._install_sdk_header_bridge()
    if stale:
        marker = "stale-token"
    else:
        monkeypatch.setattr(BaseClient, "_build_headers", BaseClient._build_headers._pr_agent_sdk_headers_original)
        marker = litellm_handler._SDKHeaderSnapshot({"custom_headers": {"Authorization": "synthetic-secret"}})
        assert "synthetic-secret" not in repr(marker)
    captured = []

    def send(request):
        captured.append(request)
        raise AssertionError("An unconsumed marker must fail before HTTP")

    with httpx.Client(transport=httpx.MockTransport(send)) as http_client:
        with openai.OpenAI(api_key="handler-key", http_client=http_client, max_retries=0) as client:
            with pytest.raises(error, match=message):
                client.chat.completions.create(model="gpt-4o", messages=[], extra_headers={
                    litellm_handler._SDK_HEADER_MARKER: marker,
                })
    assert not captured


def test_sdk_snapshot_token_is_rejected_by_http_layer_when_unconsumed():
    import h11

    from pr_agent.algo.ai_handlers import cloud_auth

    token = cloud_auth._register_sdk_snapshot({})
    try:
        with pytest.raises(h11.LocalProtocolError):
            h11.Request(method="POST", target="/", headers=[
                ("host", "example.com"), (litellm_handler._SDK_HEADER_MARKER, token),
            ])
    finally:
        cloud_auth._sdk_header_snapshots.pop(token, None)


async def test_sdk_snapshot_is_released_after_call_stream_close_and_discard():
    import gc

    from pr_agent.algo.ai_handlers import cloud_auth

    registry = cloud_auth._sdk_header_snapshots

    async def call():
        return "done"

    async def stream():
        yield 1
        yield 2

    token = cloud_auth._register_sdk_snapshot({})
    wrapped = cloud_auth._release_sdk_snapshot_after(call(), token)
    assert token in registry
    assert await wrapped == "done"
    assert token not in registry

    token = cloud_auth._register_sdk_snapshot({})
    wrapped = cloud_auth._release_sdk_snapshot_after(stream(), token)
    assert await wrapped.__anext__() == 1
    assert token in registry
    await wrapped.aclose()
    assert token not in registry

    token = cloud_auth._register_sdk_snapshot({})
    inner = call()
    wrapped = cloud_auth._release_sdk_snapshot_after(inner, token)
    assert token in registry
    wrapped.close()
    inner.close()
    del wrapped
    gc.collect()
    assert token not in registry

    token = cloud_auth._register_sdk_snapshot({})
    assert cloud_auth._release_sdk_snapshot_after("sync-result", token) == "sync-result"
    assert token not in registry


@pytest.mark.parametrize("initial_key", (None, "handler-key"))
async def test_manus_responses_transport_uses_request_local_credentials(monkeypatch, initial_key):
    monkeypatch.delenv("MANUS_API_KEY", raising=False)
    if initial_key:
        monkeypatch.setenv("MANUS_API_KEY", initial_key)
    monkeypatch.setenv("MANUS_API_BASE", "https://handler.example/v1")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("MANUS_API_KEY", "another-handler-key")
    # Keep native completion-to-Responses dispatch and authentication intact.
    captured = _intercept_native_send(monkeypatch)
    model = "manus/responses/manus-1.6"
    async with _native_chat_logging_worker(monkeypatch):
        with pytest.raises(_TransportReached):
            await handler._acompletion(
                model=model, messages=[{"role": "user", "content": "test"}],
                **handler._get_provider_request_params(model),
            )
    assert len(captured) == 1
    assert str(captured[0].url) == "https://handler.example/v1/responses"
    assert captured[0].headers["api_key"] == (initial_key or DUMMY_LITELLM_API_KEY)


@pytest.mark.parametrize(("name", "initial_key", "cap", "effort", "stop", "version", "price"), (
    *(("gemini-2.5-pro", key, cap, None, ("STOP", "stop"), None, price) for key, cap, price in (
        (None, 0, None), ("handler-palm-key", 0, ("3.8-flash", "2026-12-01", "0.001725", "0.001725")),
        ("handler-palm-key", 8192, ("2.5-pro", "2026-12-11", None, "0.0034375")))),
    ("gemini-3-flash-preview", "handler-palm-key", 8192, "none", ("STOP", "stop"), None,
     ("3-flash-preview", "2026-12-11", "0.001225", "0.001225")),
    *((f"gemini-{model}", "handler-palm-key", cap, effort, ("STOP", "stop"), None,
       ("3.8-flash", on_date, expected, "0.001725")) for model, cap, effort, on_date, expected in (
        ("3.7-flash", 0, None, "2026-10-07", None),
        ("3.7-flash", 8192, "none", "2026-10-08", "0.001725"),
        ("3.8-flash", 8192, "max", "2026-12-31", "0.001725"),
    )),
    *(("gemini-3.8-flash", "handler-palm-key", 0, None, ("STOP", "stop"), None,
       ("3.8-flash", "2026-12-11", None, None, override)) for override in (
        {"promptTokenCount": "2000"}, {"thoughtsTokenCount": 50.0}, {"toolUsePromptTokenCount": False},
        {"cachedContentTokenCount": 2100},
    )),
    *(("vertex_ai/gemini-2.5-pro", token, 8192, None, ("STOP", "stop"), None, None)
      for token in ("captured-adc-token", "owned-service-token")),
    *(("gemini-2.5-pro", "handler-palm-key", 0, None, stop, None, price) for stop, price in (
        (("MAX_TOKENS", "length"), ("3.8-flash", "2027-01-01", "0.00345", "0.001725")),
        (("MALFORMED_FUNCTION_CALL", "stop"), None), (("OTHER", "content_filter"), None), (("SAFETY", None), None))),
    *(("gemini-2.5-pro" if suffix == "v1" else "gemini-3.7-flash", "owned-palm-key", 0, None, ("STOP", "stop"),
       suffix, ("3.8-flash", "2026-12-11", None, None) if suffix.startswith("relay/") else None)
      for suffix in ("v1", "v1/", "v1alpha", "v1alpha/", "v1beta", "v1beta/", "relay//v1///")),
))
async def test_gemini_text_transport_uses_request_local_credentials(
    monkeypatch, tmp_path, vertex_test_service_account_key, name, initial_key, cap, effort, stop, version, price,
):
    reason, finish = stop
    vertex = name.startswith("vertex_ai/")
    model = name if vertex else f"gemini/{name}"
    name = model.split("/", 1)[1]
    returned, today, expected, legacy_cost, *usage_overrides = price or (
        name.removeprefix("gemini-"), "2026-12-11", None, None,
    )
    default_version = "v1" if vertex else ("v1beta" if name == "gemini-2.5-pro" else "v1alpha")
    use_default = not vertex and name == "gemini-2.5-pro" and version is None
    host = "generativelanguage.googleapis.com" if price or use_default else "gemini-palm.invalid"
    endpoint, resource = f"https://{host}/{version or default_version}", ""
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    service_account = initial_key == "owned-service-token"
    if vertex:
        if service_account:
            adc_path, exchanges = _mock_vertex_service_account(monkeypatch, tmp_path, vertex_test_service_account_key)
        else:
            _mock_vertex_default_adc(monkeypatch, tmp_path, initial_key, quota_project="unrelated-quota-project")
        monkeypatch.setenv("VERTEXAI_API_BASE", endpoint)
        project = "credential-project" if service_account else "owned-project"
        resource = f"projects/{project}/locations/us-central1/publishers/google/"
    else:
        if not use_default:
            monkeypatch.setenv("GEMINI_API_BASE", endpoint)
        if initial_key:
            monkeypatch.setenv("PALM_API_KEY", initial_key)
    settings = _make_settings({"config.output_run_cost": True})
    settings.config.ai_timeout = 7.25 if service_account else 30
    settings.config.reasoning_effort = effort
    settings.config.get = {"max_output_tokens": cap}.get
    for module in (litellm_handler, agent_ai_handler):
        monkeypatch.setattr(module, "get_settings", lambda **_: settings)
    monkeypatch.setattr(gemini_developer_cost, "_utc_today", lambda: date.fromisoformat(today))
    handler = LiteLLMAIHandler()
    if service_account:
        adc_path.unlink()
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    monkeypatch.setenv("PALM_API_KEY", "another-handler-palm-key")
    captured = []

    def respond(request):
        expected_url = f"{endpoint.rstrip('/')}/{resource}models/{name}:generateContent"
        assert (request.method, str(request.url)) == ("POST", expected_url)
        assert request.headers.get_list("authorization") == ([f"Bearer {initial_key}"] if vertex else [])
        assert request.headers.get_list("x-goog-api-key") == ([] if vertex else [initial_key or DUMMY_LITELLM_API_KEY])
        assert not {"cookie", "x-foreign-key", "x-goog-user-project"} & set(request.headers) and not request.url.query
        assert not vertex or set(request.extensions["timeout"].values()) == {settings.config.ai_timeout}
        captured.append(request.content)
        parts = [{"text": "  first\n"}, {"text": "private thought", "thought": True}, {"text": "\nsecond\nline  \n"}]
        candidate = {"content": {"role": "model", "parts": parts}, "finishReason": reason, "index": 0}
        usage = {"promptTokenCount": 2000, "cachedContentTokenCount": 500, "candidatesTokenCount": 100,
                 "thoughtsTokenCount": 50, "totalTokenCount": 2150}
        if usage_overrides and len(captured) > 1:
            usage.update(usage_overrides[0])
        return httpx.Response(200, json={"modelVersion": f"gemini-{returned}", "candidates": [candidate],
                                         "usageMetadata": usage})

    transport = httpx.MockTransport(respond)
    outcome = nullcontext() if finish else pytest.raises(openai.APIError, match="finish_reason: content_filter")
    legacy_run = init_run_details()
    with monkeypatch.context() as legacy_http, outcome:
        legacy_http.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: transport)
        async with _native_chat_logging_worker(legacy_http):
            legacy = await handler.chat_completion(model, "sys", "usr", temperature=0.3)
    legacy_sends = 1 if finish else 2
    assert len(captured) == legacy_sends and (finish is None or legacy == ("  first\n\nsecond\nline  \n", finish))
    assert not service_account or len(exchanges) == 1
    assert not legacy_cost or legacy_run.total_cost_usd == pytest.approx(Decimal(legacy_cost))
    if initial_key is None:
        return
    pytest.importorskip("langchain_google_genai")
    monkeypatch.setenv("GOOGLE_API_KEY", "late-google-key")
    prepared = handler._get_provider_request_params(model)
    if vertex:
        monkeypatch.setattr("google.auth.default", MagicMock(side_effect=AssertionError("Unexpected ambient ADC")))
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "late-project")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "late-location")
    attempt = AsyncMock(wraps=run_agent_attempt)
    monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", attempt)
    with outcome:
        result, usage = await complete_prepared_chat(
            plans[0], routes[0], base_url=prepared["api_base"], api_key=prepared.get("api_key", ""),
            auth_token=initial_key if vertex and not service_account else None,
            vertex_adc_snapshot=handler._vertex_gac_adc if service_account else None,
            vertex_project=prepared.get("vertex_project"), vertex_location=prepared.get("vertex_location"),
            http_client_factory=lambda: httpx.AsyncClient(
                transport=transport, **(_FOREIGN if use_default or price and not version else {})),
        )
        assert (result.text, result.finish_reason) == legacy
        assert [usage[key] for key in ("input_tokens", "output_tokens", "total_tokens")] == [2000, 150, 2150]
        assert result.cost_usd == (Decimal(expected) if expected else None)
    attempt.assert_awaited_once()
    assert [json.loads(body) for body in captured] == [json.loads(captured[0])] * (legacy_sends + 1)
    assert not service_account or (len(exchanges) == 2 and exchanges[0] == exchanges[1])


@pytest.mark.parametrize(("failure", "error", "sends", "wait"), (
    *((code, openai.BadRequestError, 1, None) for code in (201, 400, 403, 409, 413, b"{PRIVATE", b"null", b"[]", b"{}",
                                                         b'{"usageMetadata":{},"candidates":[{"content":"PRIVATE"}]}')),
    (b'{"candidates":[null]}', openai.APIConnectionError, 2, 0),
    (401, openai.AuthenticationError, 1, None), (404, openai.NotFoundError, 2, 0),
    (429, openai.RateLimitError, 2, 0.123),
    *((code, openai.InternalServerError, 2, 0.123) for code in (302, 500)),
    *((code, openai.APIStatusError, 2, 0.123) for code in (502, 503)),
    *((kind, openai.APITimeoutError, 2, 0) for kind in (408, 504, httpx.ReadTimeout, httpx.ConnectTimeout,
                                                     httpx.WriteTimeout, httpx.PoolTimeout)),
    (httpx.ReadTimeout, openai.APITimeoutError, 1, None), (httpx.ConnectError, openai.APIConnectionError, 4, 0.5),
    *((kind, openai.APIConnectionError, 2, 0.5) for kind in (httpx.ReadError, httpx.RemoteProtocolError,
                                                          httpx.WriteError, httpx.ProxyError)),
))
async def test_gemini_developer_preserves_retry_contract(monkeypatch, failure, error, sends, wait):
    pytest.importorskip("langchain_google_genai")
    endpoint, secret, model = "https://gemini-errors.invalid/v1beta", "synthetic-error-marker", "gemini/gemini-2.5-pro"
    plan = CompletionRequest(model, model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
                             7.25, False, temperature=0.3, reasoning_effort="medium")
    settings, sleep, captured = _make_settings(), AsyncMock(), []
    settings.config.get = {"num_retries": 1, "retry_same_model_on_timeout": wait is not None}.get
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **kwargs: lambda state: 0.5)

    def respond(request):
        captured.append(request)
        if isinstance(failure, bytes):
            return httpx.Response(200, content=failure.replace(b"PRIVATE", secret.encode()), request=request)
        if isinstance(failure, int):
            return httpx.Response(failure, headers={"Retry-After": "0.123", "X-Private": secret},
                                  json={"error": {"code": failure, "message": secret}}, request=request)
        raise failure(secret, request=request)

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        await complete_prepared_chat(
            plan, CompletionRoute("gemini", "gemini", model), base_url=endpoint, api_key=secret,
            http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )

    attempt.retry.sleep = sleep
    with pytest.raises(error) as caught:
        await attempt()
    failure_error = caught.value
    assert type(failure_error) is error and failure_error.body is None and failure_error.__context__ is None
    assert "x-goog-api-key" not in failure_error.request.headers and not failure_error.request.content
    assert secret not in str(failure_error)
    assert len(captured) == sends and all(set(r.extensions["timeout"].values()) == {7.25} for r in captured)
    assert [entry.args for entry in sleep.await_args_list] == ([] if wait is None else [(wait,)])
    if isinstance(failure, int):
        assert failure_error.status_code == {201: 422, 302: 500}.get(failure, failure)
        if error is not openai.APITimeoutError:
            assert not failure_error.response.content
            assert dict(failure_error.response.headers) == {"retry-after": "0.123"}
    elif isinstance(failure, bytes):
        assert failure_error.status_code == (422 if error is openai.BadRequestError else 500)
        assert failure_error.__cause__ is None
    else:
        assert failure_error.status_code == (408 if error is openai.APITimeoutError else 500)
        cause = failure_error.__cause__
        assert type(cause) is failure and secret not in str(cause) and "x-goog-api-key" not in cause.request.headers


@pytest.mark.parametrize("model", ("gemini-2.5-pro", "gemini-3-flash-preview"))
@pytest.mark.parametrize("entrypoint", ("chat", "probe", "stream"))
@pytest.mark.parametrize("initial_key", (None, "owned-key"))
@pytest.mark.parametrize("initial_base", (None, "https://owned.example/v1"))
@pytest.mark.parametrize(("source", "header_key"), (
    ("environment", None), ("global", None), ("environment", "explicit-header-key"),
))
async def test_native_gemini_executor_boundary(
    monkeypatch, model, entrypoint, initial_key, initial_base, source, header_key,
):
    for variable, value in (("GEMINI_API_KEY", initial_key), ("GEMINI_API_BASE", initial_base)):
        if value:
            monkeypatch.setenv(variable, value)
    if header_key:
        settings = _make_settings({"LITELLM.EXTRA_HEADERS": json.dumps({"x-goog-api-key": header_key})})
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    boundaries = []
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor

    def mutate_then_dispatch(executor, function, *args):
        if not boundaries:
            boundaries.append(function)
            if source == "environment":
                monkeypatch.setenv("GEMINI_API_KEY", "foreign-key")
                monkeypatch.setenv("GEMINI_API_BASE", "https://foreign.example/v1")
            else:
                monkeypatch.setattr(litellm, "api_key", "foreign-key")
                monkeypatch.setattr(litellm, "api_base", "https://foreign.example/v1")
        return run_in_executor(executor, function, *args)

    # Mutate only after the adapter's guards; retain native dispatch and URL/auth
    # selection and stop at HTTP before response parsing or streaming cleanup.
    monkeypatch.setattr(loop, "run_in_executor", mutate_then_dispatch)
    captured = _intercept_native_send(monkeypatch)
    if entrypoint == "stream":
        monkeypatch.setattr(handler, "_requires_streaming", lambda model: True)
    async with _native_chat_logging_worker(monkeypatch):
        with pytest.raises(_TransportReached):
            await _invoke_chat_or_probe(handler, f"gemini/{model}", "probe" if entrypoint == "probe" else "chat")
    assert len(boundaries) == len(captured) == 1
    version = "v1alpha" if "gemini-3" in model else "v1beta"
    base = initial_base or f"https://generativelanguage.googleapis.com/{version}"
    endpoint = "streamGenerateContent?alt=sse" if entrypoint == "stream" else "generateContent"
    assert str(captured[0].url) == f"{base}/models/{model}:{endpoint}"
    assert captured[0].headers["x-goog-api-key"] == (header_key or initial_key or DUMMY_LITELLM_API_KEY)


@pytest.mark.parametrize(("initial_key", "initial_account", "api_base"), (
    (None, "handler-account", None),
    ("handler-key", "handler-account", None),
    ("pat/handler-pat", "handler-account", None),
    (None, None, None),
    ("handler-key", None, None),
    ("handler-key", "", None),
    ("handler-key", "invalid account", None),
    ("handler-key", None, "https://explicit.example"),
))
@pytest.mark.parametrize("timing", (None, "before_params", "after_params"))
@pytest.mark.parametrize("model_name", ("llama3.1-8b", "claude-3-5-sonnet"))
async def test_snowflake_transport_keeps_credential_and_account_sources(
    monkeypatch, initial_key, initial_account, api_base, timing, model_name,
):
    if initial_key is not None:
        monkeypatch.setenv("SNOWFLAKE_JWT", initial_key)
    if initial_account is not None:
        monkeypatch.setenv("SNOWFLAKE_ACCOUNT_ID", initial_account)
    handler = LiteLLMAIHandler()
    if api_base:
        # Defensive precedence check: Snowflake has no API base setting today.
        handler._provider_request_params["snowflake"] = {"api_base": api_base}
    model = f"snowflake/{model_name}"
    captured = []

    def send(client, request, **kwargs):
        captured.append(request)
        raise _TransportReached

    async def async_send(client, request, **kwargs):
        return send(client, request, **kwargs)

    def mutate():
        monkeypatch.setenv("SNOWFLAKE_JWT", "another-handler-key")
        monkeypatch.setenv("SNOWFLAKE_ACCOUNT_ID", "another-account")

    # Keep both native Snowflake endpoint/auth paths; stop only at HTTP transport.
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    if timing == "before_params":
        mutate()
    resolve_params = handler._get_provider_request_params

    def request_params(*args, **kwargs):
        params = resolve_params(*args, **kwargs)
        if timing == "after_params":
            mutate()
        return params

    monkeypatch.setattr(handler, "_get_provider_request_params", request_params)
    valid_request = initial_key and (api_base or initial_account == "handler-account")
    async with _native_chat_logging_worker(monkeypatch):
        if not initial_key:
            error, match = ValueError, "Snowflake JWT was not resolved for this request"
        elif not api_base and not initial_account:
            error, match = ValueError, "Snowflake account was not resolved for this request"
        else:
            error = _TransportReached if valid_request else litellm.APIConnectionError
            match = None if valid_request else "Invalid account_id format"
        with pytest.raises(error, match=match):
            await handler.chat_completion(model=model, system="system", user="test")
    if not valid_request:
        assert not captured
        return
    assert len(captured) == 1
    endpoint = "messages" if model_name.startswith("claude") else "chat/completions"
    base = api_base or "https://handler-account.snowflakecomputing.com"
    assert str(captured[0].url) == f"{base}/api/v2/cortex/v1/{endpoint}"
    expected_key = initial_key
    assert captured[0].headers["authorization"] == f"Bearer {expected_key.removeprefix('pat/')}"
    assert captured[0].headers["x-snowflake-authorization-token-type"] == (
        "PROGRAMMATIC_ACCESS_TOKEN" if expected_key.startswith("pat/") else "KEYPAIR_JWT"
    )
    assert "account_id" not in json.loads(captured[0].content)


def test_keyless_registry_provider_does_not_read_a_missing_environment_name(monkeypatch):
    provider_config = type("ProviderConfig", (), {"api_key_env": None})()
    registry = MagicMock()
    registry.list_providers.return_value = ["keyless"]
    registry.get.return_value = provider_config
    monkeypatch.setattr(litellm_handler, "JSONProviderRegistry", registry)

    handler = LiteLLMAIHandler()

    assert handler._provider_environment_api_keys == {}
    assert litellm_handler._has_live_provider_api_key_environment("keyless") is False
    registry.get.assert_called_with("keyless")


@pytest.mark.parametrize(("model", "key"), (
    ("gpt-4o", None), ("gpt-4o", "native-openai-key"), ("custom_openai/my-model", "native-openai-key"),
))
async def test_native_openai_key_is_request_local(monkeypatch, model, key):
    if key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", key)
        monkeypatch.setattr(litellm, "api_key", "another-request-key")
    assert (await _call(LiteLLMAIHandler(), model))["api_key"] == (key or DUMMY_LITELLM_API_KEY)
    assert os.environ.get("OPENAI_API_KEY") == key
    assert litellm.api_key == ("another-request-key" if key else None)
    if key is None:
        assert litellm.openai_key is None and openai.api_key is None


@pytest.mark.parametrize(("env", "overrides", "globals_", "key", "base"), (
    pytest.param({"OPENAI_LIKE_API_KEY": "owned"}, {}, {"api_key": "foreign"}, "owned", None, id="native-vs-global"),
    pytest.param({"OPENAI_LIKE_API_KEY": "owned", "OPENAI_API_KEY": "foreign"}, {}, {}, "owned", None,
                 id="native-vs-openai-env"),
    pytest.param({"OPENAI_LIKE_API_KEY": "owned"},
                 {"OPENAI.KEY": "foreign", "OPENAI.API_BASE": "https://gateway.example/v1"},
                 {}, "owned", "https://gateway.example/v1", id="native-vs-config"),
    pytest.param({"OPENAI_LIKE_API_BASE": "https://openai-like.example/v1"}, {"OPENAI.KEY": "foreign"}, {},
                 DUMMY_LITELLM_API_KEY, "https://openai-like.example/v1", id="native-endpoint-vs-config"),
    pytest.param({"OPENAI_LIKE_API_BASE": "https://gateway.example/v1"},
                 {"OPENAI.KEY": "owned", "OPENAI.API_BASE": "https://gateway.example/v1"},
                 {}, "owned", "https://gateway.example/v1", id="matching-config"),
    pytest.param({}, {}, {}, None, None, id="keyless"),
    *(pytest.param({}, {}, {name: "foreign"}, DUMMY_LITELLM_API_KEY, None, id=name)
      for name in ("api_key", "openai_key")),
    pytest.param({"OPENAI_API_KEY": "foreign"}, {}, {}, DUMMY_LITELLM_API_KEY, None, id="unrelated-openai-env"),
))
async def test_openai_like_keeps_request_local_endpoint_and_key(monkeypatch, env, overrides, globals_, key, base):
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    for name, value in globals_.items():
        monkeypatch.setattr(litellm, name, value)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    kwargs = await _call(LiteLLMAIHandler(), "openai_like/my-model")
    assert ("api_key" in kwargs) is (key is not None) and kwargs.get("api_key") == key
    if base is not None:
        assert kwargs["api_base"] == base
    assert all(getattr(litellm, name) == value for name, value in globals_.items())


@pytest.mark.parametrize(("model", "environment_variable"), (
    ("amazon_nova/model", "AMAZON_NOVA_API_KEY"),
    ("aleph_alpha/model", "ALEPHALPHA_API_KEY"),
    ("anthropic/claude-x", "ANTHROPIC_API_KEY"),
    ("azure/gpt-4o", "AZURE_API_KEY"),
    ("azure_ai/gpt-4o", "AZURE_AI_API_KEY"),
    ("bedrock_mantle/openai.gpt-oss-120b", "AWS_BEARER_TOKEN_BEDROCK"),
    ("codestral/codestral-latest", "CODESTRAL_API_KEY"),
    ("cohere/command-r", "CO_API_KEY"),
    ("cohere_chat/command-r", "COHERE_API_KEY"),
    ("cloudflare/model", "CLOUDFLARE_API_KEY"),
    ("compactifai/model", "COMPACTIFAI_API_KEY"),
    ("dashscope/qwen-max", "DASHSCOPE_API_KEY"),
    ("databricks/model", "DATABRICKS_API_KEY"),
    ("datarobot/model", "DATAROBOT_API_TOKEN"),
    ("deepinfra/model", "DEEPINFRA_API_KEY"),
    ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY"),
    ("gemini/gemini-2.5-pro", "GEMINI_API_KEY"),
    ("gemini/gemini-2.5-pro", "PALM_API_KEY"),
    ("gradient_ai/model", "GRADIENT_AI_API_KEY"),
    ("groq/model", "GROQ_API_KEY"),
    ("heroku/model", "HEROKU_API_KEY"),
    ("huggingface/model", "HF_TOKEN"),
    ("langflow/model", "LANGFLOW_API_KEY"),
    ("langgraph/model", "LANGGRAPH_API_KEY"),
    ("mistral/model", "MISTRAL_API_KEY"),
    ("moonshot/model", "MOONSHOT_API_KEY"),
    ("minimax/model", "MINIMAX_API_KEY"),
    ("lemonade/model", "LEMONADE_API_KEY"),
    ("ollama/model", "OLLAMA_API_KEY"),
    ("openai/gpt-4o", "OPENAI_API_KEY"),
    ("opencode_go/deepseek-v4.1-flash", "OPENCODE_API_KEY"),
    ("opencode_go/deepseek-v4.1-flash", "OPENCODE_GO_API_KEY"),
    ("openrouter/model", "OPENROUTER_API_KEY"),
    ("predibase/model", "PREDIBASE_API_KEY"),
    ("replicate/model", "REPLICATE_API_TOKEN"),
    ("sambanova/model", "SAMBANOVA_API_KEY"),
    ("sap/model", "AICORE_SERVICE_KEY"),
    ("text-completion-codestral/codestral-latest", "CODESTRAL_API_KEY"),
    ("text-completion-inception/model", "INCEPTION_API_KEY"),
    ("together_ai/model", "TOGETHERAI_API_KEY"),
    ("veniceai/model", "VENICE_AI_API_KEY"),
    ("watsonx/model", "WATSONX_API_KEY"),
    ("watsonx_text/model", "WX_API_KEY"),
    ("xai/model", "XAI_API_KEY"),
    ("xiaomi_mimo/model", "XIAOMI_MIMO_API_KEY"),
    ("zai/model", "ZAI_API_KEY"),
))
async def test_native_provider_key_shadows_residual_global(monkeypatch, model, environment_variable):
    monkeypatch.setenv(environment_variable, "native-provider-key")
    monkeypatch.setattr(litellm, "api_key", "another-request-key")
    if model == "together_ai/model":
        # Isolate temperature metadata, which separately resolves the provider.
        resolve_provider = MagicMock(side_effect=AssertionError("explicit providers must use the environment snapshot"))
        monkeypatch.setattr(litellm, "get_llm_provider", resolve_provider)
        monkeypatch.setattr(
            litellm, "get_supported_openai_params", lambda model, custom_llm_provider=None: ["temperature"],
        )
    kwargs = await _call(LiteLLMAIHandler(), model)
    assert kwargs["api_key"] == "native-provider-key"
    assert litellm.api_key == "another-request-key"
    if model == "together_ai/model":
        resolve_provider.assert_not_called()


@pytest.mark.parametrize(("variable", "key", "model"), (
    ("GROQ_API_KEY", "later-provider-key", "groq/model"),
    ("OPENAI_API_KEY", "later-openai-key", "openai_like/model"),
))
async def test_late_native_key_does_not_bypass_handler_snapshot(monkeypatch, variable, key, model):
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(variable, key)
    kwargs = await _call(handler, model)
    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize(("model", "preferred_variable", "fallback_variable"), (
    ("azure/gpt-4o", "AZURE_OPENAI_API_KEY", "AZURE_API_KEY"),
    ("bedrock_mantle/openai.gpt-oss-120b", "BEDROCK_MANTLE_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"),
    ("cohere/command-r", "COHERE_API_KEY", "CO_API_KEY"),
    ("featherless_ai/model", "FEATHERLESS_AI_API_KEY", "FEATHERLESS_API_KEY"),
    ("fireworks_ai/model", "FIREWORKS_API_KEY", "FIREWORKS_AI_API_KEY"),
    ("fireworks_ai/model", "FIREWORKS_AI_API_KEY", "FIREWORKSAI_API_KEY"),
    ("fireworks_ai/model", "FIREWORKSAI_API_KEY", "FIREWORKS_AI_TOKEN"),
    ("friendliai/model", "FRIENDLIAI_API_KEY", "FRIENDLI_TOKEN"),
    ("gemini/gemini-2.5-pro", "GOOGLE_API_KEY", "GEMINI_API_KEY"),
    ("gemini/gemini-2.5-pro", "GEMINI_API_KEY", "PALM_API_KEY"),
    ("huggingface/model", "HF_TOKEN", "HUGGINGFACE_API_KEY"),
    ("mistral/model", "MISTRAL_AZURE_API_KEY", "MISTRAL_API_KEY"),
    ("openrouter/model", "OPENROUTER_API_KEY", "OR_API_KEY"),
    ("perplexity/model", "PERPLEXITYAI_API_KEY", "PERPLEXITY_API_KEY"),
    ("replicate/model", "REPLICATE_API_KEY", "REPLICATE_API_TOKEN"),
    ("together_ai/model", "TOGETHER_API_KEY", "TOGETHER_AI_API_KEY"),
    ("together_ai/model", "TOGETHER_AI_API_KEY", "TOGETHERAI_API_KEY"),
    ("together_ai/model", "TOGETHERAI_API_KEY", "TOGETHER_AI_TOKEN"),
    ("vercel_ai_gateway/model", "VERCEL_AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN"),
    ("watsonx/model", "WATSONX_APIKEY", "WATSONX_API_KEY"),
    ("watsonx/model", "WATSONX_API_KEY", "WX_API_KEY"),
    ("watsonx_text/model", "WATSONX_APIKEY", "WATSONX_API_KEY"),
    ("watsonx_text/model", "WATSONX_API_KEY", "WX_API_KEY"),
))
async def test_native_provider_environment_precedence(monkeypatch, model, preferred_variable, fallback_variable):
    monkeypatch.setenv(preferred_variable, "preferred-provider-key")
    monkeypatch.setenv(fallback_variable, "fallback-provider-key")

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["api_key"] == "preferred-provider-key"


@pytest.mark.parametrize(("model", "iam_key"), (
    ("watsonx/model", "iam-api-key"), ("watsonx_text/model", "iam-api-key"), ("watsonx_text/model", None),
))
async def test_watsonx_zen_auth_blocks_generic_api_key(monkeypatch, model, iam_key):
    if iam_key:
        monkeypatch.setenv("WX_API_KEY", iam_key)
    monkeypatch.setenv("WATSONX_ZENAPIKEY", "zen-api-key")

    kwargs = await _call(LiteLLMAIHandler(), model)
    assert kwargs["api_key"] == litellm_handler.DUMMY_LITELLM_API_KEY
    assert kwargs["zen_api_key"] == "zen-api-key"


async def test_request_setting_overrides_native_provider_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "native-anthropic-key")
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"ANTHROPIC.KEY": "request-anthropic-key"}),
    )

    kwargs = await _call(LiteLLMAIHandler(), "anthropic/claude-x")

    assert kwargs["api_key"] == "request-anthropic-key"


_CACHE_EPHEMERAL = {"type": "ephemeral"}
_CACHE_HOUR = {"type": "ephemeral", "ttl": "1h"}
_FOREIGN = {"auth": ("f", "f"), "params": {"f": "f"}, "cookies": {"f": "f"}, "headers": {"X-Foreign-Key": "f"}}
_NATIVE_CACHE_CASES = {
    "cache_system": ([{"location": "message", "role": "system"}], _CACHE_EPHEMERAL, None),
    "cache_user": ([{"location": "message", "role": "user", "control": _CACHE_HOUR}], None, _CACHE_HOUR),
    "cache_indices": ([
        {"location": "message", "index": 0, "role": "user", "control": _CACHE_HOUR},
        {"location": "message", "role": "system"},
        {"location": "message", "index": "-1", "role": "system"},
    ], _CACHE_HOUR, _CACHE_EPHEMERAL),
    "cache_malformed_string": ([
        {"location": "message", "index": "invalid", "role": "system", "control": {}},
    ], _CACHE_EPHEMERAL, None),
    "cache_ignored": ([
        None, {"location": "tool_config"}, {"location": "message", "index": -3, "role": "system"},
    ], None, None),
}


@pytest.mark.parametrize(("entrypoint", "source", "api_key", "bearer"), (
    *((entrypoint, *auth) for entrypoint, auth in product(("chat", "probe"), (
        ("settings", DUMMY_LITELLM_API_KEY, None),
        ("environment", DUMMY_LITELLM_API_KEY, None),
        ("settings", DUMMY_LITELLM_API_KEY, "owned-bearer"),
        ("environment", DUMMY_LITELLM_API_KEY, "owned-bearer"),
        ("settings", "ordinary-key", "owned-bearer"),
        ("environment", "ordinary-key", None),
        ("keyless", None, None),
        ("keyless", None, "owned-bearer"),
    ))),
    ("paired", "settings", "ordinary-key", "owned-bearer"),
    ("paired", "keyless", None, "owned-bearer"),
    ("cache", "settings", "ordinary-key", None),
    ("cache_split_user", "settings", "ordinary-key", None),
    *((mode, "settings", "ordinary-key", None) for mode in _NATIVE_CACHE_CASES),
    ("extended", "settings", "ordinary-key", None),
    ("adaptive", "settings", "ordinary-key", None),
    *((f"stream_{mode}", "settings", "ordinary-key", None)
      for mode in ("cache", "adaptive", "no_usage", "repeated", "eof", "cancel")),
))
async def test_native_anthropic_captured_literal_key(monkeypatch, entrypoint, source, api_key, bearer):
    mode = entrypoint.removeprefix("stream_")
    streaming = mode != entrypoint
    paired = entrypoint not in ("chat", "probe")
    if entrypoint == "probe":
        # The minimal probe is system-only; let native LiteLLM add its user message
        # so this test reaches authentication/HTTP without changing probe production code.
        monkeypatch.setattr(litellm, "modify_params", True)
    overrides = {"ANTHROPIC.KEY": api_key} if source == "settings" else {}
    system = "sys"
    if mode in _NATIVE_CACHE_CASES:
        points, expected_system_cache, expected_user_cache = _NATIVE_CACHE_CASES[mode]
        overrides["LITELLM.CACHE_CONTROL_INJECTION_POINTS"] = points
    if mode in ("cache", "cache_split_user"):
        points = [{"location": "message", "role": "system", "control": _CACHE_HOUR}]
        if mode == "cache_split_user":
            points += [
                {"location": "message", "index": 0}, {"location": "message", "index": -1},
            ]
        overrides["LITELLM.CACHE_CONTROL_INJECTION_POINTS"] = points
        monkeypatch.setattr(litellm_handler, "get_skills_context", lambda: "SKILL")
        prefix = litellm_handler.render_skills_prefix(skills_context="SKILL")
        system = prefix + system
    endpoint = "https://anthropic-fixture.invalid" if paired else "https://api.anthropic.com"
    if paired:
        monkeypatch.setenv("ANTHROPIC_API_BASE", endpoint)
        overrides["LITELLM.EXTRA_HEADERS"] = '{"X-Owned":"mine"}'
    settings = _make_settings(overrides)
    if paired:
        settings.config.get = {
            "max_output_tokens": 2048 if not api_key else 4096 if mode == "adaptive" else 0,
            "enable_claude_extended_thinking": mode == "extended",
            "claude_extended_thinking_budget_tokens": 2048,
            "claude_extended_thinking_max_output_tokens": 4096,
            "enable_claude_adaptive_thinking": mode == "adaptive",
            "num_retries": 2,
        }.get
        settings.config.reasoning_effort = "high" if mode == "adaptive" else None
        monkeypatch.setattr(litellm_helpers, "get_settings", lambda: settings)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings if paired else _make_settings(overrides))
    if source == "environment":
        monkeypatch.setenv("ANTHROPIC_API_KEY", api_key)
    if bearer:
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", bearer)
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "foreign-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "foreign-bearer")
    prepared = {}
    if paired:
        plans, routes = _record_prepared_chat(monkeypatch, handler)
        dispatch = handler._acompletion

        async def observe(**kwargs):
            prepared.update(kwargs)
            return await dispatch(**kwargs)

        monkeypatch.setattr(handler, "_acompletion", observe)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://foreign.invalid")
        monkeypatch.setenv(
            "ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer foreign\nX-API-Key: foreign\nX-Foreign: x",
        )
    captured, closed = [], []
    reading, disconnected = asyncio.Event(), asyncio.Event()
    model = "anthropic/" + {
        "cache": "claude-sonnet-5", "extended": "claude-opus-4-6", "adaptive": "claude-opus-4-8",
        "cache_split_user": "claude-sonnet-5",
    }.get(mode, "claude-sonnet-4")
    if streaming:
        handler.streaming_required_models = [model]
    content = "  ok  " if paired else "ok"
    length = (paired and not api_key) or (streaming and mode == "adaptive")
    reason = "max_tokens" if length else "end_turn"
    blocks = [{"type": "text", "text": content}]
    if mode in ("extended", "adaptive"):
        blocks.insert(0, {"type": "thinking", "thinking": "synthetic hidden thought", "signature": "fixture"})

    def response(request, http=httpx):
        captured.append(request)
        body = {
            "id": "test", "type": "message", "role": "assistant", "model": model.removeprefix("anthropic/"),
            "content": blocks, "stop_reason": reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        if streaming:
            return _sdk_anthropic_stream(http, request, mode, body, reading, closed, disconnected)
        return http.Response(200, request=request, json=body)

    async def complete(call, interrupted_error):
        if mode == "eof":
            with pytest.raises(interrupted_error):
                await call
        elif mode == "cancel":
            reading.clear()
            disconnected.clear()
            task = asyncio.create_task(call)
            try:
                await asyncio.wait_for(reading.wait(), 5)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            await asyncio.wait_for(disconnected.wait(), 5)
        else:
            return await call

    async def send(client, request, **kwargs):
        return response(request)

    if streaming:
        legacy_transport = httpx.MockTransport(response)
        monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: legacy_transport)
    else:
        monkeypatch.setattr(httpx.AsyncClient, "send", send)
    run = init_run_details()
    legacy_sends = 2 if mode == "eof" else 1
    async with _native_chat_logging_worker(monkeypatch):
        if api_key is None and bearer is None:
            with pytest.raises(litellm.AuthenticationError):
                await _invoke_chat_or_probe(handler, model, entrypoint)
            assert not captured
        else:
            if paired:
                legacy_result = await complete(handler.chat_completion(model, system, "usr"), MidStreamFallbackError)
            else:
                await _invoke_chat_or_probe(handler, model, entrypoint)
            assert len(captured) == legacy_sends
            assert str(captured[0].url) == f"{endpoint}/v1/messages"
            assert captured[0].headers.get_list("x-api-key") == ([api_key] if api_key else [])
            assert captured[0].headers.get_list("authorization") == ([] if api_key else [f"Bearer {bearer}"])
    assert litellm_handler._anthropic_request_auth_token.get() is None
    assert litellm_handler.AnthropicModelInfo.get_api_key() == "foreign-key"
    assert litellm_handler.AnthropicModelInfo.get_auth_token() == "foreign-bearer"
    if paired:
        pytest.importorskip("langchain.agents")
        pytest.importorskip("langchain_anthropic")
        import httpx2

        monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
        host = SimpleNamespace(config={"max_model_iterations": " 3 "}, get={}.get)
        monkeypatch.setattr(agent_ai_handler, "get_settings", lambda *, use_context=True: host)
        create_agent = MagicMock(wraps=pytest.importorskip("langchain.agents").create_agent)
        monkeypatch.setattr("langchain.agents.create_agent", create_agent)
        run_attempt = AsyncMock(wraps=agent_ai_handler.run_agent_attempt)
        monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", run_attempt)
        transport = httpx2.MockTransport(lambda request: response(request, httpx2))
        assert len(plans) == len(routes) == legacy_sends
        client = httpx2.AsyncClient(transport=transport)
        completion = await complete(complete_prepared_chat(
            plans[0], routes[0], base_url=prepared["api_base"], api_key=handler._captured_api_key("anthropic") or "",
            auth_token=handler._anthropic_auth_token, extra_headers=prepared["headers"],
            http_client_factory=lambda: client,
        ), InterruptedStreamError)
        with pytest.raises(ValueError, match="Unsupported prepared Anthropic options"):
            await complete_prepared_chat(replace(plans[0], user="synthetic"), routes[0], base_url=endpoint,
                                         api_key="test-key", http_client_factory=MagicMock(side_effect=AssertionError))
        assert run_attempt.await_count == 1 and run_attempt.await_args.kwargs == {"max_model_iterations": 3}
        assert create_agent.call_args.kwargs["middleware"][0].run_limit == 3
        telemetry = run_attempt.await_args.args[0]._async_client.open_telemetry
        assert telemetry["propagation"] is False and telemetry["traces"]["enabled"] is False
        assert len(captured) == legacy_sends + 1 and client.is_closed
        baseline, candidate = captured[0], captured[-1]
        assert candidate.method == baseline.method and str(candidate.url) == str(baseline.url)
        body = json.loads(candidate.content)
        assert body == json.loads(baseline.content)
        assert body["max_tokens"] == (4096 if not api_key or mode in ("extended", "adaptive") else 128_000)
        if streaming:
            assert body["stream"] is True and "stream_options" not in body
            assert len(closed) == len(captured)
        if mode in ("cache", "cache_split_user"):
            assert body["system"] == [
                {"type": "text", "text": text, "cache_control": _CACHE_HOUR} for text in (prefix, "sys")
            ]
            assert "temperature" not in body
        if mode in _NATIVE_CACHE_CASES:
            assert body["system"][0].get("cache_control") == expected_system_cache
            assert body["messages"][0]["content"][0].get("cache_control") == expected_user_cache
        if mode == "cache_split_user":
            assert body["messages"][0]["content"][0]["cache_control"] == _CACHE_EPHEMERAL
        if mode == "extended":
            assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048} and body["temperature"] == 1
            assert "output_config" not in body
        if mode == "adaptive":
            assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "high"}
            assert "temperature" not in body
        for header in ("x-api-key", "authorization", "x-owned", "anthropic-version", "x-foreign"):
            assert candidate.headers.get_list(header) == baseline.headers.get_list(header)
        assert candidate.headers.get_list("x-stainless-retry-count") == ["0"]
        if completion is None:
            assert legacy_result is None and run.num_ai_calls == 0
        else:
            result, usage = completion
            assert (result.text, result.finish_reason) == legacy_result == (content, "length" if length else "stop")
            expected = {"no_usage": (15, 1, 16), "repeated": (19, 2, 21)}.get(mode, (15, 4, 19))
            assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (
                expected if streaming else (1, 1, 2)
            ) == (run.prompt_tokens, run.completion_tokens, run.total_tokens)


@pytest.mark.parametrize(("failure", "error", "sends", "wait"), (
    *((code, openai.BadRequestError, 1, None) for code in (400, 402, 409, 412, 413, 422, 431, 499)),
    (401, openai.AuthenticationError, 1, None), (403, openai.PermissionDeniedError, 1, None),
    (404, openai.NotFoundError, 2, 0), (429, openai.RateLimitError, 2, 0.123),
    ((429, "31"), openai.RateLimitError, 2, 0.5), ((503, None), openai.APIStatusError, 2, 0.5),
    *((code, openai.InternalServerError, 2, 0.123) for code in (302, 500, 529)),
    *((code, openai.APIStatusError, 2, 0.123) for code in (501, 502, 503)),
    *((kind, openai.APITimeoutError, 2, 0) for kind in (408, 504, "ReadTimeout", "ConnectTimeout", "WriteTimeout",
                                                      "PoolTimeout")),
    ("ReadTimeout", openai.APITimeoutError, 1, None), ("ConnectError", openai.APIConnectionError, 4, 0.5),
    *((kind, openai.APIConnectionError, 2, 0.5) for kind in ("ReadError", "RemoteProtocolError", "WriteError",
                                                          "ProxyError")),
))
async def test_anthropic_messages_preserves_retry_contract(monkeypatch, failure, error, sends, wait):
    httpx2 = pytest.importorskip("httpx2")
    pytest.importorskip("langchain_anthropic")
    model, secret = "anthropic/claude-sonnet-4", "synthetic-error-marker"
    plan = CompletionRequest(model, model, [{"role": "user", "content": "usr"}], 7.25, False, max_tokens=4096)
    settings, sleep, captured = _make_settings(), AsyncMock(), []
    settings.config.get = {"num_retries": 1, "retry_same_model_on_timeout": wait is not None}.get
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **kwargs: lambda state: 0.5)
    code, retry_after = failure if isinstance(failure, tuple) else (failure, "0.123")

    def respond(request):
        captured.append(request)
        assert not {"authorization", "cookie", "x-foreign-key"} & set(request.headers) and not request.url.query
        if isinstance(code, int):
            headers = {"X-Private": secret, **({"Retry-After": retry_after} if retry_after else {})}
            text = f"Your credit balance is too low ({secret})" if code == 400 else secret
            return httpx2.Response(code, headers=headers, json={"error": {"message": text}}, request=request)
        raise getattr(httpx2, code)(secret, request=request)

    client_factory = MagicMock(side_effect=lambda: httpx2.AsyncClient(
        transport=httpx2.MockTransport(respond), **_FOREIGN))

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        await complete_prepared_chat(
            plan, CompletionRoute("anthropic", "anthropic", model), base_url="https://api.anthropic.com",
            api_key=secret, http_client_factory=client_factory,
        )

    attempt.retry.sleep = sleep
    with pytest.raises(error) as caught:
        await attempt()
    failure_error, cause = caught.value, caught.value.__cause__
    assert type(failure_error) is error and failure_error.body is None and failure_error.__context__ is None
    assert set(failure_error.request.headers) <= {"content-length"}
    assert not failure_error.request.content and secret not in str(failure_error)
    assert ("credit balance is too low" in str(failure_error)) == (code == 400)
    assert len(captured) == sends and all(set(r.extensions["timeout"].values()) == {7.25} for r in captured)
    assert [entry.args for entry in sleep.await_args_list] == ([] if wait is None else [(wait,)])
    assert client_factory.call_count == sleep.await_count + 1
    status = ({302: 500}.get(code, code) if isinstance(code, int)
              else 408 if error is openai.APITimeoutError else 500)
    assert failure_error.status_code == status
    if isinstance(code, str):
        assert type(cause) is getattr(httpx, code) and secret not in repr(cause)
        assert "x-api-key" not in cause.request.headers
    else:
        assert cause is None
        if error is not openai.APITimeoutError:
            headers = {"retry-after": "0.123"} if retry_after == "0.123" else {}
            assert not failure_error.response.content and dict(failure_error.response.headers) == headers


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("scenario", (
    "initial", "changed", "removed", "late_only", "missing", "configured", "configured_fallback", "azure_base",
))
async def test_native_azure_endpoint_alias_snapshot(monkeypatch, entrypoint, scenario):
    endpoint = f"https://owned-{entrypoint}-{scenario.replace('_', '-')}.openai.azure.com"
    overrides = {"OPENAI.API_VERSION": "2024-06-01"}
    monkeypatch.setenv("AZURE_API_KEY", "owned-key")
    if scenario not in ("late_only", "missing"):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", endpoint)
    if scenario in ("configured", "configured_fallback", "azure_base"):
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://lower-priority.openai.azure.com")
        if scenario == "azure_base":
            monkeypatch.setenv("AZURE_API_BASE", endpoint)
        else:
            overrides["OPENAI.API_BASE"] = endpoint
            if scenario == "configured":
                overrides["OPENAI.API_TYPE"] = "azure"
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()
    if scenario == "removed":
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT")
    elif scenario != "initial" and scenario != "missing":
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://foreign.openai.azure.com")
    captured = []

    async def send(client, request, **kwargs):
        captured.append(request)
        return _sdk_chat_response(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        async def invoke():
            await _invoke_chat_or_probe(handler, "azure/gpt-4o", entrypoint)

        if scenario == "late_only":
            with pytest.raises(ValueError, match="Refusing live api_base environment fallback for provider azure"):
                await invoke()
            assert not captured
        elif scenario == "missing":
            with pytest.raises((ValueError, litellm.APIError)):
                await invoke()
            assert not captured
        else:
            await invoke()
            assert len(captured) == 1
            assert str(captured[0].url) == (
                f"{endpoint}/openai/deployments/gpt-4o/chat/completions?api-version=2024-06-01"
            )
            assert captured[0].headers.get_list("api-key") == ["owned-key"]
            assert "authorization" not in captured[0].headers


@pytest.mark.parametrize("tokens", (("request-auth-token",), (None,), ("tenant-a-token", "tenant-b-token")))
async def test_anthropic_auth_tokens_stay_request_local(monkeypatch, tokens):
    handlers = []
    for token in tokens:
        if token is not None:
            monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", token)
        handlers.append(LiteLLMAIHandler())
    if tokens == (None,):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "another-request-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another-request-token")

    observed = {}

    async def completion(**kwargs):
        await asyncio.sleep(0)
        request_id = int(kwargs["messages"][-1]["content"])
        observed[request_id] = litellm_handler.AnthropicModelInfo.get_auth_token()
        assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY
        assert litellm_handler.AnthropicModelInfo.get_api_key(kwargs["api_key"]) is None
        assert litellm_handler.AnthropicModelInfo.get_auth_token("another-request-token") == tokens[request_id]
        return _mock_response()

    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", side_effect=completion):
        await asyncio.gather(*(handler.chat_completion(model="anthropic/claude-x", system="sys", user=str(index))
                               for index, handler in enumerate(handlers)))

    assert observed == dict(enumerate(tokens))
    assert litellm_handler.AnthropicModelInfo.get_auth_token() == "another-request-token"


@pytest.mark.parametrize(("model", "variable", "key"), (
    ("gpt-4o", "ANTHROPIC_API_KEY", "native-anthropic-key"),
    ("xiaomi_mimo/mimo-v2-flash", "OPENAI_API_KEY", "unrelated-openai-key"),
))
async def test_unrelated_native_provider_key_is_not_forwarded(monkeypatch, model, variable, key):
    monkeypatch.setenv(variable, key)
    kwargs = await _call(LiteLLMAIHandler(), model)
    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize("model", (
    "anthropic/claude-x",
    "azure/gpt-4o",
    "bedrock_mantle/openai.gpt-oss-120b",
    "veniceai/model",
    "together_ai/model",
))
async def test_provider_without_key_blocks_residual_generic_global(monkeypatch, model):
    monkeypatch.setattr(litellm, "api_key", "another-request-key")
    if model.startswith("bedrock_mantle/"):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "request-key")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "request-secret")
        monkeypatch.setenv("AWS_REGION", "us-east-1")

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY
    assert litellm.api_key == "another-request-key"


@pytest.mark.parametrize(("provider", "global_name"), [
    (provider, global_name)
    for provider, global_names in litellm_handler.PROVIDER_API_KEY_GLOBALS.items()
    for global_name in global_names
])
async def test_provider_without_key_blocks_residual_provider_global(monkeypatch, provider, global_name):
    if provider == "gdc":
        monkeypatch.setenv("GDC_API_BASE", "https://owned.example/v1/projects/owned/locations/local/chat/completions")
    monkeypatch.setattr(litellm, global_name, "another-request-key")

    kwargs = await _call(LiteLLMAIHandler(), f"{provider}/model")

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize(("provider", "global_name"), (
    ("ai21", "ai21_key"),
    ("baseten", "baseten_key"),
    ("nebius", "nebius_key"),
    ("sap", "sap_service_key"),
    ("together_ai", "togetherai_api_key"),
    ("wandb", "wandb_key"),
))
def test_provider_global_guard_matrix_is_explicit(provider, global_name):
    assert global_name in litellm_handler.PROVIDER_API_KEY_GLOBALS[provider]


@pytest.mark.parametrize("model", ("chatgpt/gpt-5", "github_copilot/gpt-4o"))
async def test_managed_auth_provider_blocks_generic_credentials(monkeypatch, model):
    monkeypatch.setattr(litellm, "api_key", "another-request-key")
    monkeypatch.setattr(litellm, "openai_key", "another-openai-key")
    monkeypatch.setattr(litellm, "headers", {"Authorization": "Bearer another-request-token"})
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({
            "OPENAI.API_BASE": "https://gateway.example/v1",
            "OPENAI.API_VERSION": "request-version",
            "OPENAI.KEY": "request-openai-key",
            "OPENAI.ORG": "request-organization",
        }),
    )

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY
    assert isinstance(kwargs["headers"]["OpenAI-Organization"], openai.Omit)
    assert isinstance(kwargs["headers"]["OpenAI-Project"], openai.Omit)
    assert not {"api_base", "api_version", "organization"} & kwargs.keys()


@pytest.mark.parametrize(
    "fallback",
    ("litellm_api_key", "litellm_openai_key", "openai_environment", "openai_sdk_key"),
)
async def test_unknown_provider_blocks_residual_openai_credentials(monkeypatch, fallback):
    if fallback == "litellm_api_key":
        monkeypatch.setattr(litellm, "api_key", "another-request-key")
    elif fallback == "litellm_openai_key":
        monkeypatch.setattr(litellm, "openai_key", "another-request-key")
    elif fallback == "openai_environment":
        monkeypatch.setenv("OPENAI_API_KEY", "another-request-key")
    else:
        monkeypatch.setattr(openai, "api_key", "another-request-key")

    kwargs = await _call(LiteLLMAIHandler(), "future_provider/model")

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize(("model", "api_key", "late_key"), (
    ("future_provider/model", None, None),
    ("future_provider/model", None, "another-request-key"),
    *((model, api_key, None) for model, api_key in product(
        ("hosted_vllm/model", "lm_studio/model"), (None, "gateway-key"),
    )),
))
async def test_gateway_uses_request_local_openai_key_or_placeholder(monkeypatch, model, api_key, late_key):
    if api_key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", api_key)
    monkeypatch.setattr(litellm_handler, "get_settings",
                        lambda: _make_settings({"OPENAI.API_BASE": "https://gateway.example/v1"}))
    handler = LiteLLMAIHandler()
    if late_key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", late_key)

    kwargs = await _call(handler, model)

    assert kwargs["api_base"] == "https://gateway.example/v1"
    assert kwargs["api_key"] == (api_key or DUMMY_LITELLM_API_KEY)


@pytest.mark.parametrize(("model", "before", "after", "overrides", "expected"), (
    *(row for model, name in (("hosted_vllm/model", "HOSTED_VLLM"), ("lm_studio/model", "LM_STUDIO")) for row in (
        (model, {f"{name}_API_BASE": "https://tenant-a.example/v1"}, {f"{name}_API_BASE": "https://tenant-b.example/v1"},
         {}, {"api_base": "https://tenant-a.example/v1", "api_key": DUMMY_LITELLM_API_KEY}),
        (model, {f"{name}_API_BASE": "https://native.example/v1", f"{name}_API_KEY": "native-key"},
         {f"{name}_API_BASE": "https://another-request.example/v1"}, {},
         {"api_base": "https://native.example/v1", "api_key": "native-key"}),
        (model, {f"{name}_API_BASE": "https://native.example/v1"},
         {f"{name}_API_BASE": "https://another-request.example/v1"}, {"OPENAI.API_BASE": "https://gateway.example/v1"},
         {"api_base": "https://native.example/v1", "api_key": DUMMY_LITELLM_API_KEY}),
        (model, {}, {f"{name}_API_BASE": "https://another-request.example/v1"}, {},
         "Refusing live api_base environment fallback"),
    )),
    ("bedrock_mantle/model", {"BEDROCK_MANTLE_API_KEY": "request-key", "BEDROCK_MANTLE_API_BASE": "https://tenant-a.example/v1",
                              "BEDROCK_MANTLE_REGION": "us-east-1"},
     {"BEDROCK_MANTLE_API_BASE": "https://tenant-b.example/v1", "BEDROCK_MANTLE_REGION": "us-west-2"}, {},
     {"api_base": "https://tenant-a.example/v1", "aws_region_name": "us-east-1"}),
    ("bedrock_mantle/model", {"BEDROCK_MANTLE_API_KEY": "request-key"}, {}, {"aws.AWS_REGION_NAME": "ap-northeast-1"},
     {"aws_region_name": "ap-northeast-1"}),
    ("bedrock_mantle/model", {"AWS_ACCESS_KEY_ID": "request-key", "AWS_SECRET_ACCESS_KEY": "request-secret",
                              "AWS_DEFAULT_REGION": "us-east-1", "BEDROCK_MANTLE_REGION": "us-west-2"}, {}, {},
     {"aws_region_name": "us-west-2", "aws_access_key_id": "request-key"}),
    ("bedrock_mantle/model", {"AWS_ACCESS_KEY_ID": "request-key", "AWS_SECRET_ACCESS_KEY": "request-secret",
                              "BEDROCK_MANTLE_REGION": "us-west-2",
                              "BEDROCK_MANTLE_API_BASE": "https://bedrock-mantle.eu-west-1.api.aws/v1"}, {}, {},
     {"api_base": "https://bedrock-mantle.eu-west-1.api.aws/v1", "aws_region_name": "eu-west-1"}),
    ("bedrock_mantle/model", {"BEDROCK_MANTLE_API_KEY": "request-key"},
     {"BEDROCK_MANTLE_API_BASE": "https://another-request.example/v1"}, {}, "Refusing live .* environment fallback"),
))
async def test_native_routing_environment_is_request_local(monkeypatch, model, before, after, overrides, expected):
    for name, value in before.items():
        monkeypatch.setenv(name, value)
    if overrides or model.startswith(("hosted_vllm/", "lm_studio/")):
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()
    for name, value in after.items():
        monkeypatch.setenv(name, value)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            await _call(handler, model)
    else:
        kwargs = await _call(handler, model)
        assert {name: kwargs[name] for name in expected} == expected


async def test_known_unmapped_provider_blocks_residual_generic_global(monkeypatch):
    monkeypatch.setattr(litellm, "api_key", "another-request-key")

    kwargs = await _call(LiteLLMAIHandler(), "vllm/model")

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize(("overrides", "key", "base"), (
    ({"OPENAI.API_BASE": "https://gateway.example/v1"}, DUMMY_LITELLM_API_KEY, "https://gateway.example/v1"),
    ({"OPENAI.KEY": "openai-key"}, "openai-key", litellm_handler.OPENAI_DEFAULT_API_BASE),
))
async def test_custom_openai_key_or_guard_preserves_base(monkeypatch, overrides, key, base):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), "custom_openai/my-model")

    assert kwargs["api_key"] == key
    assert kwargs["api_base"] == base
    if key == DUMMY_LITELLM_API_KEY:
        assert litellm.api_key is litellm.openai_key is None


@pytest.mark.parametrize("model", ("gpt-4o", "custom_openai/my-model"))
@pytest.mark.parametrize("environment_variable", ("OPENAI_BASE_URL", "OPENAI_API_BASE"))
async def test_openai_endpoint_added_after_handler_does_not_redirect_request(
    monkeypatch,
    model,
    environment_variable,
):
    monkeypatch.setenv("OPENAI_API_KEY", "request-openai-key")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(environment_variable, "https://another-request.example/v1")

    kwargs = await _call(handler, model)

    assert kwargs["api_key"] == "request-openai-key"
    assert kwargs["api_base"] == litellm_handler.OPENAI_DEFAULT_API_BASE


@pytest.mark.parametrize("global_name", ("api_key", "openai_key"))
async def test_residual_litellm_global_key_is_not_reused(monkeypatch, global_name):
    monkeypatch.setattr(litellm, global_name, "another-request-key")

    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY
    assert getattr(litellm, global_name) == "another-request-key"


@pytest.mark.parametrize(
    ("model", "global_name", "global_value", "error"),
    (
        ("chatgpt/gpt-5", "api_base", "https://another-request.example/v1", "API base"),
        ("github_copilot/gpt-4o", "api_base", "https://another-request.example/v1", "API base"),
        ("azure/gpt-4o", "api_version", "another-request-version", "API version"),
        ("vertex_ai/gemini-2.5-pro", "vertex_project", "another-request-project", "vertex_project"),
        ("vertex_ai/gemini-2.5-pro", "vertex_location", "another-request-location", "vertex_location"),
    ),
)
async def test_residual_litellm_global_routing_is_rejected(
    monkeypatch,
    model,
    global_name,
    global_value,
    error,
):
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, global_name, global_value)

    with pytest.raises(ValueError, match=error):
        await _call(handler, model)

    assert getattr(litellm, global_name) == global_value


@pytest.mark.parametrize("provider", sorted(litellm_handler.LITELLM_GLOBAL_FIRST_API_BASE_PROVIDERS))
def test_request_api_base_does_not_bypass_global_first_litellm_routing_guard(monkeypatch, provider):
    monkeypatch.setattr(litellm, "api_base", "https://another-request.example/v1")

    with pytest.raises(ValueError, match="API base"):
        litellm_handler._guard_request_routing_globals(
            provider,
            {"api_base": "https://request.example/v1"},
        )


@pytest.mark.parametrize(
    ("model", "environment_variable", "environment_value"),
    (
        ("anthropic/claude-x", "ANTHROPIC_API_BASE", "https://another-request.example"),
        ("anthropic/claude-x", "ANTHROPIC_BASE_URL", "https://another-request.example"),
        ("azure_ai/model", "AZURE_AI_API_BASE", "https://another-request.example"),
        ("cohere_chat/model", "COHERE_API_BASE", "https://another-request.example/v2/chat"),
        ("databricks/endpoint", "DATABRICKS_API_BASE", "https://another-request.example"),
        ("groq/model", "GROQ_API_BASE", "https://another-request.example/v1"),
        ("huggingface/model", "HF_API_BASE", "https://another-request.example/v1"),
        ("huggingface/model", "HUGGINGFACE_API_BASE", "https://another-request.example/v1"),
        ("mistral/model", "MISTRAL_AZURE_API_BASE", "https://another-request.example/v1"),
        ("moonshot/model", "MOONSHOT_API_BASE", "https://another-request.example/v1"),
        ("ollama/model", "OLLAMA_API_BASE", "https://another-request.example"),
        ("openai_like/model", "OPENAI_LIKE_API_BASE", "https://another-request.example/v1"),
        ("openrouter/model", "OPENROUTER_API_BASE", "https://another-request.example/v1"),
        ("text-completion-codestral/codestral-latest", "CODESTRAL_API_BASE", "https://another-request.example/v1"),
        ("azure/gpt-4o", "AZURE_API_BASE", "https://another-request.example"),
        ("azure/gpt-4o", "AZURE_API_VERSION", "another-request-version"),
        ("vertex_ai/gemini-2.5-pro", "VERTEXAI_PROJECT", "another-request-project"),
        ("vertex_ai/gemini-2.5-pro", "GOOGLE_CLOUD_PROJECT", "another-request-project"),
        ("vertex_ai/gemini-2.5-pro", "GCLOUD_PROJECT", "another-request-project"),
        ("vertex_ai/gemini-2.5-pro", "VERTEXAI_LOCATION", "another-request-location"),
        ("vertex_ai/gemini-2.5-pro", "VERTEX_LOCATION", "another-request-location"),
        ("vertex_ai/gemini-2.5-pro", "VERTEXAI_API_BASE", "https://another-request.example"),
        ("publicai/model", "PUBLICAI_API_BASE", "https://another-request.example/v1"),
    ),
)
async def test_late_provider_routing_environment_is_rejected(
    monkeypatch,
    model,
    environment_variable,
    environment_value,
):
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(environment_variable, environment_value)

    with pytest.raises(ValueError, match="environment fallback"):
        await _call(handler, model)


@pytest.mark.parametrize("model", ("gemini-2.5-pro", "gemini-3-flash-preview", "gemini-3.7-flash", "gemini-3.8-flash"))
async def test_late_gemini_endpoint_keeps_native_default(monkeypatch, model):
    version = "v1beta" if model == "gemini-2.5-pro" else "v1alpha"
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("GEMINI_API_BASE", "https://another-request.example")
    kwargs = await _call(handler, f"gemini/{model}")
    assert kwargs["api_base"] == f"https://generativelanguage.googleapis.com/{version}"
    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


def test_gemini_default_url_interface_fails_closed(monkeypatch):
    from litellm.llms.vertex_ai import common_utils

    monkeypatch.setattr(common_utils, "_get_gemini_url", lambda **kwargs: ("https://unexpected.example", "changed"))
    with pytest.raises(RuntimeError, match="Gemini default URL is incompatible"):
        LiteLLMAIHandler()._get_provider_request_params("gemini/gemini-2.5-pro")


@pytest.mark.parametrize(
    ("model", "api_key_environment", "api_base_environment"),
    (
        ("anthropic/claude-x", "ANTHROPIC_API_KEY", "ANTHROPIC_API_BASE"),
        ("anthropic/claude-x", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"),
        ("azure_ai/model", "AZURE_AI_API_KEY", "AZURE_AI_API_BASE"),
        ("cohere_chat/model", "COHERE_API_KEY", "COHERE_API_BASE"),
        ("gemini/model", "GEMINI_API_KEY", "GEMINI_API_BASE"),
        ("groq/model", "GROQ_API_KEY", "GROQ_API_BASE"),
        ("huggingface/model", "HF_TOKEN", "HF_API_BASE"),
        ("huggingface/model", "HF_TOKEN", "HUGGINGFACE_API_BASE"),
        ("mistral/model", "MISTRAL_AZURE_API_KEY", "MISTRAL_AZURE_API_BASE"),
        ("mistral/model", "MISTRAL_API_KEY", "MISTRAL_AZURE_API_BASE"),
        ("moonshot/model", "MOONSHOT_API_KEY", "MOONSHOT_API_BASE"),
        ("ollama/model", "OLLAMA_API_KEY", "OLLAMA_API_BASE"),
        ("openai_like/model", "OPENAI_LIKE_API_KEY", "OPENAI_LIKE_API_BASE"),
        ("text-completion-codestral/codestral-latest", "CODESTRAL_API_KEY", "CODESTRAL_API_BASE"),
    ),
)
async def test_native_provider_endpoint_is_snapshotted_with_its_api_key(
    monkeypatch,
    model,
    api_key_environment,
    api_base_environment,
):
    suffix = "" if model.startswith(("anthropic/", "ollama/")) else "/v1"
    monkeypatch.setenv(api_key_environment, "tenant-a-key")
    monkeypatch.setenv(api_base_environment, f"https://tenant-a.example{suffix}")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(api_base_environment, f"https://tenant-b.example{suffix}")

    kwargs = await _call(handler, model)

    assert kwargs["api_key"] == "tenant-a-key"
    assert kwargs["api_base"] == f"https://tenant-a.example{suffix}"


@pytest.mark.parametrize(
    ("model", "api_base_environment", "changes_after_capture"),
    (
        ("github_copilot/gpt-4o", "GITHUB_COPILOT_API_BASE", True),
        ("chatgpt/gpt-5", "CHATGPT_API_BASE", False),
        ("chatgpt/gpt-5", "OPENAI_CHATGPT_API_BASE", False),
    ),
)
async def test_managed_auth_endpoint_uses_capture(monkeypatch, model, api_base_environment, changes_after_capture):
    monkeypatch.setenv(api_base_environment, "https://tenant-a.example/v1")
    handler = LiteLLMAIHandler()
    if changes_after_capture:
        monkeypatch.setenv(api_base_environment, "https://tenant-b.example/v1")

    kwargs = await _call(handler, model)

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY
    assert kwargs["api_base"] == "https://tenant-a.example/v1"


@pytest.mark.parametrize("api_base_environment", ("CHATGPT_API_BASE", "OPENAI_CHATGPT_API_BASE"))
@pytest.mark.parametrize("late_value", ("https://tenant-b.example/v1", None))
async def test_changed_chatgpt_endpoint_is_rejected(monkeypatch, api_base_environment, late_value):
    monkeypatch.setenv(api_base_environment, "https://tenant-a.example/v1")
    handler = LiteLLMAIHandler()
    if late_value is None:
        monkeypatch.delenv(api_base_environment)
    else:
        monkeypatch.setenv(api_base_environment, late_value)

    with pytest.raises(ValueError, match="Refusing changed live api_base environment for provider chatgpt"):
        await _call(handler, "chatgpt/gpt-5")


@pytest.mark.parametrize(("variable", "initial", "late", "api_base"), (
    ("CLOUDFLARE_ACCOUNT_ID", "tenant-a-account", "tenant-b-account",
     "https://api.cloudflare.com/client/v4/accounts/tenant-a-account/ai/v1"),
    ("CLOUDFLARE_API_BASE", "https://tenant-a.example/v1", "https://tenant-b.example/v1", "https://tenant-a.example/v1"),
))
async def test_cloudflare_endpoint_is_snapshotted_with_its_api_key(monkeypatch, variable, initial, late, api_base):
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "tenant-a-key")
    monkeypatch.setenv(variable, initial)
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(variable, late)

    kwargs = await _call(handler, "cloudflare/model")

    assert kwargs["api_key"] == "tenant-a-key"
    assert kwargs["api_base"] == api_base


async def test_late_cloudflare_account_is_rejected(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "request-key")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "another-request-account")

    with pytest.raises(ValueError, match="Refusing live api_base environment fallback"):
        await _call(handler, "cloudflare/model")


@pytest.mark.parametrize(("provider", "variable", "value", "message"), (
    *((provider, "AWS_BEDROCK_RUNTIME_ENDPOINT", "https://another-request.example",
       "live aws_bedrock_runtime_endpoint environment") for provider in ("bedrock", "bedrock_mantle")),
    ("bedrock", "AWS_BEARER_TOKEN_BEDROCK", "another-request-token", "process-wide Bedrock bearer token"),
))
async def test_late_bedrock_static_request_input_is_rejected(monkeypatch, provider, variable, value, message):
    settings = _make_settings({"aws.AWS_ACCESS_KEY_ID": "request-key", "aws.AWS_SECRET_ACCESS_KEY": "request-secret",
                               "aws.AWS_REGION_NAME": "us-east-1"})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=f"Refusing {message} fallback"):
        await _call(handler, f"{provider}/model")


@pytest.mark.parametrize("model", ("watsonx/model", "watsonx_text/model"))
async def test_watsonx_environment_routing_is_snapshotted(monkeypatch, model):
    monkeypatch.setenv("WATSONX_APIKEY", "tenant-a-key")
    monkeypatch.setenv("WATSONX_URL", "https://tenant-a.example")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "tenant-a-project")
    monkeypatch.setenv("WATSONX_SPACE_ID", "tenant-a-space")
    monkeypatch.setenv("WATSONX_REGION", "tenant-a-region")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("WATSONX_URL", "https://tenant-b.example")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "tenant-b-project")
    monkeypatch.setenv("WATSONX_SPACE_ID", "tenant-b-space")
    monkeypatch.setenv("WATSONX_REGION", "tenant-b-region")

    kwargs = await _call(handler, model)

    assert kwargs["api_key"] == "tenant-a-key"
    assert kwargs["api_base"] == "https://tenant-a.example"
    assert kwargs["project_id"] == "tenant-a-project"
    assert kwargs["space_id"] == "tenant-a-space"
    assert kwargs["region_name"] == "tenant-a-region"


@pytest.mark.parametrize("model", ("watsonx/model", "watsonx_text/model"))
@pytest.mark.parametrize(
    ("environment_variable", "parameter"),
    (
        ("WATSONX_TOKEN", "token"),
        ("WATSONX_ZENAPIKEY", "zen_api_key"),
    ),
)
@pytest.mark.asyncio
async def test_watsonx_auth_environment_is_snapshotted(monkeypatch, model, environment_variable, parameter):
    monkeypatch.setenv(environment_variable, "tenant-a-credential")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(environment_variable, "tenant-b-credential")

    kwargs = await _call(handler, model)

    assert kwargs["api_key"] == litellm_handler.DUMMY_LITELLM_API_KEY
    if environment_variable == "WATSONX_TOKEN":
        assert kwargs["headers"]["Authorization"] == "Bearer tenant-a-credential"
        assert "token" not in kwargs
    else:
        assert kwargs[parameter] == "tenant-a-credential"


@pytest.mark.parametrize("model", ("watsonx/model", "watsonx_text/model"))
@pytest.mark.parametrize("authorization_header", ("Authorization", "authorization"))
@pytest.mark.asyncio
async def test_watsonx_request_header_overrides_snapshotted_token(monkeypatch, model, authorization_header):
    monkeypatch.setenv("WATSONX_TOKEN", "environment-token")
    monkeypatch.setenv("WATSONX_ZENAPIKEY", "environment-zen-key")
    handler = LiteLLMAIHandler()
    handler._request_headers = {authorization_header: "Bearer request-token"}

    kwargs = await _call(handler, model)

    assert kwargs["headers"] == {"Authorization": "Bearer request-token"}
    assert kwargs["api_key"] == litellm_handler.DUMMY_LITELLM_API_KEY
    assert "token" not in kwargs
    assert "zen_api_key" not in kwargs


@pytest.mark.parametrize("model", ("watsonx/model", "watsonx_text/model"))
async def test_watsonx_request_authorization_blocks_generic_api_key(monkeypatch, model):
    monkeypatch.setenv("WATSONX_APIKEY", "environment-api-key")
    handler = LiteLLMAIHandler()
    handler._request_headers = {"Authorization": "Bearer request-token"}

    kwargs = await _call(handler, model)

    assert kwargs["headers"] == {"Authorization": "Bearer request-token"}
    assert kwargs["api_key"] == litellm_handler.DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize("model", ("watsonx/model", "watsonx_text/model"))
async def test_watsonx_token_takes_precedence_without_forwarding_zen_key(monkeypatch, model):
    monkeypatch.setenv("WATSONX_TOKEN", "request-token")
    monkeypatch.setenv("WATSONX_ZENAPIKEY", "request-zen-key")

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["headers"]["Authorization"] == "Bearer request-token"
    assert "token" not in kwargs
    assert "zen_api_key" not in kwargs


@pytest.mark.parametrize("model", ("watsonx/model", "watsonx_text/model"))
@pytest.mark.parametrize(
    ("environment_variable", "environment_value"),
    (
        ("WATSONX_URL", "https://another-request.example"),
        ("WATSONX_PROJECT_ID", "another-request-project"),
        ("WATSONX_SPACE_ID", "another-request-space"),
        ("WATSONX_REGION", "another-request-region"),
        ("WATSONX_TOKEN", "another-request-token"),
        ("WATSONX_ZENAPIKEY", "another-request-zen-key"),
    ),
)
async def test_late_watsonx_routing_environment_is_rejected(
    monkeypatch,
    model,
    environment_variable,
    environment_value,
):
    monkeypatch.setenv("WATSONX_APIKEY", "request-key")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv(environment_variable, environment_value)

    with pytest.raises(ValueError, match="Refusing live .* environment fallback"):
        await _call(handler, model)


@pytest.mark.parametrize(("provider", "scenario"), (
    ("bedrock", "snapshot"), ("bedrock", "region"), ("bedrock", "selector"), ("bedrock_mantle", "selector"),
))
async def test_bedrock_bearer_uses_captured_authentication(monkeypatch, provider, scenario):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "request-bearer-token")
    if scenario == "snapshot":
        settings = _make_settings({
            "aws.AWS_ACCESS_KEY_ID": "request-key", "aws.AWS_SECRET_ACCESS_KEY": "request-secret",
            "aws.AWS_REGION_NAME": "us-east-1",
        })
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    else:
        monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    if scenario == "selector":
        monkeypatch.setenv("AWS_PROFILE_NAME", "unrelated-profile")
    handler = LiteLLMAIHandler()
    if scenario == "snapshot":
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "tenant-b-token")
    kwargs = await _call(handler, f"{provider}/model")
    assert kwargs["api_key"] == "request-bearer-token"
    if scenario != "selector":
        assert kwargs["aws_region_name"] == "us-east-1"
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs


async def test_late_bedrock_bearer_region_is_rejected(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "request-bearer-token")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("AWS_DEFAULT_REGION", "another-request-region")

    with pytest.raises(ValueError, match="Refusing live aws_region_name environment fallback"):
        await _call(handler, "bedrock/model")


@pytest.mark.parametrize("provider", sorted(litellm_handler.AWS_REQUEST_PROVIDERS))
@pytest.mark.parametrize("selector", litellm_handler.LITELLM_AWS_CREDENTIAL_SELECTOR_ENV_VARS)
async def test_aws_provider_rejects_ambient_litellm_credential_selector(monkeypatch, provider, selector):
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({
            "aws.AWS_ACCESS_KEY_ID": "request-key",
            "aws.AWS_SECRET_ACCESS_KEY": "request-secret",
            "aws.AWS_REGION_NAME": "us-east-1",
        }),
    )
    monkeypatch.setenv(selector, "another-request-selector")

    with pytest.raises(ValueError, match=f"Refusing ambient LiteLLM AWS credential selector for provider {provider}"):
        await _call(LiteLLMAIHandler(), f"{provider}/model")


async def test_openai_default_endpoint_ignores_residual_litellm_global(monkeypatch):
    monkeypatch.setattr(litellm, "api_base", "https://another-request.example/v1")

    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")

    assert kwargs["api_base"] == litellm_handler.OPENAI_DEFAULT_API_BASE
    assert litellm.api_base == "https://another-request.example/v1"


@pytest.mark.parametrize(("mode", "configured_base", "environment_base", "late", "use_environment"), (
    (None, None, "https://azure-a.example", True, True),
    (None, "https://configured.example", "https://azure.example", False, True),
    (None, "https://configured.example", None, False, False),
    ("azure", "https://configured.example", "https://azure.example", False, False),
    ("azure", None, "https://azure-environment.example", False, True),
))
async def test_azure_routing_precedence_and_snapshot(monkeypatch, mode, configured_base, environment_base, late,
                                                     use_environment):
    configured_version = None if late else "configured-version"
    environment_version = "tenant-a-version" if late else "azure-environment-version"
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "OPENAI.API_TYPE": mode, "OPENAI.API_BASE": configured_base, "OPENAI.API_VERSION": configured_version,
    }))
    if environment_base:
        monkeypatch.setenv("AZURE_API_BASE", environment_base)
    monkeypatch.setenv("AZURE_API_VERSION", environment_version)
    handler = LiteLLMAIHandler()
    if late:
        monkeypatch.setenv("AZURE_API_BASE", "https://azure-b.example")
        monkeypatch.setenv("AZURE_API_VERSION", "tenant-b-version")

    kwargs = await _call(handler, "azure/gpt-4o")
    assert kwargs["api_base"] == (environment_base if use_environment else configured_base)
    assert kwargs["api_version"] == (environment_version if use_environment else configured_version)


@pytest.mark.parametrize(
    ("api_type", "model"),
    (("azure", "azure/gpt-4o"), ("azure", "gpt-4o"), (None, "openai/gpt-4o")),
)
async def test_date_shaped_api_version_from_environment_is_sent_as_text(monkeypatch, api_type, model):
    # Read the value the way config_loader does: an unquoted date-shaped version is a TOML date.
    monkeypatch.setenv("OPENAI__API_VERSION", "2024-06-01")
    api_version = Dynaconf(envvar_prefix=False, load_dotenv=False).get("OPENAI.API_VERSION")
    assert isinstance(api_version, date)
    overrides = {
        "OPENAI.API_TYPE": api_type,
        "OPENAI.API_BASE": "https://configured.example",
        "OPENAI.API_VERSION": api_version,
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["api_version"] == "2024-06-01"


@pytest.mark.parametrize("ad_base", ("https://azure-ad.example", None))
async def test_azure_ad_endpoint_and_openai_fallback(monkeypatch, ad_base):
    overrides = {"AZURE_AD.CLIENT_ID": "client-id", "AZURE_AD.API_BASE": ad_base,
                 "OPENAI.API_VERSION": "configured-version" if ad_base else None,
                 "OPENAI.API_BASE": None if ad_base else "https://azure.example"}
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", lambda settings: object())
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_token", lambda credential: "azure-ad-token")
    if ad_base:
        monkeypatch.setenv("AZURE_API_BASE", "https://azure-environment.example")
        monkeypatch.setenv("AZURE_API_VERSION", "azure-environment-version")
    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")
    assert kwargs["api_base"] == (ad_base or "https://azure.example")
    if ad_base:
        assert kwargs["api_version"] == "configured-version"


@pytest.mark.parametrize(("initial", "late", "expected"), (
    *(({name: "tenant-a-token"}, {name: "tenant-b-token"}, "tenant-a-token")
      for name in litellm_handler.AZURE_AD_TOKEN_ENV_VARS),
    *(({}, {name: "another-request-token"}, None) for name in litellm_handler.AZURE_AD_TOKEN_ENV_VARS),
    ({"AZURE_AD_TOKEN": "litellm-token", "AZURE_OPENAI_AD_TOKEN": "openai-sdk-token"}, {}, "litellm-token"),
))
async def test_azure_ad_environment_precedence_and_snapshot(monkeypatch, initial, late, expected):
    for name, value in initial.items():
        monkeypatch.setenv(name, value)
    handler = LiteLLMAIHandler()
    for name, value in late.items():
        monkeypatch.setenv(name, value)

    if expected is None:
        with pytest.raises(ValueError, match="Azure AD token added after handler initialization"):
            await _call(handler, "azure/gpt-4o")
        return
    kwargs = await _call(handler, "azure/gpt-4o")
    assert kwargs["azure_ad_token"] == expected and kwargs["api_key"] == DUMMY_LITELLM_API_KEY


@pytest.mark.parametrize(("variable", "parameter", "original", "late"), (
    ("VERTEXAI_LOCATION", "vertex_location", "tenant-a-location", "tenant-b-location"),
    ("VERTEX_LOCATION", "vertex_location", "tenant-a-location", "tenant-b-location"),
    ("VERTEXAI_API_BASE", "api_base", "https://tenant-a.example/v1", "https://tenant-b.example/v1"),
))
async def test_vertex_environment_routing_is_snapshotted(monkeypatch, variable, parameter, original, late):
    monkeypatch.setenv("VERTEXAI_PROJECT", "tenant-a-project")
    monkeypatch.setenv(variable, original)
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("VERTEXAI_PROJECT", "tenant-b-project")
    late_variable = "VERTEXAI_LOCATION" if variable == "VERTEX_LOCATION" else variable
    monkeypatch.setenv(late_variable, late)

    kwargs = await _call(handler, "vertex_ai/gemini-2.5-pro")

    assert kwargs["vertex_project"] == "tenant-a-project"
    assert kwargs[parameter] == original


async def test_vertex_application_credentials_are_snapshotted(monkeypatch, tmp_path):
    credentials_path = tmp_path / "vertex-credentials.json"
    credentials_path.write_text('{"type": "service_account", "client_email": "tenant-a@example.com"}')
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(credentials_path))
    handler = LiteLLMAIHandler()
    credentials_path.write_text('{"type": "service_account", "client_email": "tenant-b@example.com"}')

    kwargs = await _call(handler, "vertex_ai/model")

    assert kwargs["vertex_credentials"] == handler._vertex_gac_adc["cache_key"]
    assert handler._vertex_gac_adc["info"]["client_email"] == "tenant-a@example.com"


def _impersonated_vertex_adc(tenant, quota_project=None):
    return {
        "type": "impersonated_service_account",
        "service_account_impersonation_url": (
            "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/"
            f"{tenant}@example.iam.gserviceaccount.com:generateAccessToken"
        ),
        "source_credentials": {
            "type": "authorized_user",
            "client_id": f"{tenant}-client",
            "client_secret": f"{tenant}-secret",
            "refresh_token": f"{tenant}-refresh",
        },
        "quota_project_id": quota_project,
    }


@pytest.mark.parametrize("use_async", (False, True))
@pytest.mark.parametrize("quota_project", (None, "snapshot-quota"))
@pytest.mark.parametrize("project_environment", ("VERTEXAI_PROJECT", "GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"))
@pytest.mark.parametrize("credential_source", ("GOOGLE_APPLICATION_CREDENTIALS", "VERTEXAI_CREDENTIALS", "inline"))
async def test_vertex_impersonated_adc_retains_snapshot_through_load_and_refresh(
    monkeypatch, tmp_path, use_async, quota_project, project_environment, credential_source,
):
    import google.auth
    from google.auth import impersonated_credentials
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    monkeypatch.setenv(project_environment, "same-project")
    no_default = MagicMock(side_effect=AssertionError("Ambient ADC must not be loaded"))
    monkeypatch.setattr(google.auth, "default", no_default)
    credentials_path = tmp_path / "impersonated-adc.json"
    handlers = []
    snapshots = []
    for tenant in ("tenant-a", "tenant-b"):
        snapshot = json.dumps(_impersonated_vertex_adc(tenant, quota_project))
        credentials_path.write_text(snapshot)
        if credential_source == "inline":
            monkeypatch.setenv("VERTEXAI_CREDENTIALS", snapshot)
        else:
            monkeypatch.setenv(credential_source, str(credentials_path))
        handler = LiteLLMAIHandler()
        handlers.append(handler)
        assert json.loads(handler._vertex_credentials) == json.loads(snapshot)
        snapshots.append(handler._provider_request_params["vertex_ai"]["vertex_credentials"])
    credentials_path.unlink()
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "late-credentials.json")
    monkeypatch.setenv("VERTEXAI_CREDENTIALS", "late-credentials.json")
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "late-quota")
    for variable in ("VERTEXAI_PROJECT", "GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"):
        monkeypatch.setenv(variable, "late-project")
    vertex = VertexBase()
    refreshed = []

    def refresh(credentials, request):
        assert isinstance(credentials, impersonated_credentials.Credentials)
        assert credentials.quota_project_id == quota_project
        refreshed.append(credentials.service_account_email)
        credentials.token = f"{credentials.service_account_email}:{credentials._source_credentials.refresh_token}"
        credentials.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)

    monkeypatch.setattr(impersonated_credentials.Credentials, "refresh", refresh)
    observed = []

    async def completion(**kwargs):
        snapshot = kwargs["vertex_credentials"]
        if use_async:
            token, project = await vertex.get_access_token_async(snapshot, kwargs["vertex_project"])
        else:
            token, project = vertex.get_access_token(snapshot, kwargs["vertex_project"])
        observed.append((snapshot, token, project))
        return _mock_response()

    monkeypatch.setattr(litellm_handler, "acompletion", completion)
    for probe in (False, True, False):
        if probe:
            await asyncio.gather(*(
                handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
                for handler in handlers
            ))
            for credentials, _ in vertex._credentials_project_mapping.values():
                credentials.expiry = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
        else:
            await asyncio.gather(*(
                handler.chat_completion(model="vertex_ai/gemini-2.5-pro", system="sys", user="usr")
                for handler in handlers
            ))
    for snapshot, token, project in observed:
        tenant = "tenant-a" if snapshot == snapshots[0] else "tenant-b"
        assert snapshot in snapshots
        assert token == f"{tenant}@example.iam.gserviceaccount.com:{tenant}-refresh"
        assert project == "same-project"
    assert len(observed) == 6
    assert len(vertex._credentials_project_mapping) == 2
    assert len(refreshed) == 4
    no_default.assert_not_called()
    assert litellm_handler._vertex_request_credentials.get() is None


@pytest.mark.parametrize(("setting", "environment", "expected"), (
    ("configured-project", {"VERTEXAI_PROJECT": "vertex", "GOOGLE_CLOUD_PROJECT": "google", "GCLOUD_PROJECT": "legacy"},
     "configured-project"),
    (None, {"VERTEXAI_PROJECT": "vertex", "GOOGLE_CLOUD_PROJECT": "google", "GCLOUD_PROJECT": "legacy"}, "vertex"),
    (None, {"GOOGLE_CLOUD_PROJECT": "google", "GCLOUD_PROJECT": "legacy"}, "google"),
    (None, {"GCLOUD_PROJECT": "legacy"}, "legacy"),
    (None, {"GOOGLE_CLOUD_PROJECT": "", "GCLOUD_PROJECT": "legacy"}, None),
))
async def test_vertex_project_snapshot_preserves_explicit_project_precedence(
    monkeypatch, setting, environment, expected
):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({"VERTEXAI.VERTEX_PROJECT": setting}))
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)

    params = await _call(LiteLLMAIHandler(), "vertex_ai/gemini-2.5-pro")

    assert params.get("vertex_project") == expected


@pytest.mark.parametrize("failure", ("source", "project", "refresh"))
async def test_vertex_impersonated_adc_failures_do_not_fall_back(monkeypatch, failure):
    import google.auth
    from google.auth.exceptions import InvalidType, RefreshError
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    info = _impersonated_vertex_adc("tenant-a")
    if failure == "source":
        info["source_credentials"]["type"] = "unsupported"
    no_default = MagicMock(side_effect=AssertionError("Ambient ADC must not be loaded"))
    monkeypatch.setattr(google.auth, "default", no_default)
    vertex = VertexBase()
    refresh = MagicMock(side_effect=RefreshError("refresh failed") if failure == "refresh" else None)
    monkeypatch.setattr(vertex, "refresh_auth", refresh)

    async def completion(**kwargs):
        return vertex.load_auth(kwargs["vertex_credentials"], None if failure == "project" else "project")

    expected = {"source": InvalidType, "project": ValueError, "refresh": RefreshError}[failure]
    outer = {"outer": "context"}
    token = litellm_handler._vertex_request_credentials.set(outer)
    try:
        with pytest.raises(expected):
            await LiteLLMAIHandler()._acompletion(
                _completion=completion, model="vertex_ai/gemini-2.5-pro", vertex_credentials=json.dumps(info),
            )
        assert litellm_handler._vertex_request_credentials.get() is outer
    finally:
        litellm_handler._vertex_request_credentials.reset(token)
    no_default.assert_not_called()


@pytest.mark.parametrize("context", (None, {"type": "impersonated_service_account", "other": "request"}))
def test_vertex_impersonated_adc_bridge_rejects_unscoped_or_mismatched_input(monkeypatch, context):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    original = MagicMock(return_value="original")
    # A real function avoids MagicMock fabricating the install marker.
    def load_original(self, json_obj, scopes):
        return original(json_obj, scopes)

    monkeypatch.setattr(VertexBase, "_credentials_from_service_account", load_original)
    litellm_handler._install_vertex_impersonated_credentials_bridge()
    installed = VertexBase._credentials_from_service_account
    litellm_handler._install_vertex_impersonated_credentials_bridge()
    assert VertexBase._credentials_from_service_account is installed
    info = _impersonated_vertex_adc("tenant-a")
    token = litellm_handler._vertex_request_credentials.set(context)
    try:
        assert VertexBase()._credentials_from_service_account(info, ["scope"]) == "original"
    finally:
        litellm_handler._vertex_request_credentials.reset(token)
    original.assert_called_once_with(info, ["scope"])


@pytest.mark.parametrize("credential_type", ("service_account", "authorized_user", "external_account"))
def test_vertex_impersonated_adc_bridge_preserves_other_loaders(monkeypatch, credential_type):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    vertex = VertexBase()
    credentials = MagicMock(project_id="project")
    loader = MagicMock(return_value=credentials)
    method = {
        "service_account": "_credentials_from_service_account",
        "authorized_user": "_credentials_from_authorized_user",
        "external_account": "_credentials_from_identity_pool",
    }[credential_type]
    if credential_type == "service_account":
        def load_original(self, json_obj, scopes):
            return loader(json_obj, scopes)
        monkeypatch.setattr(VertexBase, method, load_original)
    else:
        monkeypatch.setattr(vertex, method, loader)
    monkeypatch.setattr(vertex, "refresh_auth", MagicMock())
    litellm_handler._install_vertex_impersonated_credentials_bridge()
    info = {"type": credential_type}
    token = litellm_handler._vertex_request_credentials.set(info)
    try:
        loaded, project = vertex.load_auth(json.dumps(info), "project")
    finally:
        litellm_handler._vertex_request_credentials.reset(token)
    assert loaded is credentials
    assert project == "project"
    loader.assert_called_once()


def _external_vertex_adc(project_number, kind, quota_project):
    info = {
        "type": "external_account",
        "audience": (
            f"//iam.googleapis.com/projects/{project_number}/locations/global/"
            "workloadIdentityPools/pool/providers/provider"
        ),
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "token_url": "https://sts.googleapis.com/v1/token",
        "credential_source": {"file": "/unused-subject-token"},
    }
    if quota_project:
        info["quota_project_id"] = quota_project
    if kind in ("aws", "explicit_aws"):
        info["subject_token_type"] = "urn:ietf:params:aws:token-type:aws4_request"
        info["credential_source"] = {
            "environment_id": "aws1",
            "region_url": "http://169.254.169.254/latest/meta-data/placement/availability-zone",
            "url": "http://169.254.169.254/latest/meta-data/iam/security-credentials",
            "regional_cred_verification_url": "https://sts.{region}.amazonaws.com?Action=GetCallerIdentity&Version=2011-06-15",
        }
        if kind == "explicit_aws":
            info.update(aws_access_key_id="snapshot-access", aws_secret_access_key="snapshot-secret",
                        aws_region_name="us-east-1")
    elif kind == "executable":
        info["credential_source"] = {"executable": {"command": "never-execute-in-tests"}}
    return info


@pytest.mark.parametrize("source", ("inline", "vertex_file", "adc_file"))
@pytest.mark.parametrize("explicit_project", (None, "configured-project"))
@pytest.mark.parametrize("entrypoint", ("probe", "completion"))
async def test_vertex_executable_credentials_fail_before_dispatch(
    monkeypatch, tmp_path, source, explicit_project, entrypoint,
):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "VERTEXAI.VERTEX_PROJECT": explicit_project,
    }))
    info = json.dumps(_external_vertex_adc("123", "executable", None))
    if source == "inline":
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", info)
    else:
        path = tmp_path / "executable-adc.json"
        path.write_text(info)
        variable = "VERTEXAI_CREDENTIALS" if source == "vertex_file" else "GOOGLE_APPLICATION_CREDENTIALS"
        monkeypatch.setenv(variable, str(path))
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES", "1")
    completion = AsyncMock(return_value=_mock_response())
    monkeypatch.setattr(litellm_handler, "acompletion", completion)
    expected_error = ValueError if entrypoint == "probe" else openai.APIError
    with pytest.raises(expected_error, match="executable.*request isolation"):
        if entrypoint == "probe":
            await handler.probe_completion("vertex_ai/gemini-2.5-pro")
        else:
            await handler.chat_completion("vertex_ai/gemini-2.5-pro", "sys", "usr")
    completion.assert_not_called()
    assert litellm_handler._vertex_request_credentials.get() is None
    await _call(handler, "gpt-4o")


@pytest.mark.parametrize("explicit_project", (None, "configured-project"))
async def test_vertex_executable_dict_fails_before_loading_credentials(monkeypatch, explicit_project):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    loader = MagicMock(side_effect=AssertionError("Do not load executable credentials"))
    monkeypatch.setattr(VertexBase, "load_auth", loader)
    completion = AsyncMock(return_value=_mock_response())
    with pytest.raises(ValueError, match="executable.*request isolation"):
        await LiteLLMAIHandler()._acompletion(
            _completion=completion, model="vertex_ai/gemini-2.5-pro", vertex_project=explicit_project,
            vertex_credentials=_external_vertex_adc("123", "executable", None),
        )
    loader.assert_not_called()
    completion.assert_not_called()
    assert litellm_handler._vertex_request_credentials.get() is None


@pytest.mark.parametrize("source", ("cloud_sdk", "direct_path"))
@pytest.mark.parametrize("use_async", (False, True))
@pytest.mark.parametrize("project", (None, "configured-project"))
async def test_vertex_executable_default_adc_and_path_are_rejected(monkeypatch, tmp_path, source, use_async, project):
    from google.auth import _cloud_sdk, pluggable
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    path = tmp_path / "application_default_credentials.json"
    path.write_text(json.dumps(_external_vertex_adc("123", "executable", None)))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES", "1")
    monkeypatch.setattr(_cloud_sdk, "get_project_id", lambda: "sdk-project")
    helper = MagicMock(side_effect=AssertionError("Executable helper must not run"))
    monkeypatch.setattr(pluggable.subprocess, "run", helper)
    vertex = VertexBase()

    async def completion(**kwargs):
        credentials = kwargs.get("vertex_credentials")
        if use_async:
            return await vertex.get_access_token_async(credentials, project)
        return vertex.get_access_token(credentials, project)

    kwargs = {"vertex_credentials": str(path)} if source == "direct_path" else {}
    # LiteLLM 1.108 reports a generic message for unreadable credential files and logs the reason.
    with pytest.raises(ValueError, match="executable.*request isolation|Unable to load the vertex credentials file"):
        await LiteLLMAIHandler()._acompletion(
            _completion=completion, model="vertex_ai/gemini-2.5-pro", **kwargs,
        )
    helper.assert_not_called()
    assert not vertex._credentials_project_mapping
    assert litellm_handler._vertex_request_credentials.get() is None


@pytest.mark.parametrize("use_async", (False, True))
@pytest.mark.parametrize("cache_shape", ("tuple", "legacy"))
@pytest.mark.parametrize("expiry_minutes", (60, 1, -1))
async def test_vertex_cached_executable_credentials_are_rejected(monkeypatch, use_async, cache_shape, expiry_minutes):
    from google.auth import pluggable
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    credentials = pluggable.Credentials.from_info(_external_vertex_adc("123", "executable", None))
    credentials.token = "previous-identity-token"
    credentials.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(minutes=expiry_minutes)
    vertex = VertexBase()
    entry = (credentials, "project") if cache_shape == "tuple" else credentials
    vertex._credentials_project_mapping[(None, "project")] = entry
    refresh = MagicMock(side_effect=AssertionError("Do not refresh executable credentials"))
    monkeypatch.setattr(vertex, "refresh_auth", refresh)

    async def completion(**kwargs):
        if use_async:
            return await vertex.get_access_token_async(None, "project")
        return vertex.get_access_token(None, "project")

    with pytest.raises(ValueError, match="executable.*request isolation"):
        await LiteLLMAIHandler()._acompletion(_completion=completion, model="vertex_ai/gemini-2.5-pro")
    refresh.assert_not_called()
    assert not vertex._background_refresh_tasks
    assert vertex._credentials_project_mapping[(None, "project")] is entry
    assert litellm_handler._vertex_request_credentials.get() is None


async def test_vertex_executable_guard_delegates_and_restores_context(monkeypatch):
    from google.auth import pluggable
    from google.auth.credentials import TokenState

    refresh = MagicMock(return_value="original-refresh")

    def original_refresh(credentials, request):
        return refresh(credentials, request)

    pluggable.Credentials.refresh = original_refresh
    litellm_handler._install_vertex_executable_guard()
    descriptors = {name: inspect.getattr_static(pluggable.Credentials, name)
                   for name in ("from_info", "refresh", "expired", "token_state")}
    litellm_handler._install_vertex_executable_guard()
    assert all(inspect.getattr_static(pluggable.Credentials, name) is value
               for name, value in descriptors.items())

    class ExecutableCredentials(pluggable.Credentials):
        pass

    credentials = ExecutableCredentials.from_info(_external_vertex_adc("123", "executable", None))
    assert isinstance(credentials, ExecutableCredentials)
    credentials.token = "outside-request-token"
    assert credentials.expired is False
    assert credentials.token_state is TokenState.FRESH
    request = object()
    assert credentials.refresh(request) == "original-refresh"
    refresh.assert_called_once_with(credentials, request)
    refresh.reset_mock()

    async def completion(**kwargs):
        assert litellm_handler._vertex_request_active.get()
        with pytest.raises(ValueError, match="executable.*request isolation"):
            await asyncio.to_thread(credentials.refresh, request)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await LiteLLMAIHandler()._acompletion(_completion=completion, model="vertex_ai/gemini-2.5-pro")
    refresh.assert_not_called()
    assert not litellm_handler._vertex_request_active.get()
    assert litellm_handler._vertex_request_credentials.get() is None
    assert credentials.token_state is TokenState.FRESH


async def test_vertex_executable_cache_replacement_after_lock_wait_is_rejected(monkeypatch):
    from google.auth import pluggable
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    credentials = pluggable.Credentials.from_info(_external_vertex_adc("123", "executable", None))
    credentials.token = "replacement-identity-token"
    vertex = VertexBase()
    entered = asyncio.Event()
    release = asyncio.Event()

    class WaitingLock:
        async def __aenter__(self):
            entered.set()
            await release.wait()

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(vertex, "_acquire_async_refresh_lock", lambda key: WaitingLock())

    async def completion(**kwargs):
        return await vertex.get_access_token_async(None, "project")

    task = asyncio.create_task(LiteLLMAIHandler()._acompletion(
        _completion=completion, model="vertex_ai/gemini-2.5-pro",
    ))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        vertex._credentials_project_mapping[(None, "project")] = (credentials, "project")
        release.set()
        with pytest.raises(ValueError, match="executable.*request isolation"):
            await task
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not litellm_handler._vertex_request_active.get()


@pytest.fixture
def vertex_native_adc_http(monkeypatch):
    calls = []

    def request(self, url, method="GET", body=None, headers=None, **kwargs):
        assert method == "POST"
        headers = {key.lower(): value for key, value in (headers or {}).items()}
        calls.append((url, headers, body))
        if url.endswith("/fake@example.iam.gserviceaccount.com:generateAccessToken"):
            assert headers["authorization"] == "Bearer fake-source-token"
            payload = {
                "accessToken": "fake-iam-" + headers["x-goog-user-project"],
                "expireTime": (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        else:
            assert url in ("https://sts.googleapis.com/v1/token", "https://sts.googleapis.com/v1/oauth/token")
            fields = parse_qs(body.decode() if isinstance(body, bytes) else body)
            if url.endswith("/oauth/token"):
                assert fields["refresh_token"] == ["fake-refresh"]
            else:
                assert fields["subject_token"] == ["fake-subject-token"]
            payload = {
                "access_token": "fake-source-token", "expires_in": 3600, "token_type": "Bearer",
                "issued_token_type": "urn:ietf:params:oauth:token-type:access_token",
            }
        return type("Response", (), {"status": 200, "data": json.dumps(payload).encode(), "headers": {}})()

    # Keep credential factories, refresh, and header application native; intercept only HTTP.
    monkeypatch.setattr(Request, "__call__", request)
    return calls


@pytest.mark.parametrize("entrypoint", ("chat_completion", "probe_completion"))
async def test_vertex_gac_workforce_public_native_refresh(monkeypatch, tmp_path, vertex_native_adc_http, entrypoint):
    from google.auth import external_account_authorized_user
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    path = tmp_path / "non-sdk-adc.json"
    path.write_text(json.dumps({
        "type": "external_account_authorized_user", "client_id": "fake-client", "client_secret": "fake-secret",
        "refresh_token": "fake-refresh", "quota_project_id": "file-quota",
        "audience": "//iam.googleapis.com/locations/global/workforcePools/fake/providers/fake",
        "token_url": "https://sts.googleapis.com/v1/oauth/token",
    }))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "VERTEXAI.VERTEX_PROJECT": "resource-project",
    }))
    handler = LiteLLMAIHandler()
    vertex = VertexBase()
    observed = []

    async def completion(**kwargs):
        observed.append(await vertex.get_access_token_async(
            kwargs.get("vertex_credentials"), kwargs.get("vertex_project"),
        ))
        return _mock_response()

    monkeypatch.setattr(litellm_handler, "acompletion", completion)
    for _ in range(2):
        if entrypoint == "chat_completion":
            assert await handler.chat_completion("vertex_ai/gemini-2.5-pro", "sys", "usr") == ("ok", "stop")
        else:
            await handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
    assert observed == [("fake-source-token", "resource-project")] * 2
    assert len(vertex_native_adc_http) == 1
    cached = list(vertex._credentials_project_mapping.values())
    assert cached
    assert all(
        isinstance(credentials, external_account_authorized_user.Credentials)
        and credentials is cached[0][0] and project == "resource-project"
        for credentials, project in cached
    )
    assert not litellm_handler._vertex_request_active.get()


@pytest.mark.parametrize("entrypoint", ("chat_completion", "probe_completion"))
@pytest.mark.parametrize("source", ("gac", "sdk_gac", "vertex"))
async def test_vertex_adc_public_native_iam_quota_snapshot(
    monkeypatch, tmp_path, vertex_native_adc_http, entrypoint, source,
):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "resource-project")
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "VERTEXAI.VERTEX_PROJECT": "resource-project",
    }))
    subject = tmp_path / "subject-token"
    subject.write_text("fake-subject-token")
    info = _external_vertex_adc("123", "file", "file-quota")
    info["credential_source"] = {"file": str(subject)}
    info["service_account_impersonation_url"] = (
        "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/"
        "fake@example.iam.gserviceaccount.com:generateAccessToken"
    )
    path = tmp_path / ("application_default_credentials.json" if source == "sdk_gac" else "non-sdk-adc.json")
    path.write_text(json.dumps(info))
    monkeypatch.setenv("VERTEXAI_CREDENTIALS" if source == "vertex" else "GOOGLE_APPLICATION_CREDENTIALS", str(path))
    handlers = []
    for quota in ("initial-quota-a", "initial-quota-b"):
        monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", quota)
        handlers.append(LiteLLMAIHandler())
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "late-quota")
    vertex = VertexBase()
    observed = []

    async def completion(**kwargs):
        observed.append(await vertex.get_access_token_async(
            kwargs.get("vertex_credentials"), kwargs.get("vertex_project"),
        ))
        return _mock_response()

    monkeypatch.setattr(litellm_handler, "acompletion", completion)
    for _ in range(2):
        for handler in handlers:
            if entrypoint == "chat_completion":
                assert await handler.chat_completion("vertex_ai/gemini-2.5-pro", "sys", "usr") == ("ok", "stop")
            else:
                await handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
    expected_quotas = ["file-quota"] if source == "vertex" else ["initial-quota-a", "initial-quota-b"]
    iam_calls = [headers for url, headers, _ in vertex_native_adc_http if url.endswith(":generateAccessToken")]
    # Assert the actual IAM refresh header, not just a field on the credential object.
    assert [headers.get("x-goog-user-project") for headers in iam_calls] == expected_quotas
    assert len(vertex_native_adc_http) == 2 * len(expected_quotas)
    per_handler_quotas = ["file-quota"] * 2 if source == "vertex" else expected_quotas
    assert observed == [("fake-iam-" + quota, "resource-project") for quota in per_handler_quotas] * 2
    cached = list(vertex._credentials_project_mapping.values())
    assert {credentials.quota_project_id for credentials, _ in cached} == set(expected_quotas)
    assert len({id(credentials) for credentials, _ in cached}) == len(expected_quotas)
    assert all(project == "resource-project" for _, project in cached)
    assert not litellm_handler._vertex_request_active.get()


@pytest.fixture(scope="module")
def vertex_test_service_account_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ).decode()


def _vertex_service_account_info(signing_key):
    return {
        "type": "service_account", "quota_project_id": "file-quota", "project_id": "credential-project",
        "client_email": "fake@example.iam.gserviceaccount.com", "private_key": signing_key,
        "token_uri": "https://oauth2.googleapis.com/token",
    }


@pytest.mark.parametrize("credential_type", ("authorized_user", "service_account"))
@pytest.mark.parametrize("source", ("gac", "vertex"))
@pytest.mark.parametrize("quota_override", (None, "", "initial-quota"))
async def test_vertex_gac_native_factory_and_quota_precedence(
    monkeypatch, tmp_path, vertex_test_service_account_key, credential_type, source, quota_override,
):
    from google.oauth2 import service_account
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    info = {"type": credential_type, "quota_project_id": "file-quota"}
    if credential_type == "authorized_user":
        info.update(client_id="fake-client", client_secret="fake-secret", refresh_token="fake-refresh")
        project, credential_class = "resource-project", user_credentials.Credentials
    else:
        info = _vertex_service_account_info(vertex_test_service_account_key)
        project, credential_class = None, service_account.Credentials
    path = tmp_path / "non-sdk-adc.json"
    path.write_text(json.dumps(info))
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS" if source == "gac" else "VERTEXAI_CREDENTIALS", str(path))
    if quota_override is not None:
        monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", quota_override)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({"VERTEXAI.VERTEX_PROJECT": project}))
    handler = LiteLLMAIHandler()
    path.unlink()
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "late-quota")
    auth_requests = []

    def request(self, url, method="GET", **kwargs):
        assert url == "https://oauth2.googleapis.com/token" and method == "POST"
        auth_requests.append(url)
        return type("Response", (), {
            "status": 200, "headers": {},
            "data": b'{"access_token":"fake-token","expires_in":3600,"token_type":"Bearer"}',
        })()

    monkeypatch.setattr(Request, "__call__", request)
    vertex = VertexBase()

    async def completion(**kwargs):
        assert await vertex.get_access_token_async(kwargs["vertex_credentials"], kwargs.get("vertex_project")) == (
            "fake-token", project or "credential-project",
        )
        return _mock_response()

    for _ in range(2):
        await handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
    # Service-account constructors ignore a JSON quota field; only ADC applies
    # the nonempty captured environment override. Explicit Vertex does not.
    expected_quota = "file-quota" if credential_type == "authorized_user" else None
    if source == "gac" and quota_override:
        expected_quota = quota_override
    assert len(auth_requests) == 1
    assert vertex._credentials_project_mapping
    for credentials, resolved_project in vertex._credentials_project_mapping.values():
        assert isinstance(credentials, credential_class)
        assert credentials.quota_project_id == expected_quota
        assert resolved_project == (project or "credential-project")


def _write_vertex_sdk_adc(tmp_path, quota_project, *, client_id="test-client", project="sdk-project"):
    path = tmp_path / "application_default_credentials.json"
    path.write_text(json.dumps({
        "type": "authorized_user", "client_id": client_id, "client_secret": "test-secret",
        "refresh_token": "test-refresh", "quota_project_id": quota_project,
    }))
    (tmp_path / "configurations").mkdir()
    project_config = tmp_path / "configurations" / "config_default"
    project_config.write_text(f"[core]\nproject = {project}\n")
    return path, project_config


@pytest.fixture
def vertex_sdk_adc_refresh(monkeypatch, quota_project):
    refreshed = []

    def refresh(credentials, request):
        assert credentials.quota_project_id == quota_project
        refreshed.append(credentials)
        credentials.token = "authorized-user-token"
        credentials.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)

    monkeypatch.setattr(user_credentials.Credentials, "refresh", refresh)
    return refreshed


@pytest.mark.parametrize(("entrypoint", "explicit_sdk_path"), (
    ("sync", False), ("sync", True), ("async", False), ("async", True), ("chat", True), ("probe", True),
))
@pytest.mark.parametrize("quota_project", (None, "billing-project"))
async def test_vertex_default_adc_preserves_project_and_cache(
    monkeypatch, tmp_path, entrypoint, explicit_sdk_path, quota_project, vertex_sdk_adc_refresh,
):
    from google.auth import pluggable
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    path, project_config = _write_vertex_sdk_adc(tmp_path, quota_project)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    if explicit_sdk_path:
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    model, vertex, observed = "vertex_ai/gemini-2.5-pro", VertexBase(), []
    public = entrypoint in ("chat", "probe")
    if not public:
        unrelated = pluggable.Credentials.from_info(_external_vertex_adc("123", "executable", None))
        vertex._credentials_project_mapping[("unrelated", "other-project")] = (unrelated, "other-project")

    async def completion(**kwargs):
        project = kwargs.get("vertex_project") if public else None
        identity = kwargs["vertex_credentials"]
        token = (vertex.get_access_token(identity, project) if entrypoint == "sync"
                 else await vertex.get_access_token_async(identity, project))
        observed.append(token)
        return _mock_response()

    handler = LiteLLMAIHandler()
    project_config.write_text("[core]\nproject = later-sdk-project\n")
    monkeypatch.setattr(litellm_handler, "acompletion", completion)
    for _ in range(2):
        if entrypoint == "chat":
            assert await handler.chat_completion(model, "sys", "usr") == ("ok", "stop")
        elif entrypoint == "probe":
            await handler.probe_completion(model, _completion=completion)
        else:
            await handler._acompletion(_completion=completion, model=model,
                                       **handler._provider_request_params["vertex_ai"])
    assert observed == [("authorized-user-token", "sdk-project")] * 2
    assert len(vertex_sdk_adc_refresh) == 1
    if public:
        assert vertex._credentials_project_mapping
        assert all(
            credentials is vertex_sdk_adc_refresh[0] and project == "sdk-project"
            for credentials, project in vertex._credentials_project_mapping.values()
        )
    assert not litellm_handler._vertex_request_active.get()


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("change", ("late_same_sdk_path", "different_google_path", "late_vertex_credentials"))
async def test_vertex_explicit_sdk_adc_public_entrypoints_reject_changed_sources(
    monkeypatch, tmp_path, entrypoint, change,
):
    path, _ = _write_vertex_sdk_adc(tmp_path, "billing-project")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    if change != "late_same_sdk_path":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    handler = LiteLLMAIHandler()
    if change == "late_same_sdk_path":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    elif change == "different_google_path":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "other-adc.json"))
    else:
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", '{"type": "authorized_user", "client_id": "other-client"}')
    completion = AsyncMock(return_value=_mock_response())
    monkeypatch.setattr(litellm_handler, "acompletion", completion)

    with pytest.raises(ValueError, match="Refusing live Vertex credential environment fallback"):
        await _invoke_chat_or_probe(handler, "vertex_ai/gemini-2.5-pro", entrypoint)
    completion.assert_not_called()


@pytest.mark.parametrize("selector", ("vertex_inline", "vertex_file", "non_sdk_file", "literal_parent_path"))
async def test_vertex_explicit_sdk_adc_selector_precedence(monkeypatch, tmp_path, selector):
    path, _ = _write_vertex_sdk_adc(tmp_path, "billing-project")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    explicit_info = {"type": "authorized_user", "client_id": "explicit-client"}
    explicit_file = tmp_path / "explicit-adc.json"
    explicit_file.write_text(json.dumps(explicit_info))
    if selector == "vertex_inline":
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", json.dumps(explicit_info))
    elif selector == "vertex_file":
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", str(explicit_file))
    elif selector == "non_sdk_file":
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(explicit_file))
    else:
        # Google Auth compares strings, not canonical paths or file identity.
        literal_path = str(tmp_path / "configurations" / ".." / path.name)
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", literal_path)
        explicit_info = json.loads(path.read_text())
    handler = LiteLLMAIHandler()
    kwargs = await _call(handler, "vertex_ai/gemini-2.5-pro")

    if selector in ("non_sdk_file", "literal_parent_path"):
        assert kwargs["vertex_credentials"] == handler._vertex_gac_adc["cache_key"]
        assert handler._vertex_gac_adc["info"] == explicit_info
        assert handler._vertex_gac_adc["sdk_project"] is None
        assert handler._vertex_gac_adc["sdk_project_error"] is None
    else:
        assert json.loads(kwargs["vertex_credentials"]) == explicit_info
        assert handler._vertex_gac_adc is None
    assert handler._vertex_default_adc is None


async def test_vertex_default_adc_does_not_adopt_another_cloud_sdk_identity(monkeypatch, tmp_path):
    from google.auth import _cloud_sdk
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "VERTEXAI.VERTEX_PROJECT": "shared-project",
    }))
    monkeypatch.setattr(_cloud_sdk, "get_project_id", lambda: "shared-project")
    handlers = []
    for tenant in ("tenant-a", "tenant-b"):
        directory = tmp_path / tenant
        directory.mkdir()
        (directory / "application_default_credentials.json").write_text(json.dumps({
            "type": "authorized_user", "client_id": tenant, "client_secret": "test-secret",
            "refresh_token": f"refresh-{tenant}",
        }))
        monkeypatch.setenv("CLOUDSDK_CONFIG", str(directory))
        handlers.append(LiteLLMAIHandler())

    def refresh(credentials, request):
        credentials.token = f"token-{credentials.client_id}"
        credentials.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)

    monkeypatch.setattr(user_credentials.Credentials, "refresh", refresh)
    vertex = VertexBase()
    observed = []

    async def completion(**kwargs):
        token, _ = await vertex.get_access_token_async(
            kwargs.get("vertex_credentials"), kwargs.get("vertex_project"),
        )
        observed.append(token)
        return _mock_response()

    for _ in range(2):
        for handler in handlers:
            await handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
    assert observed == ["token-tenant-a", "token-tenant-b"] * 2


@pytest.mark.parametrize(("selector", "expected_project"), (
    (None, "default-project"), ("file", "named-project"),
    ("CLOUDSDK_ACTIVE_CONFIG_NAME", "named-project"), ("CLOUDSDK_CORE_PROJECT", "environment-project"),
))
async def test_vertex_default_adc_captures_resource_project_separately_from_quota(
    monkeypatch, tmp_path, selector, expected_project,
):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    path, config = _write_vertex_sdk_adc(tmp_path, "file-quota", client_id="original-client", project="default-project")
    named_config = tmp_path / "configurations" / "config_named"
    named_config.write_text("[core]\nproject = named-project\n")
    if selector == "file":
        (tmp_path / "active_config").write_text("named")
    elif selector:
        monkeypatch.setenv(selector, "named" if selector == "CLOUDSDK_ACTIVE_CONFIG_NAME" else "environment-project")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "snapshot-quota")
    handler = LiteLLMAIHandler()
    path.unlink()
    for fixture_config in (config, named_config):
        fixture_config.write_text("[core]\nproject = late-project\n")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path / "other-sdk"))
    monkeypatch.setenv("CLOUDSDK_CORE_PROJECT", "late-project")
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "late-quota")

    refreshed = []
    original_refresh = user_credentials.Credentials.refresh
    token_response = {"access_token": "original-token", "expires_in": 3600}
    auth_transport = httpx.MockTransport(lambda _: httpx.Response(200, json=token_response))

    def exchange(self, url, method="GET", body=None, **kwargs):
        assert url == "https://oauth2.googleapis.com/token" and method == "POST"
        with httpx.Client(transport=auth_transport) as client:
            response = client.post("https://vertex-adc-oauth.invalid/token", content=body)
        return SimpleNamespace(status=response.status_code, headers=response.headers, data=response.content)

    def refresh(credentials, request):
        assert credentials.client_id == "original-client" and credentials.quota_project_id == "snapshot-quota"
        refreshed.append(credentials.client_id)
        original_refresh(credentials, request)

    monkeypatch.setattr(Request, "__call__", exchange)
    monkeypatch.setattr(user_credentials.Credentials, "refresh", refresh)
    vertex = VertexBase()
    model = "vertex_ai/gemini-2.5-pro"

    async def completion(**kwargs):
        return await vertex.get_access_token_async(kwargs["vertex_credentials"], None)

    assert await handler._acompletion(_completion=completion, model=model) == ("original-token", expected_project)

    pytest.importorskip("langchain_google_genai")
    base = "https://vertex-adc.invalid"
    plan = CompletionRequest(model, model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
                             30, False, reasoning_effort="medium")

    def respond(request):
        path = f"/v1/projects/{expected_project}/locations/us-central1/publishers/google/models/gemini-2.5-pro"
        assert request.url == httpx.URL(f"{base}{path}:generateContent")
        assert request.headers["authorization"] == "Bearer original-token"
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    snapshot = handler._vertex_default_adc
    owned_adc = VertexAuthorizedUserADC(snapshot)
    for adc in (None, None, owned_adc, owned_adc):
        result, _ = await complete_prepared_chat(
            plan, CompletionRoute("vertex_ai", "vertex_ai", model), base_url=base, api_key="",
            vertex_location="us-central1", vertex_adc_snapshot=snapshot if adc is None else None, vertex_adc=adc,
            http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        assert (result.text, result.finish_reason) == ("ok", "stop")
    assert refreshed == ["original-client"] * 4
    assert "original-client" not in repr(owned_adc) and "original-token" not in repr(owned_adc)


@pytest.mark.parametrize(("configuration", "legacy", "expected"), (
    (None, None, "named-project"),
    ("", None, "named-project"),
    ("invalid config", None, "named-project"),
    ("NONE", None, "installation-project"),
    ("NONE", "[core]\nproject = legacy-project\n", "installation-project"),
    (None, "[core]\nproject = legacy-project\n", "legacy-project"),
    ("", "[core]\nproject = legacy-project\n", "named-project"),
    ("invalid config", "[core]\nproject = legacy-project\n", "legacy-project"),
    (None, "# This properties file has been superseded by named configurations.\n"
     "# Editing it will have no effect.\n\n[core]\nproject = legacy-project\n", "named-project"),
))
def test_cloud_sdk_project_snapshot_matches_configuration_precedence(
    monkeypatch, tmp_path, configuration, legacy, expected,
):
    sdk = tmp_path / "sdk"
    sdk.mkdir()
    (sdk / ".install").mkdir()
    (sdk / "properties").write_text("[core]\nproject = installation-project\n")
    monkeypatch.setattr(litellm_handler.shutil, "which", lambda command: str(sdk / "bin" / "gcloud"))
    directory = tmp_path / "config"
    directory.mkdir()
    (directory / "configurations").mkdir()
    (directory / "configurations" / "config_default").write_text(
        "[core]\nresource = named-project\nproject = %(resource)s\n",
    )
    if configuration is not None:
        (directory / "active_config").write_text(configuration)
    if legacy is not None:
        (directory / "properties").write_text(legacy)
    assert litellm_handler._snapshot_cloud_sdk_project(str(directory)) == expected


@pytest.mark.parametrize(("value", "expected"), ((" example-project ", "example-project"), (" \t ", None)))
def test_cloud_sdk_project_snapshot_normalizes_environment_output(monkeypatch, tmp_path, value, expected):
    monkeypatch.setenv("CLOUDSDK_CORE_PROJECT", value)
    assert litellm_handler._snapshot_cloud_sdk_project(str(tmp_path)) == expected


@pytest.mark.parametrize("source", ("file", "environment"))
@pytest.mark.parametrize(("value", "expected"), (
    ("named", "named-project"), ("named\n", None), ("NONE", None),
    (" named ", "default-project"), ("NONE\n", "default-project"), ("\n", "default-project"),
))
def test_cloud_sdk_project_snapshot_preserves_native_activator_names(monkeypatch, tmp_path, source, value, expected):
    monkeypatch.setattr(litellm_handler.shutil, "which", lambda command: None)
    (tmp_path / "configurations").mkdir()
    (tmp_path / "configurations" / "config_default").write_text("[core]\nproject = default-project\n")
    (tmp_path / "configurations" / "config_named").write_text("[core]\nproject = named-project\n")
    if source == "file":
        (tmp_path / "active_config").write_text(value)
    else:
        monkeypatch.setenv("CLOUDSDK_ACTIVE_CONFIG_NAME", value)
        if value in (" named ", "NONE\n", "\n"):
            # Deliberately reject malformed environment selectors rather than
            # opening arbitrary paths; the SDK's raw-env behavior is not emulated.
            with pytest.raises(ValueError, match="Invalid Cloud SDK configuration name"):
                litellm_handler._snapshot_cloud_sdk_project(str(tmp_path))
            return
    assert litellm_handler._snapshot_cloud_sdk_project(str(tmp_path)) == expected
    if value == "named\n":
        # SDK 583 accepts the terminal newline but keeps it in the filename.
        (tmp_path / "configurations" / "config_named\n").write_text("[core]\nproject = literal-name-project\n")
        assert litellm_handler._snapshot_cloud_sdk_project(str(tmp_path)) == "literal-name-project"


@pytest.mark.parametrize("initial", ("json", "directory", "absent"))
async def test_vertex_default_adc_does_not_adopt_a_later_file(monkeypatch, tmp_path, initial):
    from google.auth import _default, _helpers
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    path = tmp_path / "application_default_credentials.json"
    if initial == "json":
        path.write_text("{")
    elif initial == "directory":
        path.mkdir()
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    handler = LiteLLMAIHandler()
    if initial == "directory":
        path.rmdir()
    path.write_text(json.dumps({
        "type": "authorized_user", "client_id": "late-client", "client_secret": "late-secret",
        "refresh_token": "late-refresh",
    }))
    absent = initial == "absent"
    if absent:
        managed = user_credentials.Credentials("managed-token", expiry=_helpers.utcnow() + timedelta(hours=1))
        discover = MagicMock(return_value=(managed, "managed-project"))
        monkeypatch.setattr(user_credentials.Credentials, "refresh", lambda self, request: None)
    else:
        discover = MagicMock(side_effect=AssertionError("Must not fall back to managed ADC"))
    monkeypatch.setattr(_default, "_get_gce_credentials", discover)
    vertex = VertexBase()

    async def completion(**kwargs):
        return await vertex.get_access_token_async(kwargs["vertex_credentials"], None if absent else "project")

    model = "vertex_ai/gemini-2.5-pro"
    if absent:
        assert await handler._acompletion(_completion=completion, model=model) == ("managed-token", "managed-project")
        discover.assert_called_once()
    else:
        for _ in range(2):
            with pytest.raises(ValueError, match="Unable to snapshot default Vertex credentials"):
                await handler._acompletion(_completion=completion, model=model)
        discover.assert_not_called()
        assert not vertex._credentials_project_mapping
    assert litellm_handler._vertex_request_default_adc.get() is None
    if not absent:
        assert await handler._acompletion(_completion=AsyncMock(return_value="ok"), model="openai/gpt-4o") == "ok"


@pytest.mark.parametrize("explicit_project", (None, "explicit-project"))
@pytest.mark.parametrize("quota_project", (None,))
async def test_vertex_default_adc_keeps_project_snapshot_error(
    monkeypatch, tmp_path, explicit_project, quota_project, vertex_sdk_adc_refresh,
):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    _, config = _write_vertex_sdk_adc(tmp_path, quota_project, client_id="original-client")
    config.write_text("invalid configuration")
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    handler = LiteLLMAIHandler()
    config.write_text("[core]\nproject = late-project\n")

    vertex = VertexBase()

    async def completion(**kwargs):
        return await vertex.get_access_token_async(kwargs["vertex_credentials"], explicit_project)

    if explicit_project:
        assert await handler._acompletion(_completion=completion, model="vertex_ai/gemini-2.5-pro") == (
            "authorized-user-token", explicit_project,
        )
    else:
        with pytest.raises(ValueError, match="Unable to snapshot Cloud SDK project"):
            await handler._acompletion(_completion=completion, model="vertex_ai/gemini-2.5-pro")
        assert not vertex._credentials_project_mapping
    assert litellm_handler._vertex_request_default_adc.get() is None


@pytest.mark.parametrize("explicit_project", (None, "shared-project"))
@pytest.mark.parametrize("impersonate", (False, True))
@pytest.mark.parametrize("credential_source", ("explicit", "cloud_sdk", "cloud_sdk_no_project"))
async def test_vertex_aws_wif_binds_signing_identity_across_cache_and_refresh(
    monkeypatch, tmp_path, explicit_project, impersonate, credential_source,
):
    from google.auth.transport import requests as google_requests
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "VERTEXAI.VERTEX_PROJECT": explicit_project,
    }))
    info = _external_vertex_adc("123", "aws", None)
    impersonation_url = (
        "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/test@example.com:generateAccessToken"
    )
    if impersonate:
        info["service_account_impersonation_url"] = impersonation_url
    if credential_source == "explicit":
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", json.dumps(info))
    else:
        monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
        (tmp_path / "application_default_credentials.json").write_text(json.dumps(info))
        if credential_source == "cloud_sdk":
            monkeypatch.setenv("CLOUDSDK_CORE_PROJECT", "shared-project")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    handlers = []
    for tenant in ("tenant-a", "tenant-b"):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", tenant)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", f"secret-{tenant}")
        monkeypatch.setenv("AWS_SESSION_TOKEN", f"session-{tenant}")
        handlers.append(LiteLLMAIHandler())

    signed_identities = []

    def request(url, method="GET", headers=None, body=None, **kwargs):
        if url == "https://sts.googleapis.com/v1/token":
            from urllib.parse import parse_qs

            form = parse_qs(body.decode() if isinstance(body, bytes) else body)
            subject = json.loads(unquote(form["subject_token"][0]))
            signed_headers = {item["key"].lower(): item["value"] for item in subject["headers"]}
            authorization = signed_headers["authorization"]
            tenant = authorization.split("Credential=", 1)[1].split("/", 1)[0]
            assert signed_headers["x-amz-security-token"] == f"session-{tenant}"
            signed_identities.append(tenant)
            response = {"access_token": f"token-{tenant}", "expires_in": 3600, "token_type": "Bearer"}
        elif url == impersonation_url:
            response = {
                "accessToken": headers["authorization"].removeprefix("Bearer "),
                "expireTime": (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        else:
            assert not explicit_project and credential_source != "cloud_sdk", "Project discovery is unnecessary"
            assert url == "https://cloudresourcemanager.googleapis.com/v1/projects/123"
            response = {"projectId": "shared-project"}
        return type("Response", (), {"status": 200, "data": json.dumps(response).encode()})()

    monkeypatch.setattr(google_requests, "Request", lambda: request)
    vertex = VertexBase()
    observed = []

    async def completion(**kwargs):
        token, project = await vertex.get_access_token_async(
            kwargs["vertex_credentials"], kwargs.get("vertex_project"),
        )
        assert project == "shared-project"
        observed.append(token)
        return _mock_response()

    for round_number in range(3):
        if round_number == 2:
            for credentials, _ in vertex._credentials_project_mapping.values():
                credentials.expiry = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
        for handler in handlers:
            await handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
    assert observed == ["token-tenant-a", "token-tenant-b"] * 3
    assert set(signed_identities) == {"tenant-a", "tenant-b"}
    assert len({id(entry[0]) for entry in vertex._credentials_project_mapping.values()}) == 2


@pytest.mark.parametrize("source", ("explicit_wif", "cloud_sdk", "absent"))
def test_vertex_equivalent_source_snapshots_reuse_cache_identity(monkeypatch, tmp_path, source):
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    info = json.dumps(_external_vertex_adc("123", "aws", None))
    if source == "explicit_wif":
        monkeypatch.setenv("VERTEXAI_CREDENTIALS", info)
    elif source == "cloud_sdk":
        (tmp_path / "application_default_credentials.json").write_text(info)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "snapshot-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "snapshot-secret")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    snapshots = {
        LiteLLMAIHandler()._get_provider_request_params("vertex_ai/gemini-2.5-pro")["vertex_credentials"]
        for _ in range(20)
    }
    assert len(snapshots) == 1


@pytest.mark.parametrize("as_bytes", (False, True))
def test_vertex_aws_wif_metadata_supplier_keeps_source_and_refresh(monkeypatch, as_bytes):
    info = _external_vertex_adc("123", "aws", None)
    source = info["credential_source"]
    source["imdsv2_session_token_url"] = "http://169.254.169.254/latest/api/token"
    source["regional_cred_verification_url"] = "https://sts.{region}.amazonaws.com/custom-verification"
    credentials = litellm_handler._vertex_aws_credentials_from_snapshot(info, {}, ["scope-a"])
    credentials = credentials.with_scopes(["scope-b"]).with_quota_project("quota-project")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "late-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "late-secret")
    monkeypatch.setenv("AWS_REGION", "late-region")
    access_key = "metadata-access-a"
    requests_seen = []

    def request(url, method="GET", headers=None, **kwargs):
        requests_seen.append((url, method))
        if url == source["imdsv2_session_token_url"]:
            assert method == "PUT"
            assert headers == {"X-aws-ec2-metadata-token-ttl-seconds": "300"}
            body = "metadata-session"
        else:
            assert headers == {"X-aws-ec2-metadata-token": "metadata-session"}
            if url == source["region_url"]:
                body = "us-east-1b"
            elif url == source["url"]:
                body = "bound-role"
            else:
                assert url == source["url"] + "/bound-role"
                body = json.dumps({"AccessKeyId": access_key, "SecretAccessKey": "metadata-secret", "Token": "token"})
        return type("Response", (), {"status": 200, "data": body.encode() if as_bytes else body})()

    for access_key in ("metadata-access-a", "metadata-access-b"):
        subject = json.loads(unquote(credentials.retrieve_subject_token(request)))
        headers = {item["key"].lower(): item["value"] for item in subject["headers"]}
        assert f"Credential={access_key}/" in headers["authorization"]
        assert subject["url"] == "https://sts.us-east-1.amazonaws.com/custom-verification"
    assert requests_seen.count((source["url"] + "/bound-role", "GET")) == 2


def test_vertex_aws_wif_snapshot_preserves_native_source_validation():
    info = _external_vertex_adc("123", "aws", None)
    info["credential_source"]["environment_id"] = "aws2"
    with pytest.raises(ValueError, match="aws version"):
        litellm_handler._vertex_aws_credentials_from_snapshot(info, {}, ["scope"])


@pytest.mark.parametrize("kind", ("identity_pool", "aws", "explicit_aws"))
@pytest.mark.parametrize("use_async", (False, True))
@pytest.mark.parametrize("explicit_project", (None, "configured-project"))
async def test_vertex_wif_snapshot_resolves_project_and_preserves_cache(
    monkeypatch, tmp_path, kind, use_async, explicit_project,
):
    import google.auth
    from google.auth import aws, external_account, identity_pool
    from google.auth.transport import requests as google_requests
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({
        "VERTEXAI.VERTEX_PROJECT": explicit_project,
    }))
    no_default = MagicMock(side_effect=AssertionError("Ambient ADC must not be loaded"))
    monkeypatch.setattr(google.auth, "default", no_default)
    path = tmp_path / "wif-adc.json"
    handlers = []
    snapshots = []
    for number in ("123", "456"):
        path.write_text(json.dumps(_external_vertex_adc(number, kind, None)))
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
        handler = LiteLLMAIHandler()
        handlers.append(handler)
        assert handler._vertex_gac_adc["info"] == _external_vertex_adc(number, kind, None)
        snapshots.append(handler._provider_request_params["vertex_ai"]["vertex_credentials"])
    path.unlink()
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "late-adc.json")
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "late-quota")
    vertex = VertexBase()
    refreshed = []
    discovered = []

    def refresh(credentials, request):
        assert isinstance(credentials, external_account.Credentials)
        assert credentials.quota_project_id is None
        refreshed.append(credentials.project_number)
        credentials.token = f"token-{credentials.project_number}"
        credentials.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)

    def request(url, method, headers, **kwargs):
        number = url.rsplit("/", 1)[-1]
        assert url == f"https://cloudresourcemanager.googleapis.com/v1/projects/{number}"
        assert number in ("123", "456") and method == "GET"
        assert headers["authorization"] == f"Bearer token-{number}"
        assert "x-goog-user-project" not in headers
        discovered.append(number)
        return type("Response", (), {"status": 200, "data": json.dumps({"projectId": f"project-{number}"}).encode()})()

    for credentials_type in (identity_pool.Credentials, aws.Credentials):
        monkeypatch.setattr(credentials_type, "refresh", refresh)
    monkeypatch.setattr(google_requests, "Request", lambda: request)
    observed = []

    async def completion(**kwargs):
        snapshot = kwargs["vertex_credentials"]
        project = kwargs.get("vertex_project")
        if use_async:
            token, resolved_project = await vertex.get_access_token_async(snapshot, project)
        else:
            token, resolved_project = vertex.get_access_token(snapshot, project)
        observed.append((snapshot, token, resolved_project))
        return _mock_response()

    for round_number in range(3):
        if round_number == 2:
            for credentials, _ in vertex._credentials_project_mapping.values():
                credentials.expiry = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
        await asyncio.gather(*(
            handler.probe_completion("vertex_ai/gemini-2.5-pro", _completion=completion)
            for handler in handlers
        ))
    for snapshot, token, project in observed:
        number = "123" if snapshot == snapshots[0] else "456"
        assert snapshot in snapshots
        assert token == f"token-{number}"
        assert project == (explicit_project or f"project-{number}")
    assert len(observed) == 6
    assert sorted(discovered) == ([] if explicit_project else ["123", "456"])
    assert len({id(entry[0]) for entry in vertex._credentials_project_mapping.values()}) == 2
    assert len(refreshed) == (4 if explicit_project else 6)
    no_default.assert_not_called()
    assert litellm_handler._vertex_request_credentials.get() is None


@pytest.mark.parametrize("case", ("no_context", "other_type", "different_snapshot", "invalid_json", "explicit_project"))
def test_vertex_wif_bridge_delegates_unowned_or_explicit_requests(monkeypatch, case):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    original = MagicMock(return_value=("original-credentials", "original-project"))

    def load_original(self, credentials, project_id):
        return original(self, credentials, project_id)

    monkeypatch.setattr(VertexBase, "load_auth", load_original)
    info = _external_vertex_adc("123", "identity_pool", None)
    context = None if case == "no_context" else dict(info)
    credentials = json.dumps(info)
    project = "explicit-project" if case == "explicit_project" else None
    if case == "other_type":
        context["type"] = "service_account"
    elif case == "different_snapshot":
        context["audience"] = "different-request"
    elif case == "invalid_json":
        credentials = "not-json"
    litellm_handler._install_vertex_wif_project_bridge()
    bridge = VertexBase.load_auth
    litellm_handler._install_vertex_wif_project_bridge()
    assert VertexBase.load_auth is bridge
    vertex = VertexBase()
    token = litellm_handler._vertex_request_credentials.set(context)
    try:
        assert vertex.load_auth(credentials, project) == ("original-credentials", "original-project")
    finally:
        litellm_handler._vertex_request_credentials.reset(token)
    original.assert_called_once_with(vertex, credentials, project)


@pytest.mark.parametrize("failure", ("missing", "wrong_type", "discovery", "refresh"))
async def test_vertex_wif_failure_does_not_cache_or_fallback(monkeypatch, failure):
    import google.auth
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    info = _external_vertex_adc("123", "identity_pool", None)
    credentials = MagicMock()
    credentials.get_project_id.return_value = (
        None if failure == "missing" else 123 if failure == "wrong_type" else "project"
    )
    if failure == "discovery":
        credentials.get_project_id.side_effect = RuntimeError("discovery failed")
    vertex = VertexBase()
    monkeypatch.setattr(vertex, "_credentials_from_identity_pool", MagicMock(return_value=credentials))
    refresh = MagicMock(side_effect=RuntimeError("refresh failed") if failure == "refresh" else None)
    monkeypatch.setattr(vertex, "refresh_auth", refresh)
    no_default = MagicMock(side_effect=AssertionError("Ambient ADC must not be loaded"))
    monkeypatch.setattr(google.auth, "default", no_default)

    async def completion(**kwargs):
        return await vertex.get_access_token_async(kwargs["vertex_credentials"], None)

    expected = {
        "missing": ValueError, "wrong_type": TypeError, "discovery": RuntimeError, "refresh": RuntimeError,
    }[failure]
    with pytest.raises(expected):
        await LiteLLMAIHandler()._acompletion(
            _completion=completion, model="vertex_ai/gemini-2.5-pro", vertex_credentials=json.dumps(info),
        )
    assert not vertex._credentials_project_mapping
    no_default.assert_not_called()
    assert litellm_handler._vertex_request_credentials.get() is None


async def test_vertex_wif_cancelled_load_keeps_worker_context_isolated(monkeypatch):
    import threading

    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    info = _external_vertex_adc("123", "identity_pool", None)
    credentials = MagicMock()
    observed_context = []

    def discover(request):
        entered.set()
        assert release.wait(5)
        observed_context.append(litellm_handler._vertex_request_credentials.get())
        return "project"

    credentials.get_project_id.side_effect = discover
    vertex = VertexBase()
    monkeypatch.setattr(vertex, "_credentials_from_identity_pool", MagicMock(return_value=credentials))
    monkeypatch.setattr(vertex, "refresh_auth", MagicMock())

    def load_and_signal(credentials, project_id):
        try:
            return VertexBase.load_auth(vertex, credentials, project_id)
        finally:
            finished.set()

    monkeypatch.setattr(vertex, "load_auth", load_and_signal)

    async def completion(**kwargs):
        return await vertex.get_access_token_async(kwargs["vertex_credentials"], None)

    task = asyncio.create_task(LiteLLMAIHandler()._acompletion(
        _completion=completion, model="vertex_ai/gemini-2.5-pro", vertex_credentials=json.dumps(info),
    ))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert litellm_handler._vertex_request_credentials.get() is None
        assert not vertex._credentials_project_mapping
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
    assert observed_context == [info]


@pytest.mark.parametrize("environment_variable", ("VERTEXAI_CREDENTIALS", "GOOGLE_APPLICATION_CREDENTIALS"))
@pytest.mark.parametrize("stale", (False, True))
async def test_late_and_stale_vertex_credentials_are_rejected(monkeypatch, tmp_path, environment_variable, stale):
    if stale:
        monkeypatch.setenv(environment_variable, str(tmp_path / "missing-vertex-credentials.json"))
    handler = LiteLLMAIHandler()
    if stale:
        await _call(handler, "anthropic/claude-x")
        error = "Unable to snapshot explicit Vertex credentials: FileNotFoundError"
    else:
        monkeypatch.setenv(environment_variable, "another-request-credentials")
        error = "Refusing live Vertex credential environment fallback"
    with pytest.raises(ValueError, match=error):
        await _call(handler, "vertex_ai/model")


async def test_openai_sdk_global_does_not_suppress_litellm_placeholder(monkeypatch):
    monkeypatch.setattr(openai, "api_key", "openai-sdk-only-key")

    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY


async def test_openai_request_settings_are_forwarded(monkeypatch):
    overrides = {
        "OPENAI.KEY": "request-openai-key",
        "OPENAI.API_BASE": "https://openai.example/v1",
        "OPENAI.API_VERSION": "2026-01-01",
        "OPENAI.ORG": "org-request",
        "LITELLM.EXTRA_HEADERS": (
            '{"openai-organization": "extra-org", "openai-project": "project-request"}'
        ),
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")

    assert kwargs["api_key"] == "request-openai-key"
    assert kwargs["api_base"] == "https://openai.example/v1"
    assert kwargs["api_version"] == "2026-01-01"
    assert kwargs["organization"] == "org-request"
    assert kwargs["headers"]["OpenAI-Organization"] == "org-request"
    assert "openai-organization" not in kwargs["headers"]
    assert kwargs["headers"]["OpenAI-Project"] == "project-request"
    assert "openai-project" not in kwargs["headers"]


@pytest.mark.parametrize(("model", "mode"), (
    *((model, "sdk") for model in ("gpt-4o", "azure/gpt-4o", "deepinfra/model")),
    *((model, mode) for model, mode in product((
        "aiohttp_openai/gpt-4o", "openai_like/model", "openrouter/model", "deepseek/model", "groq/model",
        "opencode_go/deepseek-v4.1-flash", "gpt-5-pro", "azure/codex-mini", "azure/responses/custom-deployment",
        "openai/responses/gpt-4o", "chatgpt/gpt-5.2", "github/gpt-5-pro", "litellm_proxy/gpt-5-pro",
        "perplexity/openai/gpt-5.2", "perplexity/perplexity/glm-5.2",
    ), ("clean", "late"))),
))
async def test_openai_request_header_isolation(monkeypatch, model, mode):
    handler = LiteLLMAIHandler()
    if mode != "clean":
        monkeypatch.setattr(litellm, "headers", {"X-Another-Request": "secret"})
        monkeypatch.setenv("OPENAI_PROJECT_ID", "another-request-project")
    if mode == "late":
        with pytest.raises(ValueError, match="Refusing process-wide LiteLLM headers fallback"):
            await _call(handler, model)
        return
    if mode == "sdk":
        monkeypatch.setattr(litellm, "organization", "another-request-organization")

    kwargs = await _call(handler, model)
    if mode == "sdk":
        assert isinstance(kwargs["headers"]["OpenAI-Organization"], openai.Omit)
        assert isinstance(kwargs["headers"]["OpenAI-Project"], openai.Omit)
        assert "X-Another-Request" not in kwargs["headers"]
        assert litellm.organization == "another-request-organization"
        assert litellm.headers == {"X-Another-Request": "secret"}
    elif model == "openrouter/model":
        assert kwargs["headers"] == {
            "HTTP-Referer": "https://github.com/the-pr-agent/pr-agent",
            "X-OpenRouter-Title": "PR-Agent",
            "X-Title": "PR-Agent",
        }
    else:
        assert "headers" not in kwargs


async def test_custom_aiohttp_openai_provider_does_not_forward_omit_headers(monkeypatch):
    settings = _make_settings()
    settings.litellm.custom_llm_provider = "aiohttp_openai"
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)

    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")

    assert kwargs["custom_llm_provider"] == "aiohttp_openai"
    assert "headers" not in kwargs


@pytest.mark.parametrize("model", ("huggingface/model", "ollama/model", "lemonade/model"))
async def test_non_openai_request_does_not_inspect_responses_model_info(monkeypatch, model):
    get_model_info = MagicMock(side_effect=AssertionError("unexpected model-info lookup"))
    monkeypatch.setattr(litellm_handler, "_get_model_info_helper", get_model_info)

    await _call(LiteLLMAIHandler(), model)

    get_model_info.assert_not_called()


@pytest.mark.parametrize(("model", "setting", "value", "sdk_headers", "foreign_header"), (
    *((model, "experiment", "true", False, False) for model in ("gpt-4o", "cerebras/model")),
    *(("gpt-4o", "experiment", value, True, False) for value in ("1", "yes")),
    *((model, "experiment", "true", True, True) for model in (
        "text-completion-openai/gpt-3.5-turbo-instruct", "gpt-3.5-turbo-instruct",
        "ft:babbage-002:acme::abc", "ft:davinci-002:acme::abc",
    )),
    ("gpt-4o", "route_all", None, False, False), ("gpt-3.5-turbo-instruct", "route_all", None, True, False),
    ("azure/codex-mini-latest", None, None, True, False),
    ("gpt-5-pro", "deployment", "custom-deployment", True, True),
    ("custom-deployment", "deployment", "gpt-5-pro", False, False),
    ("custom-deployment", "deployment", "GPT-5-Pro", False, False),
    ("azure/openai/gpt-5-pro", None, None, False, False),
))
async def test_responses_routing_controls_sdk_headers(monkeypatch, model, setting, value, sdk_headers, foreign_header):
    if setting == "experiment":
        monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", value)
    elif setting == "route_all":
        monkeypatch.setattr(litellm, "route_all_chat_openai_to_responses", True)
    elif setting == "deployment":
        settings = _make_settings({"OPENAI.API_TYPE": "azure", "OPENAI.DEPLOYMENT_ID": value})
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    if foreign_header:
        monkeypatch.setattr(litellm, "headers", {"X-Another-Request": "secret"})
    kwargs = await _call(LiteLLMAIHandler(), model)
    if model == "azure/openai/gpt-5-pro":
        assert kwargs["model"] == "azure/gpt-5-pro"
    if setting == "deployment":
        assert kwargs["deployment_id"] == value
    if sdk_headers:
        assert isinstance(kwargs["headers"]["OpenAI-Organization"], openai.Omit)
        assert isinstance(kwargs["headers"]["OpenAI-Project"], openai.Omit)
        assert not foreign_header or "X-Another-Request" not in kwargs["headers"]
    else:
        assert "headers" not in kwargs


@pytest.mark.parametrize(("source", "error"), (
    ("explicit", None), ("environment", None),
    ("global", "Refusing process-wide LiteLLM organization fallback"),
    ("late_environment", "Refusing live organization environment fallback"),
))
async def test_openai_responses_request_organization_isolation(monkeypatch, source, error):
    owned, foreign = "request-organization", "another-request-organization"
    if source == "explicit":
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({"OPENAI.ORG": owned}))
        monkeypatch.setattr(litellm, "headers", {"X-Another-Request": "secret"})
    if source == "environment":
        monkeypatch.setenv("OPENAI_ORGANIZATION", owned)
    handler = LiteLLMAIHandler()
    if source == "global":
        monkeypatch.setattr(litellm, "organization", foreign)
    elif source != "explicit":
        monkeypatch.setenv("OPENAI_ORGANIZATION", foreign)
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        kwargs = await _call(handler, "gpt-5-pro")
        assert kwargs["organization"] == owned and kwargs["headers"] == {"OpenAI-Organization": owned}


@pytest.mark.parametrize(("reason", "finish_reason"), (
    (None, "stop"), ("max_output_tokens", "length"), ("content_filter", "content_filter"), ("reconnect", "stop"),
))
@pytest.mark.parametrize(("name", "effort", "version", "use_httpx2"), (
    ("gpt-4o", None, None, False), ("gpt-6.1-sol", "high", None, False), ("gpt-6-luna", "max", None, False),
    ("o3", "xhigh", None, False), ("o4-mini", "low", None, False), ("gpt-4o", None, "2025-04-01-preview", False),
    ("gpt-4o", None, "v1", False), ("gpt-6-luna", "max", None, True),
))
async def test_prepared_responses_matches_legacy(monkeypatch, reason, finish_reason, name, effort, version, use_httpx2):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    provider, origin = ("azure" if version else "openai"), "https://responses.invalid"
    model, endpoint = f"{provider}/responses/{name}", origin if version else f"{origin}/v1"
    settings = _make_settings({"OPENAI.KEY": "owned-key", "OPENAI.API_BASE": endpoint, "OPENAI.API_TYPE": provider,
                               "OPENAI.ORG": None if version else "owned-org", "OPENAI.API_VERSION": version})
    settings.config.reasoning_effort = effort
    settings.config.get = {"max_output_tokens": 8192, "seed": 71, "add_user_to_requests": True,
                           "no_temperature_models": [model] if effort else []}.get
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(handler, "_get_request_user_field", lambda: "x" * 90)
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign-key")
    sent = []
    path = "/openai" if version == "2025-04-01-preview" else "/openai/v1" if version else "/v1"
    query, auth = (f"?api-version={version}", "api-key") if version else ("", "authorization")

    async def send(request):
        assert str(request.url) == f"{origin}{path}/responses{query}"
        assert "Cookie" not in request.headers and "X-Foreign-Key" not in request.headers
        sent.append((json.loads(request.content), request.extensions["timeout"],
                     request.headers.get("authorization", request.headers[auth]),
                     request.headers.get("openai-organization")))
        library = native_http if isinstance(request, native_http.Request) else httpx
        if reason == "reconnect" and len(sent) % 2:
            raise library.ConnectError("synthetic first connection failed", request=request)
        payload = _sdk_responses_response(None, content=" partial ", output_tokens=2,
                                          reason=None if reason == "reconnect" else reason).json()
        return library.Response(200, json=payload)

    native_http = pytest.importorskip("httpx2") if use_httpx2 else httpx
    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda *_: httpx.MockTransport(send))
    async with _native_chat_logging_worker(monkeypatch):
        expected = await handler.chat_completion(model, "sys", "usr", temperature=0)
    result, usage = await complete_prepared_chat(
        plans[0], routes[0], base_url=endpoint, api_key="owned-key", api_version=version,
        extra_headers=None if version else {"OpenAI-Organization": "owned-org"},
        http_client_factory=lambda: native_http.AsyncClient(transport=native_http.MockTransport(send), **_FOREIGN),
    )
    assert sent == [sent[0]] * (4 if reason == "reconnect" else 2)
    assert sent[0][2:] == (("owned-key", None) if version else ("Bearer owned-key", "owned-org"))
    assert {k: sent[0][0][k] for k in ("user", "max_output_tokens")} == {"user": "x" * 64, "max_output_tokens": 8192}
    assert (sent[0][0].get("reasoning"), "temperature" in sent[0][0]) == (effort and {"effort": effort}, not effort)
    assert (result.text, result.finish_reason) == expected == (" partial ", finish_reason)
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (1, 2, 3)


async def test_openai_request_merges_explicit_extra_headers(monkeypatch):
    headers = {"openai-organization": "request-organization", "OPENAI-PROJECT": "request-project",
               "X-Request": "request-value"}
    settings = _make_settings({"LITELLM.EXTRA_HEADERS": json.dumps(headers)})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    kwargs = await _call(LiteLLMAIHandler(), "gpt-4o")
    expected = {"OpenAI-Organization": "request-organization", "OpenAI-Project": "request-project",
                "X-Request": "request-value"}
    assert {header: kwargs["headers"][header] for header in expected} == expected
    assert not {"openai-organization", "OPENAI-PROJECT"} & kwargs["headers"].keys()
    assert "extra_headers" not in kwargs


@pytest.mark.parametrize(("model", "snapshot"), (
    ("anthropic/claude-x", False), ("cohere/command-r", False), ("anthropic/claude-x", True),
))
async def test_non_openai_request_uses_only_snapshotted_headers(monkeypatch, model, snapshot):
    if snapshot:
        monkeypatch.setattr(litellm_handler, "get_settings",
                            lambda: _make_settings({"LITELLM.EXTRA_HEADERS": '{"X-Request": "request-value"}'}))
        handler = LiteLLMAIHandler()
    foreign_headers = {"Authorization": "Bearer another-request-token"}
    monkeypatch.setattr(litellm, "headers", foreign_headers)

    if snapshot:
        kwargs = await _call(handler, model)
        assert kwargs["headers"] == {"X-Request": "request-value"}
        assert litellm.headers == foreign_headers
    else:
        with pytest.raises(ValueError, match="Refusing process-wide LiteLLM headers fallback"):
            await _call(LiteLLMAIHandler(), model)


@pytest.mark.parametrize(("model", "key_source"), (
    ("openai_like/my-model", "settings"), ("custom_openai/my-model", "settings"),
    ("meta-llama/model", "settings"), ("meta-llama/model", "environment"),
))
async def test_openai_gateway_base_fallback_forwards_request_local_credentials(monkeypatch, model, key_source):
    overrides = {
        "OPENAI.API_BASE": "https://gateway.example/v1",
        "OPENAI.API_VERSION": "2026-01-01",
        "OPENAI.ORG": "openai-org",
    }
    if key_source == "settings":
        overrides["OPENAI.KEY"] = "gateway-key"
    else:
        monkeypatch.setenv("OPENAI_API_KEY", "gateway-key")
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["api_base"] == "https://gateway.example/v1"
    assert kwargs["api_key"] == "gateway-key"
    assert "api_version" not in kwargs
    assert "organization" not in kwargs


async def test_openai_gateway_base_does_not_redirect_native_provider_credentials(monkeypatch):
    overrides = {
        "OPENAI.KEY": "gateway-key",
        "OPENAI.API_BASE": "https://gateway.example/v1",
        "OPENAI.API_VERSION": "2026-01-01",
        "OPENAI.ORG": "openai-org",
        "ANTHROPIC.KEY": "anthropic-key",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), "anthropic/claude-x")

    assert "api_base" not in kwargs
    assert kwargs["api_key"] == "anthropic-key"
    assert "api_version" not in kwargs
    assert "organization" not in kwargs


@pytest.mark.parametrize(
    ("model", "overrides", "expected_params"),
    (
        (
            "bedrock/anthropic.claude-v2",
            {
                "aws.AWS_ACCESS_KEY_ID": "request-access-key",
                "aws.AWS_SECRET_ACCESS_KEY": "request-secret-key",
                "aws.AWS_REGION_NAME": "us-east-1",
            },
            {
                "aws_access_key_id": "request-access-key",
                "aws_secret_access_key": "request-secret-key",
                "aws_region_name": "us-east-1",
            },
        ),
        (
            "vertex_ai/gemini-2.5-pro",
            {
                "VERTEXAI.VERTEX_PROJECT": "request-project",
                "VERTEXAI.VERTEX_LOCATION": "us-central1",
            },
            {
                "vertex_project": "request-project",
                "vertex_location": "us-central1",
            },
        ),
    ),
)
async def test_openai_gateway_base_does_not_redirect_native_provider_context(
    monkeypatch,
    model,
    overrides,
    expected_params,
):
    overrides = {**overrides, "OPENAI.API_BASE": "https://gateway.example/v1"}
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert "api_base" not in kwargs
    assert expected_params.items() <= kwargs.items()


@pytest.mark.parametrize(("model", "api_base"), (
    ("together_ai/model", "https://gateway.example/v1"),
    ("openrouter/mistralai/devstral-small", "https://openrouter.ai/api/v1"),
    ("xiaomi_mimo/mimo-v2-flash", "https://gateway.example/v1"),
))
async def test_openai_gateway_credentials_reach_compatible_provider(monkeypatch, model, api_base):
    monkeypatch.setattr(litellm_handler, "get_settings",
                        lambda: _make_settings({"OPENAI.KEY": "gateway-key", "OPENAI.API_BASE": api_base}))
    kwargs = await _call(LiteLLMAIHandler(), model)
    assert kwargs["api_key"] == "gateway-key"
    assert kwargs["api_base"] == api_base


async def test_json_provider_environment_base_is_request_local(monkeypatch):
    monkeypatch.setenv("PUBLICAI_API_BASE", "https://request.example/v1")
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"OPENAI.API_BASE": "https://gateway.example/v1"}),
    )
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("PUBLICAI_API_BASE", "https://another-request.example/v1")

    kwargs = await _call(handler, "publicai/model")

    assert kwargs["api_base"] == "https://request.example/v1"


async def test_opencode_go_key_is_not_replaced_by_openai_guard(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "native-opencode-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")

    kwargs = await _call(LiteLLMAIHandler(), "opencode_go/deepseek-v4.1-flash")

    assert kwargs["api_key"] == "native-opencode-key"


@pytest.mark.parametrize("source", ("native_environment", "configured", "ambient_openai"))
async def test_native_compatible_provider_key_ignores_openai_gateway(monkeypatch, source):
    overrides = {"OPENAI.API_BASE": "https://gateway.example/v1"}
    if source == "ambient_openai":
        monkeypatch.setenv("OPENAI_API_KEY", "native-openai-key")
    else:
        overrides["OPENAI.KEY"] = "gateway-key"
    key = "configured-deepseek-key" if source == "configured" else "native-deepseek-key"
    if source == "configured":
        overrides["DEEPSEEK.KEY"] = key
    else:
        monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), "deepseek/deepseek-chat")
    assert kwargs["api_key"] == key
    assert "api_base" not in kwargs


@pytest.mark.parametrize(("api_base", "key_source"), ((None, "settings"), ("", "settings"),
                                                    (None, "env"), (None, "missing")))
async def test_openrouter_uses_only_native_credentials_and_endpoint(monkeypatch, api_base, key_source):
    overrides = {"OPENAI.API_BASE": "https://gateway.example/v1"}
    if key_source == "env":
        monkeypatch.setenv("OPENROUTER_API_KEY", "router-key")
    elif key_source == "settings":
        overrides.update({"OPENROUTER.KEY": "router-key", "OPENROUTER.API_BASE": api_base})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), "openrouter/model")
    if key_source == "missing":
        assert "api_base" not in kwargs
    else:
        assert (kwargs["api_key"], kwargs["api_base"]) == ("router-key", "https://openrouter.ai/api/v1")


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("floor", "finish", "status", "error_type", "waits", "sends", "stream"), (
    *((*row, None) for row in (
        (False, None, None, None, [], 1), (True, "length", None, None, [], 1),
        (False, "stop", 400, openai.BadRequestError, [], 1), (False, "stop", 422, openai.BadRequestError, [], 1),
        (False, "stop", 401, openai.AuthenticationError, [], 1), (False, "stop", 403, openai.APIStatusError, [0], 2),
        (False, "stop", 408, openai.APITimeoutError, [0], 2), (False, "stop", 504, openai.APITimeoutError, [0], 2),
        (False, "stop", 429, openai.RateLimitError, [7, 7], 3), (False, "stop", 500, openai.APIStatusError, [7, 7], 3),
        (False, "stop", (200, 429), openai.RateLimitError, [0.5, 0.5], 3),
        (False, "stop", (200, 503), openai.APIError, [0], 2),
        (False, "stop", httpx.ConnectError, openai.APIConnectionError, [0.5, 0.5], 6),
        (False, "stop", httpx.ReadError, openai.APIConnectionError, [0.5, 0.5], 3),
    )),
    (False, "stop", None, None, [], 1, "usage"), (True, "max_tokens", None, None, [], 1, "cumulative"),
    (True, None, None, None, [], 1, "usage"), (True, "stop", None, None, [], 1, httpx.ReadError),
    *((True, reason, None, InterruptedStreamError, [0], 2, mode) for reason, mode in (
        (None, "eof"), (None, "in-band"), (None, "string-error"), (None, httpx.ReadError),
        (None, httpx.DecodingError), ("stop", httpx.ReadTimeout),
    )),
    (True, "stop", None, openai.BadRequestError, [], 1, "json"),
    (True, "stop", 429, openai.RateLimitError, [7, 7], 3, "usage"),
    (True, None, None, asyncio.CancelledError, [], 1, "cancel"),
))
async def test_prepared_native_openrouter_wire_and_reported_cost(
    monkeypatch, caplog, floor, finish, status, error_type, waits, sends, stream,
):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openrouter")

    model = "google/gemini-2.5-pro:floor" if floor else "openrouter/auto"
    endpoint = "https://openrouter-fixture.invalid/api/v1"
    settings = _make_settings({
        "OPENROUTER.KEY": "owned-key", "OPENROUTER.API_BASE": endpoint, "config.output_run_cost": floor,
        "LITELLM.EXTRA_HEADERS": '{"http-referer":"https://owned.invalid","X-Title":"Legacy",'
                               '"x-openrouter-title":"Owned","X-Owned":"captured"}',
        "openrouter": {"provider_only": ["google"], "reasoning_max_tokens": 2048, "max_tokens": 8192} if floor else {},
    })
    settings.litellm.custom_llm_provider = "openrouter" if floor else ""
    settings.config.get = {"num_retries": 2, "add_user_to_requests": floor}.get
    for module in (litellm_handler, litellm_helpers, agent_ai_handler):
        monkeypatch.setattr(module, "get_settings", lambda **kwargs: settings)
    monkeypatch.setattr(litellm_handler, "fetch_model_context", AsyncMock(return_value=None))
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(handler, "_get_request_user_field", lambda: "synthetic-router-user")
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    handler.streaming_required_models = [model if floor else "openrouter/openrouter/auto"] if stream else []
    dispatch = AsyncMock(wraps=handler._acompletion)
    monkeypatch.setattr(handler, "_acompletion", dispatch)
    captured, closed = [], []
    reading, disconnected = asyncio.Event(), asyncio.Event()
    candidate = False

    class SSE(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b": OPENROUTER PROCESSING\n\n"
            cumulative = stream == "cumulative"
            yield _sdk_chat_event({"role": "assistant", "content": "  owned\n", "reasoning": "hidden thought"},
                                  counts=(1, 1, 2) if cumulative else None, cost=0.001 if cumulative else None)
            if stream == "cancel":
                reading.set()
                await asyncio.Future()
            if stream in ("in-band", "string-error"):
                error = "upstream private detail"
                if stream == "in-band":
                    error = {"code": 429, "message": error, "metadata": {}}
                yield f"data: {json.dumps({'error': error})}\n\n".encode()
            if stream in ("eof", "in-band", "string-error"):
                return
            yield _sdk_chat_event({"content": "answer é  "}, finish if cumulative else None)
            if finish and not cumulative:
                yield _sdk_chat_event({}, finish)
            yield _sdk_chat_event(counts=(10, 2, 12), cost=0.0042)
            if isinstance(stream, type):
                raise stream("upstream private detail", request=captured[-1])
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            closed.append(self)
            disconnected.set()

    http_status, error_code = status if isinstance(status, tuple) else (status, status)

    def send(request):
        captured.append(request)
        if (candidate or stream) and status:
            if isinstance(status, type):
                raise status("upstream private detail", request=request)
            return httpx.Response(http_status, headers={"Retry-After": "7", "X-Private": "private header"},
                                  json={"error": {"code": error_code, "message": "upstream private detail"}})
        if stream and stream != "json":
            media_type = "Text/Event-Stream" if not floor else "text/event-stream"
            return httpx.Response(200, headers={"Content-Type": media_type}, stream=SSE())
        payload = _sdk_chat_response(request, model=model, content="  owned answer  ", finish_reason=finish).json()
        payload["choices"][0]["message"]["reasoning"] = "hidden thought"
        payload["usage"].update(prompt_tokens=10, completion_tokens=2, total_tokens=12, cost=0.0042)
        return httpx.Response(200, json={key: value for key, value in payload.items() if not floor or key != "id"})

    transport = httpx.MockTransport(send)
    run = init_run_details()
    wait = AsyncMock()
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **kwargs: lambda state: 0.5)

    async def invoke(completion, expected_error):
        match = "OpenRouter|Connection|timed out" if candidate and stream != "cancel" else None
        with pytest.raises(expected_error, match=match) if expected_error else nullcontext() as failure:
            if stream != "cancel":
                return await completion, None
            task = asyncio.create_task(completion)
            try:
                await asyncio.wait_for(reading.wait(), 5)
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    await asyncio.wait_for(disconnected.wait(), 5)
                    raise
        return None, failure

    with monkeypatch.context() as legacy:
        legacy.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: transport)
        legacy.setattr(handler._chat_completion_with_retry.retry, "sleep", wait)
        expected = MidStreamFallbackError if error_type is InterruptedStreamError else error_type
        result, baseline_error = await invoke(
            handler.chat_completion(model, "synthetic-system", "synthetic-prompt"), expected if stream else None,
        )
    baseline_sends = len(captured)
    assert baseline_sends == (sends if stream else 1)
    assert [call.args[0] for call in wait.await_args_list] == (waits if stream else [])
    if baseline_error and error_type is InterruptedStreamError:
        assert baseline_error.value.status_code == (408 if stream is httpx.ReadTimeout else 429 if stream == "in-band"
                                                   else 500)
    wait.reset_mock()
    reading.clear()
    disconnected.clear()
    candidate = True
    for field in ("API_KEY", "API_BASE", "APP_URL", "APP_TITLE", "HTTP_REFERER", "X_OPEN_ROUTER_TITLE",
                  "X_OPEN_ROUTER_CATEGORIES", "SESSION_ID", "DEBUG"):
        monkeypatch.setenv(f"OPENROUTER_{field}", "foreign")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    args = dispatch.await_args_list[0].kwargs
    clients = [httpx.AsyncClient(transport=transport, auth=("foreign", "foreign")) for _ in range(len(waits) + 1)]
    client_factory = iter(clients).__next__

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        return await complete_prepared_chat(
            plans[0], routes[0], base_url=args["api_base"], api_key=args["api_key"], extra_headers=args["headers"],
            http_client_factory=client_factory,
        )

    monkeypatch.setattr(attempt.retry, "sleep", wait)
    graph = AsyncMock(wraps=agent_ai_handler.run_agent_attempt)
    monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", graph)
    caplog.clear()
    with caplog.at_level("DEBUG"):
        response, error = await invoke(attempt(), error_type)
    assert [call.args[0] for call in wait.await_args_list] == waits
    if error and error_type is not asyncio.CancelledError:
        code = baseline_error.value.status_code if baseline_error else 500 if isinstance(status, type) else error_code
        assert error.value.status_code == code
        assert error.value.body is None and not error.value.request.content
        assert set(getattr(error.value, "response", httpx.Response(200)).headers) <= {"retry-after"}
        assert "upstream private detail" not in repr(error.value.__cause__)
    elif not error:
        output, usage = response
        expected = ("  owned\nanswer é  " if stream else "  owned answer  ",
                    "length" if stream and finish == "max_tokens" else finish or "stop")
        assert (output.text, output.finish_reason) == result == expected
        if stream:
            assert usage["input_token_details"] == {"cache_read": 1}
            assert usage["output_token_details"] == {"reasoning": 1}
        assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (
            run.prompt_tokens, run.completion_tokens, run.total_tokens,
        ) == (10, 2, 12)
        assert run.total_cost_usd == (Decimal("0.0042") if floor else Decimal(0))
        assert output.cost_usd == (run.total_cost_usd if floor else None)
    assert graph.await_count == len(clients)
    assert all(client.is_closed for client in clients)
    assert len(closed) == (2 * sends if stream and stream != "json" and not status else 0)
    assert not any(value in caplog.text for value in ("owned-key", "owned answer", "hidden thought", "synthetic-prompt",
                                                       "upstream private detail", "private header"))
    before, after = captured[0], captured[baseline_sends]
    assert (len(captured), before.method, after.method) == (baseline_sends + sends, "POST", "POST")
    assert str(before.url) == str(after.url) == f"{endpoint}/chat/completions"
    assert json.loads(before.content) == json.loads(after.content)
    assert json.loads(after.content).get("user") == ("synthetic-router-user" if floor else None)
    assert before.extensions["timeout"] == after.extensions["timeout"]
    assert after.headers["authorization"] == "Bearer owned-key"
    for name in ("authorization", "http-referer", "x-openrouter-title", "x-title", "x-owned",
                 "x-openrouter-categories", "x-session-id", "traceparent", *(("accept",) if stream else ())):
        assert after.headers.get_list(name) == before.headers.get_list(name)


@pytest.mark.parametrize("model", ("anthropic/claude-x", "openai_like/model", "openrouter/model"))
async def test_azure_endpoint_is_not_used_for_non_azure_fallback(monkeypatch, model):
    overrides = {
        "OPENAI.API_TYPE": "azure",
        "OPENAI.KEY": "azure-key",
        "OPENAI.API_BASE": "https://azure.example/v1",
        "OPENAI.DEPLOYMENT_ID": "azure-deployment",
        "ANTHROPIC.KEY": "anthropic-key",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert "api_base" not in kwargs
    assert "deployment_id" not in kwargs
    if model.startswith("anthropic/"):
        assert kwargs["api_key"] == "anthropic-key"
    else:
        assert "api_key" not in kwargs


@pytest.mark.parametrize(("model", "deployment_id"), (
    ("gpt-4o", "fallback-deployment"), ("openai/gpt-4o", "fallback-deployment"), ("gpt-4o", ""),
))
async def test_deployment_id_follows_the_current_fallback_attempt(monkeypatch, model, deployment_id):
    overrides = {"OPENAI.API_TYPE": "azure", "OPENAI.DEPLOYMENT_ID": "primary-deployment"}
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()
    overrides["OPENAI.DEPLOYMENT_ID"] = deployment_id

    kwargs = await _call(handler, model)
    assert kwargs["model"] == "azure/gpt-4o"
    if deployment_id:
        assert kwargs["deployment_id"] == deployment_id
    else:
        assert "deployment_id" not in kwargs


async def test_azure_deployment_id_is_not_used_for_non_azure_probe(monkeypatch):
    overrides = {
        "OPENAI.API_TYPE": "azure",
        "OPENAI.DEPLOYMENT_ID": "azure-deployment",
        "ANTHROPIC.KEY": "anthropic-key",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()
    completion = AsyncMock(return_value=_mock_response())

    await handler.probe_completion("anthropic/claude-x", _completion=completion)

    assert completion.call_args.kwargs["model"] == "anthropic/claude-x"
    assert "deployment_id" not in completion.call_args.kwargs


@pytest.mark.parametrize(("setting_path", "model", "expected_key"), (
    ("ANTHROPIC.KEY", "anthropic/claude-sonnet-4-5", "anthropic-key"),
    ("COHERE.KEY", "cohere/command-r", "cohere-key"),
    ("COMPACTIFAI.KEY", "compactifai/glm-5-3", "compactifai-key"),
    ("COMPACTIFAI.KEY", "compactifai/glm-5-2", "compactifai-key"),
    ("COMPACTIFAI.KEY", "compactifai/quasar-438b", "compactifai-key"),
    ("GROQ.KEY", "groq/llama-3.3-70b-versatile", "groq-key"),
    ("SAMBANOVA.KEY", "sambanova/Meta-Llama-3.3-70B-Instruct", "sambanova-key"),
    ("REPLICATE.KEY", "replicate/meta/model", "replicate-key"),
    ("XAI.KEY", "xai/grok-4", "xai-key"),
    ("GOOGLE_AI_STUDIO.GEMINI_API_KEY", "gemini/gemini-2.5-pro", "gemini-key"),
    ("DEEPSEEK.KEY", "deepseek/deepseek-chat", "deepseek-key"),
    ("ZAI.KEY", "zai/glm-4.5", "zai-key"),
    ("DASHSCOPE.KEY", "dashscope/qwen3.8-max", "dashscope-key"),
    ("XIAOMI_MIMO.KEY", "xiaomi_mimo/mimo-v2-flash", "xiaomi-key"),
    ("OPENCODE_GO.KEY", "opencode_go/deepseek-v4.1-flash", "opencode-go-key"),
    ("DEEPINFRA.KEY", "deepinfra/meta-llama/model", "deepinfra-key"),
    ("MISTRAL.KEY", "mistral/mistral-large-latest", "mistral-key"),
    ("CODESTRAL.KEY", "codestral/codestral-latest", "codestral-key"),
))
@pytest.mark.asyncio
async def test_provider_key_is_forwarded_only_for_matching_model(monkeypatch, setting_path, model, expected_key):
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({setting_path: expected_key}),
    )
    handler = LiteLLMAIHandler()

    matching_kwargs = await _call(handler, model)
    openai_kwargs = await _call(handler, "gpt-4o")

    assert matching_kwargs["api_key"] == expected_key
    assert openai_kwargs["api_key"] == DUMMY_LITELLM_API_KEY


async def test_compactifai_configured_key_overrides_native_environment(monkeypatch):
    monkeypatch.setenv("COMPACTIFAI_API_KEY", "native-compactifai-key")
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"COMPACTIFAI.KEY": "configured-compactifai-key"}),
    )

    kwargs = await _call(LiteLLMAIHandler(), "compactifai/glm-5-3")

    assert kwargs["api_key"] == "configured-compactifai-key"
    assert os.environ["COMPACTIFAI_API_KEY"] == "native-compactifai-key"


async def test_provider_specific_endpoints_do_not_cross_models(monkeypatch):
    overrides = {
        "MOONSHOT.KEY": "moonshot-key",
        "MOONSHOT.API_BASE": "https://api.moonshot.cn/v1",
        "OLLAMA.API_KEY": "ollama-key",
        "OLLAMA.API_BASE": "http://ollama-a:11434",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()

    moonshot_kwargs = await _call(handler, "moonshot/kimi-k3")
    ollama_kwargs = await _call(handler, "ollama/llama3")

    assert moonshot_kwargs["api_key"] == "moonshot-key"
    assert moonshot_kwargs["api_base"] == "https://api.moonshot.cn/v1"
    assert ollama_kwargs["api_key"] == "ollama-key"
    assert ollama_kwargs["api_base"] == "http://ollama-a:11434"


async def test_sequential_handlers_keep_request_credentials_isolated(monkeypatch):
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"MOONSHOT.KEY": "tenant-a", "MOONSHOT.API_BASE": "https://a.example/v1"}),
    )
    tenant_a = LiteLLMAIHandler()
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"MOONSHOT.KEY": "tenant-b", "MOONSHOT.API_BASE": "https://b.example/v1"}),
    )
    tenant_b = LiteLLMAIHandler()

    tenant_a_kwargs = await _call(tenant_a, "moonshot/kimi-k3")
    tenant_b_kwargs = await _call(tenant_b, "moonshot/kimi-k3")

    assert (tenant_a_kwargs["api_key"], tenant_a_kwargs["api_base"]) == ("tenant-a", "https://a.example/v1")
    assert (tenant_b_kwargs["api_key"], tenant_b_kwargs["api_base"]) == ("tenant-b", "https://b.example/v1")


async def test_concurrent_handlers_keep_request_credentials_isolated(monkeypatch):
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"OPENROUTER.KEY": "tenant-a", "OPENROUTER.API_BASE": "https://a.example/v1"}),
    )
    tenant_a = LiteLLMAIHandler()
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"OPENROUTER.KEY": "tenant-b", "OPENROUTER.API_BASE": "https://b.example/v1"}),
    )
    tenant_b = LiteLLMAIHandler()
    calls = []

    async def capture_call(**kwargs):
        await asyncio.sleep(0)
        calls.append(kwargs)
        return _mock_response()

    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", side_effect=capture_call):
        await asyncio.gather(
            tenant_a.chat_completion(model="openrouter/openai/gpt-4o", system="sys", user="usr"),
            tenant_b.chat_completion(model="openrouter/openai/gpt-4o", system="sys", user="usr"),
        )

    credentials = {(call["api_key"], call["api_base"]) for call in calls}
    assert credentials == {("tenant-a", "https://a.example/v1"), ("tenant-b", "https://b.example/v1")}


async def test_vertex_routing_is_request_local(monkeypatch):
    overrides = {
        "VERTEXAI.VERTEX_PROJECT": "request-project",
        "VERTEXAI.VERTEX_LOCATION": "asia-east1",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    monkeypatch.setattr(litellm, "api_key", "another-request-key")

    kwargs = await _call(LiteLLMAIHandler(), "vertex_ai/gemini-2.5-pro")

    assert kwargs["vertex_project"] == "request-project"
    assert kwargs["vertex_location"] == "asia-east1"
    assert "api_key" not in kwargs


@pytest.mark.parametrize(("model", "setting_path", "expected_key"), (
    ("anthropic_text/claude-2", "ANTHROPIC.KEY", "anthropic-key"),
    ("azure_text/gpt-35-turbo-instruct", "OPENAI.KEY", "azure-key"),
    ("ollama_chat/llama3", "OLLAMA.API_KEY", "ollama-key"),
    ("text-completion-openai/gpt-3.5-turbo-instruct", "OPENAI.KEY", "openai-key"),
    ("vertex_ai_beta/gemini-2.5-pro", "VERTEXAI.VERTEX_PROJECT", "vertex-project"),
))
@pytest.mark.asyncio
async def test_provider_alias_uses_canonical_request_settings(monkeypatch, model, setting_path, expected_key):
    overrides = {setting_path: expected_key}
    if model.startswith("azure_text/"):
        overrides["OPENAI.API_TYPE"] = "azure"
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), model)

    parameter = "vertex_project" if setting_path == "VERTEXAI.VERTEX_PROJECT" else "api_key"
    assert kwargs[parameter] == expected_key


async def test_explicit_azure_model_uses_native_key_outside_azure_mode(monkeypatch):
    monkeypatch.setenv("AZURE_API_KEY", "native-azure-key")
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({"OPENAI.KEY": "openai-key"}),
    )

    kwargs = await _call(LiteLLMAIHandler(), "azure/gpt-4o")

    assert kwargs["api_key"] == "native-azure-key"


async def test_bare_model_provider_alias_uses_canonical_request_settings(monkeypatch):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({"ANTHROPIC.KEY": "anthropic-key"}))
    monkeypatch.setattr(litellm, "get_llm_provider", lambda model: (model, "anthropic_text", None, None))

    kwargs = await _call(LiteLLMAIHandler(), "claude-2")

    assert kwargs["api_key"] == "anthropic-key"


async def test_bare_model_provider_resolution_is_cached_per_handler(monkeypatch):
    resolve_provider = MagicMock(return_value=("gpt-4o", "openai", None, None))
    monkeypatch.setattr(litellm, "get_llm_provider", resolve_provider)
    # Isolate the temperature metadata probe (see the shadowing test above).
    monkeypatch.setattr(
        litellm,
        "get_supported_openai_params",
        lambda model, custom_llm_provider=None: ["temperature"],
    )
    handler = LiteLLMAIHandler()

    await _call(handler, "gpt-4o")
    await _call(handler, "gpt-4o")

    resolve_provider.assert_called_once_with(model="gpt-4o")


async def test_bare_model_provider_resolution_only_falls_back_for_bad_requests(monkeypatch):
    bad_request = litellm.BadRequestError(
        message="provider not found",
        model="custom-model",
        llm_provider="",
    )
    resolve_provider = MagicMock(side_effect=bad_request)
    monkeypatch.setattr(litellm, "get_llm_provider", resolve_provider)

    kwargs = await _call(LiteLLMAIHandler(), "custom-model")

    assert kwargs["api_key"] == DUMMY_LITELLM_API_KEY

    resolve_provider.side_effect = RuntimeError("provider resolution failed")
    with pytest.raises(RuntimeError, match="provider resolution failed"):
        await _call(LiteLLMAIHandler(), "another-custom-model")


@pytest.mark.parametrize("probe", (False, True))
async def test_azure_ad_token_and_endpoint_are_request_local(monkeypatch, probe):
    overrides = {"AZURE_AD.CLIENT_ID": "client-id", "AZURE_AD.API_BASE": "https://azure.example",
                 "OPENAI.DEPLOYMENT_ID": "azure-deployment"}
    overrides.update({} if probe else {"OPENAI.API_VERSION": "2026-01-01"})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    credential = object()
    tokens = ["probe-token"] if probe else ["azure-ad-token-1", "azure-ad-token-2"]
    get_token = MagicMock(side_effect=tokens)
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", lambda settings: credential)
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_token", get_token)
    handler = LiteLLMAIHandler()
    if probe:
        completion = AsyncMock(return_value=_mock_response())
        await handler.probe_completion("gpt-4o", _completion=completion)
        completion.assert_awaited_once()
        calls = [completion.call_args.kwargs]
    else:
        calls = [await _call(handler, "gpt-4o") for _ in tokens]
        assert calls[0]["api_version"] == "2026-01-01"
    first = calls[0]
    assert (first["model"], first["api_base"]) == ("azure/gpt-4o", "https://azure.example")
    assert first["deployment_id"] == "azure-deployment"
    assert [kwargs["azure_ad_token"] for kwargs in calls] == tokens
    assert [call.args for call in get_token.call_args_list] == [(credential,)] * len(tokens)


def test_azure_ad_token_requires_request_local_credential():
    with pytest.raises(ValueError, match="credential is required"):
        litellm_handler._get_azure_ad_token(None)


def test_azure_ad_token_error_redacts_provider_details(monkeypatch):
    credential = MagicMock()
    credential.get_token.side_effect = RuntimeError("provider-secret")
    logger = MagicMock()
    monkeypatch.setattr(litellm_helpers, "get_logger", lambda: logger)

    with pytest.raises(RuntimeError, match="provider-secret"):
        litellm_helpers._get_azure_ad_token(credential)

    logger.error.assert_called_once_with("Failed to get Azure AD token: RuntimeError")
    assert "provider-secret" not in logger.error.call_args.args[0]


def test_azure_ad_credential_creation_failure_is_logged(monkeypatch):
    settings = _make_settings({"AZURE_AD.CLIENT_ID": "client-id"})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    logger = MagicMock()
    monkeypatch.setattr(litellm_handler, "get_logger", lambda: logger)
    secret = "azure-client-secret"

    def fail_to_create_credential(settings):
        raise RuntimeError(f"credential setup failed with {secret}")

    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", fail_to_create_credential)

    with pytest.raises(RuntimeError, match="credential setup failed"):
        LiteLLMAIHandler()

    logger.error.assert_called_once_with("Failed to create Azure AD credential: RuntimeError")
    assert secret not in logger.error.call_args.args[0]


async def test_azure_ad_refresh_failure_is_not_retried(monkeypatch):
    overrides = {
        "AZURE_AD.CLIENT_ID": "client-id",
        "AZURE_AD.API_BASE": "https://azure.example",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    credential = object()
    get_token = MagicMock(side_effect=RuntimeError("refresh failed"))
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", lambda settings: credential)
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_token", get_token)

    async def run_inline(function, *args):
        return function(*args)

    monkeypatch.setattr(litellm_handler.asyncio, "to_thread", run_inline)
    completion = AsyncMock()
    handler = LiteLLMAIHandler()

    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", completion):
        with pytest.raises(RuntimeError, match="refresh failed"):
            await handler.chat_completion(model="gpt-4o", system="sys", user="usr")

    assert get_token.call_count == 1
    completion.assert_not_awaited()


async def test_azure_ad_preserves_native_non_azure_provider_routing(monkeypatch):
    overrides = {
        "AZURE_AD.CLIENT_ID": "client-id",
        "AZURE_AD.API_BASE": "https://azure.example",
        "OPENAI.API_BASE": "https://gateway.example/v1",
        "DEEPSEEK.KEY": "deepseek-key",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", lambda settings: object())

    kwargs = await _call(LiteLLMAIHandler(), "deepseek/deepseek-chat")

    assert kwargs["api_key"] == "deepseek-key"
    assert "api_base" not in kwargs


async def test_azure_mode_preserves_explicit_non_openai_provider(monkeypatch):
    overrides = {
        "OPENAI.API_TYPE": "azure",
        "OPENAI.KEY": "azure-key",
        "ANTHROPIC.KEY": "anthropic-key",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))

    kwargs = await _call(LiteLLMAIHandler(), "anthropic/claude-sonnet-4-5")

    assert kwargs["model"] == "anthropic/claude-sonnet-4-5"
    assert kwargs["api_key"] == "anthropic-key"


@pytest.mark.parametrize(("model", "expected_model"), (
    ("text-completion-openai/gpt-3.5-turbo-instruct", "azure_text/gpt-3.5-turbo-instruct"),
    ("azure_text/gpt-3.5-turbo-instruct", "azure_text/gpt-3.5-turbo-instruct"),
    ("aiohttp_openai/gpt-4o", "azure/gpt-4o"),
))
async def test_azure_mode_routes_openai_aliases_to_azure(monkeypatch, model, expected_model):
    monkeypatch.setattr(
        litellm_handler,
        "get_settings",
        lambda: _make_settings({
            "OPENAI.API_TYPE": "azure",
            "OPENAI.KEY": "azure-key",
            "OPENAI.API_BASE": "https://azure.example",
            "OPENAI.API_VERSION": "2026-01-01",
        }),
    )

    kwargs = await _call(LiteLLMAIHandler(), model)

    assert kwargs["model"] == expected_model
    assert kwargs["api_key"] == "azure-key"
    assert kwargs["api_base"] == "https://azure.example"
    assert kwargs["api_version"] == "2026-01-01"


@pytest.mark.parametrize(("prefix", "azure_mode", "probe"), (
    ("text-completion-openai", True, False), ("azure_text", True, False), ("azure_text", False, False),
    ("text-completion-openai", True, True), ("azure_text", True, True),
))
async def test_azure_text_routes_to_deployment_id(monkeypatch, prefix, azure_mode, probe):
    overrides = {
        "OPENAI.API_BASE": "https://azure.example", "OPENAI.API_VERSION": "2026-01-01",
        "OPENAI.DEPLOYMENT_ID": "azure-text-deployment",
    }
    if azure_mode:
        overrides.update({"OPENAI.API_TYPE": "azure", "OPENAI.KEY": "azure-key"})
    else:
        monkeypatch.setenv("AZURE_API_KEY", "azure-key")
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()
    model = f"{prefix}/gpt-3.5-turbo-instruct"
    if probe:
        completion = AsyncMock(return_value=_mock_response())
        await handler.probe_completion(model, _completion=completion)
        kwargs = completion.call_args.kwargs
    else:
        kwargs = await _call(handler, model)

    assert kwargs["model"] == "azure_text/azure-text-deployment"
    assert "deployment_id" not in kwargs
    assert (kwargs["api_key"], kwargs["api_base"]) == ("azure-key", "https://azure.example")
    assert kwargs["api_version"] == "2026-01-01"


@pytest.mark.parametrize("retry", (False, True))
async def test_deployment_id_is_snapshotted_per_request(monkeypatch, retry):
    monkeypatch.setenv("AZURE_API_KEY", "azure-key")
    overrides = {
        "OPENAI.API_BASE": "https://azure.example",
        "OPENAI.API_VERSION": "2026-01-01",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    handler = LiteLLMAIHandler()
    deployment_reads = 0

    def changing_deployment_id(self):
        nonlocal deployment_reads
        deployment_reads += 1
        return f"deployment-{deployment_reads}"

    monkeypatch.setattr(LiteLLMAIHandler, "deployment_id", property(changing_deployment_id))

    model = "azure_text/gpt-3.5-turbo-instruct"
    if retry:
        completion = AsyncMock(side_effect=[
            openai.APIError("retry", request=httpx.Request("POST", "https://azure.example"), body=None),
            _mock_response(),
        ])

        with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion", completion):
            await handler.chat_completion(model=model, system="sys", user="usr")

        assert [call.kwargs["model"] for call in completion.await_args_list] == [
            "azure_text/deployment-1", "azure_text/deployment-1",
        ]
        assert deployment_reads == 1
    else:
        chat_kwargs = await _call(handler, model)
        completion = AsyncMock(return_value=_mock_response())
        await handler.probe_completion(model, _completion=completion)

        assert chat_kwargs["model"] == "azure_text/deployment-1"
        assert completion.call_args.kwargs["model"] == "azure_text/deployment-2"
        assert deployment_reads == 2


@pytest.mark.parametrize("model", ("gpt-5_thinking", "openai/gpt-5_thinking"))
async def test_health_probe_normalizes_gpt5_thinking_model(monkeypatch, model):
    monkeypatch.setattr(litellm_handler, "get_settings", _make_settings)
    completion = AsyncMock(return_value=_mock_response())

    await LiteLLMAIHandler().probe_completion(model, _completion=completion)

    assert completion.call_args.kwargs["model"] == "openai/gpt-5"


@pytest.mark.parametrize("initial_base", (None, "https://handler.example/v1"))
async def test_image_wait_preserves_native_endpoint_isolation(monkeypatch, initial_base):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings({"GROQ.KEY": "handler-key"}))
    if initial_base:
        monkeypatch.setenv("GROQ_API_BASE", initial_base)
    async def image_wait(*args, **kwargs):
        monkeypatch.setenv("GROQ_API_BASE", "https://another-handler.example/v1")
        return 200

    # Run real LiteLLM dispatch/authentication; intercept only image I/O and HTTP transport.
    monkeypatch.setattr("pr_agent.algo.url_safety.with_safe_redirects", image_wait)
    captured = _intercept_native_send(monkeypatch)
    handler = LiteLLMAIHandler()
    async with _native_chat_logging_worker(monkeypatch):
        if initial_base:
            with pytest.raises(_TransportReached):
                await handler.chat_completion(
                    model="groq/llama-3.3-70b-versatile", system="sys", user="usr",
                    img_path="https://image.example/test.png",
                )
            assert len(captured) == 1
            assert str(captured[0].url) == f"{initial_base}/chat/completions"
            assert captured[0].headers["authorization"] == "Bearer handler-key"
            assert json.loads(captured[0].content)["messages"][1]["content"][1] == {
                "type": "image_url", "image_url": {"url": "https://image.example/test.png"},
            }
        else:
            with pytest.raises(ValueError, match="Refusing live api_base environment fallback for provider groq"):
                await handler.chat_completion(
                    model="groq/llama-3.3-70b-versatile", system="sys", user="usr",
                    img_path="https://image.example/test.png",
                )
            assert not captured


async def test_azure_ad_token_is_not_resolved_for_explicit_non_azure_provider(monkeypatch):
    overrides = {
        "AZURE_AD.CLIENT_ID": "client-id",
        "ANTHROPIC.KEY": "anthropic-key",
    }
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    credential = object()
    get_token = MagicMock(side_effect=RuntimeError("Azure AD unavailable"))
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_credential", lambda settings: credential)
    monkeypatch.setattr(litellm_handler, "_get_azure_ad_token", get_token)

    kwargs = await _call(LiteLLMAIHandler(), "anthropic/claude-sonnet-4-5")

    assert kwargs["model"] == "anthropic/claude-sonnet-4-5"
    assert kwargs["api_key"] == "anthropic-key"
    get_token.assert_not_called()


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("route", ("global", "captured", "host"))
@pytest.mark.parametrize("timing", ("before", "after"))
async def test_native_gdc_rejects_uncaptured_routing(monkeypatch, entrypoint, route, timing):
    endpoint = "https://owned.example/v1/projects/owned/locations/local/chat/completions"
    monkeypatch.setenv("GDC_API_KEY", "owned-gdc-token")
    if route == "captured":
        monkeypatch.setenv("GDC_API_BASE", endpoint)
    elif route == "host":
        monkeypatch.setenv("GDC_API_BASE", "https://owned.example")
    def set_foreign_route():
        monkeypatch.setattr(
            litellm, "gdc_api_base",
            "https://foreign.example/v1/projects/foreign/locations/other/chat/completions",
        )
        monkeypatch.setattr(litellm, "vertex_project", "foreign")
        monkeypatch.setattr(litellm, "vertex_location", "other")

    if timing == "before":
        set_foreign_route()
    handler = LiteLLMAIHandler()
    if timing == "after":
        set_foreign_route()
    if route == "captured":
        monkeypatch.setenv("GDC_API_BASE", "https://changed.example")
    sent = []

    async def send(client, request, **kwargs):
        sent.append(request)
        return _sdk_chat_response(request, model="gemini")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with _native_chat_logging_worker(monkeypatch):
        async def invoke():
            await _invoke_chat_or_probe(handler, "gdc/gemini", entrypoint)

        if route == "captured":
            await invoke()
            assert len(sent) == 1
            assert str(sent[0].url) == endpoint
            assert sent[0].headers["Authorization"] == "Bearer owned-gdc-token"
            assert sent[0].headers["x-goog-user-project"] == "projects/owned"
        else:
            with pytest.raises(ValueError, match="(?i)gdc|routing|process-wide"):
                await invoke()
            assert sent == []


@pytest.mark.parametrize("provider", ("mistral", "deepseek", "groq"))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("captured_key", (None, "owned-key", DUMMY_LITELLM_API_KEY))
@pytest.mark.parametrize(("header_name", "authorization"), (
    ("Authorization", "Bearer owned-header"), ("aUtHoRiZaTiOn", "Basic owned-header"),
))
async def test_native_raw_guard_preserves_explicit_authorization(
    monkeypatch, provider, entrypoint, captured_key, header_name, authorization,
):
    settings = _make_settings({
        f"{provider.upper()}.KEY": captured_key,
        "LITELLM.EXTRA_HEADERS": json.dumps({header_name: authorization}),
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "api_key", "foreign-key")
    sent = _intercept_native_send(monkeypatch)
    async with _native_chat_logging_worker(monkeypatch):
        with pytest.raises(_TransportReached):
            await _invoke_chat_or_probe(handler, f"{provider}/test-model", entrypoint)
    assert len(sent) == 1
    if captured_key:
        # A real key retains native precedence, including a literal dummy key.
        assert f"Bearer {captured_key}" in sent[0].headers.get_list("authorization")
    else:
        assert sent[0].headers.get_list("authorization") == [authorization]
    assert "foreign-key" not in str(sent[0].headers)
    assert litellm_handler._raw_api_key_guard_provider.get() is None


@pytest.mark.parametrize("control", ("active", "no-header", "changed-key", "provider", "override", "outside"))
@pytest.mark.asyncio
async def test_raw_guard_bridge_boundaries(monkeypatch, control):
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

    litellm_handler._install_raw_api_key_guard_bridge()

    class InheritedConfig(OpenAIGPTConfig):
        pass

    class OverrideConfig(OpenAIGPTConfig):
        def validate_environment(self, *args, **kwargs):
            return super().validate_environment(*args, **kwargs)

    config = OverrideConfig() if control == "override" else InheritedConfig()
    key = "native-key" if control == "changed-key" else DUMMY_LITELLM_API_KEY

    async def completion(**kwargs):
        assert "_raw_api_key_guard" not in kwargs
        return config.validate_environment(
            headers={} if control == "no-header" else {"authorization": "Basic owned"},
            model="test-model", messages=[], optional_params={},
            litellm_params={"custom_llm_provider": "deepseek" if control == "provider" else "mistral"},
            api_key=key,
        )

    result = await LiteLLMAIHandler()._acompletion(
        _completion=completion, _raw_api_key_guard=control != "outside", model="mistral/test-model",
        api_key=DUMMY_LITELLM_API_KEY, headers={"authorization": "Basic owned"},
    )
    if control == "active":
        assert result == {"authorization": "Basic owned", "Content-Type": "application/json"}
    else:
        assert result["Authorization"] == f"Bearer {key}"
    assert litellm_handler._raw_api_key_guard_provider.get() is None


async def test_raw_guard_nested_and_concurrent_contexts(monkeypatch):
    from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig

    handler = LiteLLMAIHandler()
    both_started = asyncio.Event()
    started = []

    async def inner(**kwargs):
        assert litellm_handler._raw_api_key_guard_provider.get() is None
        return OpenAIGPTConfig().validate_environment(
            headers={"Authorization": "Basic inner"}, model="test-model", messages=[], optional_params={},
            litellm_params={"custom_llm_provider": "mistral"}, api_key=DUMMY_LITELLM_API_KEY,
        )

    async def outer(**kwargs):
        started.append(kwargs["headers"]["Authorization"])
        if len(started) == 2:
            both_started.set()
        await both_started.wait()
        assert litellm_handler._raw_api_key_guard_provider.get() == "mistral"
        result = await handler._acompletion(
            _completion=inner, model="mistral/test-model", api_key=DUMMY_LITELLM_API_KEY,
        )
        assert result["Authorization"] == f"Bearer {DUMMY_LITELLM_API_KEY}"
        assert litellm_handler._raw_api_key_guard_provider.get() == "mistral"
        return OpenAIGPTConfig().validate_environment(
            headers=dict(kwargs["headers"]), model="test-model", messages=[], optional_params={},
            litellm_params={"custom_llm_provider": "mistral"}, api_key=DUMMY_LITELLM_API_KEY,
        )

    results = await asyncio.gather(*(
        handler._acompletion(
            _completion=outer, _raw_api_key_guard=True, model="mistral/test-model",
            api_key=DUMMY_LITELLM_API_KEY, headers={"Authorization": value},
        )
        for value in ("Basic first", "Basic second")
    ))
    assert [result["Authorization"] for result in results] == ["Basic first", "Basic second"]
    assert litellm_handler._raw_api_key_guard_provider.get() is None


@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("source", ("settings", "environment"))
@pytest.mark.parametrize("complete_url", (False, True))
async def test_native_gdc_captured_host_routing(monkeypatch, entrypoint, source, complete_url):
    endpoint = "https://owned.example/v1/projects/owned/locations/local/chat/completions"
    monkeypatch.setenv("GDC_API_BASE", endpoint if complete_url else "https://owned.example")
    monkeypatch.setenv("GDC_API_KEY", "owned-token")
    project = "ignored" if complete_url else "owned"
    if source == "settings":
        settings = _make_settings({
            "VERTEXAI.VERTEX_PROJECT": project, "VERTEXAI.VERTEX_LOCATION": "local",
        })
        monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    else:
        monkeypatch.setenv("VERTEXAI_PROJECT", project)
        monkeypatch.setenv("VERTEX_LOCATION", "local")
    handler = LiteLLMAIHandler()
    boundaries = []
    loop = asyncio.get_running_loop()
    executor = loop.run_in_executor

    def dispatch(pool, function, *args):
        if not boundaries:
            boundaries.append(function)
            monkeypatch.setattr(litellm, "vertex_project", "foreign")
            monkeypatch.setattr(litellm, "vertex_location", "other")
            monkeypatch.setattr(litellm, "gdc_api_base", "https://foreign.example")
        return executor(pool, function, *args)

    monkeypatch.setattr(loop, "run_in_executor", dispatch)
    sent = _intercept_native_send(monkeypatch)
    async with _native_chat_logging_worker(monkeypatch):
        with pytest.raises(_TransportReached):
            await _invoke_chat_or_probe(handler, "gdc/gemini", entrypoint)
    assert len(boundaries) == len(sent) == 1
    assert str(sent[0].url) == endpoint
    assert sent[0].headers["authorization"] == "Bearer owned-token"
    assert sent[0].headers["x-goog-user-project"] == "projects/owned"
    assert "vertex_" not in sent[0].content.decode()


@pytest.mark.parametrize(("base", "project", "location"), (
    (None, "owned", "local"), ("https://owned.example", None, "local"),
    ("https://owned.example", "owned", None), ("https://owned.example", "bad/project", "local"),
    ("https://owned.example", "owned", "bad/location"),
))
@pytest.mark.asyncio
async def test_gdc_invalid_host_routing_fails_before_auth(monkeypatch, base, project, location):
    from litellm.llms.gdc.chat.transformation import GDCGeminiConfig

    if base:
        monkeypatch.setenv("GDC_API_BASE", base)
    monkeypatch.setenv("GDC_API_KEY", json.dumps({"type": "gdch_service_account"}))
    settings = _make_settings({"VERTEXAI.VERTEX_PROJECT": project, "VERTEXAI.VERTEX_LOCATION": location})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "gdc_api_base", "https://foreign.example")
    monkeypatch.setattr(litellm, "vertex_project", "foreign")
    monkeypatch.setattr(litellm, "vertex_location", "other")
    auth = MagicMock(side_effect=AssertionError("invalid routing must not resolve credentials"))
    monkeypatch.setattr(GDCGeminiConfig, "_load_creds_from_key", auth)
    with pytest.raises((ValueError, litellm.AuthenticationError)):
        await handler.probe_completion("gdc/gemini")
    auth.assert_not_called()


@pytest.mark.parametrize("configured", (None, "settings-location"))
async def test_vertex_location_alias_precedence(monkeypatch, configured):
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    settings = _make_settings({"VERTEXAI.VERTEX_LOCATION": configured})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    monkeypatch.setenv("VERTEXAI_LOCATION", "primary-location")
    monkeypatch.setenv("VERTEX_LOCATION", "secondary-location")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("VERTEXAI_LOCATION", "foreign-primary")
    monkeypatch.setenv("VERTEX_LOCATION", "foreign-secondary")
    params = await _call(handler, "vertex_ai/gemini-2.5-pro")
    expected = configured or "primary-location"
    assert VertexBase.get_vertex_ai_location(dict(params)) == expected
    assert VertexBase.safe_get_vertex_ai_location(params) == expected


async def test_gdc_handlers_keep_separate_routing(monkeypatch):
    monkeypatch.setenv("GDC_API_BASE", "https://owned.example")
    monkeypatch.setenv("GDC_API_KEY", "owned-token")
    monkeypatch.setenv("VERTEXAI_PROJECT", "first")
    monkeypatch.setenv("VERTEXAI_LOCATION", "local")
    first = LiteLLMAIHandler()
    monkeypatch.setenv("VERTEXAI_PROJECT", "second")
    second = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "vertex_project", "foreign")
    for handler, project in ((first, "first"), (second, "second"), (first, "first")):
        params = await _call(handler, "gdc/gemini")
        assert params["api_base"] == f"https://owned.example/v1/projects/{project}/locations/local/chat/completions"
        assert "vertex_credentials" not in params


@pytest.mark.parametrize("complete_url", (False, True))
async def test_native_gdc_service_account_host_routing(monkeypatch, complete_url):
    import requests
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from google.auth import jwt

    private_key = ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ).decode()
    endpoint = "https://owned.example/v1/projects/routing-project/locations/local/chat/completions"
    monkeypatch.setenv("GDC_API_BASE", endpoint if complete_url else "https://owned.example")
    monkeypatch.setenv("GDC_API_KEY", json.dumps({
        "type": "gdch_service_account", "format_version": "1", "private_key_id": "test-key",
        "private_key": private_key, "name": "test-service", "project": "identity-project",
        "token_uri": "https://identity.example/authenticate",
    }))
    settings = _make_settings({
        "VERTEXAI.VERTEX_PROJECT": "routing-project", "VERTEXAI.VERTEX_LOCATION": "local",
    })
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    exchanged = []

    def token_send(session, request, **kwargs):
        assert request.url == "https://identity.example/authenticate"
        body = json.loads(request.body)
        assert body["audience"] == "https://owned.example"
        claims = jwt.decode(body["subject_token"], verify=False)
        assert claims["iss"] == "system:serviceaccount:identity-project:test-service"
        assert claims["aud"] == request.url
        exchanged.append(body)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"access_token": "exchanged-token", "expires_in": 3600}).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", token_send)
    sent = _intercept_native_send(monkeypatch)
    async with _native_chat_logging_worker(monkeypatch):
        with pytest.raises(_TransportReached):
            await handler.probe_completion("gdc/gemini")
    assert len(exchanged) == len(sent) == 1
    assert str(sent[0].url) == endpoint
    assert sent[0].headers["authorization"] == "Bearer exchanged-token"
    assert sent[0].headers["x-goog-user-project"] == "projects/routing-project"


@pytest.fixture
def header_only_native_auth(monkeypatch):
    from azure.core.pipeline.transport import RequestsTransport

    for name in (*litellm_handler.AZURE_OIDC_ENV_VARS, *litellm_handler.AZURE_OIDC_AUTH_ENV_VARS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", False)
    for name in ("callbacks", "success_callback", "failure_callback", "input_callback",
                 "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, [], raising=False)

    def unexpected_auth_http(*args, **kwargs):
        raise AssertionError("Unexpected Azure auth HTTP in header-only test")

    monkeypatch.setattr(RequestsTransport, "send", unexpected_auth_http)


@pytest.mark.parametrize("route", (
    "neosantara", "tensormesh", "parasail", "empiriolabs", "meta", "pinstripes",
    "xai", "ragflow", "ragflow_agent", "azure_ai", "azure_ai_key",
))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("captured_key", (None, "owned-key", DUMMY_LITELLM_API_KEY))
@pytest.mark.parametrize(("header_name", "authorization"), (
    ("Authorization", "Bearer owned-header"), ("authorization", "Basic owned-header"),
    ("aUtHoRiZaTiOn", "Bearer owned-header"),
))
async def test_native_guard_header_only_equivalence(
    monkeypatch, header_only_native_auth, route, entrypoint, captured_key, header_name, authorization,
):
    if route.startswith("ragflow"):
        kind = "agent" if route == "ragflow_agent" else "chat"
        model = f"ragflow/{kind}/owned/test-model"
        base_variable, base, key_variable = "RAGFLOW_API_BASE", "https://owned.example", "RAGFLOW_API_KEY"
        endpoint = f"{base}/api/v1/{kind}s_openai/owned/chat/completions"
    elif route.startswith("azure_ai"):
        model = "azure_ai/test-model"
        base_variable, key_variable = "AZURE_AI_API_BASE", "AZURE_AI_API_KEY"
        base = "https://owned.services.ai.azure.com" if route == "azure_ai_key" else "https://owned.example"
        endpoint = base + ("/models/chat/completions" if route == "azure_ai_key" else "/chat/completions")
    elif route == "xai":
        model = "xai/test-model"
        base_variable, base, key_variable = "XAI_API_BASE", "https://owned.example/v1", "XAI_API_KEY"
        endpoint = base + "/chat/completions"
    else:
        config = litellm_handler.JSONProviderRegistry.get(route)
        model = f"{route}/responses/test-model"
        base_variable, base, key_variable = config.api_base_env, "https://owned.example/v1", config.api_key_env
        endpoint = base + "/responses"
    monkeypatch.setenv(base_variable, base)
    if captured_key:
        monkeypatch.setenv(key_variable, captured_key)
    settings = _make_settings({"LITELLM.EXTRA_HEADERS": json.dumps({header_name: authorization})})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    snapshot = dict(handler._request_headers)
    # Unlike api_key, the base handler did not forward this unrelated key.
    monkeypatch.setattr(litellm, "openai_key", "foreign-key")
    sent = _intercept_native_send(monkeypatch)
    async with _native_chat_logging_worker(monkeypatch):
        # Keep native dispatch/authentication as the oracle; stop only at HTTP.
        with pytest.raises(_TransportReached):
            await litellm.acompletion(
                model=model, messages=[{"role": "user", "content": "usr"}],
                extra_headers={header_name: authorization},
            )
        with pytest.raises(_TransportReached):
            await _invoke_chat_or_probe(handler, model, entrypoint)
    assert len(sent) == 2
    for request in sent:
        assert str(request.url) == endpoint
        assert json.loads(request.content)["model"] == "test-model"
        assert "foreign-key" not in str(request.headers)
    for name in ("authorization", "api-key"):
        assert sent[1].headers.get_list(name) == sent[0].headers.get_list(name)
    if captured_key is None:
        assert sent[1].headers.get_list("authorization") == [authorization]
        assert sent[1].headers.get_list("api-key") == []
    assert handler._request_headers == snapshot
    assert litellm_handler._raw_api_key_guard_provider.get() is None
    assert litellm_handler._raw_api_key_guard_auth.get() is None


def test_json_responses_native_config_contract():
    from litellm.llms.openai_like.dynamic_config import create_responses_config_class
    from litellm.llms.sail.responses.transformation import SailResponsesAPIConfig
    from litellm.utils import ProviderConfigManager

    registry = litellm_handler.JSONProviderRegistry
    providers = {name for name in registry.list_providers() if registry.supports_responses_api(name)}
    assert providers == {
        "neosantara", "tensormesh", "parasail", "empiriolabs", "meta", "pinstripes",
        "cortecs", "prism", "sail", "coralbricks", "inferenceapis", "aiand", "openinfer",
        "refuseless", "zerogpu",
    }
    assert providers <= {provider.value for provider in litellm.LlmProviders}
    for provider in providers:
        # The native manager checks Python overrides before the JSON registry.
        selected = ProviderConfigManager.get_provider_responses_api_config(provider, model="test-model")
        expected = create_responses_config_class(registry.get(provider))
        assert type(selected) is (SailResponsesAPIConfig if provider == "sail" else expected)
        assert type(selected).validate_environment is expected.validate_environment


@pytest.mark.parametrize("control", (
    "active", "initial-generic", "initial-empty", "no-guard", "changed-key", "multiple",
    "chat", "non-json", "no-header",
))
@pytest.mark.asyncio
async def test_json_guard_normalization_boundaries(monkeypatch, header_only_native_auth, control):
    if control in ("initial-generic", "initial-empty"):
        monkeypatch.setattr(litellm, "api_key", "initial-key" if control == "initial-generic" else "")
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "api_key", "late-key")
    headers = {} if control == "no-header" else {"authorization": "Basic owned"}
    if control == "multiple":
        headers["AUTHORIZATION"] = "Basic duplicate"
    initial_headers = dict(headers)
    model = "parasail/responses/test-model"
    if control == "chat":
        model = "parasail/test-model"
    elif control == "non-json":
        model = "openai/responses/test-model"

    async def completion(**kwargs):
        assert "_raw_api_key_guard" not in kwargs
        return kwargs["headers"]

    result = await handler._acompletion(
        _completion=completion, _raw_api_key_guard=control != "no-guard", model=model,
        api_key="real-key" if control == "changed-key" else DUMMY_LITELLM_API_KEY, headers=headers,
    )
    assert result == ({"Authorization": "Basic owned"} if control in ("active", "initial-empty") else initial_headers)
    assert headers == initial_headers


@pytest.mark.parametrize("raise_error", (False, True))
async def test_raw_guard_auth_snapshot_nested_concurrency(monkeypatch, header_only_native_auth, raise_error):
    first = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "api_key", "initial-key")
    second = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "api_key", "late-key")
    started = []
    both_started = asyncio.Event()

    class ExpectedError(Exception):
        pass

    async def inner(**kwargs):
        assert litellm_handler._raw_api_key_guard_auth.get() is None
        assert litellm_handler._raw_api_key_guard_provider.get() is None

    async def invoke(handler, expected):
        async def completion(**kwargs):
            state = litellm_handler._raw_api_key_guard_auth.get()
            assert state["generic_key"] is expected
            started.append(expected)
            if len(started) == 2:
                both_started.set()
            await both_started.wait()
            await handler._acompletion(_completion=inner, model="xai/test-model", api_key=DUMMY_LITELLM_API_KEY)
            assert litellm_handler._raw_api_key_guard_auth.get() is state
            if raise_error:
                raise ExpectedError
            return state["generic_key"]

        try:
            return await handler._acompletion(
                _completion=completion, _raw_api_key_guard=True, model="xai/test-model",
                api_key=DUMMY_LITELLM_API_KEY, headers={"Authorization": "Basic owned"},
            )
        except ExpectedError:
            return expected
        finally:
            # Check cleanup inside the owning task, not only its parent.
            assert litellm_handler._raw_api_key_guard_auth.get() is None
            assert litellm_handler._raw_api_key_guard_provider.get() is None

    assert await asyncio.gather(invoke(first, False), invoke(second, True)) == [False, True]


@pytest.mark.parametrize("provider", ("ragflow", "xai", "azure_ai"))
@pytest.mark.parametrize("control", (
    "active", "initial-generic", "changed-key", "no-guard", "provider-mismatch", "subclass", "multiple",
))
@pytest.mark.asyncio
async def test_raw_override_guard_boundaries(monkeypatch, header_only_native_auth, provider, control):
    from functools import wraps

    from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig
    from litellm.llms.ragflow.chat.transformation import RAGFlowConfig
    from litellm.llms.xai.chat.transformation import XAIChatConfig

    config = {"azure_ai": AzureAIStudioConfig, "ragflow": RAGFlowConfig, "xai": XAIChatConfig}[provider]
    native = config.validate_environment
    signature = inspect.signature(native)
    observed_keys = []

    @wraps(native)
    def tracked(self, *args, **kwargs):
        observed_keys.append(signature.bind(self, *args, **kwargs).arguments["api_key"])
        return native(self, *args, **kwargs)

    monkeypatch.setattr(config, "validate_environment", tracked)
    if control == "initial-generic":
        monkeypatch.setattr(litellm, "api_key", "initial-key")
    handler = LiteLLMAIHandler()
    monkeypatch.setattr(litellm, "api_key", "late-key")
    headers = {"authorization": "Basic owned-header"}
    if control == "multiple":
        headers["AUTHORIZATION"] = "Basic duplicate"
    initial_headers = dict(headers)
    model = "ragflow/chat/owned/test-model" if provider == "ragflow" else f"{provider}/test-model"
    key = "changed-key" if control == "changed-key" else DUMMY_LITELLM_API_KEY
    results = []

    async def completion(**kwargs):
        assert "_raw_api_key_guard" not in kwargs
        selected = type("DerivedConfig", (config,), {}) if control == "subclass" else config
        params = {"custom_llm_provider": "other" if control == "provider-mismatch" else provider}
        results.append(selected().validate_environment(
            headers=kwargs["headers"], model=model, messages=[], optional_params={},
            litellm_params=params, api_key=kwargs["api_key"], api_base="https://owned.example",
        ))

    await handler._acompletion(
        _completion=completion, _raw_api_key_guard=control != "no-guard",
        model=model, api_key=key, headers=headers,
    )
    assert observed_keys == [key]
    if control == "active":
        assert httpx.Headers(results[0]).get_list("authorization") == ["Basic owned-header"]
        assert headers == initial_headers
    else:
        assert f"Bearer {key}" in httpx.Headers(results[0]).get_list("authorization")
    litellm_handler._install_raw_api_key_guard_override_bridge(provider)
    installed = config.validate_environment
    litellm_handler._install_raw_api_key_guard_override_bridge(provider)
    assert config.validate_environment is installed
    assert litellm_handler._raw_api_key_guard_provider.get() is None
    assert litellm_handler._raw_api_key_guard_auth.get() is None


@pytest.mark.parametrize(("provider", "environment", "params", "initial_global", "refresh", "expected"), (
    ("ragflow", {}, {}, None, False, True),
    ("xai", {}, {}, None, False, True),
    ("xai", {}, {"use_xai_oauth": True}, None, False, False),
    ("xai", {}, {"use_xai_oauth": "false"}, None, False, False),
    ("xai", {}, {}, "xai_key", False, False),
    ("azure_ai", {}, {}, None, False, True),
    ("azure_ai", {}, {}, "azure_key", False, False),
    ("azure_ai", {}, {}, None, True, False),
    ("azure_ai", {"AZURE_AD_TOKEN": "initial-token"}, {}, None, False, False),
    ("azure_ai", {"AZURE_OPENAI_AD_TOKEN": "sdk-only-alias"}, {}, None, False, True),
    ("azure_ai", {"AZURE_API_KEY": "initial-key"}, {}, None, False, False),
    ("azure_ai", {"AZURE_OPENAI_API_KEY": "initial-key"}, {}, None, False, False),
    ("azure_ai", {}, {"azure_ad_token": "request-token"}, None, False, False),
    ("azure_ai", {}, {"azure_ad_token_provider": object()}, None, False, False),
    ("azure_ai", {"AZURE_TENANT_ID": "tenant"}, {}, None, False, True),
    ("azure_ai", {"AZURE_CLIENT_ID": "client"}, {}, None, False, True),
    ("azure_ai", {"AZURE_TENANT_ID": "tenant", "AZURE_CLIENT_ID": "client"},
     {"client_secret": "secret"}, None, False, False),
    ("azure_ai", {"AZURE_CLIENT_SECRET": "secret"},
     {"tenant_id": "tenant", "client_id": "client"}, None, False, False),
    ("azure_ai", {"AZURE_USERNAME": "user", "AZURE_PASSWORD": "password"},
     {"client_id": "client"}, None, False, False),
    ("azure_ai", {"AZURE_CLIENT_ID": "client"},
     {"azure_username": "user", "azure_password": "password"}, None, False, False),
))
def test_raw_guard_initial_auth_selection(
    monkeypatch, header_only_native_auth, provider, environment, params, initial_global, refresh, expected,
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    if initial_global:
        monkeypatch.setattr(litellm, initial_global, "initial-key")
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", refresh)
    handler = LiteLLMAIHandler()
    for name in environment:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "enable_azure_ad_token_refresh", not refresh)
    token = litellm_handler._raw_api_key_guard_auth.set(handler._raw_guard_auth_snapshot)
    try:
        assert bool(litellm_handler._raw_guard_has_header_only_auth(
            provider, params, {"Authorization": "Basic owned"},
        )) is expected
        if provider == "azure_ai":
            for name in ("api-key", "API-KEY"):
                assert not litellm_handler._raw_guard_has_header_only_auth(
                    provider, params, {"Authorization": "Basic owned", name: ""},
                )
    finally:
        litellm_handler._raw_api_key_guard_auth.reset(token)


@pytest.fixture
async def native_endpoint_runtime(monkeypatch):
    from litellm.caching.llm_caching_handler import LLMClientCache

    cache = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", cache)
    monkeypatch.setenv("LITELLM_RUST", "false")
    for name in ("callbacks", "input_callback", "success_callback", "failure_callback",
                 "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, [])

    monkeypatch.setattr(httpx.Client, "send", MagicMock(side_effect=AssertionError("Unexpected synchronous HTTP")))
    try:
        async with _native_chat_logging_worker(monkeypatch):
            yield
    finally:
        for client in {id(value): value for value in cache.cache_dict.values()}.values():
            result = client.close()
            if inspect.isawaitable(result):
                await result


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("model", "ignored", "effective", "default_url"), (
    (_MISTRAL_CHAT[0], "MISTRAL_API_BASE", _MISTRAL_CHAT[2],
     "https://api.mistral.ai/v1/chat/completions"),
    ("baseten/Qwen3-Coder", "BASETEN_API_BASE", None,
     "https://inference.baseten.co/v1/chat/completions"),
    ("baseten/abc12345", "BASETEN_API_BASE", None,
     "https://model-abc12345.api.baseten.co/environments/production/sync/v1/chat/completions"),
    ("volcengine/doubao-pro-32k", "ARK_API_BASE", "VOLCENGINE_API_BASE",
     "https://ark.cn-beijing.volces.com/api/v3/chat/completions"),
    ("volcengine/responses/doubao-pro-32k", "ARK_API_BASE", "VOLCENGINE_API_BASE",
     "https://ark.cn-beijing.volces.com/api/v3/responses"),
    ("vertex_ai/gemini-2.5-flash", "VERTEX_API_BASE", "VERTEXAI_API_BASE",
     "https://us-central1-aiplatform.googleapis.com/v1/projects/owned-project/locations/us-central1/"
     "publishers/google/models/gemini-2.5-flash:generateContent"),
))
@pytest.mark.parametrize("selection", ("absent", "ignored", "effective", "both", "ignored_late"))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
async def test_native_initial_endpoint(monkeypatch, tmp_path, model, ignored, effective, default_url,
                                       selection, entrypoint):
    if effective is None and selection in ("effective", "both"):
        pytest.skip("No separate effective environment endpoint for this native provider")
    provider = model.partition("/")[0]
    vertex = provider == "vertex_ai"
    if vertex:
        _mock_vertex_default_adc(monkeypatch, tmp_path, "owned-token")
    else:
        monkeypatch.setenv(provider.upper() + "_API_KEY", "owned-key")
    base_path = "" if vertex else "/v1"
    if selection in ("ignored", "both"):
        monkeypatch.setenv(ignored, f"https://ignored.example{base_path}")
    if selection in ("effective", "both"):
        monkeypatch.setenv(effective, f"https://effective.example{base_path}")
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings())
    seen = _intercept_native_send(monkeypatch)
    with pytest.raises(_TransportReached):
        await litellm.acompletion(model=model, messages=[{"role": "user", "content": "usr"}])
    if vertex:
        effective_url = str(httpx.URL(default_url).copy_with(host="effective.example"))
    else:
        suffix = "/api/v3/responses" if default_url.endswith("/responses") else "/chat/completions"
        effective_url = f"https://effective.example/v1{suffix}"
    assert str(seen[0].url) == (effective_url if selection in ("effective", "both") else default_url)
    assert seen[0].headers["Authorization"] == ("Bearer owned-token" if vertex else "Bearer owned-key")
    handler = LiteLLMAIHandler()
    if selection == "ignored_late":
        monkeypatch.setenv(ignored, f"https://ignored.example{base_path}")
    with pytest.raises(_TransportReached):
        await _invoke_chat_or_probe(handler, model, entrypoint)
    assert len(seen) == 2
    assert str(seen[1].url) == str(seen[0].url)
    for header in ("Authorization", "api-key"):
        assert seen[1].headers.get_list(header) == seen[0].headers.get_list(header)


def _mock_vertex_service_account(monkeypatch, tmp_path, signing_key):
    info = _vertex_service_account_info(signing_key)
    path = tmp_path / "captured-service-account.json"
    path.write_text(json.dumps(info))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-central1")
    monkeypatch.setattr("google.auth.default", MagicMock(side_effect=AssertionError("Unexpected ambient ADC")))
    exchanges = []

    def exchange(self, url, method="GET", body=None, headers=None, **kwargs):
        assert url == info["token_uri"] and method == "POST"
        form = parse_qs(body.decode())
        assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"] and form["assertion"]
        assert "x-goog-user-project" not in httpx.Headers(headers)
        exchanges.append(url)
        return SimpleNamespace(status=200, headers={}, data=b'{"access_token":"owned-service-token","expires_in":3600}')

    monkeypatch.setattr(Request, "__call__", exchange)
    return path, exchanges


def _mock_vertex_default_adc(monkeypatch, tmp_path, token, quota_project=None):
    import importlib

    import google.auth
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexLLM

    credentials = user_credentials.Credentials(token, quota_project_id=quota_project)
    monkeypatch.setattr(credentials, "refresh", lambda request: None)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))
    monkeypatch.setattr(google.auth, "default", lambda *args, **kwargs: (credentials, "owned-project"))
    monkeypatch.setattr(litellm_handler, "_load_vertex_default_adc", lambda snapshot, project: (credentials, project))
    monkeypatch.setattr(importlib.import_module("litellm.main"), "vertex_chat_completion", VertexLLM())

    class UnexpectedAuthHTTP(BaseException):
        pass

    def deny_auth(*args, **kwargs):
        raise UnexpectedAuthHTTP("Unexpected Google authentication HTTP")

    monkeypatch.setattr(Request, "__call__", deny_auth)
    monkeypatch.setenv("VERTEXAI_PROJECT", "owned-project")
    monkeypatch.setenv("VERTEXAI_LOCATION", "us-central1")


@pytest.mark.parametrize(("route", "resource"), (
    ("", "foundation-model/anthropic.claude-3-haiku-20240307-v1:0"),
    ("invoke/", "foundation-model/anthropic.claude-3-haiku-20240307-v1:0"),
) + tuple(
    (prefix + spec + "/", "imported-model/example")
    for prefix in ("", "invoke/")
    for spec in ("llama", "deepseek_r1", "openai", "qwen2", "qwen3", "moonshot", "nova-2", "nova")
))
@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.asyncio
async def test_arn_routing_region(monkeypatch, route, resource):
    for name in ("AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION", "DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    credentials = {
        "aws_access_key_id": "owned-key", "aws_secret_access_key": "owned-secret",
        "aws_session_token": "owned-session",
    }
    for key, value in credentials.items():
        monkeypatch.setenv(key.upper(), value)
    monkeypatch.setenv("AWS_USE_IMDS", "false")
    settings = _make_settings()
    # Imported OpenAI reasoning models reject the default temperature parameter.
    settings.config.custom_reasoning_model = route == "invoke/openai/"
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    seen = _intercept_native_send(monkeypatch)
    handler = LiteLLMAIHandler()
    original_credentials = dict(handler._aws_active_creds)
    for region in ("eu-west-1", "us-east-1"):
        account = "" if resource.startswith("foundation-model/") else "123456789012"
        model = f"bedrock/{route}arn:aws:bedrock:{region}:{account}:{resource}"
        with pytest.raises(_TransportReached):
            await litellm.acompletion(model=model, messages=[{"role": "user", "content": "usr"}], **credentials)
        native = seen[-1]
        assert native.url.host == f"bedrock-runtime.{region}.amazonaws.com"
        assert native.headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
        assert "Credential=owned-key/" in native.headers["Authorization"]
        assert f"/{region}/bedrock/aws4_request" in native.headers["Authorization"]
        assert native.headers["X-Amz-Security-Token"] == "owned-session"
        with pytest.raises(_TransportReached):
            await handler.chat_completion(model, "sys", "usr")
        actual = seen[-1]
        assert actual.url == native.url
        assert actual.headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
        assert f"/{region}/bedrock/aws4_request" in actual.headers["Authorization"]
        assert "Credential=owned-key/" in actual.headers["Authorization"]
        assert actual.headers["X-Amz-Security-Token"] == "owned-session"
        assert handler._aws_active_creds == original_credentials
    assert len(seen) == 4


_MANTLE_REGIONS = (
    ("absent", {}, "us-east-1", None),
    ("default", {"AWS_DEFAULT_REGION": "eu-west-1"}, "us-east-1", None),
    *((f"{name}_late", {}, "us-east-1", None) for name in ("default", "region", "region_name", "mantle")),
    ("region", {"AWS_DEFAULT_REGION": "eu-west-1", "AWS_REGION": "us-west-2"}, "us-west-2", None),
    ("region_name", {"AWS_REGION": "us-west-2", "AWS_REGION_NAME": "eu-west-1"}, "eu-west-1", None),
    ("mantle", {"AWS_REGION_NAME": "eu-west-1", "BEDROCK_MANTLE_REGION": "us-east-1"}, "us-east-1", None),
    ("settings", {"AWS_DEFAULT_REGION": "eu-west-1"}, "us-west-2", None),
    ("host", {"BEDROCK_MANTLE_API_BASE": "https://bedrock-mantle.eu-west-1.api.aws/v1"},
     "eu-west-1", "https://bedrock-mantle.eu-west-1.api.aws/v1"),
    ("custom", {"BEDROCK_MANTLE_API_BASE": "https://mantle-fixture.invalid/v1", "AWS_REGION": "us-west-2"},
     "us-west-2", "https://mantle-fixture.invalid/v1"),
    ("full", {"BEDROCK_MANTLE_API_BASE": "https://mantle-fixture.invalid/gateway/chat/completions/"},
     "us-east-1", "https://mantle-fixture.invalid/gateway"),
)


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize(("auth", "selection", "env", "expected_region", "expected_base"), (
    *((auth, *case) for auth, case in product(("sigv4", "bearer", "bearer_only"), _MANTLE_REGIONS)),
    *((auth, "http_auth", {}, "us-east-1", None) for auth in ("sigv4", "late_foreign", "captured_bearer")),
    ("bearer_only", "settings_bearer", {}, "ap-northeast-1", None),
))
async def test_native_mantle_region(monkeypatch, auth, entrypoint, selection, env, expected_region, expected_base):
    for name in ("AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION", "DEFAULT_REGION", "BEDROCK_MANTLE_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_USE_IMDS", "false")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    credentials = {"aws_access_key_id": "owned-key", "aws_secret_access_key": "owned-secret",
                   "aws_session_token": "owned-session"}
    overrides = {"aws.AWS_REGION_NAME": expected_region} if selection.startswith(("settings", "http_auth")) else {}
    if selection == "http_auth":
        overrides.update({f"aws.{key.upper()}": value for key, value in credentials.items()})
    elif auth != "bearer_only":
        for key, value in credentials.items():
            monkeypatch.setenv(key.upper(), value)
    bearer = auth in ("bearer", "bearer_only", "captured_bearer")
    if bearer:
        key_variable = "AWS_BEARER_TOKEN_BEDROCK" if auth == "captured_bearer" else "BEDROCK_MANTLE_API_KEY"
        monkeypatch.setenv(key_variable, "owned-bearer")
    overrides["config.output_run_cost"] = True
    settings = _make_settings({**overrides, "LITELLM.EXTRA_HEADERS": '{"X-Owned":"captured"}'})
    settings.config.ai_timeout, settings.config.reasoning_effort = 7.25, "high"
    settings.config.get = {"max_output_tokens": 8192 if expected_base else 0, "num_retries": 0}.get
    for module in (litellm_handler, litellm_helpers, agent_ai_handler):
        monkeypatch.setattr(module, "get_settings", lambda **kwargs: settings)

    model = "bedrock_mantle/openai.gpt-oss-120b"
    host = expected_base or f"https://bedrock-mantle.{expected_region}.api.aws/v1"
    seen, send_answer = [], False

    def respond(request):
        seen.append(request)
        if not send_answer:
            raise _TransportReached
        return _sdk_chat_response(request, model="openai.gpt-oss-120b", content="  visible Mantle answer  ",
                                  finish_reason="length", completion_tokens=2)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: transport)
    if selection != "http_auth":
        native = {"api_key": "owned-bearer"} if bearer else credentials
        region = {"aws_region_name": expected_region} if selection.startswith("settings") else {}
        with pytest.raises(_TransportReached):
            await litellm.acompletion(model=model, messages=[{"role": "user", "content": "usr"}], **(native | region))
    handler = LiteLLMAIHandler()
    captured = dict(handler._aws_active_creds)
    late_variable = {"default_late": "AWS_DEFAULT_REGION", "region_late": "AWS_REGION",
                     "region_name_late": "AWS_REGION_NAME", "mantle_late": "BEDROCK_MANTLE_REGION"}.get(selection)
    if late_variable:
        monkeypatch.setenv(late_variable, "eu-west-1")
    if auth == "late_foreign" or bearer:
        monkeypatch.setenv(key_variable if bearer else "AWS_BEARER_TOKEN_BEDROCK", "foreign-bearer")
        monkeypatch.setattr(litellm, "api_key", "foreign-global")

    send_answer = bearer and entrypoint == "chat"
    if send_answer:
        plans, routes = _record_prepared_chat(monkeypatch, handler)
        result = await handler.chat_completion(model, "sys", "usr")
        params = handler._get_provider_request_params(model)
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer foreign\nX-Foreign: late")
        completed, usage = await complete_prepared_chat(
            plans[0], routes[0], base_url=params.get("api_base") or "", api_key="", auth_token=params["api_key"],
            mantle_region=params["aws_region_name"], extra_headers=_prepared_sdk_headers(params),
            http_client_factory=lambda: httpx.AsyncClient(transport=transport),
        )
        assert (completed.text, completed.finish_reason) == result == ("  visible Mantle answer  ", "length")
        assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (1, 2, 3)
        regional_cost = {"eu-west-1": "0.00000158", "ap-northeast-1": "0.00000164"}
        estimate = Decimal(regional_cost.get(expected_region, "0.00000135"))
        assert completed.cost_usd == (None if selection in ("custom", "full") else estimate)
        old, new = seen[-2:]
        assert json.loads(old.content) == json.loads(new.content)
        timeout = dict.fromkeys(("connect", "read", "write", "pool"), 7.25)
        assert old.extensions["timeout"] == new.extensions["timeout"] == timeout
        assert old.headers.get_list("x-owned") == new.headers.get_list("x-owned") == ["captured"]
    else:
        with pytest.raises(_TransportReached):
            await _invoke_chat_or_probe(handler, model, entrypoint)
    assert len(seen) == 1 + (selection != "http_auth") + send_answer
    for request in seen:
        assert str(request.url) == f"{host}/chat/completions"
        authorization = request.headers["Authorization"]
        if bearer:
            assert authorization == "Bearer owned-bearer"
        else:
            assert authorization.startswith("AWS4-HMAC-SHA256 Credential=owned-key/")
            assert f"/{expected_region}/bedrock/aws4_request" in authorization
            assert request.headers["X-Amz-Security-Token"] == "owned-session"
        assert "foreign" not in str(request.headers)
        assert litellm_handler.DUMMY_LITELLM_API_KEY not in authorization
        assert set(litellm_handler.BEDROCK_MANTLE_REQUEST_BODY_EXCLUDED_KEYS).isdisjoint(json.loads(request.content))
        assert all(value.encode() not in request.content for value in ("owned-secret", "owned-session", "foreign"))
    assert handler._aws_active_creds == captured
    assert litellm_handler._bedrock_mantle_request_credentials.get() is None
    assert litellm_handler._bedrock_mantle_block_bearer.get() is False


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("failure", "error_type", "status", "sends", "waits"), (
    *((code, openai.BadRequestError, code, 1, []) for code in (400, 402, 413)),
    (401, openai.AuthenticationError, 401, 1, []), (403, openai.PermissionDeniedError, 403, 1, []),
    (404, openai.NotFoundError, 404, 2, [0]), (429, openai.RateLimitError, 429, 3, [0.123, 0.123]),
    ((429, "31"), openai.RateLimitError, 429, 3, [0.5, 0.5]), ("error", openai.APIError, None, 2, [0]),
    *((code, openai.APIStatusError, {302: 500, 500: 503}.get(code, code), 3, [0.123] * 2) for code in (302, 500, 529)),
    *((kind, openai.APITimeoutError, None, 2, [0]) for kind in (408, 504, httpx.ReadTimeout, httpx.ConnectTimeout)),
    *((kind, openai.APITimeoutError, None, 1, []) for kind in (408, 504, httpx.ReadTimeout)),
    (httpx.ConnectError, openai.APIConnectionError, None, 6, [0.5, 0.5]),
    ("redirect", None, None, 2, []),
    *((kind, openai.APIConnectionError, None, 2, [0]) for kind in (httpx.DecodingError, OSError)),
    *((kind, openai.APIConnectionError, None, 3, [0.5, 0.5]) for kind in (httpx.ReadError, httpx.ProxyError)),
))
async def test_prepared_mantle_bearer_preserves_failure_contract(
    monkeypatch, caplog, failure, error_type, status, sends, waits,
):
    secret, model, captured = "synthetic-error-marker", "bedrock_mantle/openai.gpt-oss-120b", []
    monkeypatch.setenv("AWS_USE_IMDS", "false")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "owned-bearer")
    settings = _make_settings()
    settings.config.get = {"num_retries": 2, "retry_same_model_on_timeout": bool(waits)}.get
    for module in (litellm_handler, litellm_helpers):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    graphs, legacy_sleep, candidate_sleep = AsyncMock(wraps=run_agent_attempt), AsyncMock(), AsyncMock()
    monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", graphs)
    monkeypatch.setattr(handler._chat_completion_with_retry.retry, "sleep", legacy_sleep)
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **kwargs: lambda state: 0.5)
    code, retry_after = failure if isinstance(failure, tuple) else (failure, "0.123")

    def send(request):
        captured.append(request)
        if code == "redirect":
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(307, headers={"Location": "/redirected"}, request=request)
            return _sdk_chat_response(request, model="openai.gpt-oss-120b")
        if code == "error":
            return httpx.Response(200, request=request, json={"error": {"code": 500, "message": secret}})
        if isinstance(code, int):
            return httpx.Response(code, headers={"Retry-After": retry_after, "X-Private": secret},
                                  json={"error": {"message": secret}})
        raise code(secret, request=request) if issubclass(code, httpx.RequestError) else code(secret)

    transport = httpx.MockTransport(send)
    with monkeypatch.context() as legacy, (pytest.raises(openai.APIError) if error_type else nullcontext()):
        legacy.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: transport)
        legacy_result = await handler.chat_completion(model, "sys", "usr")
    params = handler._get_provider_request_params(model)
    clients = [httpx.AsyncClient(transport=transport, auth=("foreign", "foreign")) for _ in waits + [0]]

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        return await complete_prepared_chat(
            plans[0], routes[0], base_url="", api_key="", auth_token=params["api_key"],
            mantle_region=params["aws_region_name"], extra_headers=_prepared_sdk_headers(params),
            http_client_factory=factory,
        )

    factory = iter(clients).__next__
    attempt.retry.sleep = candidate_sleep
    caplog.set_level("DEBUG")
    caplog.clear()
    with (pytest.raises(error_type) if error_type else nullcontext()) as caught:
        candidate_result, _ = await attempt()
    assert len(captured) == 2 * sends and graphs.await_count == len(clients) and all(c.is_closed for c in clients)
    assert [call.args[0] for sleep in (legacy_sleep, candidate_sleep) for call in sleep.await_args_list] == waits * 2
    assert {json.dumps(json.loads(request.content), sort_keys=True) for request in captured} == {
        json.dumps(json.loads(captured[0].content), sort_keys=True)}
    assert all(request.headers.get("authorization") == "Bearer owned-bearer" for request in captured)
    if not caught:
        assert (candidate_result.text, candidate_result.finish_reason) == legacy_result == ("ok", "stop")
        return
    assert getattr(caught.value, "status_code", None) == status
    links = [caught.value]
    while links[-1].__cause__ or links[-1].__context__:
        links.append(links[-1].__cause__ or links[-1].__context__)
    assert all(not x.request.headers.get("authorization") for x in links)
    shown = caplog.text + "".join(f"{x!r}{x.request.headers}{x.request.content}{getattr(x, 'body', '')}" for x in links)
    assert secret not in shown and "owned-bearer" not in shown
    assert all(set(x.response.headers) <= {"retry-after"} and not x.response.content
               for x in links if hasattr(x, "response"))


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("model", "selection"), (
    ("volcengine/doubao-pro-32k", "volcengine"),
    ("volcengine/doubao-pro-32k", "both"),
    ("volcengine/responses/doubao-pro-32k", "volcengine"),
    ("volcengine/responses/doubao-pro-32k", "both"),
    ("volcengine/responses/doubao-pro-32k", "ark"),
    ("volcengine/responses/doubao-pro-32k", "ark_gateway"),
    ("volcengine/responses/doubao-pro-32k", "gateway_late"),
))
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
async def test_native_volcengine_key_precedence(monkeypatch, model, selection, entrypoint):
    if selection in ("volcengine", "both"):
        monkeypatch.setenv("VOLCENGINE_API_KEY", "owned-volcengine-key")
    if selection in ("both", "ark", "ark_gateway"):
        monkeypatch.setenv("ARK_API_KEY", "owned-ark-key")
    settings = _make_settings({
        "OPENAI.KEY": "gateway-key", "OPENAI.API_BASE": "https://gateway.example/v1",
    } if selection in ("ark_gateway", "gateway_late") else {})
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: settings)
    seen = _intercept_native_send(monkeypatch)
    native_params = (
        {"api_key": "gateway-key", "api_base": "https://gateway.example/v1"}
        if selection == "gateway_late" else {}
    )
    with pytest.raises(_TransportReached):
        await litellm.acompletion(model=model, messages=[{"role": "user", "content": "usr"}], **native_params)
    expected = "owned-volcengine-key" if selection in ("volcengine", "both") else "owned-ark-key"
    if selection == "gateway_late":
        expected = "gateway-key"
    assert seen[0].headers["Authorization"] == f"Bearer {expected}"
    assert seen[0].url.host == ("gateway.example" if selection == "gateway_late" else "ark.cn-beijing.volces.com")
    handler = LiteLLMAIHandler()
    monkeypatch.setenv("VOLCENGINE_API_KEY", "foreign-volcengine-key")
    monkeypatch.setenv("ARK_API_KEY", "foreign-ark-key")
    with pytest.raises(_TransportReached):
        await _invoke_chat_or_probe(handler, model, entrypoint)
    assert len(seen) == 2
    assert seen[1].url == seen[0].url
    assert seen[1].headers.get_list("Authorization") == seen[0].headers.get_list("Authorization")


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize("entrypoint", ("chat", "probe"))
@pytest.mark.parametrize("responses", (False, True))
async def test_native_volcengine_disallows_unowned_ark_key(monkeypatch, entrypoint, responses):
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings())
    seen = _intercept_native_send(monkeypatch)
    if responses:
        model = "volcengine/responses/doubao-pro-32k"
        handler = LiteLLMAIHandler()
        monkeypatch.setenv("ARK_API_KEY", "foreign-ark-key")
        error, match = ValueError, "Refusing Volcengine ARK API key added after handler initialization"
    else:
        model = "volcengine/doubao-pro-32k"
        monkeypatch.setenv("ARK_API_KEY", "owned-ark-key")
        error, match = litellm.InternalServerError, "Missing credentials"
        with pytest.raises(error, match=match):
            await litellm.acompletion(model=model, messages=[{"role": "user", "content": "usr"}])
        handler = LiteLLMAIHandler()
        assert "api_key" not in handler._get_provider_request_params(model)
    with pytest.raises(error, match=match):
        await _invoke_chat_or_probe(handler, model, entrypoint)
    assert not seen


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize("route", ("converse", "invoke", "implicit_invoke"))
@pytest.mark.parametrize("model_source", ("plain", "model_id", "model_arn", "region_path"))
@pytest.mark.parametrize("region_source", (
    "AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION", "settings", "static", "imds",
))
@pytest.mark.parametrize("auth", ("sigv4", "bearer"))
async def test_native_bedrock_model_region_precedence(monkeypatch, model_source, region_source, auth, route):
    if route != "converse" and model_source == "region_path":
        pytest.skip("Native region/model syntax is only supported by Converse")
    native_model = (
        "mistral.mistral-7b-instruct-v0:2" if route == "implicit_invoke"
        else "anthropic.claude-3-haiku-20240307-v1:0"
    )
    arn = f"arn:aws:bedrock:eu-west-1:123456789012:inference-profile/{native_model}"
    model = f"bedrock/{native_model}"
    overrides = {"litellm.model_id": arn} if model_source == "model_id" else {}
    if model_source == "model_arn":
        model = f"bedrock/{arn}"
    elif model_source == "region_path":
        model = f"bedrock/eu-west-1/{native_model}"
    if route == "invoke":
        model = model.replace("bedrock/", "bedrock/invoke/", 1)
    for name in ("AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION", "DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_USE_IMDS", "true" if region_source == "imds" else "false")
    credentials = {"aws_access_key_id": "owned-key", "aws_secret_access_key": "owned-secret",
                   "aws_session_token": "owned-session"}
    for name, value in credentials.items():
        monkeypatch.setenv(name.upper(), value)
    if region_source in ("settings", "static"):
        overrides["aws.AWS_REGION_NAME"] = "us-east-1"
        if region_source == "static":
            overrides.update({f"aws.{name.upper()}": value for name, value in credentials.items()})
    else:
        monkeypatch.setenv("AWS_REGION_NAME" if region_source == "imds" else region_source, "us-east-1")
    if region_source == "imds":
        session = MagicMock()
        session.region_name = "us-east-1"
        session.get_credentials.return_value.get_frozen_credentials.return_value = SimpleNamespace(
            access_key="owned-key", secret_key="owned-secret", token="owned-session",
        )
        monkeypatch.setattr("boto3.Session", lambda **kwargs: session)
    native_params = dict(credentials)
    if auth == "bearer":
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "owned-bearer")
        native_params = {"api_key": "owned-bearer"}
    if model_source == "model_id":
        native_params["model_id"] = arn
        overrides["config.model"] = model
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(overrides))
    seen = _intercept_native_send(monkeypatch)
    with monkeypatch.context() as native_environment:
        if region_source in ("settings", "static"):
            # The original handler exported the settings region, not a kwarg.
            native_environment.setenv("AWS_REGION_NAME", "us-east-1")
        with pytest.raises(_TransportReached):
            await litellm.acompletion(model=model, messages=[{"role": "user", "content": "usr"}], **native_params)
    expected_region = (
        "eu-west-1" if model_source == "model_arn" or (route == "converse" and model_source != "plain")
        else "us-east-1"
    )

    def assert_request(request):
        assert request.url.host == f"bedrock-runtime.{expected_region}.amazonaws.com"
        if auth == "bearer":
            assert request.headers["Authorization"] == "Bearer owned-bearer"
        else:
            assert "Credential=owned-key/" in request.headers["Authorization"]
            assert f"/{expected_region}/bedrock/aws4_request" in request.headers["Authorization"]
            assert request.headers["X-Amz-Security-Token"] == "owned-session"

    assert len(seen) == 1
    assert_request(seen[0])
    handler = LiteLLMAIHandler()
    captured = dict(handler._aws_active_creds)
    with pytest.raises(_TransportReached):
        await handler.chat_completion(model, "sys", "usr")
    assert len(seen) == 2
    assert seen[1].url == seen[0].url
    assert_request(seen[1])
    assert handler._aws_active_creds == captured


def _converse_stream_frame(name, value, *, exception=False):
    def header(key, text):
        key, text = key.encode(), text.encode()
        return bytes([len(key)]) + key + b"\x07" + pack("!H", len(text)) + text

    headers = (header(":message-type", "exception" if exception else "event")
               + header(":exception-type" if exception else ":event-type", name)
               + header(":content-type", "application/json"))
    payload = json.dumps(value, ensure_ascii=False).encode()
    prelude = pack("!II", 16 + len(headers) + len(payload), len(headers))
    frame = prelude + pack("!I", crc32(prelude)) + headers + payload
    return frame + pack("!I", crc32(frame))


@pytest.mark.usefixtures("native_endpoint_runtime")
@pytest.mark.parametrize(("target", "failure", "error_type", "sends", "waits"), (
    *((target, None, None, 1, []) for target in ("plain", "model_arn", "configured_arn")),
    ("stream", None, None, 1, []), ("stream_eof", None, InterruptedStreamError, 2, [0]),
    ("guardrail", None, None, 1, []), ("guardrail_blocked", None, ValueError, 1, []),
    ("stream_cancel", None, asyncio.CancelledError, 1, []),
    *(("stream_bad_status", kind, openai.APIStatusError, 3, [0.123, 0.123])
      for kind in (httpx.ReadTimeout, httpx.RemoteProtocolError)),
    ("stream_error", "modelStreamErrorException", openai.BadRequestError, 1, []),
    ("stream_error", "throttlingException", InterruptedStreamError, 2, [0]),
    ("plain", 400, openai.BadRequestError, 1, []), ("plain", 401, openai.AuthenticationError, 1, []),
    ("plain", (400, "The security token included in the request is invalid"), openai.AuthenticationError, 1, []),
    ("plain", (403, "The security token included in the request is invalid"), openai.AuthenticationError, 1, []),
    ("plain", (403, "AccessDeniedException"), openai.PermissionDeniedError, 1, []),
    ("plain", 403, openai.PermissionDeniedError, 1, []), ("plain", 404, openai.NotFoundError, 2, [0]),
    *(("plain", code, openai.APITimeoutError, 2, [0]) for code in (408, 504, httpx.ReadTimeout)),
    ("plain", httpx.ConnectTimeout, openai.APITimeoutError, 1, []),
    ("plain", 429, openai.RateLimitError, 3, [0.123, 0.123]),
    *(("plain", code, openai.APIStatusError, 3, [0.123, 0.123]) for code in (500, 502, 503)),
    ("plain", 529, openai.APIError, 3, [0.123, 0.123]),
    ("plain", 302, openai.APIConnectionError, 3, [0.123, 0.123]),
    ("plain", httpx.ConnectError, openai.APIConnectionError, 6, [0.5, 0.5]),
    ("plain", httpx.ReadError, openai.APIConnectionError, 3, [0.5, 0.5]),
))
async def test_prepared_bedrock_converse_uses_owned_sigv4(
    monkeypatch, caplog, target, failure, error_type, sends, waits,
):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_aws")
    from pr_agent.algo.ai_handlers import agent_ai_handler
    from pr_agent.algo.ai_handlers.providers.bedrock_converse import BedrockSigV4Credentials

    streaming, guarded = target.startswith("stream"), target.startswith("guardrail")
    sonnet = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    arn = f"arn:aws:bedrock:eu-west-1:123456789012:inference-profile/{sonnet}"
    model = "bedrock/converse/" + (arn if target == "model_arn" else sonnet)
    endpoint = "https://bedrock-fixture.invalid"
    settings = _make_settings({
        "aws.AWS_ACCESS_KEY_ID": "owned-key", "aws.AWS_SECRET_ACCESS_KEY": "owned-secret",
        "aws.AWS_SESSION_TOKEN": "owned-session", "aws.AWS_REGION_NAME": "us-east-1", "config.model": model,
        "aws.AWS_BEDROCK_RUNTIME_ENDPOINT": endpoint, "litellm.model_id": arn if target == "configured_arn" else None,
        "BEDROCK.GUARDRAIL_IDENTIFIER": "fixtureid" if guarded else "",
        "BEDROCK.GUARDRAIL_VERSION": "DRAFT" if guarded else "", "BEDROCK.GUARDRAIL_TRACE": "enabled_full",
    })
    settings.config.ai_timeout = 7.25
    settings.config.get = {"max_output_tokens": 8192 if streaming or target == "model_arn" else 0,
                           "num_retries": 2, "retry_same_model_on_timeout": bool(waits)}.get
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    for module in (litellm_handler, litellm_helpers):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    handler = LiteLLMAIHandler()
    if streaming:
        monkeypatch.setattr(handler, "_requires_streaming", lambda model: True)
    plans, routes = _record_prepared_chat(monkeypatch, handler)
    dispatch = AsyncMock(wraps=handler._acompletion)
    monkeypatch.setattr(handler, "_acompletion", dispatch)
    legacy_sleep, candidate_sleep = AsyncMock(), AsyncMock()
    monkeypatch.setattr(handler._chat_completion_with_retry.retry, "sleep", legacy_sleep)
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **kwargs: lambda state: 0.5)
    captured, closed, blocked = [], [], asyncio.Event()
    stop_reason = {"model_arn": "content_filtered", "configured_arn": "malformed_model_output",
                   "stream": "max_tokens", "guardrail_blocked": "guardrail_intervened"}.get(target, "end_turn")
    tokens = {
        "inputTokens": 5, "outputTokens": 2, "totalTokens": 17, "cacheReadInputTokens": 7, "cacheWriteInputTokens": 3,
    }

    class Wire(httpx.AsyncByteStream):
        async def __aiter__(self):
            if target == "stream_bad_status":
                raise failure("upstream private detail", request=captured[-1])
            data = _converse_stream_frame("messageStart", {"role": "assistant"})
            for index, text in enumerate(("  owned-\n", "answer  ")):
                data += _converse_stream_frame(
                    "contentBlockDelta", {"contentBlockIndex": index, "delta": {"text": text}},
                )
                data += _converse_stream_frame("contentBlockStop", {"contentBlockIndex": index})
            if target == "stream":
                data += _converse_stream_frame("messageStop", {"stopReason": stop_reason})
                data += _converse_stream_frame("metadata", {"usage": tokens, "metrics": {"latencyMs": 3}})
            if target == "stream_error":
                data += _converse_stream_frame(failure, {"message": "upstream private detail"}, exception=True)
            for index in range(0, len(data), 19):
                yield data[index:index + 19]
            if target == "stream_cancel":
                blocked.set()
                await asyncio.Future()

        async def aclose(self):
            closed.append(self)

    async def invoke(call):
        if target != "stream_cancel":
            return await call
        task = asyncio.create_task(call)
        await asyncio.wait_for(blocked.wait(), timeout=2)
        blocked.clear()
        task.cancel()
        return await task

    def send(request):
        captured.append(request)
        if streaming:
            status = 503 if target == "stream_bad_status" else 200
            return httpx.Response(status, headers={"content-type": "application/vnd.amazon.eventstream",
                                                   "Retry-After": "0.123"}, stream=Wire())
        if failure:
            if isinstance(failure, type):
                raise failure("upstream private detail", request=request)
            status, message = failure if isinstance(failure, tuple) else (failure, "rejected")
            return httpx.Response(status, headers={"Retry-After": "0.123", "X-Private": "private header"},
                                  json={"message": f"{message} upstream private detail"})
        return httpx.Response(200, request=request, json={
            "output": {"message": {"role": "assistant", "content": [{"text": "  owned-answer  "}]}},
            "stopReason": stop_reason, "metrics": {"latencyMs": 3},
            "usage": tokens, "trace": {"guardrail": {"modelOutput": ["private guardrail trace"]}} if guarded else {},
        })

    transport = httpx.MockTransport(send)
    run = init_run_details()
    legacy_type = MidStreamFallbackError if streaming and error_type is InterruptedStreamError else error_type
    with monkeypatch.context() as legacy, (pytest.raises(legacy_type) if legacy_type else nullcontext()) as upstream:
        legacy.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: transport)
        result = await invoke(handler.chat_completion(model, "synthetic-system", "synthetic-prompt"))
    assert len(captured) == sends and len(plans) == len(routes) == len(waits) + 1
    closed.clear()
    args = dispatch.await_args.kwargs
    credentials = BedrockSigV4Credentials(
        args["aws_region_name"], args["aws_access_key_id"], args["aws_secret_access_key"], args["aws_session_token"],
    )
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "foreign-bearer")
    monkeypatch.setenv("AWS_PROFILE", "foreign-profile")
    monkeypatch.setenv("AWS_REGION", "foreign-region")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "foreign-key")
    monkeypatch.setattr("botocore.session.Session.create_client", MagicMock(side_effect=AssertionError))
    clients = [httpx.AsyncClient(transport=transport, auth=("foreign-http-key", "foreign-http-secret"))
               for _ in range(len(waits) + 1)]

    async def assert_trace_removed(*args, **kwargs):
        states = await run_agent_attempt(*args, **kwargs)
        assert not guarded or "trace" not in states[-1].response_metadata
        return states

    monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", assert_trace_removed)

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        return await complete_prepared_chat(
            plans[0], routes[0], base_url=args["aws_bedrock_runtime_endpoint"], api_key="",
            bedrock_credentials=credentials, http_client_factory=client_factory,
        )
    client_factory = iter(clients).__next__
    attempt.retry.sleep = candidate_sleep
    caplog.clear()
    with caplog.at_level("DEBUG"), (pytest.raises(error_type) if error_type else nullcontext()) as caught:
        completed, usage = await invoke(attempt())
    for sleep in (legacy_sleep, candidate_sleep):
        assert [entry.args[0] for entry in sleep.await_args_list] == waits
    assert all(client.is_closed for client in clients) and len(captured) == 2 * sends
    assert not any(value in caplog.text for value in (
        "synthetic-prompt", "owned-answer", "owned-session", "upstream private detail", "private header",
        "private guardrail trace",
    ))
    expected_path = quote(arn if target in ("model_arn", "configured_arn") else sonnet, safe="")
    operation = "converse-stream" if streaming else "converse"
    expected_guardrail = {"guardrailIdentifier": "fixtureid", "guardrailVersion": "DRAFT", "trace": "enabled_full"}
    assert json.loads(captured[0].content).get("guardrailConfig") == (expected_guardrail if guarded else None)
    for request in captured:
        assert str(request.url) == f"{endpoint}/model/{expected_path}/{operation}" and request.method == "POST"
        assert json.loads(request.content) == json.loads(captured[0].content)
        auth = request.headers["Authorization"]
        assert auth.startswith("AWS4-HMAC-SHA256 Credential=owned-key/")
        region = "eu-west-1" if target in ("model_arn", "configured_arn") else "us-east-1"
        assert f"/{region}/bedrock/aws4_request" in auth
        assert request.headers["X-Amz-Security-Token"] == "owned-session"
        assert set(request.extensions["timeout"].values()) == {7.25}
    if target == "guardrail_blocked":
        expected_error = f"Bedrock guardrail fixtureid (version DRAFT) blocked the {model} request"
        assert str(caught.value) == str(upstream.value) == expected_error and run.num_ai_calls == 0
        return
    if caught:
        error = caught.value
        if streaming:
            assert len(closed) == sends and type(error) is error_type
        if streaming and target != "stream_bad_status":
            assert getattr(error, "status_code", None) == getattr(upstream.value, "status_code", None)
            assert not getattr(error, "body", None)
            assert "upstream private detail" not in str(error)
            return
        assert type(error) is error_type and error.status_code == upstream.value.status_code
        assert error.__context__ is None and error.body is None
        assert not error.request.content and set(error.request.headers) <= {"content-length"}
        assert "upstream private detail" not in str(error)
        if not streaming and isinstance(failure, type):
            assert type(error.__cause__) is failure and "upstream private detail" not in str(error.__cause__)
            assert set(error.__cause__.request.headers) <= {"content-length"} and not error.__cause__.request.content
        else:
            assert not error.response.content and dict(error.response.headers) == {"retry-after": "0.123"}
        return
    expected = (("  owned-\nanswer  ", "length") if streaming
                else ("  owned-answer  ", "content_filter" if target == "model_arn" else "stop"))
    assert (completed.text, completed.finish_reason) == result == expected
    if streaming:
        assert len(closed) == 1 and captured[0].content == captured[-1].content
        assert usage["input_token_details"] == {"cache_creation": 3, "cache_read": 7}
    counts = usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]
    assert counts == (run.prompt_tokens, run.completion_tokens, run.total_tokens) == (15, 2, 17)


@pytest.mark.parametrize(
    ("api_base", "expected"),
    (
        ("https://gateway.ai.cloudflare.com/v1/account/gateway/azure-openai/resource", True),
        ("https://eu.gateway.ai.cloudflare.com/v1/account/gateway/azure-openai/resource", True),
        ("https://owned.example/?next=gateway.ai.cloudflare.com", False),
        ("https://owned.example/gateway.ai.cloudflare.com/v1/account", False),
        ("https://gateway.ai.cloudflare.com.owned.example/v1", False),
        ("https://owned.openai.azure.com", False),
        (None, False),
    ),
)
def test_cloudflare_gateway_matches_the_host_not_the_string(api_base, expected):
    assert litellm_handler._is_cloudflare_gateway(api_base) is expected
