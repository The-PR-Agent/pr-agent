"""Native model request isolation, failure classification and retry contracts."""

import asyncio
import json
from binascii import crc32
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import partial
from itertools import product
from struct import pack
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, quote

import httpx
import openai
import pytest
from anyio import BrokenResourceError, EndOfStream
from dynaconf import Dynaconf

from pr_agent.algo.ai_handlers import agent_ai_handler, completion_retry
from pr_agent.algo.ai_handlers.agent_ai_handler import (
    AgentAIHandler,
    CompletionResult,
    complete_agent_attempt,
    complete_prepared_chat,
    probe_prepared_chat,
)
from pr_agent.algo.ai_handlers.completion_errors import EmptyTruncatedResponseError, InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_results import normalize_finish_reason
from pr_agent.algo.ai_handlers.providers import azure_oidc, gemini_developer_cost
from pr_agent.algo.ai_handlers.providers.azure_oidc import AzureOIDCExchange
from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import BedrockSigV4Credentials
from pr_agent.algo.ai_handlers.providers.openai_compatible import build_openai_chat_model
from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
from pr_agent.algo.run_details import init_run_details
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from tests.unittest._sdk_llm_responses import (
    _sdk_chat_event,
    _sdk_chat_response,
    _sdk_responses_response,
)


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
        "ai": type("AI", (), {
            "extra_headers": overrides.get("AI.EXTRA_HEADERS"),
            "get": lambda self, key, default=None: default,
        })(),
        "get": lambda self, key, default=None: overrides.get(key, default),
    })()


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


_MISTRAL_CHAT = ("mistral/mistral-small-latest", "MISTRAL", "MISTRAL_AZURE_API_BASE")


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
        {"base_url": "https://a.gateway.ai.cloudflare.com./v1"},
        {"base_url": "https://gateway.ai.cloudflare.com/v1"}, {"auth_token": "t"}, {"mantle_region": "us-east-1"},
    )),
))
async def test_prepared_text_completion_rejects_unverified_requests(azure, plan, extra):
    plan, route, kwargs = _text_completion_prepared(azure, plan)
    transport = httpx.MockTransport(lambda request: pytest.fail("Unexpected text completion request"))
    with pytest.raises(ValueError):
        await complete_prepared_chat(plan, route, http_client_factory=lambda: httpx.AsyncClient(transport=transport),
                                     **(kwargs | extra))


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


_FOREIGN = {"auth": ("f", "f"), "params": {"f": "f"}, "cookies": {"f": "f"}, "headers": {"X-Foreign-Key": "f"}}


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


@pytest.mark.parametrize(("reason", "finish_reason"), (
    (None, "stop"), ("max_output_tokens", "length"), ("content_filter", "content_filter"), ("reconnect", "stop"),
))
@pytest.mark.parametrize(("name", "effort", "version", "use_httpx2"), (
    ("gpt-4o", None, None, False), ("gpt-6.1-sol", "high", None, False), ("gpt-6-luna", "max", None, False),
    ("o3", "xhigh", None, False), ("o4-mini", "low", None, False), ("gpt-4o", None, "2025-04-01-preview", False),
    ("gpt-4o", None, "v1", False), ("gpt-6-luna", "max", None, True),
))
async def test_prepared_responses_isolates_client_defaults(
    monkeypatch, reason, finish_reason, name, effort, version, use_httpx2,
):
    provider, origin = ("azure" if version else "openai"), "https://responses.invalid"
    model, endpoint = f"{provider}/responses/{name}", origin if version else f"{origin}/v1"
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    request = CompletionRequest(
        model, model, messages, 30, False, temperature=None if effort else 0,
        reasoning_effort=effort, max_completion_tokens=8192, user="x" * 90,
    )
    route = CompletionRoute(provider, provider, model)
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
    result, usage = await complete_prepared_chat(
        request, route, base_url=endpoint, api_key="owned-key", api_version=version,
        extra_headers=None if version else {"OpenAI-Organization": "owned-org"},
        http_client_factory=lambda: native_http.AsyncClient(
            transport=native_http.MockTransport(send), auth=("f", "f"),
            params={"f": "f"}, cookies={"f": "f"}, headers={"X-Foreign-Key": "f"}, follow_redirects=True,
        ),
    )
    assert sent == [sent[0]] * (2 if reason == "reconnect" else 1)
    assert sent[0][2:] == (("owned-key", None) if version else ("Bearer owned-key", "owned-org"))
    assert {k: sent[0][0][k] for k in ("user", "max_output_tokens")} == {"user": "x" * 64, "max_output_tokens": 8192}
    assert (sent[0][0].get("reasoning"), "temperature" in sent[0][0]) == (effort and {"effort": effort}, not effort)
    assert (result.text, result.finish_reason) == (" partial ", finish_reason)
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (1, 2, 3)


@pytest.mark.parametrize(("streaming", "returned", "today", "extra_usage", "expected"), (
    *((streaming, returned, today, extra_usage, expected)
      for streaming, (returned, today, extra_usage, expected) in product((False, True), (
          ("gemini-3.8-flash", date(2026, 12, 31), {}, "0.001725"),
          ("gemini-3.8-flash", date(2027, 1, 1), {}, "0.00345"),
          ("gemini-3.7-flash", date(2026, 12, 31), {}, None),
          ("gemini-3.8-flash", date(2026, 12, 31), {"cachedContentTokenCount": 2100}, None),
      ))),
))
async def test_gemini_text_wire_and_verified_cost(monkeypatch, streaming, returned, today, extra_usage, expected):
    monkeypatch.setattr(gemini_developer_cost, "_utc_today", lambda: today)
    settings = _make_settings({"config.output_run_cost": True})
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    monkeypatch.setenv("GOOGLE_API_KEY", "late-google-key")
    model = "gemini/gemini-3.8-flash"
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    request = CompletionRequest(model, model, messages, 30, streaming, reasoning_effort="high", max_tokens=8192)
    route = CompletionRoute("gemini", "gemini", model)
    sent = []
    visible = " visible text "
    payload = {
        "modelVersion": returned,
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": visible}, {"text": "private thought", "thought": True}]},
            "finishReason": "STOP",
            "index": 0,
        }],
        "usageMetadata": {
            "promptTokenCount": 2000, "cachedContentTokenCount": 500, "candidatesTokenCount": 100,
            "thoughtsTokenCount": 50, "totalTokenCount": 2150, **extra_usage,
        },
    }

    def respond(wire):
        sent.append(wire)
        suffix = "streamGenerateContent?alt=sse" if streaming else "generateContent"
        assert str(wire.url) == f"https://generativelanguage.googleapis.com/v1alpha/models/gemini-3.8-flash:{suffix}"
        assert wire.headers.get_list("x-goog-api-key") == ["owned-key"]
        assert wire.headers.get_list("x-owned") == ["request"]
        assert not {"authorization", "cookie", "x-foreign-key"} & set(wire.headers)
        assert json.loads(wire.content)["generationConfig"]["max_output_tokens"] == 8192
        if streaming:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {json.dumps(payload)}\n\n")
        return httpx.Response(200, json=payload)

    result, usage = await complete_prepared_chat(
        request, route, base_url="https://generativelanguage.googleapis.com/v1alpha", api_key="owned-key",
        extra_headers={"X-Owned": "request"}, http_client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(respond), auth=("foreign", "foreign"),
            params={"foreign": "foreign"}, cookies={"foreign": "foreign"}, headers={"X-Foreign-Key": "foreign"},
        ),
    )
    assert len(sent) == 1
    assert (result.text, result.finish_reason) == (visible, "stop")
    assert [usage[key] for key in ("input_tokens", "output_tokens", "total_tokens")] == [2000, 150, 2150]
    assert result.cost_usd == (Decimal(expected) if expected else None)



@pytest.mark.parametrize(("setting", "value"), (
    ("AI.BASE_MODELS", {"opaque-model": "fixture-secret"}),
    ("AI.SERVICE_CALLBACK", ["fixture-secret"]),
))
def test_configured_native_handler_refuses_legacy_controls(monkeypatch, setting, value):
    settings = _make_settings({setting: value})
    client = MagicMock()
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    with pytest.raises(ValueError, match="does not support the configured") as failure:
        AgentAIHandler.from_settings(http_client_factory=client)
    assert setting in str(failure.value) and "fixture-secret" not in str(failure.value)
    client.assert_not_called()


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
    settings = _make_settings()
    settings.config.get = {"num_retries": 2, "retry_same_model_on_timeout": bool(waits)}.get
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    request = CompletionRequest(model, model, messages, 30, False, temperature=0.2)
    route = CompletionRoute("bedrock_mantle", "bedrock_mantle", model)
    graphs, candidate_sleep = AsyncMock(wraps=agent_ai_handler.run_agent_attempt), AsyncMock()
    monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", graphs)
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
    clients = [httpx.AsyncClient(transport=transport, auth=("foreign", "foreign")) for _ in waits + [0]]

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        return await complete_prepared_chat(
            request, route, base_url="", api_key="", auth_token="owned-bearer", mantle_region="us-east-1",
            http_client_factory=factory,
        )

    factory = iter(clients).__next__
    attempt.retry.sleep = candidate_sleep
    caplog.set_level("DEBUG")
    caplog.clear()
    with (pytest.raises(error_type) if error_type else nullcontext()) as caught:
        candidate_result, _ = await attempt()
    assert len(captured) == sends and graphs.await_count == len(clients) and all(c.is_closed for c in clients)
    assert [call.args[0] for call in candidate_sleep.await_args_list] == waits
    assert {json.dumps(json.loads(request.content), sort_keys=True) for request in captured} == {
        json.dumps(json.loads(captured[0].content), sort_keys=True)}
    assert all(request.headers.get("authorization") == "Bearer owned-bearer" for request in captured)
    if not caught:
        assert (candidate_result.text, candidate_result.finish_reason) == ("ok", "stop")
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
    streaming, guarded = target.startswith("stream"), target.startswith("guardrail")
    sonnet = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    arn = f"arn:aws:bedrock:eu-west-1:123456789012:inference-profile/{sonnet}"
    model = "bedrock/converse/" + (arn if target == "model_arn" else sonnet)
    endpoint = "https://bedrock-fixture.invalid"
    settings = _make_settings({"config.model": model})
    settings.config.get = {"num_retries": 2, "retry_same_model_on_timeout": bool(waits)}.get
    region = "eu-west-1" if target in ("model_arn", "configured_arn") else "us-east-1"
    credentials = BedrockSigV4Credentials(region, "owned-key", "owned-secret", "owned-session")
    messages = [{"role": "system", "content": "synthetic-system"}, {"role": "user", "content": "synthetic-prompt"}]
    plan = CompletionRequest(
        model, model, messages, 7.25, streaming, temperature=0.2,
        max_tokens=8192 if streaming or target == "model_arn" else None,
        bedrock_model_id=arn if target == "configured_arn" else None,
        bedrock_guardrail_config={"guardrailIdentifier": "fixtureid", "guardrailVersion": "DRAFT",
                                  "trace": "enabled_full"} if guarded else None,
    )
    route = CompletionRoute("bedrock", "bedrock", model)
    candidate_sleep = AsyncMock()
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
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "foreign-bearer")
    monkeypatch.setenv("AWS_PROFILE", "foreign-profile")
    monkeypatch.setenv("AWS_REGION", "foreign-region")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "foreign-key")
    monkeypatch.setattr("botocore.session.Session.create_client", MagicMock(side_effect=AssertionError))
    clients = [httpx.AsyncClient(transport=transport, auth=("foreign-http-key", "foreign-http-secret"))
               for _ in range(len(waits) + 1)]

    original_attempt = agent_ai_handler.run_agent_attempt

    async def assert_trace_removed(*args, **kwargs):
        states = await original_attempt(*args, **kwargs)
        assert not guarded or "trace" not in states[-1].response_metadata
        return states

    monkeypatch.setattr(agent_ai_handler, "run_agent_attempt", assert_trace_removed)

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        return await complete_prepared_chat(
            plan, route, base_url=endpoint, api_key="",
            bedrock_credentials=credentials, http_client_factory=client_factory,
        )
    client_factory = iter(clients).__next__
    attempt.retry.sleep = candidate_sleep
    caplog.clear()
    with caplog.at_level("DEBUG"), (pytest.raises(error_type) if error_type else nullcontext()) as caught:
        completed, usage = await invoke(attempt())
    assert [entry.args[0] for entry in candidate_sleep.await_args_list] == waits
    assert all(client.is_closed for client in clients) and len(captured) == sends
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
        assert str(caught.value) == expected_error
        return
    if caught:
        error = caught.value
        if streaming:
            assert len(closed) == sends and type(error) is error_type
        if streaming and target != "stream_bad_status":
            assert not getattr(error, "body", None)
            assert "upstream private detail" not in str(error)
            return
        assert type(error) is error_type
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
    assert (completed.text, completed.finish_reason) == expected
    if streaming:
        assert len(closed) == 1 and captured[0].content == captured[-1].content
        assert usage["input_token_details"] == {"cache_creation": 3, "cache_read": 7}
    counts = usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]
    assert counts == (15, 2, 17)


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
    name = "google/gemini-2.5-pro:floor" if floor else "openrouter/auto"
    model = f"openrouter/{name}"
    endpoint = "https://openrouter-fixture.invalid/api/v1"
    settings = _make_settings({"config.output_run_cost": floor})
    settings.config.get = {"num_retries": 2}.get
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    headers = {"HTTP-Referer": "https://owned.invalid", "X-Title": "Legacy",
               "X-OpenRouter-Title": "Owned", "X-Owned": "captured"}
    messages = [{"role": "system", "content": "synthetic-system"}, {"role": "user", "content": "synthetic-prompt"}]
    plan = CompletionRequest(
        model, model, messages, 30, bool(stream), temperature=0.2, max_tokens=8192 if floor else None,
        user="synthetic-router-user" if floor else None,
        openrouter_reasoning={"max_tokens": 2048} if floor else None,
        openrouter_provider={"only": ["google"]} if floor else None,
    )
    route = CompletionRoute("openrouter", "openrouter", model)
    captured, closed = [], []
    reading, disconnected = asyncio.Event(), asyncio.Event()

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
        if status:
            if isinstance(status, type):
                raise status("upstream private detail", request=request)
            return httpx.Response(http_status, headers={"Retry-After": "7", "X-Private": "private header"},
                                  json={"error": {"code": error_code, "message": "upstream private detail"}})
        if stream and stream != "json":
            media_type = "Text/Event-Stream" if not floor else "text/event-stream"
            return httpx.Response(200, headers={"Content-Type": media_type}, stream=SSE())
        payload = _sdk_chat_response(request, model=name, content="  owned answer  ", finish_reason=finish).json()
        payload["choices"][0]["message"]["reasoning"] = "hidden thought"
        payload["usage"].update(prompt_tokens=10, completion_tokens=2, total_tokens=12, cost=0.0042)
        return httpx.Response(200, json={key: value for key, value in payload.items() if not floor or key != "id"})

    transport = httpx.MockTransport(send)
    wait = AsyncMock()
    monkeypatch.setattr(completion_retry, "wait_random_exponential", lambda **kwargs: lambda state: 0.5)

    async def invoke(completion, expected_error):
        match = "OpenRouter|Connection|timed out" if stream != "cancel" else None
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

    for field in ("API_KEY", "API_BASE", "APP_URL", "APP_TITLE", "HTTP_REFERER", "X_OPEN_ROUTER_TITLE",
                  "X_OPEN_ROUTER_CATEGORIES", "SESSION_ID", "DEBUG"):
        monkeypatch.setenv(f"OPENROUTER_{field}", "foreign")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    clients = [httpx.AsyncClient(transport=transport, auth=("foreign", "foreign")) for _ in range(len(waits) + 1)]
    client_factory = iter(clients).__next__

    @completion_retry.retry_sdk_completion(lambda: settings)
    async def attempt():
        return await complete_prepared_chat(
            plan, route, base_url=endpoint, api_key="owned-key", extra_headers=headers,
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
        code = (
            408 if stream is httpx.ReadTimeout else 429 if stream == "in-band" else 500
        ) if error_type is InterruptedStreamError else 500 if isinstance(status, type) else error_code
        if stream == "json":
            code = 400
        assert error.value.status_code == code
        assert error.value.body is None and not error.value.request.content
        assert set(getattr(error.value, "response", httpx.Response(200)).headers) <= {"retry-after"}
        assert "upstream private detail" not in repr(error.value.__cause__)
    elif not error:
        output, usage = response
        expected = ("  owned\nanswer é  " if stream else "  owned answer  ",
                    "length" if stream and finish == "max_tokens" else finish or "stop")
        assert (output.text, output.finish_reason) == expected
        if stream:
            assert usage["input_token_details"] == {"cache_read": 1}
            assert usage["output_token_details"] == {"reasoning": 1}
        assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (10, 2, 12)
        assert output.cost_usd == (Decimal("0.0042") if floor else None)
    assert graph.await_count == len(clients)
    assert all(client.is_closed for client in clients)
    assert len(closed) == (sends if stream and stream != "json" and not status else 0)
    assert not any(value in caplog.text for value in ("owned-key", "owned answer", "hidden thought", "synthetic-prompt",
                                                       "upstream private detail", "private header"))
    assert len(captured) == sends
    for wire in captured:
        body = json.loads(wire.content)
        assert (wire.method, str(wire.url)) == ("POST", f"{endpoint}/chat/completions")
        assert body == json.loads(captured[0].content)
        assert body["model"] == name and body.get("user") == plan.user
        assert wire.headers.get_list("authorization") == ["Bearer owned-key"]
        assert {name: wire.headers.get(name) for name in headers} == headers
        assert not {"x-session-id", "traceparent", "x-openrouter-categories"} & set(wire.headers)


@pytest.mark.parametrize("version", ("2024-06-01", "v1"))
@pytest.mark.parametrize(("case", "scope"), (
    ("token", None), ("key", ""), ("header", "owned-scope"),
    ("401", None), ("missing_token", None), ("missing_expiry", None),
))
async def test_prepared_azure_oidc_exchanges_and_reuses_owned_credential(monkeypatch, version, case, scope):
    now = 0.0
    monkeypatch.setattr(azure_oidc, "monotonic", lambda: now)
    monkeypatch.setattr(azure_oidc, "_sdk_auth", azure_oidc._AzureTokenCache())
    monkeypatch.setattr(azure_oidc, "_exchange_tokens", azure_oidc._AzureTokenCache())
    key = "" if case == "token" else "owned-key"
    explicit = {"Authorization": "Bearer owned-header"} if case == "header" else {}
    selector = "oidc/env/PR_AGENT_TEST_OWNED_ASSERTION"
    monkeypatch.setenv("PR_AGENT_TEST_OWNED_ASSERTION", "rotated-assertion")
    monkeypatch.setenv("AZURE_AD_TOKEN", "oidc/env/PR_AGENT_TEST_FOREIGN_ASSERTION")
    monkeypatch.setenv("AZURE_CLIENT_ID", "foreign-client")
    base_url = "https://azure-oidc.invalid"
    endpoint = (
        f"{base_url}/openai/v1/chat/completions" if version == "v1"
        else f"{base_url}/openai/deployments/deployed-blue/chat/completions?api-version={version}"
    )
    exchanged, sent = [], []

    def exchange(request):
        exchanged.append(request)
        assert str(request.url) == "https://entra.invalid/owned-tenant/oauth2/v2.0/token"
        assert not {"authorization", "api-key", "cookie"} & set(request.headers)
        assert set(request.extensions["timeout"].values()) == {11.0}
        assert parse_qs(request.content.decode(), keep_blank_values=True) == {
            "client_id": ["owned-client"], "grant_type": ["client_credentials"],
            "scope": ["https://cognitiveservices.azure.com/.default" if scope is None else scope],
            "client_assertion_type": ["urn:ietf:params:oauth:client-assertion-type:jwt-bearer"],
            "client_assertion": ["rotated-assertion"],
        }
        if case == "401":
            return httpx.Response(401, json={"error": "invalid_client"})
        data = {"expires_in": 2, "access_token": "owned-token"}
        data.pop({"missing_token": "access_token", "missing_expiry": "expires_in"}.get(case), None)
        return httpx.Response(200, json=data)

    def send(request):
        sent.append(request)
        assert str(request.url) == endpoint and len(exchanged) == 1
        assert set(request.extensions["timeout"].values()) == {11.0}
        expected = explicit.get("Authorization", f"Bearer {key}" if version == "v1" and key else "Bearer owned-token")
        assert request.headers.get_list("authorization") == [expected]
        return _sdk_chat_response(request, model="gpt-4o", content="ok")

    oidc = AzureOIDCExchange("owned-client", "owned-tenant", "https://entra.invalid", scope,
                             lambda: httpx.AsyncClient(transport=httpx.MockTransport(exchange), timeout=11.0))
    model = "azure/deployed-blue"
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    plan = CompletionRequest(model, model, messages, 11.0, False, temperature=0)
    route = CompletionRoute("azure", "azure", model)

    async def complete():
        return await complete_prepared_chat(
            plan, route, base_url=base_url, api_version=version, api_key=key,
            azure_ad_token=selector, extra_headers=explicit, azure_oidc=oidc,
            http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)),
        )

    if case in ("401", "missing_token", "missing_expiry"):
        error_type, status = (openai.AuthenticationError, 401) if case == "401" else (openai.BadRequestError, 422)
        with pytest.raises(error_type) as failure:
            await complete()
        error = failure.value
        assert (error.status_code, error.body, error.request.content) == (status, None, b"")
        assert not completion_retry.should_retry_same_model(error, get_settings=lambda: _make_settings())
        assert exchanged and not sent
        return

    result, usage = await complete()
    assert (result.text, result.finish_reason, usage["total_tokens"]) == ("ok", "stop", 2)
    now = 3.0
    monkeypatch.delenv("PR_AGENT_TEST_OWNED_ASSERTION")
    assert await complete() == (result, usage)
    assert len(exchanged) == 1 and len(sent) == 2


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


@pytest.mark.parametrize("mode", ("cache", "adaptive", "no_usage", "repeated", "eof", "cancel", "key", "bearer"))
async def test_prepared_anthropic_owned_stream_and_cache(monkeypatch, mode):
    httpx2 = pytest.importorskip("httpx2")
    streaming = mode not in ("key", "bearer")
    name = "claude-opus-4-8" if mode == "adaptive" else "claude-sonnet-5"
    model = f"anthropic/{name}"
    cache_point = {"type": "ephemeral", "ttl": "1h"}
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    adaptive = mode == "adaptive"
    plan = CompletionRequest(
        model, model, messages, 30, streaming, max_tokens=4096 if adaptive else None,
        cache_control_injection_points=[{"location": "message", "role": "system", "control": cache_point}]
        if mode == "cache" else None,
        thinking={"type": "adaptive"} if adaptive else None,
        output_config={"effort": "high"} if adaptive else None,
    )
    route = CompletionRoute("anthropic", "anthropic", model)
    api_key = "" if mode == "bearer" else "owned-key"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "late-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "late-bearer")
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE", "content")
    sent, closed = [], []
    reading, disconnected = asyncio.Event(), asyncio.Event()
    content = "  ok  "
    blocks = [{"type": "text", "text": content}]
    if adaptive:
        blocks.insert(0, {"type": "thinking", "thinking": "hidden thought", "signature": "fixture"})
    payload = {
        "id": "owned-message", "type": "message", "role": "assistant", "model": name,
        "content": blocks, "stop_reason": "max_tokens" if adaptive else "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def respond(wire):
        sent.append(wire)
        assert (wire.method, str(wire.url)) == ("POST", "https://api.anthropic.com/v1/messages")
        assert wire.headers.get_list("x-api-key") == ([api_key] if api_key else [])
        assert wire.headers.get_list("authorization") == ([] if api_key else ["Bearer owned-bearer"])
        assert wire.headers.get_list("x-owned") == ["captured"]
        assert not {"cookie", "x-foreign-key", "traceparent"} & set(wire.headers)
        body = json.loads(wire.content)
        assert body["max_tokens"] == (4096 if adaptive else 128_000)
        assert bool(body.get("stream")) is streaming
        if mode == "cache":
            assert body["system"] == [{"type": "text", "text": "sys", "cache_control": cache_point}]
        if adaptive:
            assert body["thinking"] == {"type": "adaptive"} and body["output_config"] == {"effort": "high"}
            assert "temperature" not in body
        if streaming:
            return _sdk_anthropic_stream(httpx2, wire, mode, payload, reading, closed, disconnected)
        return httpx2.Response(200, request=wire, json=payload)

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond), auth=("foreign", "foreign"),
                               params={"foreign": "f"}, cookies={"foreign": "f"}, headers={"X-Foreign-Key": "f"})
    attempt = complete_prepared_chat(
        plan, route, base_url="https://api.anthropic.com", api_key=api_key, auth_token="owned-bearer",
        extra_headers={"X-Owned": "captured"}, http_client_factory=lambda: client,
    )
    if mode == "eof":
        with pytest.raises(InterruptedStreamError):
            await attempt
    elif mode == "cancel":
        task = asyncio.create_task(attempt)
        try:
            await asyncio.wait_for(reading.wait(), 5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await asyncio.wait_for(disconnected.wait(), 5)
    else:
        result, usage = await attempt
        assert (result.text, result.finish_reason) == (content, "length" if adaptive else "stop")
        counts = {"no_usage": (15, 1, 16), "repeated": (19, 2, 21)}.get(mode, (15, 4, 19))
        assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (
            counts if streaming else (1, 1, 2)
        )
    assert len(sent) == 1 and len(closed) == int(streaming) and client.is_closed


@pytest.mark.parametrize(("model", "base_url", "served", "usage_fields", "expected"), (
    ("mistral/mistral-small-latest", "https://api.mistral.ai", "mistral-small-2603",
     {"service_tier": "standard", "prompt_tokens_details": {"cached_tokens": 64}}, ".00000756"),
    *(("mistral/mistral-medium-latest", "https://api.mistral.ai/v1/", served,
       {"service_tier": "standard", **extra}, cost)
      for served, extra, cost in (
          ("mistral-medium-2604", {}, ".000165"),
          ("mistral-medium-3-5", {"prompt_tokens_details": {"cached_tokens": 64}}, ".0000786"),
          ("mistral-medium-latest", {}, None),
          ("mistral-small-2603", {}, None),
          ("mistral-medium-2604", {"cache_read_input_tokens": 1}, None),
          ("mistral-medium-2604", {"prompt_tokens_details": {"cached_tokens": 101}}, None),
      )),
    ("xai/grok-3-mini", "https://api.x.ai/v1/chat/completions/", "grok-3-mini",
     {"cost_in_usd_ticks": 10000}, ".000001"),
    ("xai/grok-3-mini", "https://api.x.ai/v1", "grok-3-mini",
     {"cost_in_usd_ticks": 37756000, "cost": 0.03}, ".0037756"),
    ("xai/grok-3-mini", "https://api.x.ai/v1", "grok-3-mini",
     {"cost_in_usd_ticks": 1, "response_cost": 0.02, "cost": 0.03}, ".02"),
    ("xai/grok-3-mini", "https://relay.invalid/v1", "grok-3-mini", {"cost_in_usd_ticks": 10000}, None),
    ("cerebras/gpt-oss-120b", "https://api.cerebras.ai/v1", "gpt-oss-120b", {}, ".0000365"),
    ("together_ai/meta-models/Muse-Glimmer-30B", "https://api.together.ai/v1", "meta-models/Muse-Glimmer-30B",
     {"cached_tokens": 64}, ".00001816"),
))
async def test_compatible_chat_uses_verified_cost_and_captured_headers(monkeypatch, model, base_url, served,
                                                                 usage_fields, expected):
    settings = _make_settings({"config.output_run_cost": True})
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    provider, name = model.split("/", 1)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    plan = CompletionRequest(model, model, messages, 30, False, 0.2)
    route = CompletionRoute(provider, provider, model)
    sent = []

    def respond(wire):
        sent.append(wire)
        assert wire.headers.get_list("authorization") == ["Bearer owned-key"]
        assert wire.headers.get_list("x-owned") == ["captured"]
        origin = base_url.rstrip("/").removesuffix("/chat/completions").removesuffix("/v1")
        assert str(wire.url) == f"{origin}/v1/chat/completions"
        body = json.loads(wire.content)
        assert wire.method == "POST" and body["model"] == name and "stream" not in body
        return _sdk_chat_response(
            wire, model=served, content=" visible ", prompt_tokens=100, completion_tokens=2,
            total_tokens=102, **usage_fields,
        )

    result, usage = await complete_prepared_chat(
        plan, route, base_url=base_url, api_key="owned-key", extra_headers={"X-Owned": "captured"},
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    assert len(sent) == 1 and (result.text, result.finish_reason) == (" visible ", "stop")
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (100, 2, 102)
    assert result.cost_usd == (Decimal(expected) if expected is not None else None)


@pytest.mark.parametrize(("identifier", "version", "trace"), (
    ("fixture-id", "", "disabled"), ("", "1", "disabled"), ("fixture-id", "1", "invalid"),
))
def test_configured_bedrock_guardrail_requires_complete_known_controls(identifier, version, trace):
    settings = _make_settings({
        "BEDROCK.GUARDRAIL_IDENTIFIER": identifier,
        "BEDROCK.GUARDRAIL_VERSION": version,
        "BEDROCK.GUARDRAIL_TRACE": trace,
    })
    with pytest.raises(ValueError, match="BEDROCK.GUARDRAIL"):
        agent_ai_handler._capture_bedrock_guardrail(settings)


@pytest.mark.parametrize(("setting", "value"), (
    ("AI.MODEL_ID", "fixture-invalid-profile"),
    ("AI.MODEL_IDS", {"model": "fixture-invalid-profile"}),
))
def test_configured_bedrock_profile_error_names_the_native_setting(monkeypatch, setting, value):
    for name in ("AWS_USE_IMDS", "AWS_PROFILE_NAME", "AWS_ROLE_NAME", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    settings = _make_settings({
        "AWS.AWS_ACCESS_KEY_ID": "fixture-access-key",
        "AWS.AWS_SECRET_ACCESS_KEY": "fixture-secret-key",
        "AWS.AWS_REGION_NAME": "us-east-1",
        setting: value,
    })
    with pytest.raises(ValueError, match=r"AI\.MODEL_ID$"):
        agent_ai_handler._capture_bedrock_route(
            settings, ("bedrock/converse/anthropic.claude-3-5-sonnet-20240620-v1:0",), {},
        )


def test_bedrock_per_model_inference_profile_does_not_replace_another_models_profile(monkeypatch):
    for name in ("AWS_USE_IMDS", "AWS_PROFILE_NAME", "AWS_ROLE_NAME", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    sonnet = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    primary = f"bedrock/converse/{sonnet}"
    fallback = f"bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/{sonnet}"
    mapped = f"arn:aws:bedrock:eu-west-1:123456789012:inference-profile/{sonnet}"
    primary_profile = f"arn:aws:bedrock:us-west-2:123456789012:inference-profile/{sonnet}"
    settings = _make_settings({
        "config.model": primary, "AI.MODEL_ID": primary_profile, "AI.MODEL_IDS": {fallback: mapped},
        "AWS.AWS_ACCESS_KEY_ID": "fixture-key", "AWS.AWS_SECRET_ACCESS_KEY": "fixture-secret",
        "AWS.AWS_REGION_NAME": "us-east-1",
    })
    models = agent_ai_handler._capture_bedrock_route(settings, (primary, fallback), {})["models"]
    assert models[primary]["model_id"] == primary_profile
    assert models[primary]["credentials"].region == "us-west-2"
    assert models[fallback]["model_id"] == mapped
    assert models[fallback]["credentials"].region == "eu-west-1"


@pytest.mark.parametrize("metadata_available", [False, True])
async def test_configured_bedrock_uses_current_ec2_credentials_or_static_fallback(monkeypatch, metadata_available):
    from botocore.credentials import ReadOnlyCredentials

    from pr_agent.algo.ai_handlers.providers.bedrock_sigv4 import BedrockRoleCredentials

    for name in (
        "AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_PROFILE_NAME", "AWS_ROLE_NAME", "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_ROLE_ARN", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_EC2_METADATA_SERVICE_ENDPOINT", "AWS_BEARER_TOKEN_BEDROCK",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_USE_IMDS", "true")
    settings = _make_settings({
        "AWS.AWS_ACCESS_KEY_ID": "fixture-static", "AWS.AWS_SECRET_ACCESS_KEY": "fixture-static-secret",
        "AWS.AWS_REGION_NAME": "us-east-1",
    })
    reads = MagicMock(side_effect=[
        ReadOnlyCredentials(f"fixture-role-{i}", "fixture-role-secret", f"fixture-session-{i}")
        if metadata_available else None for i in (1, 2)
    ])
    monkeypatch.setattr(BedrockRoleCredentials, "read_credentials", reads)
    model = "bedrock/converse/anthropic.claude-3-5-sonnet-20240620-v1:0"
    control = agent_ai_handler._capture_bedrock_route(settings, (model,), {})["models"][model]
    reads.assert_not_called()
    for i in (1, 2):
        resolved = await control["credentials"].for_attempt()
        assert resolved.region == "us-east-1"
        assert resolved.access_key_id == (f"fixture-role-{i}" if metadata_available else "fixture-static")
        assert resolved.session_token == (f"fixture-session-{i}" if metadata_available else None)
    assert reads.call_count == 2


def test_bedrock_imds_mode_preserves_ambient_identity_precedence(monkeypatch):
    for name in ("AWS_PROFILE_NAME", "AWS_ROLE_NAME", "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(name, raising=False)
    env = {
        "AWS_USE_IMDS": "true", "AWS_ACCESS_KEY_ID": "fixture-env-key", "AWS_SECRET_ACCESS_KEY": "fixture-env-secret",
        "AWS_SESSION_TOKEN": "fixture-session", "AWS_SECURITY_TOKEN": "fixture-legacy-session",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    settings = _make_settings({
        "AWS.AWS_ACCESS_KEY_ID": "fixture-config-key", "AWS.AWS_SECRET_ACCESS_KEY": "fixture-config-secret",
        "AWS.AWS_REGION_NAME": "us-east-1",
    })
    model = "bedrock/converse/anthropic.claude-3-5-sonnet-20240620-v1:0"
    credentials = agent_ai_handler._capture_bedrock_route(settings, (model,), {})["models"][model]["credentials"]
    assert credentials.role is None
    assert credentials.access_key_id == "fixture-env-key" and credentials.session_token == "fixture-legacy-session"
    assert credentials.static_fallback.access_key_id == "fixture-config-key"


async def test_bedrock_resigns_once_with_static_credentials_after_managed_access_denied():
    model = "bedrock/converse/anthropic.claude-3-5-sonnet-20240620-v1:0"
    region = "us-east-1"
    endpoint = f"https://bedrock-runtime.{region}.amazonaws.com"
    fallback = BedrockSigV4Credentials(region, "fixture-static", "fixture-static-secret")
    credentials = BedrockSigV4Credentials(
        region, "fixture-role", "fixture-role-secret", "fixture-role-session", static_fallback=fallback,
    )
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(403, json={"message": "redacted-fixture"})
        return httpx.Response(200, json={
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16},
        })

    request = CompletionRequest(
        model, model, [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}], 1, False,
    )
    result, _ = await complete_prepared_chat(
        request, CompletionRoute("bedrock", "bedrock", model), base_url=endpoint, api_key="",
        bedrock_credentials=credentials,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    managed, static = requests
    assert managed.url == static.url and managed.content == static.content
    assert "Credential=fixture-role/" in managed.headers["authorization"]
    assert "Credential=fixture-static/" in static.headers["authorization"]
    assert "x-amz-security-token" not in static.headers
    assert (result.text, result.finish_reason) == ("ok", "stop")


def test_bedrock_container_role_retains_only_its_captured_environment(monkeypatch):
    from pr_agent.algo.ai_handlers.providers import bedrock_sigv4

    provider = MagicMock()
    constructor = MagicMock(return_value=provider, **{
        key: getattr(bedrock_sigv4.ContainerProvider, key)
        for key in ("ENV_VAR", "ENV_VAR_FULL", "ENV_VAR_AUTH_TOKEN", "ENV_VAR_AUTH_TOKEN_FILE")
    })
    monkeypatch.setattr(bedrock_sigv4, "ContainerProvider", constructor)
    environment = {"AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "/v2/creds/fixture", "UNRELATED": "fixture"}
    source = bedrock_sigv4.capture_bedrock_role("us-east-1", environment)
    environment["AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"] = "/v2/creds/other"
    assert source.read_credentials() == provider.load.return_value.get_frozen_credentials.return_value
    constructor.assert_called_once_with(environ={"AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "/v2/creds/fixture"})
    with pytest.raises(ValueError, match="AWS container metadata endpoint"):
        bedrock_sigv4.capture_bedrock_role("us-east-1", {
            "AWS_CONTAINER_CREDENTIALS_FULL_URI": "https://foreign.invalid/token",
        })


def test_bedrock_web_identity_uses_its_captured_role_and_regional_sts(monkeypatch):
    from pr_agent.algo.ai_handlers.providers import bedrock_sigv4

    sts = MagicMock()
    sts.assume_role_with_web_identity.return_value = {"Credentials": {
        "AccessKeyId": "fixture-role-key", "SecretAccessKey": "fixture-role-secret",
        "SessionToken": "fixture-role-token",
        "Expiration": datetime.now(UTC) + timedelta(hours=1),
    }}
    create = MagicMock(return_value=sts)
    monkeypatch.setattr(bedrock_sigv4, "Session", lambda: SimpleNamespace(create_client=create))
    monkeypatch.setattr(bedrock_sigv4, "FileWebIdentityTokenLoader", lambda path: lambda: f"token-from:{path}")
    role = "arn:aws:iam::123456789012:role/fixture"
    source = bedrock_sigv4.capture_bedrock_role("us-east-1", {
        "AWS_WEB_IDENTITY_TOKEN_FILE": "/fixture/token", "AWS_ROLE_ARN": role, "AWS_ROLE_SESSION_NAME": "fixture",
    })
    assert source.read_credentials().access_key == "fixture-role-key"
    assert create.call_args.args == ("sts",)
    assert create.call_args.kwargs["endpoint_url"] == "https://sts.us-east-1.amazonaws.com"
    assert create.call_args.kwargs["config"].proxies == {}
    sts.assume_role_with_web_identity.assert_called_once_with(
        RoleArn=role, RoleSessionName="fixture", WebIdentityToken="token-from:/fixture/token",
    )


@pytest.mark.parametrize(("controls", "expected"), (
    ({}, {"provider": None, "reasoning": None, "max_tokens": 0}),
    ({"provider_only": "google", "max_tokens": "16000"},
     {"provider": {"only": ["google"]}, "reasoning": None, "max_tokens": 16_000}),
    ({"provider_order": ["google", "deepseek"], "allow_fallbacks": "false", "max_tokens": "16k"},
     {"provider": {"order": ["google", "deepseek"], "allow_fallbacks": False}, "reasoning": None, "max_tokens": 0}),
    ({"reasoning_effort": "none", "reasoning_max_tokens": 2048},
     {"provider": None, "reasoning": {"enabled": False}, "max_tokens": 0}),
    ({"reasoning_effort": "high", "reasoning_max_tokens": "2048"},
     {"provider": None, "reasoning": {"max_tokens": 2048}, "max_tokens": 0}),
    ({"reasoning_effort": "max"},
     {"provider": None, "reasoning": {"effort": "xhigh"}, "max_tokens": 0}),
))
def test_configured_openrouter_controls_keep_provider_and_reasoning_precedence(controls, expected):
    settings = _make_settings({"openrouter": controls})
    assert agent_ai_handler._capture_openrouter_controls(settings) == expected


@pytest.mark.parametrize("azure", (False, True))
@pytest.mark.parametrize(("response", "expected"), (
    *(({"choices": [{"text": " ok ", "finish_reason": reason}]}, (" ok ", finish, 12))
      for reason, finish in (("stop", "stop"), ("length", "length"), ("content_filter", "content_filter"),
                             (None, "stop"), ("", "stop"), ("unmapped", "stop"))),
    ({"choices": [{"text": "first"}, {"text": "second", "finish_reason": "length"}]}, ("first", "stop", 12)),
    ({"usage": None}, (" ok ", "stop", None)),
    ({"usage": {"prompt_tokens": 5, "completion_tokens": 7}}, (" ok ", "stop", 12)),
    ({"usage": {}}, (" ok ", "stop", 0)),
    ({"endpoint_path": "/v1/gateway.ai.cloudflare.com"}, (" ok ", "stop", 12)),
    ({"choices": [{"text": " ", "finish_reason": "length"}]}, EmptyTruncatedResponseError),
    *(({"choices": choices}, openai.APIError) for choices in ([], None, "x", ["x"], [{"text": None}], [{"text": 5}])),
    ({"status": 429}, openai.RateLimitError), ({"status": 500}, openai.InternalServerError),
    ({"body": b"<"}, openai.APIError),
))
async def test_prepared_text_completion_response_contract(azure, response, expected):
    response = response.copy()
    endpoint_path = response.pop("endpoint_path", None)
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
    if endpoint_path:
        kwargs["base_url"] = "https://text.invalid" + endpoint_path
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
    assert sent[0].url.host == "text.invalid"
