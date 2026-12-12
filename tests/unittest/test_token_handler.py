import asyncio
import json
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from math import ceil
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from pr_agent.algo import token_handler
from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler, count_prepared_input_tokens
from pr_agent.algo.ai_handlers.providers import bedrock_sigv4
from pr_agent.algo.ai_handlers.request_plan import CompletionRoute

_SIGV4 = partial(bedrock_sigv4.BedrockSigV4Credentials, region="us-east-1", access_key_id="owned-access",
                 secret_access_key="owned-secret")


def _settings(model="primary-model", estimate_factor=0, openai_key=None, anthropic_key=None,
              gemini_key=None, ai_timeout=None, azure_api_type=None, openai_api_base=None,
              deployment_id=None):
    values = {
        "OPENAI.KEY": openai_key, "ANTHROPIC.KEY": anthropic_key, "GOOGLE_AI_STUDIO.GEMINI_API_KEY": gemini_key,
        "OPENAI.API_TYPE": azure_api_type, "OPENAI.API_BASE": openai_api_base, "openai.deployment_id": deployment_id,
        "config.model_token_count_estimate_factor": estimate_factor, "config.ai_timeout": ai_timeout,
    }
    return SimpleNamespace(config=SimpleNamespace(model=model), get=values.get)


def _patch_acount_tokens(monkeypatch, mock):
    import litellm

    monkeypatch.setattr(litellm, "acount_tokens", mock)
    return mock


def _handler(model, tokens=10):
    handler = token_handler.TokenHandler.__new__(token_handler.TokenHandler)
    handler.model, handler.encoder = model, MagicMock()
    handler.encoder.encode.return_value = [0] * tokens
    return handler


def test_no_pr_handler_initializes_zero_prompt_tokens(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings())
    monkeypatch.setattr(token_handler.TokenEncoder, "get_token_encoder", lambda _model=None: MagicMock())

    handler = token_handler.TokenHandler(model="fallback-model")

    assert (handler.model, handler.prompt_tokens) == ("fallback-model", 0)


def test_for_model_rebinds_rendered_prompt_without_mutating_source(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings())
    encoders = {}

    def get_encoder(model=None):
        encoder = SimpleNamespace(model=model, encode=lambda text, disallowed_special=(): list(text))
        return encoders.setdefault(model, encoder)

    monkeypatch.setattr(token_handler.TokenEncoder, "get_token_encoder", get_encoder)
    variables = {"title": "PR"}
    handler = token_handler.TokenHandler(object(), variables, "system {{ title }}", "user")

    fallback_handler = handler.for_model("fallback-model")

    assert handler.for_model("primary-model") is handler
    assert handler.model == "primary-model"
    assert fallback_handler is not handler
    assert fallback_handler.model == "fallback-model"
    assert fallback_handler.vars is variables
    assert fallback_handler.encoder.model == "fallback-model"
    assert fallback_handler.prompt_tokens == len("system PR") + len("user")


def test_for_model_does_not_replace_configured_primary_encoder_cache(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings())
    monkeypatch.setattr(token_handler.TokenEncoder, "_encoder_instance", None)
    monkeypatch.setattr(token_handler.TokenEncoder, "_model", None)
    create_encoder = MagicMock(side_effect=lambda _model: SimpleNamespace(encode=lambda *_args, **_kwargs: []))
    monkeypatch.setattr(token_handler.TokenEncoder, "_create_encoder", staticmethod(create_encoder))
    handler = token_handler.TokenHandler(object(), {}, "system", "user")
    primary_encoder = token_handler.TokenEncoder._encoder_instance

    fallback_handler = handler.for_model("fallback-model")

    assert fallback_handler.encoder is not primary_encoder
    assert token_handler.TokenEncoder._encoder_instance is primary_encoder
    assert token_handler.TokenEncoder._model == "primary-model"
    assert [call.args[0] for call in create_encoder.call_args_list] == ["primary-model", "fallback-model"]


def test_concurrent_model_switch_does_not_hand_out_previous_model_encoder(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings(model="new-model"))
    monkeypatch.setattr(token_handler.TokenEncoder, "_model", "old-model")
    stale_encoder = MagicMock(name="old-model-encoder")
    monkeypatch.setattr(token_handler.TokenEncoder, "_encoder_instance", stale_encoder)

    building, release = threading.Event(), threading.Event()

    def create_encoder(model):
        building.set()
        assert release.wait(5), "test did not release the encoder build"
        return MagicMock(name=f"{model}-encoder")

    monkeypatch.setattr(token_handler.TokenEncoder, "_create_encoder", staticmethod(create_encoder))
    results = []

    def get_new_encoder():
        results.append(token_handler.TokenEncoder.get_token_encoder("new-model"))

    builder, caller = (threading.Thread(target=get_new_encoder) for _ in range(2))
    builder.start()
    assert building.wait(5), "encoder build never started"
    # A new lookup must still see the old model label until the encoder is ready.
    assert token_handler.TokenEncoder._model == "old-model"
    caller.start()
    release.set()
    builder.join(5)
    caller.join(5)
    assert len(results) == 2 and results[0] is results[1] and results[0] is not stale_encoder


def test_concurrent_model_swap_after_unlock_does_not_replace_returned_encoder(monkeypatch):
    """A second request must not be able to swap the cache between the end of the
    critical section and the encoder the first request returns."""
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings(model="model-a"))
    monkeypatch.setattr(token_handler.TokenEncoder, "_model", None)
    monkeypatch.setattr(token_handler.TokenEncoder, "_encoder_instance", None)

    encoders = {name: MagicMock(name=f"{name}-encoder") for name in ("model-a", "model-b")}
    monkeypatch.setattr(token_handler.TokenEncoder, "_create_encoder", staticmethod(encoders.__getitem__))

    @contextmanager
    def interleaving_lock():
        try:
            yield
        finally:
            # Stand in for the second request publishing its entry at unlock.
            token_handler.TokenEncoder._model = "model-b"
            token_handler.TokenEncoder._encoder_instance = encoders["model-b"]

    monkeypatch.setattr(token_handler.TokenEncoder, "_lock", interleaving_lock())
    assert token_handler.TokenEncoder.get_token_encoder("model-a") is encoders["model-a"]


@pytest.mark.parametrize("model,configured_model,key_setting,azure_deployment,routed_model,kind,count", (
    ("gpt-4o", "claude-sonnet-4-6", "openai_key", None, "gpt-4o", "openai_api", 42),
    ("gpt-4o", "gpt-4o", "openai_key", None, "azure/gpt-4o", "azure_tokenizer", 42),
    ("gpt-4o", "gpt-4o", "openai_key", "my-deployment", "azure/my-deployment", "azure_tokenizer", 42),
    ("claude-opus-4-8", "claude-opus-4-8", "anthropic_key", None, "claude-opus-4-8", "anthropic_api", 99),
    ("gemini/gemini-2.5-pro", "gemini/gemini-2.5-pro", "gemini_key", None,
     "gemini/gemini-2.5-pro", "gemini_tokenizer", 77),
))
def test_force_accurate_routes_to_litellm_acount_tokens(
    monkeypatch, model, configured_model, key_setting, azure_deployment, routed_model, kind, count,
):
    api_base = "https://acme.openai.azure.com/" if routed_model.startswith("azure/") else None
    key = ("azure" if api_base else key_setting.removesuffix("_key")) + "-settings-key"
    settings = _settings(model=configured_model, estimate_factor=0.3, openai_api_base=api_base,
                         azure_api_type="azure" if api_base else None, deployment_id=azure_deployment,
                         **{key_setting: key})
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)
    for name in ("AZURE_API_BASE", "AZURE_OPENAI_ENDPOINT", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    response = SimpleNamespace(tokenizer_type=kind, total_tokens=count)
    mock = _patch_acount_tokens(monkeypatch, AsyncMock(return_value=response))
    handler = _handler(model)
    count_args = {"model": routed_model, "messages": [{"role": "user", "content": "patch"}],
                  "system": "system", "api_key": key, "api_base": api_base}
    assert handler.count_tokens("patch", force_accurate=True) == count
    mock.assert_awaited_once_with(**count_args)
    if api_base or model != "gpt-4o":
        mock.reset_mock()
        factory = MagicMock(side_effect=AssertionError("unexpected direct OpenAI client"))
        handler.ai_handler = AgentAIHandler(
            model="gpt-4o", base_url="https://openai-count.invalid/v1", api_key="owned-key",
            timeout=2, http_client_factory=factory,
        )
        assert handler.count_tokens("patch", force_accurate=True) == count
        mock.assert_awaited_once_with(**count_args)
        factory.assert_not_called()


@pytest.mark.parametrize(("model", "outcome"), [
    *(("gpt-4o", outcome) for outcome in (200, 201, 401, 429, 500, "bad-json", "missing", "no-content-type",
      "read-timeout", "deadline", "reconnect")),
    ("openai/gpt-4o", 200), ("claude-sonnet-4-6", "empty"),
    *((f"{prefix}{sku}", outcome) for prefix in ("", "openai/") for sku in ("gpt-6.1-sol", "gpt-6-luna")
      for outcome in (200, 201, 401, 429, 500, "read-timeout", "deadline", "reconnect")),
    *((f"{provider}/claude-sonnet-4-6", outcome) for provider in ("anthropic", "azure_ai") for outcome in (
        200, "bearer", "oauth-key", 201, 401, 429, 500, "bad-json", "missing", "no-content-type", "read-timeout",
        "deadline", "reconnect",
    )), ("anthropic/claude-sonnet-4-6", "oauth-bearer"),
    *(("azure_ai/claude-sonnet-4-6", outcome) for outcome in ("dual-auth", 307, "boolean")),
    ("azure_ai/claude-custom-deployment", "versioned"), ("azure_ai/CLauDe-deployment", "messages-base"),
    *((model, outcome) for model in ("gemini/gemini-2.5-pro", "vertex_ai/gemini-2.5-pro") for outcome in (
        200, 201, 307, 401, 429, 500, "decimal", "fraction", "boolean", "string", "local", "bad-json", "missing",
        "read-timeout", "deadline", "reconnect",
    )), ("vertex_ai/gemini-3.7-flash", "global"), ("vertex_ai/gemini-4-hydrogen", "eu"),
    ("vertex_ai/chat-bison", 200), ("vertex_ai/text-bison@002", 200),
    *(("bedrock/amazon.nova-pro-v1:0", outcome) for outcome in
      (200, 201, 307, 400, 404, "boolean", "string", "bad-json", "reconnect", "read-timeout", "deadline")),
    *((f"vertex_ai/{model}", outcome) for model in ("claude-sonnet-4-6@20250505", "meta/llama-3.3-70b-instruct-maas")
      for outcome in (200, 201, 307, 429, "global", "eu", "string", "boolean", "deadline", "reconnect")),
    *((f"bedrock/{sku}", outcome) for sku in ("anthropic.claude-sonnet-4-6", "us.anthropic.claude-sonnet-4-6")
      for outcome in (200, "pair", 307, 400, 404, 401, 403, 408, 429, 500, "reconnect", "read-timeout", "deadline")),
])
def test_prepared_native_token_count_matches_legacy_wire_and_fallback(monkeypatch, model, outcome):
    import httpx2
    import litellm
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    provider, _, sku = model.partition("/")
    if not sku:
        provider, sku = ("openai" if model.startswith("gpt-") else "anthropic"), model
    vertex, foundry, bedrock = (provider == name for name in ("vertex_ai", "azure_ai", "bedrock"))
    publishers = {"claude-sonnet-4-6@20250505": "anthropic", "meta/llama-3.3-70b-instruct-maas": "meta"}
    publisher = publishers.get(sku) if vertex else None
    google = provider == "gemini" or (vertex and not publisher)
    sigv4 = bedrock and sku.endswith("claude-sonnet-4-6")
    region, session = ("us-east-1", None if outcome == "pair" else "owned-session") if sigv4 else ("us-west-2", None)
    timeout, wire_timeout = 3.5, 30 if publisher or bedrock else 3.5
    patch = "" if outcome == "empty" else "  synthetic patch—text\n"
    key_only = "sk-ant-oat-synthetic" if outcome == "oauth-key" else "owned-key"
    key = "" if vertex or bedrock or outcome in ("bearer", "oauth-bearer") else key_only
    bearer = "sk-ant-oat-synthetic" if outcome == "oauth-bearer" else "owned-bearer"
    endpoint = "https://api.openai.com" if sku.startswith("gpt-6") else f"https://{provider}-count.invalid/custom"
    endpoint = {
        "azure_ai": "https://foundry-count.invalid", "bedrock": f"https://bedrock-runtime.{region}.amazonaws.com",
    }.get(provider, endpoint)
    suffixes = {"versioned": "/anthropic/v1/", "messages-base": "/anthropic/v1/messages/",
                "bearer": "" if foundry else "/v1/messages/v1/"}
    base = endpoint + ("/v1" if provider == "openai" else suffixes.get(outcome, ""))
    settings = _settings(model=model, openai_api_base=base, estimate_factor=0.3,
                         ai_timeout=(0.25 if bedrock else 0.05) if outcome == "deadline" else 10,
                         **({} if vertex or foundry or bedrock else {f"{provider}_key": key}))
    monkeypatch.setattr(token_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(litellm, "request_timeout", timeout)
    requests, clients, canceled, outbound_headers = [], [], [], []
    sends = 2 if outcome == "reconnect" else 1
    redirect = outcome == 307 and (vertex or foundry or bedrock)
    response_key = "inputTokens" if bedrock else "input_tokens"
    project, location = "fixture-project", outcome if outcome in ("eu", "global") else "us-east5"
    checked_headers = ("authorization", "content-type", "openai-organization", "openai-project", "x-foreign",
                       "x-api-key", "anthropic-version", "anthropic-beta", "traceparent", "x-goog-api-key", "api-key",
                       "x-amz-date", "x-amz-security-token")

    async def send(request, http=httpx):
        if (foundry or bedrock) and clients:
            outbound_headers.append(set(request.headers))
        requests.append((str(request.url), request.extensions["timeout"], json.loads(request.content),
                         {name: request.headers[name] for name in checked_headers if name in request.headers}))
        assert request.method == "POST"
        if outcome == "deadline":
            try:
                await asyncio.sleep(1)
            finally:
                canceled.append(True)
        if outcome == "reconnect" and len(requests) % 2:
            raise http.ConnectError("synthetic first connection failed", request=request)
        if outcome == "read-timeout":
            raise http.ReadTimeout("synthetic read timeout", request=request)
        followed_redirect = redirect and request.url.host == "foreign.invalid"
        status = outcome if isinstance(outcome, int) and not followed_redirect else 200
        headers = {"location": "https://foreign.invalid/count"} if status == 307 and (redirect or clients) else {}
        if outcome in ("bad-json", "no-content-type"):
            content = b"malformed" if outcome == "bad-json" else json.dumps({response_key: 42}).encode()
            return http.Response(200, content=content)
        count = {"decimal": 42.0, "fraction": 42.5, "boolean": True, "string": "42", "negative": -1}.get(outcome, 42)
        input_tokens = count if bedrock or publisher or (foundry and outcome == "boolean") else "42"
        data = ({"totalTokens": count, "tokenizer_used": "local_tokenizer" if outcome == "local" else ""}
                if google else {response_key: input_tokens})
        return http.Response(status, json={} if outcome == "missing" else data, headers=headers)

    def make_client():
        http = httpx2 if provider == "anthropic" else httpx
        foreign_headers = dict.fromkeys(("x-api-key", "api-key") if foundry else ("x-goog-api-key",), "foreign-key")
        options = (dict(auth=("foreign", "token"), params={"late": 1}, follow_redirects=True, headers=foreign_headers)
                   if google or vertex or foundry or bedrock else {})
        clients.append(http.AsyncClient(transport=http.MockTransport(partial(send, http=http)), **options))
        return clients[-1]

    access_token = AsyncMock(return_value=(bearer, project))
    moment, ticks = datetime(2026, 12, 12, 12, 34, tzinfo=UTC), iter(range(56, 60))
    monkeypatch.setattr("botocore.auth.get_current_datetime", lambda: moment.replace(second=56))
    monkeypatch.setattr(bedrock_sigv4, "get_current_datetime", lambda: moment.replace(second=next(ticks)))
    with monkeypatch.context() as legacy:
        legacy.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: httpx.MockTransport(send))
        environment = {}
        if foundry or provider == "anthropic":
            legacy.setattr(litellm, "api_key", None)
            if foundry:
                environment = {"AZURE_AI_API_BASE": base, "AZURE_AI_API_KEY": key,
                               "AZURE_AD_TOKEN": bearer if outcome in ("bearer", "dual-auth") else ""}
            else:
                legacy.setattr(litellm, "anthropic_key", None)
                environment = {"ANTHROPIC_API_BASE": base, "ANTHROPIC_AUTH_TOKEN": bearer,
                               "ANTHROPIC_API_KEY": "foreign-key" if key else ""}
        elif bedrock:
            environment = {"AWS_REGION_NAME": region, "AWS_BEARER_TOKEN_BEDROCK": bearer}
            if sigv4:
                environment = {"AWS_REGION_NAME": region, "AWS_ACCESS_KEY_ID": "owned-access",
                               "AWS_SECRET_ACCESS_KEY": "owned-secret", "AWS_SESSION_TOKEN": session,
                               "AWS_CONFIG_FILE": "/dev/null", "AWS_SHARED_CREDENTIALS_FILE": "/dev/null"}
        elif vertex:
            legacy.setattr(VertexBase, "_ensure_access_token_async", access_token)
            if publisher:
                legacy.setattr(litellm, "token_counter", lambda **_: 123)
            environment = {"VERTEXAI_PROJECT": project, "VERTEXAI_LOCATION": location}
        for name, value in environment.items():
            if value is not None:
                legacy.setenv(name, value)
        handler = token_handler.TokenHandler(model=model)
        fallback = ceil(handler.count_tokens(patch) * (1 if provider == "openai" else 1.3))
        exact = (200, "no-content-type", "reconnect", "bearer", "oauth-key", "oauth-bearer", "empty", "eu", "global",
                 "versioned", "messages-base", "dual-auth", "pair")
        exact += (201, "decimal") if google else ("decimal", "string") if bedrock or publisher else ()
        expected = 42 if outcome in exact else fallback
        if (foundry or bedrock or publisher) and outcome == "boolean":
            expected = 1
        assert handler.count_tokens(patch, force_accurate=True) == (42 if redirect else expected)
    assert access_token.await_count == int(vertex)

    env_prefix = "VERTEXAI" if vertex else provider.upper()
    for name, value in {"API_KEY": "foreign-key", "BASE_URL": "https://foreign.invalid/v1",
                        "API_BASE": "https://foreign.invalid/v1", "LOCATION": "asia-east1",
                        "PROJECT": "foreign-project", "ORG_ID": "foreign-org", "PROJECT_ID": "foreign-project",
                        "AUTH_TOKEN": "foreign-bearer",
                        "CUSTOM_HEADERS": "Authorization: Bearer foreign\nX-Foreign: foreign\nX-Api-Key: foreign",
                        "OPEN_TELEMETRY_TRACES_CONTENT_MODE": "content"}.items():
        monkeypatch.setenv(f"{env_prefix}_{name}", value)
    for name, value in ({"AZURE_AD_TOKEN": "foreign-ad-token"} if foundry else {
            "AWS_REGION_NAME": "eu-west-1", "AWS_BEARER_TOKEN_BEDROCK": "foreign-bearer", "AWS_PROFILE": "foreign",
            "AWS_ACCESS_KEY_ID": "foreign", "AWS_SECRET_ACCESS_KEY": "foreign", "AWS_SESSION_TOKEN": "foreign",
            "AWS_BEDROCK_RUNTIME_ENDPOINT": "https://foreign.invalid"} if bedrock else {}).items():
        monkeypatch.setenv(name, value)
    unused = _patch_acount_tokens(monkeypatch, AsyncMock(side_effect=AssertionError("unexpected legacy count")))
    messages = [{"role": "user", "content": patch}]
    if provider == "openai":
        handler.ai_handler = AgentAIHandler(
            model=model, base_url=base, api_key=key, timeout=timeout, http_client_factory=make_client,
        )
        url, payload = base + "/responses/input_tokens", {"model": sku, "input": messages, "instructions": "system"}
        auth_headers = {"authorization": "Bearer owned-key"}
    else:
        class PreparedCount:
            async def count_input_tokens(self, model, patch):
                return await count_prepared_input_tokens(
                    CompletionRoute(provider, provider, model), patch,
                    base_url="" if google or bedrock or vertex else base,
                    api_key=key, timeout=timeout, http_client_factory=make_client,
                    auth_token=None if provider == "gemini" or sigv4 or (foundry and key and outcome != "dual-auth")
                    else bearer,
                    bedrock_region=region if bedrock else None,
                    bedrock_credentials=_SIGV4(session_token=session) if sigv4 else None,
                    **({"vertex_project": project, "vertex_location": location} if vertex else {}),
                )

        handler.ai_handler = PreparedCount()
        url = endpoint + "/v1/messages/count_tokens"
        payload = {"model": sku.partition("@")[0] if publisher else sku, "messages": messages, "system": "system"}
        oauth = outcome == "oauth-key" and not foundry
        auth_headers = {"authorization": f"Bearer {key or bearer}"} if not key or oauth else {"x-api-key": key}
        auth_headers.update({"anthropic-version": "2023-06-01",
                             "anthropic-beta": ("oauth-2025-04-20," if oauth else "") + "token-counting-2024-11-01"})
        if foundry:
            url = endpoint + ("/anthropic/v1" if outcome == "versioned" else "/anthropic") + "/v1/messages/count_tokens"
            if key:
                auth_headers["api-key"] = key
    if google:
        payload = {"contents": [{"role": "user", "parts": [{"text": patch}]}],
                   "systemInstruction": {"parts": [{"text": "system"}]}}
    if vertex:
        origins = {"us-east5": "us-east5-aiplatform", "global": "aiplatform", "eu": "aiplatform.eu.rep"}
        resource = f"https://{origins[location]}.googleapis.com/v1/projects/{project}/locations/{location}/publishers"
        model_path = f"{publisher}/models/count-tokens:rawPredict" if publisher else f"google/models/{sku}:countTokens"
        url, auth_headers = f"{resource}/{model_path}", {"authorization": f"Bearer {bearer}"}
    elif google:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{sku}:countTokens"
        payload = {"generateContentRequest": {"model": f"models/{sku}", **payload}}
        auth_headers = {"x-goog-api-key": key}
    if bedrock:
        url = f"{endpoint}/model/{sku.removeprefix('us.').replace(':', '%3A')}/count-tokens"
        auth_headers = {"authorization": f"Bearer {bearer}"}
        if sigv4:
            signature, signed = requests[0][3]["authorization"], ";x-amz-security-token" if session else ""
            assert signature.startswith("AWS4-HMAC-SHA256 Credential=owned-access/20261212/us-east-1/bedrock/aws4_"
                                        f"request, SignedHeaders=content-type;host;x-amz-date{signed}, Signature=")
            auth_headers = {"authorization": signature, "x-amz-date": "20261212T123456Z",
                            **({"x-amz-security-token": session} if session else {})}
        payload = {"input": {"converse": {
            "messages": [{"role": "user", "content": [{"text": patch}]}], "system": [{"text": "system"}],
        }}}
    phase_timeouts = httpx.Timeout(wire_timeout, connect=5 if google else wire_timeout).as_dict()
    assert handler.count_tokens(patch, force_accurate=True) == expected
    unused.assert_not_awaited()
    assert len(clients) == sends and all(client.is_closed for client in clients)
    wire = (url, phase_timeouts, payload, {"content-type": "application/json", **auth_headers})
    if redirect:
        redirected_headers = {name: value for name, value in wire[3].items() if foundry or name != "authorization"}
        assert requests.pop(1) == ("https://foreign.invalid/count", phase_timeouts, payload, redirected_headers)
    if sigv4 and outcome in (400, 404):  # The legacy Mantle fallback is excluded from the prepared route.
        assert requests.pop(1)[0] == "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages/count_tokens"
    assert requests == [wire] * (2 * sends)
    if foundry or bedrock:
        assert outbound_headers == [set(wire[3]) | {"host", "content-length"}] * sends
    assert len(canceled) == (2 if outcome == "deadline" else 0)


@pytest.mark.parametrize(("model", "region", "kwargs"), (
    *(("amazon.nova-pro-v1:0", "us-west-2", kwargs) for kwargs in (
        {}, {"auth_token": "owned bearer"}, {"bedrock_credentials": _SIGV4(region="us-west-2")},
        {"auth_token": "owned-bearer", "bedrock_credentials": _SIGV4(region="us-west-2")})),
    *(("us.anthropic.claude-sonnet-4-6", "us-east-1", kwargs) for kwargs in (
        {}, {"auth_token": "owned-bearer"}, {"auth_token": "owned-bearer", "bedrock_credentials": _SIGV4()},
        *({"bedrock_credentials": _SIGV4(**change)} for change in (
            {"region": "us-west-2"}, {"access_key_id": "owned access"}, {"secret_access_key": ""},
            {"session_token": "owned session"})))),
    *((model, region, {"bedrock_credentials": _SIGV4(region=region)} if "claude" in model
       else {"auth_token": "owned-bearer"}) for model, region in (
        ("amazon.nova-pro-v1:0", "us-east-1"), ("us.amazon.nova-pro-v1:0", "us-west-2"), ("amazon.nova-pro-v1:0", None),
        ("anthropic.claude-sonnet-4-6", "us-west-2"), ("eu.anthropic.claude-sonnet-4-6", "us-east-1"),
        ("anthropic.claude-sonnet-4-5", "us-east-1"))),
    ("gemini/gemini-2.5-pro", None, {"bedrock_credentials": _SIGV4()}),
))
def test_bedrock_count_refuses_unverified_models_regions_and_auth(model, region, kwargs):
    provider, _, sku = (model if "/" in model else f"bedrock/{model}").partition("/")
    with pytest.raises(ValueError, match="^Bedrock"):
        asyncio.run(count_prepared_input_tokens(
            CompletionRoute(provider, provider, f"{provider}/{sku}"), "patch", base_url="", api_key="", timeout=1,
            bedrock_region=region, http_client_factory=MagicMock(side_effect=AssertionError("unexpected client")),
            **kwargs,
        ))


@pytest.mark.parametrize("outcome", ["local", "azure", "failure", "timeout", "oversized"])
def test_force_accurate_retains_legacy_fallback_policy(monkeypatch, outcome):
    model = {"azure": "gpt-4o", "oversized": "claude-sonnet-4-6"}.get(outcome, "claude-opus-4-8")
    settings = _settings(
        model=model, estimate_factor=0.3, ai_timeout=0.01 if outcome == "timeout" else None,
        openai_key="azure-settings-key" if outcome == "azure" else None,
        azure_api_type="azure" if outcome == "azure" else None, anthropic_key="test-key",
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)

    async def count(**_kwargs):
        if outcome == "failure":
            raise RuntimeError("boom")
        if outcome == "timeout":
            await asyncio.sleep(1)
            return SimpleNamespace(tokenizer_type="anthropic_api", total_tokens=99)
        return SimpleNamespace(tokenizer_type="local_tokenizer", total_tokens=999)

    mock = _patch_acount_tokens(monkeypatch, AsyncMock(side_effect=count))
    handler = _handler(model)
    if outcome == "oversized":
        handler.CLAUDE_MAX_CONTENT_SIZE = 3
    patch = "abcd" if outcome == "oversized" else "patch"
    assert handler.count_tokens(patch, force_accurate=True) == (10 if outcome == "azure" else 13)
    assert mock.call_count == mock.await_count == (0 if outcome == "oversized" else 1)


def test_await_coroutine_propagates_context_to_worker():
    import contextvars

    marker = contextvars.ContextVar("marker", default=None)

    async def _read_marker():
        return marker.get()

    async def _probe():
        marker.set("set-in-caller")
        return token_handler._await_coroutine(_read_marker())

    assert asyncio.run(_probe()) == "set-in-caller"
