import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from pr_agent.algo import token_handler
from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler


def _settings(model="primary-model", estimate_factor=0, openai_key=None, anthropic_key=None,
              gemini_key=None, ai_timeout=None, azure_api_type=None, openai_api_base=None,
              deployment_id=None):
    return SimpleNamespace(
        config=SimpleNamespace(model=model),
        get=lambda key, default=None: {
            "OPENAI.KEY": openai_key,
            "ANTHROPIC.KEY": anthropic_key,
            "GOOGLE_AI_STUDIO.GEMINI_API_KEY": gemini_key,
            "OPENAI.API_TYPE": azure_api_type,
            "OPENAI.API_BASE": openai_api_base,
            "openai.deployment_id": deployment_id,
            "config.model_token_count_estimate_factor": estimate_factor,
            "config.ai_timeout": ai_timeout,
        }.get(key, default),
    )


def _patch_acount_tokens(monkeypatch, acount_tokens=None):
    import litellm

    mock = acount_tokens or AsyncMock()
    monkeypatch.setattr(litellm, "acount_tokens", mock)
    return mock


def _handler(model, tokens=10):
    handler = token_handler.TokenHandler.__new__(token_handler.TokenHandler)
    handler.model = model
    handler.encoder = MagicMock()
    handler.encoder.encode.return_value = [0] * tokens
    return handler


def test_oversized_claude_patch_falls_back_to_local_estimate(monkeypatch):
    settings = _settings(
        model="claude-sonnet-4-6",
        estimate_factor=0.3,
        anthropic_key="test-key",
    )
    monkeypatch.setattr(
        token_handler, "get_settings", lambda use_context=False: settings
    )
    mock = _patch_acount_tokens(monkeypatch)

    handler = _handler("claude-sonnet-4-6")
    handler.CLAUDE_MAX_CONTENT_SIZE = 3

    assert handler.count_tokens("abcd", force_accurate=True) == 13
    mock.assert_not_called()


def test_no_pr_handler_initializes_zero_prompt_tokens(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings())
    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "get_token_encoder",
        lambda _model=None: MagicMock(),
    )

    handler = token_handler.TokenHandler(model="fallback-model")

    assert handler.model == "fallback-model"
    assert handler.prompt_tokens == 0


def test_for_model_rebinds_rendered_prompt_without_mutating_source(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings())
    encoders = {}

    class CharacterEncoder:
        def __init__(self, model):
            self.model = model

        @staticmethod
        def encode(text, disallowed_special=()):
            return list(text)

    def get_encoder(model=None):
        encoders.setdefault(model, CharacterEncoder(model))
        return encoders[model]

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
    created_models = []

    def create_encoder(model):
        created_models.append(model)
        encoder = MagicMock()
        encoder.encode.return_value = []
        return encoder

    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "_create_encoder",
        staticmethod(create_encoder),
    )
    handler = token_handler.TokenHandler(object(), {}, "system", "user")
    primary_encoder = token_handler.TokenEncoder._encoder_instance

    fallback_handler = handler.for_model("fallback-model")

    assert fallback_handler.encoder is not primary_encoder
    assert token_handler.TokenEncoder._encoder_instance is primary_encoder
    assert token_handler.TokenEncoder._model == "primary-model"
    assert created_models == ["primary-model", "fallback-model"]


def test_concurrent_model_switch_does_not_hand_out_previous_model_encoder(monkeypatch):
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: _settings(model="new-model"))
    monkeypatch.setattr(token_handler.TokenEncoder, "_model", "old-model")
    stale_encoder = MagicMock(name="old-model-encoder")
    monkeypatch.setattr(token_handler.TokenEncoder, "_encoder_instance", stale_encoder)

    building = threading.Event()
    release = threading.Event()

    def create_encoder(model):
        building.set()
        assert release.wait(5), "test did not release the encoder build"
        encoder = MagicMock(name=f"{model}-encoder")
        return encoder

    monkeypatch.setattr(token_handler.TokenEncoder, "_create_encoder", staticmethod(create_encoder))

    switched = []

    def switch_model():
        switched.append(token_handler.TokenEncoder.get_token_encoder("new-model"))

    builder = threading.Thread(target=switch_model)
    builder.start()
    assert building.wait(5), "encoder build never started"

    # The cache must not advertise the new model while its encoder is still being
    # built, otherwise a concurrent caller sees a match and returns the old encoder.
    assert token_handler.TokenEncoder._model == "old-model"

    concurrent = []

    def concurrent_call():
        concurrent.append(token_handler.TokenEncoder.get_token_encoder("new-model"))

    caller = threading.Thread(target=concurrent_call)
    caller.start()
    release.set()
    builder.join(5)
    caller.join(5)

    assert switched and concurrent
    for encoder in switched + concurrent:
        assert encoder is not stale_encoder
        assert encoder is concurrent[0]
        assert encoder is switched[0]


def test_concurrent_model_swap_after_unlock_does_not_replace_returned_encoder(monkeypatch):
    """A second request must not be able to swap the cache between the end of the
    critical section and the encoder the first request returns."""
    per_thread_model = {}

    def fake_get_settings(use_context=True):
        settings = SimpleNamespace(config=SimpleNamespace(model=per_thread_model.get("a", "model-a")))
        return settings

    monkeypatch.setattr(token_handler, "get_settings", fake_get_settings)
    monkeypatch.setattr(token_handler.TokenEncoder, "_model", None)
    monkeypatch.setattr(token_handler.TokenEncoder, "_encoder_instance", None)

    encoder_a = MagicMock(name="model-a-encoder")
    encoder_b = MagicMock(name="model-b-encoder")
    encoders = {"model-a": encoder_a, "model-b": encoder_b}
    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "_create_encoder",
        staticmethod(lambda model: encoders[model]),
    )

    def second_request_replaces_the_cache():
        token_handler.TokenEncoder._model = "model-b"
        token_handler.TokenEncoder._encoder_instance = encoder_b

    class InterleavingLock:
        """Lock that runs a hook as the critical section ends, to stand in for a
        concurrent request committing its own cache entry at that instant."""

        def __init__(self, real_lock, on_exit):
            self._real_lock = real_lock
            self._on_exit = on_exit

        def __enter__(self):
            return self._real_lock.__enter__()

        def __exit__(self, *exc_info):
            self._on_exit()
            return self._real_lock.__exit__(*exc_info)

    monkeypatch.setattr(
        token_handler.TokenEncoder,
        "_lock",
        InterleavingLock(threading.Lock(), second_request_replaces_the_cache),
    )

    assert token_handler.TokenEncoder.get_token_encoder("model-a") is encoder_a


@pytest.mark.parametrize(
    ("model", "configured_model", "key_setting", "azure_deployment", "routed_model", "kind", "count"),
    [
        ("gpt-4o", "claude-sonnet-4-6", "openai_key", None, "gpt-4o", "openai_api", 42),
        ("gpt-4o", "gpt-4o", "openai_key", None, "azure/gpt-4o", "azure_tokenizer", 42),
        ("gpt-4o", "gpt-4o", "openai_key", "my-deployment", "azure/my-deployment", "azure_tokenizer", 42),
        ("claude-opus-4-8", "claude-opus-4-8", "anthropic_key", None, "claude-opus-4-8", "anthropic_api", 99),
        ("gemini/gemini-2.5-pro", "gemini/gemini-2.5-pro", "gemini_key", None,
         "gemini/gemini-2.5-pro", "gemini_tokenizer", 77),
    ],
)
def test_force_accurate_routes_to_litellm_acount_tokens(
    monkeypatch, model, configured_model, key_setting, azure_deployment, routed_model, kind, count,
):
    api_base = "https://acme.openai.azure.com/" if routed_model.startswith("azure/") else None
    key = ("azure" if api_base else key_setting.removesuffix("_key")) + "-settings-key"
    settings = _settings(
        model=configured_model, estimate_factor=0.3, openai_api_base=api_base,
        azure_api_type="azure" if api_base else None, deployment_id=azure_deployment, **{key_setting: key},
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)
    for name in ("AZURE_API_BASE", "AZURE_OPENAI_ENDPOINT", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    mock = _patch_acount_tokens(monkeypatch, AsyncMock(return_value=SimpleNamespace(
        tokenizer_type=kind, total_tokens=count,
    )))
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
    ("gpt-4o", 200), ("openai/gpt-4o", 200), ("gpt-4o", 201), ("gpt-4o", 401), ("gpt-4o", 429), ("gpt-4o", 500),
    ("gpt-4o", "bad-json"), ("gpt-4o", "missing"), ("gpt-4o", "no-content-type"),
    ("gpt-4o", "read-timeout"), ("gpt-4o", "deadline"), ("gpt-4o", "reconnect"),
])
def test_programmatic_openai_token_count_matches_legacy_wire_and_fallback(monkeypatch, model, outcome):
    import litellm

    patch, endpoint, timeout = "  synthetic patch—text\n", "https://openai-count.invalid/custom/v1", 3.5
    settings = _settings(
        model=model, openai_key="owned-key", openai_api_base=endpoint, estimate_factor=0.3,
        ai_timeout=0.02 if outcome == "deadline" else 2,
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda: settings)
    monkeypatch.setattr(litellm, "request_timeout", timeout)
    requests, clients = [], []
    sends = 2 if outcome == "reconnect" else 1

    async def send(request):
        requests.append((
            request.method, str(request.url), json.loads(request.content), request.extensions["timeout"],
            tuple(request.headers.get(name) for name in (
                "authorization", "content-type", "openai-organization", "openai-project", "x-foreign",
            )),
        ))
        if outcome == "deadline":
            await asyncio.sleep(1)
        if outcome == "reconnect" and len(requests) % 2:
            raise httpx.ConnectError("synthetic first connection failed", request=request)
        if outcome == "read-timeout":
            raise httpx.ReadTimeout("synthetic read timeout", request=request)
        if outcome == "bad-json":
            return httpx.Response(200, content=b"malformed")
        if outcome == "missing":
            return httpx.Response(200, json={})
        if outcome == "no-content-type":
            return httpx.Response(200, content=b'{"input_tokens": 42}')
        return httpx.Response(outcome if isinstance(outcome, int) else 200, json={"input_tokens": "42"})

    transport = httpx.MockTransport(send)

    def make_client():
        clients.append(httpx.AsyncClient(transport=transport))
        return clients[-1]

    with monkeypatch.context() as legacy:
        legacy.setattr(httpx.AsyncClient, "_transport_for_url", lambda client, url: transport)
        handler = token_handler.TokenHandler(model=model)
        local = handler.count_tokens(patch)
        expected = 42 if outcome in (200, "no-content-type", "reconnect") else local
        assert handler.count_tokens(patch, force_accurate=True) == expected
    for name, value in {
        "API_KEY": "foreign-key", "BASE_URL": "https://foreign.invalid/v1",
        "ORG_ID": "foreign-org", "PROJECT_ID": "foreign-project",
        "CUSTOM_HEADERS": "Authorization: Bearer foreign\nX-Foreign: foreign",
    }.items():
        monkeypatch.setenv(f"OPENAI_{name}", value)
    unused = _patch_acount_tokens(monkeypatch, AsyncMock(side_effect=AssertionError("unexpected legacy count")))
    agent = AgentAIHandler(
        model=model, base_url=endpoint, api_key="owned-key", timeout=timeout, http_client_factory=make_client,
    )
    handler = token_handler.TokenHandler(model=model, ai_handler=agent)
    assert handler.count_tokens(patch, force_accurate=True) == expected
    unused.assert_not_awaited()
    assert len(clients) == sends and all(client.is_closed for client in clients)
    assert requests == [(
        "POST", f"{endpoint}/responses/input_tokens",
        {"model": "gpt-4o", "input": [{"role": "user", "content": patch}], "instructions": "system"},
        dict.fromkeys(("connect", "read", "write", "pool"), timeout),
        ("Bearer owned-key", "application/json", None, None, None),
    )] * (2 * sends)


def test_force_accurate_local_tokenizer_estimate_applies_factor(monkeypatch):
    settings = _settings(
        model="claude-opus-4-8",
        estimate_factor=0.3,
        anthropic_key="test-key",
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)
    _patch_acount_tokens(
        monkeypatch,
        acount_tokens=AsyncMock(
            return_value=SimpleNamespace(tokenizer_type="local_tokenizer", total_tokens=999)
        ),
    )
    handler = _handler("claude-opus-4-8")

    assert handler.count_tokens("patch", force_accurate=True) == 13


def test_force_accurate_azure_local_fallback_keeps_exact_openai_count(monkeypatch):
    settings = _settings(
        model="gpt-4o",
        estimate_factor=0.3,
        openai_key="azure-settings-key",
        azure_api_type="azure",
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)
    _patch_acount_tokens(
        monkeypatch,
        acount_tokens=AsyncMock(
            return_value=SimpleNamespace(tokenizer_type="local_tokenizer", total_tokens=999)
        ),
    )
    handler = _handler("gpt-4o")

    assert handler.count_tokens("patch", force_accurate=True) == 10


def test_force_accurate_acount_tokens_error_falls_back_to_factor(monkeypatch):
    settings = _settings(
        model="claude-opus-4-8",
        estimate_factor=0.3,
        anthropic_key="test-key",
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)
    mock = _patch_acount_tokens(monkeypatch, acount_tokens=AsyncMock(side_effect=RuntimeError("boom")))
    handler = _handler("claude-opus-4-8")

    assert handler.count_tokens("patch", force_accurate=True) == 13
    mock.assert_awaited_once()


def test_force_accurate_acount_tokens_timeout_falls_back_to_factor(monkeypatch):
    settings = _settings(
        model="claude-opus-4-8",
        estimate_factor=0.3,
        anthropic_key="test-key",
        ai_timeout=0.01,
    )
    monkeypatch.setattr(token_handler, "get_settings", lambda use_context=True: settings)

    async def _slow_count(**kwargs):
        await asyncio.sleep(1)
        return SimpleNamespace(tokenizer_type="anthropic_api", total_tokens=99)

    _patch_acount_tokens(monkeypatch, acount_tokens=_slow_count)
    handler = _handler("claude-opus-4-8")

    assert handler.count_tokens("patch", force_accurate=True) == 13


def test_await_coroutine_propagates_context_to_worker():
    import contextvars

    marker = contextvars.ContextVar("marker", default=None)

    async def _read_marker():
        return marker.get()

    async def _probe():
        marker.set("set-in-caller")
        return token_handler._await_coroutine(_read_marker())

    assert asyncio.run(_probe()) == "set-in-caller"
