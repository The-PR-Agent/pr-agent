"""Public MOSAICO health probes through native request capture and mock HTTP."""

import asyncio
import json
from unittest.mock import Mock

import httpx
import pytest

from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler
from pr_agent.config_loader import get_settings
from pr_agent.mosaico import executor
from pr_agent.mosaico.server import build_app
from tests.unittest._sdk_llm_responses import _sdk_chat_event, _sdk_chat_response
from tests.unittest._settings_helpers import restore_settings, snapshot_settings
from tests.unittest._telemetry_helpers import capture_loguru


@pytest.fixture
def probe_settings():
    settings = get_settings()
    updates = {
        "CONFIG.MODEL": "gpt-6.1-sol",
        "CONFIG.MODEL_WEAK": "gpt-6.1-sol",
        "CONFIG.FALLBACK_MODELS": [],
        "CONFIG.REASONING_EFFORT": "medium",
        "OPENAI.KEY": "fixture-key",
        "OPENAI.API_BASE": "https://api.openai.com/v1",
        "OPENAI.API_TYPE": "",
        "AI.CUSTOM_LLM_PROVIDER": "",
        "AI.FORCE_STREAMING_CUSTOM_LLM_PROVIDER": "",
        "AI.FORCE_STREAMING_API_BASE_SUBSTRINGS": [],
        "MOSAICO.HEALTH_TIMEOUT_SECONDS": 5,
    }
    saved = snapshot_settings(updates)
    try:
        for key, value in updates.items():
            settings.set(key, value)
        yield settings
    finally:
        restore_settings(saved)


async def _get_health(app):
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="https://app.invalid") as client:
            return await client.get("/health")


def _enable_streaming(settings):
    settings.set("AI.CUSTOM_LLM_PROVIDER", "openai")
    settings.set("AI.FORCE_STREAMING_CUSTOM_LLM_PROVIDER", "openai")
    settings.set("AI.FORCE_STREAMING_API_BASE_SUBSTRINGS", ["api.openai.com"])


@pytest.mark.parametrize(("status", "streaming"), [(200, False), (400, False), (200, True), (400, True)])
async def test_health_uses_its_captured_untraced_route(probe_settings, status, streaming):
    if streaming:
        _enable_streaming(probe_settings)
    sends, clients = [], []
    detail = "private provider response fixture"

    def send(request):
        sends.append(request)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": detail, "type": "invalid_request_error"}})
        if streaming:
            content = _sdk_chat_event({"role": "assistant", "content": "fixture-ping"}, "stop", model="gpt-6.1-sol")
            return httpx.Response(200, content=content + b"data: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})
        return _sdk_chat_response(request, model="gpt-6.1-sol")

    def client():
        clients.append(httpx.AsyncClient(transport=httpx.MockTransport(send)))
        return clients[-1]

    received = []

    def factory(tracing):
        received.append(tracing)
        return lambda: AgentAIHandler.from_settings(client, tracing=tracing)

    with capture_loguru() as logs:
        response = await _get_health(build_app(native_handler=factory))
    assert response.status_code == (200 if status == 200 else 503)
    assert len(sends) == len(clients) == 1 and clients[0].is_closed
    assert received == [None]
    request = sends[0]
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers.get_list("authorization") == ["Bearer fixture-key"]
    payload = json.loads(request.content)
    assert ("stop" not in payload and payload.get("stream", False) is streaming)
    assert detail not in response.text + "".join(logs)
    assert "fixture-ping" not in response.text


@pytest.mark.parametrize("value", [None, 0, -1, True, float("inf"), "slow"])
async def test_invalid_health_timeout_fails_before_handler_capture(probe_settings, value):
    probe_settings.set("MOSAICO.HEALTH_TIMEOUT_SECONDS", value)
    factory = Mock(side_effect=AssertionError("Invalid timeout must not build a client"))
    assert await executor.health_check(factory) == "Unhealthy: LLM probe failed"
    factory.assert_not_called()


async def test_missing_model_fails_before_handler_capture(probe_settings):
    probe_settings.set("CONFIG.MODEL", "")
    factory = Mock(side_effect=AssertionError("Missing model must not build a client"))
    assert await executor.health_check(factory) == "Unhealthy: no model configured"
    factory.assert_not_called()


async def test_factory_error_returns_canonical_health_failure(probe_settings):
    factory = Mock(side_effect=ValueError("private factory detail"))
    response = await _get_health(build_app(native_handler=factory))
    assert response.status_code == 503
    assert response.json() == {"is_healthy": False, "status": "Unhealthy: LLM probe failed",
                               "detail": "Unhealthy: LLM probe failed"}
    factory.assert_called_once_with(None)


@pytest.mark.parametrize("cancel_caller", [False, True])
async def test_health_cancels_one_provider_send_and_closes_the_client(probe_settings, cancel_caller):
    probe_settings.set("MOSAICO.HEALTH_TIMEOUT_SECONDS", 5 if cancel_caller else 0.1)
    sending, canceled = asyncio.Event(), asyncio.Event()
    clients = []

    async def send(_request):
        sending.set()
        try:
            await asyncio.Event().wait()
        finally:
            canceled.set()

    def factory():
        def client():
            clients.append(httpx.AsyncClient(transport=httpx.MockTransport(send)))
            return clients[-1]
        return AgentAIHandler.from_settings(client)

    with capture_loguru() as logs:
        pending = asyncio.create_task(executor.health_check(factory))
        try:
            await asyncio.wait_for(sending.wait(), timeout=2)
            if cancel_caller:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                assert await asyncio.wait_for(pending, timeout=2) == "Unhealthy: LLM probe failed"
        finally:
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
    assert canceled.is_set()
    assert len(clients) == 1 and clients[0].is_closed
    assert ("MOSAICO health_check unhealthy" in "".join(logs)) is not cancel_caller
