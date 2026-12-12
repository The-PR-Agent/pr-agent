import asyncio
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai
import pytest

from pr_agent.algo.ai_handlers import agent_ai_handler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.algo.ai_handlers.litellm_helpers import MockResponse
from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
from pr_agent.algo.run_details import get_run_details, init_run_details


class _Usage:
    def __init__(self, prompt_tokens, completion_tokens, total_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class _Response:
    """Minimal stand-in for a litellm response object."""

    def __init__(self, usage):
        self.usage = usage

    def dict(self):
        return {
            "choices": [{"message": {"content": "resp"}, "finish_reason": "stop"}],
            "usage": self.usage,
        }


def _set_cost_collection(monkeypatch, enabled):
    settings = SimpleNamespace(
        get=lambda key, default=None: enabled if key == "config.output_run_cost" else default,
        litellm=SimpleNamespace(get=lambda key, default=None: default),
    )
    monkeypatch.setattr("pr_agent.algo.ai_handlers.litellm_ai_handler.get_settings", lambda: settings)


def test_record_completion_metadata_accumulates_usage():
    init_run_details()

    LiteLLMAIHandler._record_completion_metadata(_Response(_Usage(100, 10, 110)))
    LiteLLMAIHandler._record_completion_metadata(_Response(_Usage(50, 5, 55)))

    details = get_run_details()
    assert details.num_ai_calls == 2
    assert details.prompt_tokens == 150
    assert details.completion_tokens == 15
    assert details.total_tokens == 165


@pytest.mark.parametrize(("model", "display_model"), (("model-a", None), ("azure/gpt-5", "gpt-5_thinking")))
def test_record_completion_metadata_prices_routed_model(monkeypatch, model, display_model):
    usage = _Usage(100, 10, 110)
    _set_cost_collection(monkeypatch, True)
    details = init_run_details()
    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.completion_cost",
        return_value=0.0842,
    ) as completion_cost:
        LiteLLMAIHandler._record_completion_metadata(_Response(usage), model=model, display_model=display_model)

    assert details.total_cost_usd == Decimal("0.0842")
    assert details.known_cost_call_count == 1
    assert details.cost_status == "complete"
    assert details.model_costs_usd == {display_model or model: Decimal("0.0842")}
    assert completion_cost.call_args.kwargs["model"] == model
    assert completion_cost.call_args.kwargs["completion_response"]["usage"] is usage
    assert "base_model" not in completion_cost.call_args.kwargs


def test_record_completion_metadata_prices_mapped_base_model(monkeypatch):
    """An opaque id such as a Bedrock inference profile ARN is priced through litellm.base_models."""
    arn = "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"
    base_model = "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0"
    usage = _Usage(100, 10, 110)
    response = _Response(usage)
    settings = SimpleNamespace(
        get=lambda key, default=None: (
            True if key == "config.output_run_cost"
            else {arn: base_model} if key == "litellm.base_models"
            else default
        )
    )
    monkeypatch.setattr("pr_agent.algo.ai_handlers.litellm_ai_handler.get_settings", lambda: settings)
    init_run_details()

    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.completion_cost",
        return_value=0.0842,
    ) as completion_cost:
        LiteLLMAIHandler._record_completion_metadata(response, model=arn)

    assert completion_cost.call_args.kwargs["model"] == arn
    assert completion_cost.call_args.kwargs["base_model"] == base_model


@pytest.mark.parametrize(("response", "enabled", "expected"), (
    ({"usage": {"cost": "0.0031"}}, True, Decimal("0.0031")),
    ({"usage": {"response_cost": 0}}, True, None),
    ({"usage": {"prompt_tokens": 0, "completion_tokens": 0, "queue_time": 0.019, "prompt_time": 0.004}}, True, None),
    (_Response(_Usage(100, 10, 110)), False, None),
    ({"usage": {"response_cost": Decimal("0.0031"), "cost": 4}, "_hidden_params": {"response_cost": 5}},
     True, Decimal("0.0031")),
    ({"usage": {"response_cost": True, "cost": "NaN"}, "_hidden_params": {"response_cost": "0.0042"}},
     True, Decimal("0.0042")),
))
def test_record_completion_metadata_inline_cost_without_catalog_lookup(monkeypatch, response, enabled, expected):
    _set_cost_collection(monkeypatch, enabled)
    details = init_run_details()
    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.completion_cost") as completion_cost:
        LiteLLMAIHandler._record_completion_metadata(response, model="model-a")
    assert details.num_ai_calls == 1
    assert details.total_cost_usd == (expected or Decimal(0))
    assert details.known_cost_call_count == int(expected is not None)
    assert details.cost_status == ("complete" if expected else "unavailable")
    completion_cost.assert_not_called()


@pytest.mark.parametrize(("fields", "enabled", "expected"), (
    ({"response_cost": "0.0031", "cost": 4}, True, Decimal("0.0031")),
    ({"response_cost": 0, "cost": "0.0042"}, True, Decimal("0.0042")),
    ({"response_cost": 0, "cost": 0}, True, None),
    ({"response_cost": True, "cost": "NaN"}, True, None),
    ({}, True, None),
    ({"response_cost": "0.0031"}, False, None),
))
async def test_agent_chat_collects_only_finalized_provider_usage_cost(monkeypatch, fields, enabled, expected):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    settings = SimpleNamespace(config={}, get={"config.output_run_cost": enabled}.get)
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    endpoint, sent = "https://reported-cost.invalid/v1", []

    def send(request):
        sent.append(request)
        assert str(request.url) == f"{endpoint}/chat/completions"
        return httpx.Response(200, json={
            "id": "cost-fixture", "created": 0, "object": "chat.completion", "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "  answer  "},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3, **fields},
        })

    with patch.object(agent_ai_handler, "read_positive_response_cost",
                      wraps=agent_ai_handler.read_positive_response_cost) as read_cost:
        details = init_run_details()
        handler = agent_ai_handler.AgentAIHandler(
            model="gpt-4o", base_url=endpoint, api_key="fixture-key", timeout=5,
            http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)),
        )
        assert await handler.chat_completion("gpt-4o", "sys", "usr") == ("  answer  ", "stop")
    assert read_cost.call_count == int(enabled)
    assert len(sent) == details.num_ai_calls == 1
    assert (details.prompt_tokens, details.completion_tokens, details.total_tokens) == (1, 2, 3)
    assert details.model_costs_usd == ({"gpt-4o": expected} if expected else {})
    assert details.cost_status == ("complete" if expected else "unavailable")


@pytest.mark.parametrize(("model", "tier", "requested", "prompt", "inline_cost", "direct", "expected"), (
    ("gpt-6.1-sol", "default", "flex", 272000, None, True, "0.597"),
    ("gpt-6.1-sol", "priority", None, 272001, None, True, "2.288008"),
    ("gpt-6.1-sol", "ultrafast", None, 272001, None, True, "6.864024"),
    ("gpt-6-luna", "fast", None, 272001, None, True, "0.1150004"),
    ("gpt-6-luna", "flex", None, 272001, None, True, "0.0287501"),
    ("gpt-6-luna", "ultrafast", None, 272001, None, True, None),
    ("gpt-6-luna", None, None, 272001, None, True, "0.0575002"),
    ("gpt-6-luna", None, "flex", 272001, None, True, "0.0287501"),
    ("gpt-6-luna", "auto", "priority", 272001, None, True, "0.1150004"),
    ("gpt-6.1-sol", "unknown", "flex", 272001, None, True, "0.572002"),
    ("gpt-6-luna", "scale", None, 272001, None, True, "0.0575002"),
    ("gpt-6.1-sol", "default", None, 272001, "0.0031", True, "0.0031"),
    ("gpt-6.1-sol", "default", None, 272001, None, False, None),
))
async def test_prepared_openai_text_cost(monkeypatch, model, tier, requested, prompt, inline_cost, direct, expected):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    settings = SimpleNamespace(config={}, get={"config.output_run_cost": True}.get)
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)
    endpoint = "https://api.openai.com/v1" if direct else "https://pricing-gateway.invalid/v1"
    sent = []

    def send(request):
        sent.append(request)
        assert str(request.url) == f"{endpoint}/chat/completions"
        return httpx.Response(200, json={
            "id": "cost-fixture", "created": 0, "object": "chat.completion", "model": model,
            **({"service_tier": tier} if tier is not None else {}),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "  answer  "},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": 10000, "total_tokens": prompt + 10000,
                      "prompt_tokens_details": {"cached_tokens": 30000, "cache_write_tokens": 20000},
                      "completion_tokens_details": {"reasoning_tokens": 5000}, "response_cost": inline_cost},
        })

    request = CompletionRequest(model, model, [{"role": "user", "content": "usr"}], 5, False, service_tier=requested)
    result, usage = await agent_ai_handler.complete_prepared_chat(
        request, CompletionRoute("openai", "openai", model), base_url=endpoint, api_key="fixture-key",
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)),
    )
    assert len(sent) == 1 and (result.text, result.finish_reason) == ("  answer  ", "stop")
    assert usage["total_tokens"] == prompt + 10000
    assert result.cost_usd == (Decimal(expected) if expected is not None else None)


@pytest.mark.parametrize("response", (MockResponse("resp", "stop"), None))
def test_record_completion_metadata_counts_calls_without_tokens(response):
    details = init_run_details()
    LiteLLMAIHandler._record_completion_metadata(response)
    assert details.num_ai_calls == 1
    assert details.has_token_usage is False


def _bare_handler():
    """Build a handler without __init__, which would demand real provider credentials."""
    handler = LiteLLMAIHandler.__new__(LiteLLMAIHandler)
    handler.azure = False
    handler.api_base = None
    handler.repetition_penalty = None
    handler.add_litellm_callbacks = False
    handler.claude_extended_thinking_models = []
    handler.claude_adaptive_thinking_models_override = []
    handler.no_temperature_models = []
    handler.additional_reasoning_effort_models = []
    handler.user_message_only_models = []
    handler._claude_thinking_controls = {
        "enable_claude_adaptive_thinking": False,
        "enable_claude_extended_thinking": False,
        "extended_thinking_budget_tokens": 2048,
        "extended_thinking_max_output_tokens": 4096,
    }
    handler._custom_llm_provider = ""
    handler._aws_imds_mode = False
    handler._aws_imds_fell_back = False
    handler._aws_static_creds = None
    handler._aws_active_creds = {}
    handler._aws_bedrock_lock = None
    return handler


def _streaming_handler():
    handler = LiteLLMAIHandler.__new__(LiteLLMAIHandler)
    handler._sdk_header_defaults = {"organization": None, "project": None, "custom_headers": {}}
    handler.streaming_required_models = ["streaming-model"]
    handler.force_streaming_provider = ""
    handler.force_streaming_api_base_substrings = []
    return handler


async def _async_chunks(*chunks):
    for chunk in chunks:
        yield chunk


@pytest.mark.asyncio
async def test_streamed_completion_preserves_finalized_usage_and_collects_known_cost(monkeypatch):
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cache_read_input_tokens": 80,
        "cache_creation_input_tokens": 10,
        "completion_tokens_details": {"reasoning_tokens": 8},
    }
    content_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="streamed"), finish_reason="stop")],
        usage=None,
    )
    usage_chunk = SimpleNamespace(choices=[], usage=usage)
    handler = _streaming_handler()
    _set_cost_collection(monkeypatch, True)

    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
    ) as acompletion, patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.completion_cost",
        return_value=0.071,
    ) as completion_cost:
        acompletion.return_value = _async_chunks(content_chunk, usage_chunk)
        init_run_details()
        resp, finish_reason, response = await handler._get_completion(
            model="streaming-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        handler._record_completion_metadata(response, model="streaming-model")

    details = get_run_details()
    assert (resp, finish_reason) == ("streamed", "stop")
    assert response.usage is usage
    assert details.total_tokens == 120
    assert details.total_cost_usd == Decimal("0.071")
    assert details.cost_status == "complete"
    assert acompletion.call_args.kwargs["stream_options"] == {"include_usage": True}
    assert completion_cost.call_args.kwargs["completion_response"]["usage"] == usage


@pytest.mark.asyncio
async def test_streamed_completion_without_finalized_usage_marks_cost_unavailable(monkeypatch):
    content_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="streamed"), finish_reason="stop")],
        usage=None,
    )
    handler = _streaming_handler()
    _set_cost_collection(monkeypatch, True)

    with patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
        new_callable=AsyncMock,
    ) as acompletion, patch(
        "pr_agent.algo.ai_handlers.litellm_ai_handler.litellm.completion_cost",
    ) as completion_cost:
        acompletion.return_value = _async_chunks(content_chunk)
        init_run_details()
        _, _, response = await handler._get_completion(model="streaming-model", messages=[])
        handler._record_completion_metadata(response, model="streaming-model")

    details = get_run_details()
    assert response.usage is None
    assert details.num_ai_calls == 1
    assert details.has_token_usage is False
    assert details.known_cost_call_count == 0
    assert details.cost_status == "unavailable"
    assert details.total_cost_usd == Decimal(0)
    completion_cost.assert_not_called()


@pytest.mark.asyncio
async def test_chat_completion_records_the_call_it_just_made(monkeypatch):
    """Guard the wiring, not just the recorder.

    litellm is the default handler, so if `chat_completion` stops calling
    `_record_completion_metadata` every counter silently drops to zero.
    """
    handler = _bare_handler()

    async def fake_get_completion(**_kwargs):
        return "resp", "stop", _Response(_Usage(100, 10, 110))

    monkeypatch.setattr(handler, "_get_completion", fake_get_completion)

    init_run_details()
    resp, finish_reason = await handler.chat_completion(model="some-model", system="sys", user="usr")

    details = get_run_details()
    assert (resp, finish_reason) == ("resp", "stop")
    assert details.num_ai_calls == 1
    assert details.prompt_tokens == 100
    assert details.completion_tokens == 10
    assert details.total_tokens == 110


@pytest.mark.asyncio
async def test_chat_completion_preserves_configured_model_for_cost_breakdown(monkeypatch):
    handler = _bare_handler()
    handler.azure = True
    response = _Response(_Usage(100, 10, 110))
    routed_models = []

    async def fake_get_completion(**kwargs):
        routed_models.append(kwargs["model"])
        return "resp", "stop", response

    monkeypatch.setattr(handler, "_get_completion", fake_get_completion)

    with patch.object(
        handler,
        "_record_completion_metadata",
        wraps=handler._record_completion_metadata,
    ) as record_completion_metadata:
        init_run_details()
        await handler.chat_completion(model="gpt-4.1", system="sys", user="usr")

    assert routed_models == ["azure/gpt-4.1"]
    record_completion_metadata.assert_called_once_with(
        response,
        model="azure/gpt-4.1",
        display_model="gpt-4.1",
    )


@pytest.mark.asyncio
async def test_chat_completion_does_not_record_when_the_call_fails(monkeypatch):
    """A failed model must not be counted, or fallback runs would inflate the totals."""
    handler = _bare_handler()

    async def failing_get_completion(**_kwargs):
        raise ValueError("provider exploded")

    monkeypatch.setattr(handler, "_get_completion", failing_get_completion)

    init_run_details()
    with pytest.raises(openai.APIError) as raised:
        await handler.chat_completion(model="some-model", system="sys", user="usr")

    # The handler wraps the provider failure; the original cause must survive for diagnostics.
    assert isinstance(raised.value.__cause__, ValueError)

    details = get_run_details()
    assert details.num_ai_calls == 0
    assert details.has_token_usage is False


@pytest.mark.asyncio
async def test_concurrent_chat_completions_accumulate_into_one_collector(monkeypatch):
    """`/improve` fans out chunks with asyncio.gather; every chunk must be counted."""
    handler = _bare_handler()

    async def fake_get_completion(**_kwargs):
        await asyncio.sleep(0)
        return "resp", "stop", _Response(_Usage(10, 1, 11))

    monkeypatch.setattr(handler, "_get_completion", fake_get_completion)

    init_run_details()
    await asyncio.gather(*(
        handler.chat_completion(model="some-model", system="sys", user=f"usr-{i}")
        for i in range(3)
    ))

    details = get_run_details()
    assert details.num_ai_calls == 3
    assert details.total_tokens == 33
