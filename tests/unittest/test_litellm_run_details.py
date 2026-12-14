import asyncio
import json
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
import openai
import pytest

from pr_agent.algo.ai_handlers import agent_ai_handler, litellm_ai_handler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.algo.ai_handlers.litellm_helpers import MockResponse
from pr_agent.algo.ai_handlers.providers.anthropic_messages_cost import estimate_anthropic_messages_cost
from pr_agent.algo.ai_handlers.providers.openai_chat_cost import estimate_openai_chat_cost
from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
from pr_agent.algo.run_details import init_run_details
from pr_agent.telemetry import model_attempt
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from tests.unittest._telemetry_helpers import build_in_memory_meter
from tests.unittest.test_litellm_api_key_guard import _sdk_chat_event, _sdk_chat_response, _sdk_responses_response


@dataclass(eq=False)
class _Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _response(usage):
    choices = [{"message": {"content": "resp"}, "finish_reason": "stop"}]
    return SimpleNamespace(usage=usage, dict=lambda: {"choices": choices, "usage": usage})


def _set_cost_collection(monkeypatch, enabled, base_models=None):
    settings = SimpleNamespace(config={}, litellm={}, get={
        "config.output_run_cost": enabled, "litellm.base_models": base_models}.get)
    for module in (litellm_ai_handler, agent_ai_handler):
        monkeypatch.setattr(module, "get_settings", lambda **_: settings)


def test_record_completion_metadata_accumulates_usage():
    details = init_run_details()
    LiteLLMAIHandler._record_completion_metadata(_response(_Usage(100, 10, 110)))
    LiteLLMAIHandler._record_completion_metadata(_response(_Usage(50, 5, 55)))
    counts = (details.num_ai_calls, details.prompt_tokens, details.completion_tokens, details.total_tokens)
    assert counts == (2, 150, 15, 165)


# An opaque id such as a Bedrock inference profile ARN is priced through litellm.base_models.
_ARN = "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc"


@pytest.mark.parametrize(("model", "display_model", "base_model"), (
    ("model-a", None, None), ("azure/gpt-5", "gpt-5_thinking", None),
    (_ARN, None, "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0"),
))
def test_record_completion_metadata_prices_routed_model(monkeypatch, model, display_model, base_model):
    usage = _Usage(100, 10, 110)
    _set_cost_collection(monkeypatch, True, {model: base_model} if base_model else None)
    details = init_run_details()
    with patch.object(litellm_ai_handler.litellm, "completion_cost", return_value=0.0842) as completion_cost:
        LiteLLMAIHandler._record_completion_metadata(_response(usage), model=model, display_model=display_model)

    assert details.total_cost_usd == Decimal("0.0842")
    assert details.known_cost_call_count == 1
    assert details.cost_status == "complete"
    assert details.model_costs_usd == {display_model or model: Decimal("0.0842")}
    assert completion_cost.call_args.kwargs["model"] == model
    assert completion_cost.call_args.kwargs["completion_response"]["usage"] is usage
    assert completion_cost.call_args.kwargs.get("base_model") == base_model
    assert ("base_model" in completion_cost.call_args.kwargs) == bool(base_model)


@pytest.mark.parametrize(("response", "enabled", "expected"), (
    ({"usage": {"cost": "0.0031"}}, True, Decimal("0.0031")),
    ({"usage": {"response_cost": 0}}, True, None),
    ({"usage": {"prompt_tokens": 0, "completion_tokens": 0, "queue_time": 0.019, "prompt_time": 0.004}}, True, None),
    (_response(_Usage(100, 10, 110)), False, None),
    ({"usage": {"response_cost": Decimal("0.0031"), "cost": 4}, "_hidden_params": {"response_cost": 5}},
     True, Decimal("0.0031")),
    ({"usage": {"response_cost": True, "cost": "NaN"}, "_hidden_params": {"response_cost": "0.0042"}},
     True, Decimal("0.0042")),
))
def test_record_completion_metadata_inline_cost_without_catalog_lookup(monkeypatch, response, enabled, expected):
    _set_cost_collection(monkeypatch, enabled)
    details = init_run_details()
    with patch.object(litellm_ai_handler.litellm, "completion_cost") as completion_cost:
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
    _set_cost_collection(monkeypatch, enabled)
    endpoint, sent = "https://reported-cost.invalid/v1", []

    def send(request):
        sent.append(request)
        assert str(request.url) == f"{endpoint}/chat/completions"
        return _sdk_chat_response(request, content="  answer  ", completion_tokens=2, **fields)

    read_cost = Mock(wraps=agent_ai_handler.read_positive_response_cost)
    monkeypatch.setattr(agent_ai_handler, "read_positive_response_cost", read_cost)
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


@pytest.mark.parametrize("report_cost", (True, False))
@pytest.mark.parametrize(("model", "tier", "requested", "prompt", "inline_cost", "direct", "expected", "long_writes"), (
    ("gpt-6.1-sol", "default", "flex", 272000, None, True, "0.597", None),
    ("gpt-6.1-sol", "priority", None, 272001, None, True, "2.288008", None),
    ("gpt-6.1-sol", "ultrafast", None, 272001, None, True, "6.864024", None),
    *(("gpt-6-luna", tier, requested, 272001, None, True, expected, None) for tier, requested, expected in (
        ("fast", None, "0.1150004"), ("flex", None, "0.0287501"), ("ultrafast", None, None),
        (None, None, "0.0575002"), (None, "flex", "0.0287501"), ("auto", "priority", "0.1150004"),
        ("scale", None, "0.0575002"),
    )),
    ("gpt-6.1-sol", "unknown", "flex", 272001, None, True, "0.572002", None),
    ("gpt-6.1-sol", "default", None, 272001, "0.0031", True, "0.0031", None),
    ("gpt-6.1-sol", "default", None, 272001, None, False, None, None),
    ("responses/gpt-6.1-sol", "default", None, 272000, None, True, "0.597", 0),
    ("responses/gpt-6-luna", "default", None, 272001, None, True, "0.0605002", 12000),
    ("responses/gpt-6.1-sol", "priority", None, 272001, None, True, "2.408008", 12000),
    ("responses/gpt-6-luna", "flex", None, 272001, None, True, "0.0302501", 12000),
    *(("responses/gpt-6-luna", "default", None, 272001, None, True, None, invalid) for invalid in (None, True, 25000)),
    *(("responses/gpt-6-sol", tier, None, prompt, None, True, expected, ttl) for tier, prompt, expected, ttl in (
        ("default", 272000, "0.600", 0), ("flex", 272001, "0.605002", 12000),
        ("priority", 272001, "2.420008", 12000), ("ultrafast", 272001, None, 12000),
    )),
    ("responses/gpt-6-luna", "default", None, 272001, None, False, None, 12000),
    ("gpt-6.1-sol", None, None, 2000, None, (("chatcmpl-a1", "chatcmpl-a1"), "chatcmpl-a1"), "0.104", None),
    ("gpt-6-luna", None, None, 2000, None, (("chatcmpl-a1", None), "chatcmpl-a1"), "0.0052", None),
    *(("gpt-6.1-sol", None, None, 2000, None, (ids, None), "0.104", None) for ids in (
        (None, None), ("chatcmpl-a1", "chatcmpl-b2"), ("sk-fixture", "sk-fixture"), ("chatcmpl-a1", "sk-fixture"))),
))
async def test_prepared_openai_text_cost(monkeypatch, model, tier, requested, prompt, inline_cost, direct,
                                         expected, long_writes, report_cost):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    _set_cost_collection(monkeypatch, report_cost)
    (meter, reader), price = build_in_memory_meter(), Mock(wraps=agent_ai_handler.estimate_openai_chat_cost)
    monkeypatch.setattr(agent_ai_handler, "estimate_openai_chat_cost", price)
    monkeypatch.setattr(model_attempt, "get_meter", lambda: meter)
    monkeypatch.setattr(model_attempt, "global_settings", {"LITELLM.SUCCESS_CALLBACK": ["otel"]})
    monkeypatch.setenv(model_attempt.METRICS_ENV, str(report_cost).lower())
    monkeypatch.setattr(model_attempt, "time", SimpleNamespace(time_ns=lambda: 1_700_000_000_000_000_000))
    endpoint = "https://api.openai.com/v1" if direct else "https://pricing-gateway.invalid/v1"
    responses, streaming = model.startswith("responses/"), isinstance(direct, tuple)
    transport_model = f"openai/{model}" if responses else model
    tracer = Mock()
    tracing = (LangfuseBinding(tracer=tracer, environment=None, record_success=True, record_failure=True)
               if direct and model in ("gpt-6.1-sol", "gpt-6-luna") else None)
    details = {"cached_tokens": 30000, "cache_write_tokens": 20000}
    if long_writes is not None:
        details["cache_write_tokens_details"] = {"ttl_30m_tokens": 20000 - long_writes, "ttl_12h_tokens": long_writes}
    common = {"model": model.removeprefix("responses/")} | ({"service_tier": tier} if tier is not None else {})

    def send(request):
        assert str(request.url) == f"{endpoint}/{'responses' if responses else 'chat/completions'}"
        if responses:
            body = _sdk_responses_response(request, content="  answer  ").json()
            body["usage"] = dict(input_tokens=prompt, output_tokens=10000, total_tokens=prompt + 10000,
                                 input_tokens_details=details, output_tokens_details={"reasoning_tokens": 5000})
            return httpx.Response(200, json=body | common)
        if streaming:
            events = (_sdk_chat_event({"role": "assistant", "content": "  answer  "}, "stop", model=model,
                                      chunk_id=direct[0][0]),
                      _sdk_chat_event(counts=(prompt, 10000, prompt + 10000), model=model, chunk_id=direct[0][1]),
                      b"data: [DONE]\n\n")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"".join(events))
        chat = _sdk_chat_response(request, content="  answer  ", completion_tokens=10000, prompt_tokens=prompt,
                                  total_tokens=prompt + 10000, prompt_tokens_details=details,
                                  completion_tokens_details={"reasoning_tokens": 5000}, response_cost=inline_cost)
        return httpx.Response(200, json=chat.json() | common)
    request = CompletionRequest(model, transport_model, [{"role": "user", "content": "usr"}], 5, streaming,
                                service_tier=requested, reasoning_effort="high" if responses else None)
    respond = Mock(side_effect=send)
    result, actual_usage = await agent_ai_handler.complete_prepared_chat(
        request, CompletionRoute("openai", "openai", transport_model), base_url=endpoint, api_key="fixture-key",
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)), tracing=tracing,
    )
    assert respond.call_count == 1 and (result.text, result.finish_reason) == ("  answer  ", "stop")
    assert actual_usage["total_tokens"] == prompt + 10000
    assert result.cost_usd == (Decimal(expected) if report_cost and expected is not None else None)
    attributes = [call.kwargs["attributes"] for call in tracer.start_span.call_args_list]
    assert [attr.get("llm.cost.total") for attr in attributes] == ([expected and float(expected)] if tracing else [])
    if streaming:
        (span,) = attributes
        assert span["llm.is_streaming"] == "True"
        assert json.loads(span["llm.invocation_parameters"]) == {
            "stream": True, "stream_options": {"include_usage": True}}
        start = datetime.fromisoformat(json.loads(span["langfuse.observation.completion_start_time"]))
        assert (start.timestamp(), span.get("llm.response.id")) == (1.7e9, direct[1])
        assert not any(i in str(span) for i in direct[0] if i not in (None, direct[1]))
    data = reader.get_metrics_data()
    points = [(m.name, p) for r in (data.resource_metrics if data else ()) for s in r.scope_metrics
              for m in s.metrics for p in m.data.data_points]
    sums = {(name, p.attributes.get("gen_ai.token.type")): p.sum for name, p in points}
    labels = {"gen_ai.operation.name": "chat", "gen_ai.system": "openai", "gen_ai.request.model": model,
              "gen_ai.framework": "litellm"}
    assert all({k: v for k, v in p.attributes.items() if k != "gen_ai.token.type"} == labels for _, p in points)
    assert price.call_count <= 1 and len(sums) == bool((tracing or streaming) and report_cost) * (
        4 + bool(expected) + 2 * streaming)
    if streaming and report_cost:
        first = sums["gen_ai.server.time_to_first_token", None]
        generation = 10000 * sums["gen_ai.server.time_per_output_token", None]
        assert first >= 0 and generation > 0 and first + generation == pytest.approx(
            sums["gen_ai.client.response.duration", None])
    assert not sums or (sums["gen_ai.client.token.usage", "input"], sums.get(("gen_ai.usage.cost", None))) == (
        prompt, expected and float(expected))
    assert not sums or sums["gen_ai.client.response.duration", None] < sums["gen_ai.client.operation.duration", None]


_IMAGE_QUESTION = [{"type": "text", "text": "q"}, {"type": "image_url", "image_url": {"url": "https://image.test/q"}}]

@pytest.mark.parametrize(("model", "content", "cost"), (
    ("gpt-6.1-sol", "q", "0.003"), ("gpt-6.1-sol", _IMAGE_QUESTION, "0.003"),
    ("gpt-6-sol", _IMAGE_QUESTION, None), ("gpt-6.1-sol", [{"type": "text", "text": "q"}], None),
    ("gpt-6.1-sol", [_IMAGE_QUESTION[0], {"type": "image_url", "image_url": {}}], None),
))
def test_openai_chat_cost_prices_text_and_image_questions_alike(model, content, cost):
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    request = CompletionRequest(model, model, [{"role": "user", "content": content}], 5, False)
    route, metadata = CompletionRoute("openai", "openai", model), {"model_name": model, "token_usage": usage}
    assert estimate_openai_chat_cost(request, route, "https://api.openai.com/v1", metadata) == (
        Decimal(cost) if cost else None
    )


_ANTHROPIC_USAGE = {
    "input_tokens": 100000, "output_tokens": 10000, "cache_read_input_tokens": 30000,
    "cache_creation_input_tokens": 20000,
    "cache_creation": {"ephemeral_5m_input_tokens": 8000, "ephemeral_1h_input_tokens": 12000},
    "output_tokens_details": {"thinking_tokens": 5000},
}


@pytest.mark.parametrize(("model", "usage", "call", "expected"), (
    ("claude-sonnet-5", {}, {}, "0.374"),
    ("claude-opus-4-6", {}, {}, "0.935"),
    ("claude-opus-4-8", {}, {}, "0.935"),
    ("claude-sonnet-5", {"cache_read_input_tokens": None, "cache_creation_input_tokens": None,
                         "cache_creation": None, "output_tokens_details": None}, {}, "0.3"),
    *(("claude-sonnet-5", {field: value}, {}, None) for field, value in (
        ("cache_creation", None), ("cache_creation_input_tokens", 25000), ("cache_creation_input_tokens", None),
        ("service_tier", "priority"), ("cache_read_input_tokens", -1), ("input_tokens", True),
    )),
    *(("claude-opus-4-8", usage, {}, None) for usage in ({"speed": "fast"}, {"inference_geo": "us"})),
    *(("claude-sonnet-5", {}, call, None) for call in (
        {"served": "claude-sonnet-5-5"}, {"endpoint": "https://pricing-gateway.invalid"},
        {"api_key": "sk-ant-oat-fixture"}, {"api_key": "", "auth_token": "fixture-bearer"},
    )),
    *(("claude-sonnet-5", {}, {"extra_headers": {name: "fixture"}}, None)
      for name in ("Anthropic-Beta", "Authorization", "X-Api-Key")),
    *((model, {}, {}, None) for model in ("claude-sonnet-4", "claude-sonnet-4-5")),
))
async def test_prepared_anthropic_text_cost(monkeypatch, model, usage, call, expected):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_anthropic")
    httpx2 = pytest.importorskip("httpx2")
    _set_cost_collection(monkeypatch, True)
    options = {"api_key": "fixture-key", **call}
    endpoint, served = options.pop("endpoint", "https://api.anthropic.com"), options.pop("served", model)
    body_usage = _ANTHROPIC_USAGE | usage

    def send(request):
        assert str(request.url) == f"{endpoint}/v1/messages"
        return httpx2.Response(200, request=request, json={
            "id": "cost-fixture", "type": "message", "role": "assistant", "model": served,
            "content": [{"type": "text", "text": "  answer  "}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": body_usage,
        })
    respond, name = Mock(side_effect=send), f"anthropic/{model}"
    request = CompletionRequest(name, name, [{"role": "user", "content": "usr"}], 5, False, max_tokens=4096)
    result, reported = await agent_ai_handler.complete_prepared_chat(
        request, CompletionRoute("anthropic", "anthropic", name), base_url=endpoint,
        http_client_factory=lambda: httpx2.AsyncClient(transport=httpx2.MockTransport(respond)), **options,
    )
    assert respond.call_count == 1 and (result.text, result.finish_reason) == ("  answer  ", "stop")
    assert reported["output_tokens"] == 10000
    for field in ("cache_read_input_tokens", "cache_creation_input_tokens"):
        assert result.reported_cache_tokens.get(field, 0) == max(body_usage[field] or 0, 0)
    assert result.cost_usd == (Decimal(expected) if expected is not None else None)
    assert estimate_anthropic_messages_cost(replace(request, streaming=True), endpoint,
        options["api_key"] or options.get("auth_token", ""), options.get("extra_headers"),
        {"model_name": served, "usage": body_usage}) == (Decimal("0.374") if "auth_token" in call else result.cost_usd)


@pytest.mark.parametrize("response", (MockResponse("resp", "stop"), None))
def test_record_completion_metadata_counts_calls_without_tokens(response):
    details = init_run_details()
    LiteLLMAIHandler._record_completion_metadata(response)
    assert details.num_ai_calls == 1
    assert details.has_token_usage is False


def _bare_handler():
    """Build a handler without __init__, which would demand real provider credentials."""
    handler = LiteLLMAIHandler.__new__(LiteLLMAIHandler)
    switches = ("azure", "add_litellm_callbacks", "_aws_imds_mode", "_aws_imds_fell_back")
    vars(handler).update(dict.fromkeys(switches, False))
    vars(handler).update(dict.fromkeys(("api_base", "repetition_penalty", "_aws_static_creds", "_aws_bedrock_lock")))
    for field in ("claude_extended_thinking_models", "claude_adaptive_thinking_models_override",
                  "no_temperature_models", "additional_reasoning_effort_models", "user_message_only_models"):
        setattr(handler, field, [])
    handler._claude_thinking_controls = {
        "enable_claude_adaptive_thinking": False,
        "enable_claude_extended_thinking": False,
        "extended_thinking_budget_tokens": 2048,
        "extended_thinking_max_output_tokens": 4096,
    }
    handler._custom_llm_provider = ""
    handler._aws_active_creds = {}
    return handler


@pytest.mark.parametrize("usage", ({
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "cache_read_input_tokens": 80,
    "cache_creation_input_tokens": 10,
    "completion_tokens_details": {"reasoning_tokens": 8},
}, None))
async def test_streamed_completion_preserves_finalized_usage_and_prices_only_known_cost(monkeypatch, usage):
    async def chunks():
        choice = SimpleNamespace(delta=SimpleNamespace(content="streamed"), finish_reason="stop")
        yield SimpleNamespace(choices=[choice], usage=None)
        if usage:
            yield SimpleNamespace(choices=[], usage=usage)
    handler = LiteLLMAIHandler.__new__(LiteLLMAIHandler)
    handler._sdk_header_defaults = {"organization": None, "project": None, "custom_headers": {}}
    handler.streaming_required_models = ["streaming-model"]
    handler.force_streaming_provider = ""
    handler.force_streaming_api_base_substrings = []
    _set_cost_collection(monkeypatch, True)

    acompletion, completion_cost = AsyncMock(return_value=chunks()), Mock(return_value=0.071)
    monkeypatch.setattr(litellm_ai_handler, "acompletion", acompletion)
    monkeypatch.setattr(litellm_ai_handler.litellm, "completion_cost", completion_cost)
    details = init_run_details()
    messages = [{"role": "user", "content": "hello"}]
    resp, finish_reason, response = await handler._get_completion(model="streaming-model", messages=messages)
    handler._record_completion_metadata(response, model="streaming-model")
    assert (resp, finish_reason) == ("streamed", "stop")
    assert response.usage is usage
    assert details.num_ai_calls == 1
    assert details.has_token_usage is bool(usage)
    assert details.total_tokens == (120 if usage else 0)
    assert details.total_cost_usd == (Decimal("0.071") if usage else Decimal(0))
    assert details.known_cost_call_count == int(bool(usage))
    assert details.cost_status == ("complete" if usage else "unavailable")
    assert acompletion.call_args.kwargs["stream_options"] == {"include_usage": True}
    assert completion_cost.call_count == int(bool(usage))
    if usage:
        assert completion_cost.call_args.kwargs["completion_response"]["usage"] == usage


@pytest.mark.parametrize(("calls", "azure"), ((1, False), (3, False), (1, True), (0, False)))
async def test_chat_completion_records_only_successful_calls(monkeypatch, calls, azure):
    """Record each successful call, including concurrent chunks, and preserve the provider failure cause."""
    handler = _bare_handler()
    handler.azure = azure
    response, routed_models = _response(_Usage(100, 10, 110)), []

    async def fake_get_completion(**kwargs):
        if not calls:
            raise ValueError("provider exploded")
        await asyncio.sleep(0)
        routed_models.append(kwargs["model"])
        return "resp", "stop", response

    monkeypatch.setattr(handler, "_get_completion", fake_get_completion)
    details = init_run_details()
    if not calls:
        with pytest.raises(openai.APIError) as raised:
            await handler.chat_completion(model="some-model", system="sys", user="usr")
        assert isinstance(raised.value.__cause__, ValueError)
        assert details.num_ai_calls == 0 and details.has_token_usage is False
        return

    with patch.object(handler, "_record_completion_metadata", wraps=handler._record_completion_metadata) as record:
        results = await asyncio.gather(*(
            handler.chat_completion(model="gpt-4.1", system="sys", user=f"usr-{i}")
            for i in range(calls)
        ))
    routed = "azure/gpt-4.1" if azure else "gpt-4.1"
    assert results == [("resp", "stop")] * calls and routed_models == [routed] * calls
    assert record.call_count == calls
    record.assert_called_with(response, model=routed, display_model="gpt-4.1")
    assert (details.num_ai_calls, details.prompt_tokens, details.completion_tokens, details.total_tokens) == (
        calls, 100 * calls, 10 * calls, 110 * calls,
    )
