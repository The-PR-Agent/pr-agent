import asyncio
import json
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest

from pr_agent.algo.ai_handlers import agent_ai_handler
from pr_agent.algo.ai_handlers.providers.anthropic_messages_cost import estimate_anthropic_messages_cost
from pr_agent.algo.ai_handlers.providers.openai_chat_cost import estimate_openai_chat_cost
from pr_agent.algo.ai_handlers.request_plan import CompletionRequest, CompletionRoute
from pr_agent.algo.run_details import init_run_details
from pr_agent.telemetry import model_attempt
from pr_agent.telemetry.langfuse_attempt import LangfuseBinding
from tests.unittest._sdk_llm_responses import _sdk_chat_event, _sdk_chat_response, _sdk_responses_response
from tests.unittest._telemetry_helpers import build_in_memory_meter


def _set_cost_collection(monkeypatch, enabled):
    settings = SimpleNamespace(config={}, ai={}, get={"config.output_run_cost": enabled}.get)
    monkeypatch.setattr(agent_ai_handler, "get_settings", lambda **_: settings)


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
    monkeypatch.setattr(model_attempt, "global_settings", {"AI.SUCCESS_CALLBACK": ["otel"]})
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


@pytest.mark.parametrize("calls", [1, 3, 0])
async def test_chat_completion_records_only_successful_calls(monkeypatch, calls):
    _set_cost_collection(monkeypatch, False)

    def respond(request):
        if not calls:
            return httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "fixture"}})
        return _sdk_chat_response(request, model="gpt-4o", content="resp", prompt_tokens=100,
                                  completion_tokens=10, total_tokens=110)

    handler = agent_ai_handler.AgentAIHandler(
        model="gpt-4o", base_url="https://api.openai.com/v1", api_key="fixture-key", timeout=10,
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    details = init_run_details()
    if not calls:
        with pytest.raises(openai.APIError):
            await handler.chat_completion(model="gpt-4o", system="sys", user="usr")
        assert details.num_ai_calls == 0 and details.has_token_usage is False
        return

    results = await asyncio.gather(*(
        handler.chat_completion(model="gpt-4o", system="sys", user=f"usr-{i}") for i in range(calls)
    ))
    assert results == [("resp", "stop")] * calls
    assert (details.num_ai_calls, details.prompt_tokens, details.completion_tokens, details.total_tokens) == (
        calls, 100 * calls, 10 * calls, 110 * calls,
    )
