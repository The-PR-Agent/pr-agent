"""A model attempt exports one span; content leaves only while message logging is enabled."""

import json
from asyncio import CancelledError
from functools import partial
from types import SimpleNamespace

import pytest
from opentelemetry.trace import NonRecordingSpan, SpanContext, StatusCode, TraceFlags, set_span_in_context, use_span

from pr_agent.telemetry import model_attempt as telemetry
from pr_agent.telemetry.langfuse_attempt import langfuse_model_attempt
from tests.unittest._telemetry_helpers import build_in_memory_tracer

KEY = "LITELLM.TURN_OFF_MESSAGE_LOGGING"
MESSAGES = [{"role": "system", "content": "SECRET-SYSTEM"}, {"role": "user", "content": "SECRET-DIFF"}]
BOUNDED = {
    "gen_ai.request.model": "gpt-4o", "gen_ai.system": "openai", "gen_ai.request.temperature": 0.2,
    "llm.is_streaming": "False", "llm.request.type": "acompletion",
}
ANSWERED = {
    "gen_ai.response.id": "chatcmpl-1", "gen_ai.response.model": "gpt-4o-2024",
    "gen_ai.usage.input_tokens": 11, "gen_ai.usage.output_tokens": 7, "gen_ai.usage.total_tokens": 18,
}
FAILED = {"error.type": "RateLimited", "error.code": "429", "http.response.status_code": 429}


class RateLimited(Exception):
    status_code = 429


def _unreadable():
    raise RuntimeError


def _attempt(monkeypatch, outcome, *, host=False, request=lambda: {KEY: False}, provider="openai", tracer=None,
             callback=("otel",)):
    ai_message = pytest.importorskip("langchain_core.messages").AIMessage
    command_tracer, exporter = build_in_memory_tracer()
    monkeypatch.setattr(telemetry, "get_tracer", tracer or (lambda: command_tracer))
    callback_key = "LITELLM.FAILURE_CALLBACK" if outcome else "LITELLM.SUCCESS_CALLBACK"
    monkeypatch.setattr(telemetry, "global_settings", {KEY: host, callback_key: list(callback)})
    monkeypatch.setattr(telemetry, "get_settings", request)
    chat_model = SimpleNamespace(model_name="gpt-4o", temperature=0.2, streaming=False)
    with command_tracer.start_as_current_span("pr_agent.command"):
        try:
            with telemetry.model_attempt(provider, chat_model, MESSAGES) as attempt:
                if outcome:
                    raise outcome
                attempt.response = ai_message(
                    "SECRET-ANSWER", usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
                    response_metadata={"id": "chatcmpl-1", "model_name": "gpt-4o-2024", "finish_reason": "stop"},
                )
        except RateLimited as error:
            assert error is outcome  # an export never changes what the attempt raises
    return {span.name: span for span in exporter.get_finished_spans()}


@pytest.mark.parametrize(("host", "request_policy", "exported"), [
    (False, lambda: {KEY: False}, True), (True, lambda: {KEY: False}, False), (False, lambda: {KEY: True}, False),
    (True, lambda: {KEY: True}, False), (False, _unreadable, False),
])
@pytest.mark.parametrize("outcome", [None, RateLimited("SECRET-ERROR")])
def test_attempt_span_mirrors_the_litellm_otel_callback(monkeypatch, outcome, host, request_policy, exported):
    spans = _attempt(monkeypatch, outcome, host=host, request=request_policy)
    attempt, command = spans["litellm_request"], spans["pr_agent.command"]
    parts = lambda content: [{"type": "text", "content": content}]  # noqa: E731
    expected = BOUNDED | (FAILED if outcome else ANSWERED)
    if exported:
        expected |= {
            "gen_ai.operation.name": "acompletion",
            "gen_ai.input.messages": json.dumps([{"role": m["role"], "parts": parts(m["content"])} for m in MESSAGES]),
        } | ({} if outcome else {
            "gen_ai.response.finish_reasons": '["stop"]',
            "gen_ai.output.messages": json.dumps(
                [{"role": "assistant", "parts": parts("SECRET-ANSWER"), "finish_reason": "stop"}]
            ),
        })
    assert attempt.parent.span_id == command.context.span_id and dict(attempt.attributes) == expected
    assert attempt.status.status_code is (StatusCode.ERROR if outcome else StatusCode.OK)
    assert attempt.status.description is None and not attempt.events
    assert "SECRET-ERROR" not in attempt.to_json()


def test_export_failure_and_unprepared_providers_leave_the_attempt_unexported(monkeypatch):
    for options in ({"tracer": _unreadable}, {"provider": None}, {"callback": ()}):
        assert list(_attempt(monkeypatch, None, **options)) == ["pr_agent.command"]


@pytest.mark.parametrize(("record_success", "record_failure", "explicit_parent"), [
    (True, False, False), (False, True, False), (True, True, False), (False, False, False), (True, True, True),
])
def test_langfuse_attempts_respect_independent_outcomes_and_privacy(record_success, record_failure, explicit_parent):
    tracer, exporter = build_in_memory_tracer()
    observe = partial(langfuse_model_attempt, tracer, "openai", "gpt-4o", MESSAGES, include_content=False,
                      record_success=record_success, record_failure=record_failure)
    with pytest.raises(RateLimited) as error, observe():
        raise (outcome := RateLimited("SECRET-ERROR"))
    assert error.value is outcome
    with pytest.raises(CancelledError), observe():
        raise CancelledError
    flags = TraceFlags.SAMPLED if explicit_parent else TraceFlags.DEFAULT
    parent = NonRecordingSpan(SpanContext(1, 2, False, TraceFlags(flags)))
    options = {"parent_context": set_span_in_context(parent) if explicit_parent else None,
               "parent_attributes": {"session.id": "session", "langfuse.trace.name": "x" * 201, "bad": "SECRET-EXTRA"}}
    with use_span(parent), observe(**options) as attempt:
        attempt.response = SimpleNamespace(
            text="SECRET-ANSWER", usage_metadata={"input_tokens": 31, "input_token_details": {"cache_read": 5}},
            response_metadata=None,
        )
        attempt.cost_usd = float("nan")

    spans = exporter.get_finished_spans()
    assert [span.status.status_code for span in spans] == [StatusCode.ERROR] * record_failure + (
        [StatusCode.OK] * record_success
    )
    for span in spans:
        assert span.attributes["langfuse.observation.type"] == "generation"
        expected_parent = parent.get_span_context() if explicit_parent and span is spans[-1] else None
        assert span.parent == expected_parent
        assert span.attributes.get("session.id") == ("session" if expected_parent else None)
        assert ("langfuse.trace.name" in span.attributes) == (expected_parent is None)
        assert span.end_time >= span.start_time
        assert "redacted-by-litellm" in span.attributes["langfuse.observation.input"]
        assert "SECRET-" not in span.to_json() and not span.events and span.status.description is None
    if record_success:
        assert spans[-1].attributes["llm.token_count.prompt_details.cache_read"] == 5
        assert "llm.cost.total" not in spans[-1].attributes
