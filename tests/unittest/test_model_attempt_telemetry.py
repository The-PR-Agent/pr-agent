"""A model attempt exports one span; content leaves only while message logging is enabled."""

import json
from types import SimpleNamespace

import pytest
from opentelemetry.trace import StatusCode

from pr_agent.telemetry import model_attempt as telemetry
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
    def broken():
        raise RuntimeError

    for options in ({"tracer": broken}, {"provider": None}, {"callback": ()}):
        assert list(_attempt(monkeypatch, None, **options)) == ["pr_agent.command"]
