"""Tests for the settings that hand pr-agent's telemetry choices to litellm.

pr-agent does not instrument LLM calls itself — litellm's built-in "otel"
callback does. These tests cover only the wiring in LiteLLMAIHandler.__init__:
that the configured values reach litellm's module globals and environment.
What litellm then emits is litellm's own behavior, covered by its test suite.
"""
import os
from types import SimpleNamespace

import litellm
import pytest

from pr_agent.algo.ai_handlers import litellm_ai_handler

REQUEST_SPAN_ENV = "USE_OTEL_LITELLM_REQUEST_SPAN"


@pytest.fixture(autouse=True)
def _restore_litellm_globals(monkeypatch):
    """litellm's callbacks and turn_off_message_logging are process globals."""
    monkeypatch.setattr(litellm, "turn_off_message_logging", False, raising=False)
    monkeypatch.setattr(litellm, "suppress_debug_info", False, raising=False)
    monkeypatch.setattr(litellm, "success_callback", [], raising=False)
    monkeypatch.setattr(litellm, "failure_callback", [], raising=False)
    monkeypatch.setattr(litellm, "service_callback", [], raising=False)
    monkeypatch.setattr(litellm, "callbacks", [], raising=False)
    monkeypatch.delenv(REQUEST_SPAN_ENV, raising=False)


def _settings(**values):
    """Settings double whose .get answers the dotted keys __init__ reads."""
    return SimpleNamespace(
        get=values.get,
        config=SimpleNamespace(get=lambda key, default=None: default),
        litellm=SimpleNamespace(
            get=lambda key, default=None: default,
            success_callback=values.get("LITELLM.SUCCESS_CALLBACK", []),
            failure_callback=values.get("LITELLM.FAILURE_CALLBACK", []),
            service_callback=values.get("LITELLM.SERVICE_CALLBACK", []),
        ),
    )


def _build(monkeypatch, **values):
    monkeypatch.setattr(litellm_ai_handler, "global_settings", _settings(**values))
    monkeypatch.setattr(litellm_ai_handler, "get_settings", lambda: _settings(**values))
    return litellm_ai_handler.LiteLLMAIHandler()


@pytest.mark.parametrize(("settings", "disabled"), [({}, False), ({"LITELLM.TURN_OFF_MESSAGE_LOGGING": True}, True)])
def test_message_logging_follows_policy(monkeypatch, settings, disabled):
    _build(monkeypatch, **settings)
    assert litellm.turn_off_message_logging is disabled


@pytest.mark.parametrize(("settings", "suppressed"), [
    ({}, True), *[({"LITELLM.SUPPRESS_DEBUG_INFO": value}, False) for value in (False, "false", 0)],
])
def test_litellm_feedback_banner_respects_host_setting(monkeypatch, settings, suppressed):
    _build(monkeypatch, **settings)
    assert litellm.suppress_debug_info is suppressed


def test_litellm_feedback_banner_opt_out_leaves_an_existing_choice(monkeypatch):
    """Opting out stops pr-agent from setting the flag; it does not undo an embedding application's choice."""
    monkeypatch.setattr(litellm, "suppress_debug_info", True, raising=False)

    _build(monkeypatch, **{"LITELLM.SUPPRESS_DEBUG_INFO": False})

    assert litellm.suppress_debug_info is True


def test_litellm_feedback_banner_setting_is_host_controlled(monkeypatch):
    """A repository's settings must not turn the process-wide banner back on."""
    monkeypatch.setattr(litellm_ai_handler, "global_settings", _settings())
    monkeypatch.setattr(litellm_ai_handler, "get_settings", lambda: _settings(**{"LITELLM.SUPPRESS_DEBUG_INFO": False}))

    litellm_ai_handler.LiteLLMAIHandler()

    assert litellm.suppress_debug_info is True


@pytest.mark.parametrize(("settings", "initial", "expected"), [
    ({"LITELLM.SUCCESS_CALLBACK": ["otel"], "OTEL.IS_ENABLED": True}, None, "true"),
    ({"LITELLM.SUCCESS_CALLBACK": ["otel"], "OTEL.IS_ENABLED": True}, "false", "false"),
    ({"LITELLM.SUCCESS_CALLBACK": ["otel"], "OTEL.IS_ENABLED": "FALSE"}, None, None),
    ({"LITELLM.SUCCESS_CALLBACK": ["otel"]}, None, None),
    ({"OTEL.IS_ENABLED": True}, None, None),
])
def test_litellm_requests_own_span_when_both_layers_enabled(monkeypatch, settings, initial, expected):
    if initial is not None:
        monkeypatch.setenv(REQUEST_SPAN_ENV, initial)
    _build(monkeypatch, **settings)
    assert os.getenv(REQUEST_SPAN_ENV) == expected


@pytest.mark.parametrize(
    ("config_key", "callback_name"),
    [
        ("LITELLM.SUCCESS_CALLBACK", "success_callback"),
        ("LITELLM.FAILURE_CALLBACK", "failure_callback"),
        ("LITELLM.SERVICE_CALLBACK", "service_callback"),
    ],
)
def test_repo_settings_cannot_install_litellm_callbacks(monkeypatch, config_key, callback_name):
    """Repository settings cannot install callbacks shared with later requests."""
    monkeypatch.setattr(litellm_ai_handler, "global_settings", _settings())
    monkeypatch.setattr(litellm_ai_handler, "get_settings", lambda: _settings(**{config_key: ["otel"]}))

    litellm_ai_handler.LiteLLMAIHandler()

    assert getattr(litellm, callback_name) == []
