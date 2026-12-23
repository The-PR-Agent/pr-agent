import asyncio

import httpx
import openai
import pytest
from jinja2 import UndefinedError

from pr_agent.algo.pr_processing import FallbackEligibleError, retry_with_fallback_models
from pr_agent.algo.run_details import get_run_details, init_run_details
from pr_agent.algo.utils import ModelType
from pr_agent.config_loader import get_settings
from tests.unittest._settings_helpers import SENTINEL, restore_settings, snapshot_settings

_TRACKED_KEYS = (
    "config.model",
    "config.model_weak",
    "config.model_reasoning",
    "config.fallback_models",
    "openai.deployment_id",
    "openai.fallback_deployments",
)


def _snapshot_settings():
    return snapshot_settings(_TRACKED_KEYS)


def _restore_settings(snapshot):
    restore_settings(snapshot)


@pytest.fixture
def fallback_settings():
    snapshot = _snapshot_settings()
    settings = get_settings()
    try:
        settings.set("config.model", "primary-model")
        settings.set("config.fallback_models", ["fallback-1"])
        settings.set("openai.deployment_id", None)
        settings.set("openai.fallback_deployments", [])
        yield
    finally:
        _restore_settings(snapshot)


def test_primary_model_success_invoked_once_and_returns_value(fallback_settings):
    get_settings().set("config.fallback_models", ["fallback-1", "fallback-2"])

    calls = []

    async def fake_f(model):
        calls.append(model)
        return "primary-result"

    result = asyncio.run(retry_with_fallback_models(fake_f))

    assert result == "primary-result"
    assert calls == ["primary-model"]


def test_primary_fails_fallback_succeeds(fallback_settings):
    get_settings().set("config.fallback_models", ["fallback-1", "fallback-2"])

    calls = []

    async def fake_f(model):
        calls.append(model)
        if model == "primary-model":
            raise FallbackEligibleError("primary failed")
        return f"ok:{model}"

    result = asyncio.run(retry_with_fallback_models(fake_f))

    assert result == "ok:fallback-1"
    assert calls == ["primary-model", "fallback-1"]


def test_all_models_fail_raises_with_aggregate_message_and_cause(fallback_settings):
    last_error = FallbackEligibleError("last failure")
    attempted = []

    async def fake_f(model):
        attempted.append(model)
        if model == "fallback-1":
            raise last_error
        raise FallbackEligibleError("primary failure")

    with pytest.raises(Exception) as exc_info:
        asyncio.run(retry_with_fallback_models(fake_f))

    assert attempted == ["primary-model", "fallback-1"]
    assert "Failed to generate prediction with any model" in str(exc_info.value)
    # Production code uses `raise ... from e`, so the last failure should be chained.
    assert exc_info.value.__cause__ is last_error


def test_deployment_id_updated_per_attempt(fallback_settings):
    get_settings().set("config.fallback_models", ["fallback-1", "fallback-2"])
    get_settings().set("openai.deployment_id", "deployment-primary")
    get_settings().set(
        "openai.fallback_deployments",
        ["deployment-fb1", "deployment-fb2"],
    )

    observed = []

    async def fake_f(model):
        observed.append(
            (model, get_settings().get("openai.deployment_id", None))
        )
        if model != "fallback-1":
            raise FallbackEligibleError(f"fail for {model}")
        return "fallback-ok"

    result = asyncio.run(retry_with_fallback_models(fake_f))

    assert result == "fallback-ok"
    assert observed == [
        ("primary-model", "deployment-primary"),
        ("fallback-1", "deployment-fb1"),
    ]


def test_fallback_deployment_does_not_poison_the_next_retry(fallback_settings):
    get_settings().set("openai.deployment_id", "deployment-primary")
    get_settings().set("openai.fallback_deployments", ["deployment-fallback"])

    observed = []

    async def fake_f(model):
        observed.append((model, get_settings().get("openai.deployment_id", None)))
        if model == "primary-model":
            raise FallbackEligibleError("primary failed")
        return "fallback-ok"

    assert asyncio.run(retry_with_fallback_models(fake_f)) == "fallback-ok"
    assert get_settings().get("openai.deployment_id") == "deployment-primary"
    assert asyncio.run(retry_with_fallback_models(fake_f)) == "fallback-ok"

    assert observed == [
        ("primary-model", "deployment-primary"),
        ("fallback-1", "deployment-fallback"),
        ("primary-model", "deployment-primary"),
        ("fallback-1", "deployment-fallback"),
    ]


def test_deployment_id_is_restored_when_retry_is_cancelled(fallback_settings):
    get_settings().set("openai.deployment_id", "deployment-primary")
    get_settings().set("openai.fallback_deployments", ["deployment-fallback"])

    async def fake_f(model):
        if model == "primary-model":
            raise FallbackEligibleError("primary failed")
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(retry_with_fallback_models(fake_f))

    assert get_settings().get("openai.deployment_id") == "deployment-primary"


def test_weak_model_type_uses_weak_setting_and_forwards_identifier(fallback_settings):
    get_settings().set("config.model", "regular-model")
    get_settings().set("config.model_weak", "weak-model-id")
    get_settings().set("config.fallback_models", [])

    calls = []

    async def fake_f(model):
        calls.append(model)
        return model

    result = asyncio.run(
        retry_with_fallback_models(fake_f, model_type=ModelType.WEAK)
    )

    assert result == "weak-model-id"
    assert calls == ["weak-model-id"]


def test_reasoning_model_type_uses_reasoning_setting(fallback_settings):
    get_settings().set("config.model", "regular-model")
    get_settings().set("config.model_reasoning", "reasoning-model-id")
    get_settings().set("config.fallback_models", [])

    calls = []

    async def fake_f(model):
        calls.append(model)
        return model

    result = asyncio.run(
        retry_with_fallback_models(fake_f, model_type=ModelType.REASONING)
    )

    assert result == "reasoning-model-id"
    assert calls == ["reasoning-model-id"]


def test_restore_settings_truly_removes_originally_missing_dotted_keys():
    """Regression: SENTINEL-snapshotted dotted leaves must be removed, not left behind."""
    settings = get_settings()
    key = "openai.fallback_deployments"
    # Ensure key is absent on entry; if a previous test leaked it, clean it.
    if settings.get(key, SENTINEL) is not SENTINEL:
        _restore_settings({key: SENTINEL})
    assert settings.get(key, SENTINEL) is SENTINEL

    snapshot = _snapshot_settings()
    try:
        settings.set(key, ["leaked-deployment"])
        assert settings.get(key) == ["leaked-deployment"]
    finally:
        _restore_settings(snapshot)

    assert settings.get(key, SENTINEL) is SENTINEL


@pytest.mark.parametrize(("fail_primary", "expected_model"), ((False, "primary-model"), (True, "fallback-1")))
def test_records_effective_model_and_fallback_flag(fail_primary, expected_model, fallback_settings):
    init_run_details()

    async def fake_f(model):
        if fail_primary and model == "primary-model":
            raise FallbackEligibleError("primary failed")
        return "ok"

    asyncio.run(retry_with_fallback_models(fake_f))
    details = get_run_details()
    assert details.model_used == expected_model
    assert details.fallback_used is fail_primary


def test_fallback_flag_set_even_when_fallback_repeats_primary_model_name(fallback_settings):
    """`fallback_models` may repeat the primary model; the flag is index-based."""
    get_settings().set("config.model", "same-model")
    get_settings().set("config.fallback_models", ["same-model"])
    init_run_details()

    attempts = []

    async def fake_f(model):
        attempts.append(model)
        if len(attempts) == 1:
            raise FallbackEligibleError("first attempt failed")
        return "ok"

    asyncio.run(retry_with_fallback_models(fake_f))

    details = get_run_details()
    assert details.model_used == "same-model"
    assert details.fallback_used is True


def test_recording_successful_model_does_not_trigger_fallback_retry(monkeypatch, fallback_settings):
    init_run_details()

    calls = []

    async def fake_f(model):
        calls.append(model)
        return "ok"

    def boom(*_args, **_kwargs):
        raise RuntimeError("telemetry failed")

    monkeypatch.setattr("pr_agent.algo.pr_processing.record_model_used", boom)

    with pytest.raises(RuntimeError, match="telemetry failed"):
        asyncio.run(retry_with_fallback_models(fake_f))

    assert calls == ["primary-model"]


@pytest.mark.parametrize("error", [
    TypeError("bad local type"),
    KeyError("missing local key"),
    UndefinedError("missing prompt variable"),
    ValueError("unclassified local value"),
    RuntimeError("unclassified local runtime"),
])
def test_local_errors_propagate_without_billing_fallback(error, fallback_settings):
    get_settings().set("openai.deployment_id", "deployment-primary")
    get_settings().set("openai.fallback_deployments", ["deployment-fallback"])
    calls = []

    async def fake_f(model):
        calls.append(model)
        raise error

    with pytest.raises(type(error)) as exc_info:
        asyncio.run(retry_with_fallback_models(fake_f))

    assert exc_info.value is error
    assert calls == ["primary-model"]
    assert get_settings().get("openai.deployment_id") == "deployment-primary"


@pytest.mark.parametrize("error", [
    openai.APIError("provider failed", request=httpx.Request("POST", "https://example.invalid"), body=None),
    TimeoutError("provider timed out"),
])
def test_provider_errors_and_timeouts_remain_fallback_eligible(error, fallback_settings):
    calls = []

    async def fake_f(model):
        calls.append(model)
        if model == "primary-model":
            raise error
        return "fallback-ok"

    assert asyncio.run(retry_with_fallback_models(fake_f)) == "fallback-ok"
    assert calls == ["primary-model", "fallback-1"]


def test_typed_model_fit_failures_report_each_attempt_when_exhausted(fallback_settings):
    last_error = FallbackEligibleError("no non-empty review mapping")
    calls = []

    async def fake_f(model):
        calls.append(model)
        if model == "primary-model":
            raise FallbackEligibleError("No PR diff fits")
        raise last_error

    with pytest.raises(Exception, match="Failed to generate prediction with any model") as exc_info:
        asyncio.run(retry_with_fallback_models(fake_f))

    assert calls == ["primary-model", "fallback-1"]
    assert "primary-model: FallbackEligibleError: No PR diff fits" in str(exc_info.value)
    assert "fallback-1: FallbackEligibleError: no non-empty review mapping" in str(exc_info.value)
    assert exc_info.value.__cause__ is last_error
