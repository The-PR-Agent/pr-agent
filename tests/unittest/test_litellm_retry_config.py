"""Verify SDK retry classification, configuration coercion and scheduling."""

import httpx
import openai
import pytest
from tenacity import RetryCallState

from pr_agent.algo.ai_handlers.completion_errors import EmptyTruncatedResponseError, InterruptedStreamError
from pr_agent.algo.ai_handlers.completion_retry import (
    DEFAULT_NUM_RETRIES,
    MODEL_RETRIES,
    configured_client_retries,
    is_rejected_request,
    retry_after_seconds,
    retry_sdk_completion,
    should_retry_same_model,
)
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.config_loader import get_settings
from pr_agent.config_security import is_repo_host_only_key
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

KEYS = (
    "config.retry_same_model_on_timeout",
    "config.retry_same_model_on_length",
    "config.num_retries",
)


@pytest.fixture(autouse=True)
def _isolate_settings():
    snap = snapshot_settings(KEYS)
    yield
    restore_settings(snap)


def _timeout_error():
    return openai.APITimeoutError(request=httpx.Request("POST", "http://model.invalid"))


def _api_error():
    return openai.APIError("boom", request=httpx.Request("POST", "http://model.invalid"), body=None)


def _empty_truncated_error():
    return EmptyTruncatedResponseError(
        "Empty content in model response (finish_reason: length)",
        request=httpx.Request("POST", "http://model.invalid"),
        body=None,
    )


def _status_error(error_type=openai.RateLimitError, status=429, headers=None):
    request = httpx.Request("POST", "https://model.invalid")
    return error_type("provider declined request", response=httpx.Response(status, request=request, headers=headers),
                      body=None)


def _rate_limit_error(headers=None):
    return _status_error(headers=headers)


def _connection_error(cause):
    error = openai.APIConnectionError(request=httpx.Request("POST", "https://model.invalid"))
    error.__cause__ = cause
    return error


def _retry_state(error, attempt_number=1):
    state = RetryCallState(retry_object=None, fn=None, args=(), kwargs={})
    state.attempt_number = attempt_number
    state.set_exception((type(error), error, None))
    return state


class TestShouldRetrySameModel:
    @pytest.mark.parametrize(("error", "expected"), [(_timeout_error, True), (_empty_truncated_error, False)])
    def test_timeout_and_length_defaults(self, error, expected):
        assert should_retry_same_model(error(), get_settings=get_settings) is expected

    @pytest.mark.parametrize(("key", "error"), zip(KEYS[:2], (_timeout_error, _empty_truncated_error), strict=True))
    @pytest.mark.parametrize(("value", "expected"), [
        *((value, True) for value in (True, 1, "true", "TRUE", "1", "yes", "on")),
        *((value, False) for value in (False, 0, "false", "False", "0", "no", "off", "", "invalid")),
    ])
    def test_explicit_timeout_and_length_flags(self, key, error, value, expected):
        get_settings().set(key, value)
        assert should_retry_same_model(error(), get_settings=get_settings) is expected

    @pytest.mark.parametrize(("error", "expected"), [
        (openai.RateLimitError(
            "slow down", response=httpx.Response(429, request=httpx.Request("POST", "http://model.invalid")), body=None
        ), True), (_api_error(), True), (ValueError("not an API error"), False),
        *((error_type(
            "invalid request", response=httpx.Response(status, request=httpx.Request("POST", "http://model.invalid")),
            body=None,
        ), False) for error_type, status in ((openai.BadRequestError, 400), (openai.UnprocessableEntityError, 422))),
        (_status_error(openai.AuthenticationError, 401), False),
        (_status_error(openai.PermissionDeniedError, 403), False),
    ])
    def test_retry_policy_by_error_type(self, error, expected):
        assert should_retry_same_model(error, get_settings=get_settings) is expected

    def test_empty_truncated_error_is_an_api_error(self):
        # retry_with_fallback_models advances to the next model only for openai.APIError subclasses.
        assert isinstance(_empty_truncated_error(), openai.APIError)


class TestAsBool:
    def test_non_string_non_bool_falls_back_to_default(self):
        assert _as_bool_setting(object(), default=True) is True and _as_bool_setting(None, default=False) is False


class TestConfiguredClientRetries:
    @pytest.mark.parametrize("unset", (False, True))
    def test_handler_default(self, unset):
        if unset:
            get_settings().set("config.num_retries", None)
        assert configured_client_retries(get_settings().get("config.num_retries", None)) == DEFAULT_NUM_RETRIES

    @pytest.mark.parametrize(("value", "expected"), [
        (0, 0), (2, 2), ("0", 0), (" 3 ", 3), (11, 10), (100, 10), ("15", 10),
        *((value, DEFAULT_NUM_RETRIES) for value in ("abc", "1.5", "", -1, "-2")),
    ])
    def test_configured_values_parse_use_default_or_clamp(self, value, expected):
        get_settings().set("config.num_retries", value)
        assert configured_client_retries(get_settings().get("config.num_retries", None)) == expected

    def test_repository_settings_cannot_set_num_retries(self):
        assert is_repo_host_only_key("config", "num_retries")


class TestIsRejectedRequest:
    @pytest.mark.parametrize("error", [
        pytest.param(_rate_limit_error(), id="429"),
        pytest.param(_status_error(openai.APIStatusError, 503), id="503"),
        pytest.param(_status_error(openai.InternalServerError, 500), id="500"),
        pytest.param(_status_error(openai.APIStatusError, 529), id="529"),
        pytest.param(_connection_error(httpx.ConnectError("refused")), id="connection-error"),
    ])
    def test_rejected(self, error):
        assert is_rejected_request(error) is True

    @pytest.mark.parametrize("error", [
        # A 200 that fails to parse: LiteLLM reports a 5xx or a connection error with no answer behind it.
        pytest.param(
            _api_error(), id="unparsed-500",
        ),
        pytest.param(_connection_error(KeyError("output")), id="unparsed-connection-error"),
        pytest.param(_connection_error(httpx.ReadTimeout("slow")), id="transport-timeout"),
        pytest.param(_timeout_error(), id="timeout"),
        pytest.param(
            InterruptedStreamError("cut off", request=httpx.Request("POST", "https://model.invalid"), body=None),
            id="mid-stream",
        ),
        pytest.param(_empty_truncated_error(), id="empty-truncated"),
        pytest.param(_status_error(openai.BadRequestError, 400), id="400"),
        pytest.param(ValueError("not an API error"), id="not-an-api-error"),
    ])
    def test_not_rejected(self, error):
        assert is_rejected_request(error) is False


class TestRetryAfterSeconds:
    @pytest.mark.parametrize(("header", "value", "expected"), [
        ("Retry-After", "7", 7.0), ("Retry-After", "0.5", 0.5), ("Retry-After", " 30 ", 30.0),
        *(("retry-after", value, None) for value in
          ("nan", "inf", "1e400", "-1", "0", "31", "86400", "soon", "Wed, 21 Oct 2026 07:28:00 GMT")),
    ])
    def test_honors_only_usable_values(self, header, value, expected):
        assert retry_after_seconds({header: value}) == expected

    def test_missing(self):
        assert retry_after_seconds({}) is None
        assert retry_after_seconds(None) is None


@pytest.fixture
def retry_policy():
    @retry_sdk_completion(get_settings)
    async def attempt():
        pass

    return attempt.retry


class TestSameModelRetrySchedule:
    @pytest.mark.parametrize("error,delay", [(_rate_limit_error({"retry-after": "7"}), 7.0), (_timeout_error(), 0)])
    def test_retry_after_and_timeout_waits(self, retry_policy, error, delay):
        assert retry_policy.wait(_retry_state(error)) == delay

    @pytest.mark.parametrize("value", [None, "nan", "-1", "0", "3600"])
    def test_rejected_request_without_usable_retry_after_waits_with_jitter(self, retry_policy, value):
        headers = {"retry-after": value} if value else None
        for attempt in range(1, 6):
            wait = retry_policy.wait(_retry_state(_rate_limit_error(headers), attempt))
            assert 0 <= wait <= min(20, 2 ** (attempt - 1))

    @pytest.mark.parametrize(("error", "num_retries", "attempts"), [
        (_rate_limit_error, None, DEFAULT_NUM_RETRIES + 1), (_rate_limit_error, 0, 1), (_rate_limit_error, 2, 3),
        (_timeout_error, 0, MODEL_RETRIES), (_timeout_error, 7, MODEL_RETRIES),
    ])
    def test_rejected_requests_and_timeouts_stop_on_schedule(self, retry_policy, error, num_retries, attempts):
        get_settings().set("config.num_retries", num_retries)
        stops = [retry_policy.stop(_retry_state(error(), n)) for n in range(1, 8)]
        assert stops.index(True) + 1 == attempts
