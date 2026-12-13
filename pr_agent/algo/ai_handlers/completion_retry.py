"""Same-model retry policy for completion handlers."""

from functools import partial
from math import isfinite

import httpx
import openai
from tenacity import RetryCallState, retry, retry_if_exception, wait_random_exponential

from pr_agent.algo.ai_handlers.completion_errors import (
    AzureOIDCTransportError,
    EmptyTruncatedResponseError,
    InterruptedStreamError,
)
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.log import get_logger

MODEL_RETRIES = 2
DEFAULT_NUM_RETRIES = 4
MAX_CONFIG_NUM_RETRIES = 10
MAX_RETRY_AFTER_SECONDS = 30


def configured_client_retries(value: object) -> int:
    """Read a non-negative config.num_retries, using the default for invalid values."""
    if value is None:
        return DEFAULT_NUM_RETRIES
    try:
        parsed = int(str(value).strip())
    except ValueError:
        get_logger().warning(f"Ignoring invalid config.num_retries: {value!r}")
        return DEFAULT_NUM_RETRIES
    if parsed < 0:
        get_logger().warning(f"Ignoring negative config.num_retries: {parsed}")
        return DEFAULT_NUM_RETRIES
    if parsed > MAX_CONFIG_NUM_RETRIES:
        get_logger().warning(f"Clamping config.num_retries from {parsed} to {MAX_CONFIG_NUM_RETRIES}")
        return MAX_CONFIG_NUM_RETRIES
    return parsed


def should_retry_same_model(exc: BaseException, *, get_settings) -> bool:
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError,
                        openai.AuthenticationError, openai.PermissionDeniedError)):
        return False
    if isinstance(exc, openai.APITimeoutError):
        value, default = get_settings().config.get("retry_same_model_on_timeout", True), True
    elif isinstance(exc, EmptyTruncatedResponseError):
        value, default = get_settings().config.get("retry_same_model_on_length", False), False
    else:
        return isinstance(exc, openai.APIError)
    return _as_bool_setting(value, default=False if isinstance(value, str) else default)


def _http_status(exc: openai.APIError) -> int | None:
    response = getattr(exc, "response", None)
    return response.status_code if isinstance(response, httpx.Response) else None


def is_rejected_request(exc: BaseException, *, response_status=_http_status) -> bool:
    """Recognize a rejected request that warrants a delayed replay."""
    if not isinstance(exc, openai.APIError) or isinstance(exc, (openai.APITimeoutError, InterruptedStreamError)):
        return False
    if isinstance(exc, AzureOIDCTransportError):
        return True
    status = response_status(exc)
    if status is not None:
        return status == 429 or status >= 500
    cause = exc.__cause__ or exc.__context__
    while cause is not None:
        if isinstance(cause, httpx.TransportError) and not isinstance(cause, httpx.TimeoutException):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def retry_after_seconds(headers) -> float | None:
    """Honor a positive Retry-After no longer than 30 seconds."""
    if not headers:
        return None
    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if isfinite(seconds) and 0 < seconds <= MAX_RETRY_AFTER_SECONDS else None


def stop_same_model_retries(retry_state: RetryCallState, *, is_rejected, configured_retries) -> bool:
    if is_rejected(retry_state.outcome.exception()):
        return retry_state.attempt_number > configured_retries()
    return retry_state.attempt_number >= MODEL_RETRIES


def same_model_retry_wait(retry_state: RetryCallState, *, is_rejected, retry_after) -> float:
    exc = retry_state.outcome.exception()
    if not is_rejected(exc):
        return 0
    seconds = retry_after(exc)
    return seconds if seconds is not None else wait_random_exponential(multiplier=1, max=20)(retry_state)


def _sdk_retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    return retry_after_seconds(response.headers) if isinstance(response, httpx.Response) else None


def retry_sdk_completion(get_settings):
    """Apply the common policy to an SDK-backed completion."""
    def configured_retries():
        return configured_client_retries(get_settings().config.get("num_retries", None))

    return retry(
        retry=retry_if_exception(partial(should_retry_same_model, get_settings=get_settings)),
        stop=partial(stop_same_model_retries, is_rejected=is_rejected_request, configured_retries=configured_retries),
        wait=partial(same_model_retry_wait, is_rejected=is_rejected_request, retry_after=_sdk_retry_after),
        reraise=True,
    )
