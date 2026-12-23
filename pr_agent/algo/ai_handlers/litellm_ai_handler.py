import asyncio
import configparser
import contextlib
import copy
import hashlib
import json
import math
import os
import re
import shutil  # noqa: F401  (module attribute asserted by tests)
import stat
import threading
import uuid
from functools import partial
from urllib.parse import urlparse

import aiohttp
import httpx
import litellm
import openai
from litellm import acompletion
from litellm.exceptions import MidStreamFallbackError
from starlette_context import context
from tenacity import RetryCallState, retry, retry_if_exception, wait_random_exponential

try:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo
except ImportError:
    AnthropicModelInfo = None

try:
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry
except ImportError:
    JSONProviderRegistry = None

try:
    from litellm.utils import _get_model_info_helper
except ImportError:
    _get_model_info_helper = None

try:
    from litellm.llms.bedrock_mantle.common_utils import MANTLE_HOST_RE, BedrockMantleAuthMixin
except ImportError:
    BedrockMantleAuthMixin = None
    MANTLE_HOST_RE = None

from pr_agent.algo import (
    CLAUDE_EXTENDED_THINKING_MODELS,
    GPT6_MODELS,
    GPT6_MODELS_WITHOUT_NONE_EFFORT,
    GPT6_OPENROUTER_ROUTING_SUFFIXES,
    GPT6_PROVIDER_BRIDGE_MODELS,
    GPT6_SOL_TIER_MODELS,
    GPT6_XHIGH_EXTRA_BODY_MODELS,
    GROK_REASONING_EFFORT_LEVELS,
    STREAMING_REQUIRED_MODELS,
    USER_MESSAGE_ONLY_MODELS,
    normalize_litellm_model,
)
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler, api_version_text
from pr_agent.algo.ai_handlers.cloud_auth import (
    _BEDROCK_MANTLE_ORIGINAL_SIGNER,  # noqa: F401  (module attribute asserted by tests)
    _BEDROCK_MANTLE_ORIGINAL_TOKEN_RESOLVER,  # noqa: F401  (module attribute asserted by tests)
    _SDK_HEADER_MARKER,  # noqa: F401  (module attribute asserted by tests)
    AWS_CREDENTIAL_CHAIN_ENV_VARS,
    AWS_REQUEST_CREDENTIAL_KEYS,
    AWS_REQUEST_ENDPOINT_ENV_VARS,
    AWS_REQUEST_PROVIDERS,
    AZURE_OIDC_ENV_VARS,
    BEDROCK_MANTLE_REQUEST_BODY_EXCLUDED_KEYS,  # noqa: F401  (module attribute asserted by tests)
    BEDROCK_MANTLE_REQUEST_CONTEXT_KEYS,
    DUMMY_LITELLM_API_KEY,
    LITELLM_AWS_CREDENTIAL_SELECTOR_ENV_VARS,
    LITELLM_GLOBAL_FIRST_API_BASE_PROVIDERS,  # noqa: F401  (module attribute asserted by tests)
    MANAGED_AUTH_REQUEST_PROVIDERS,
    OPENAI_COMPATIBLE_REQUEST_PROVIDERS,
    OPENAI_RAW_HTTP_REQUEST_PROVIDERS,  # noqa: F401  (module attribute asserted by tests)
    PROVIDER_API_BASE_ENV_VARS,
    PROVIDER_API_KEY_ENV_VARS,
    PROVIDER_API_KEY_GLOBALS,  # noqa: F401  (module attribute asserted by tests)
    PROVIDER_ROUTING_ENV_VARS,
    PROVIDER_SETTING_ALIASES,
    _anthropic_get_api_key,  # noqa: F401  (module attribute asserted by tests)
    _anthropic_get_auth_token,  # noqa: F401  (module attribute asserted by tests)
    _anthropic_request_auth_token,
    _azure_ad_responses_request,
    _azure_ai_native_transport,
    _azure_oidc_entra_provider,  # noqa: F401  (module attribute asserted by tests)
    _azure_oidc_request,
    _bedrock_mantle_block_bearer,
    _bedrock_mantle_request_credentials,
    _bedrock_mantle_resolve_bearer_token,  # noqa: F401  (module attribute asserted by tests)
    _bedrock_mantle_sign_request,  # noqa: F401  (module attribute asserted by tests)
    _CapturedSDKHeader,  # noqa: F401  (module attribute asserted by tests)
    _check_sdk_marker_collision,
    _databricks_request_keyless,
    _exchange_azure_oidc_token,
    _get_bedrock_model_region,
    _google_cloud_sdk,
    _guard_request_routing_globals,
    _has_live_provider_api_key_environment,
    _has_provider_api_key_global,
    _install_anthropic_auth_token_bridge,
    _install_azure_oidc_bridge,
    _install_bedrock_mantle_signer_bridge,
    _install_databricks_keyless_bridge,
    _install_raw_api_key_guard_bridge,
    _install_raw_api_key_guard_override_bridge,
    _install_sdk_header_bridge,
    _install_vertex_default_adc_bridge,
    _install_vertex_executable_guard,
    _install_vertex_impersonated_credentials_bridge,
    _install_vertex_wif_project_bridge,
    _is_cloudflare_gateway,
    _is_openai_compatible_request_provider,
    _load_vertex_default_adc,  # noqa: F401  (module attribute asserted by tests)
    _merge_sdk_headers,
    _raw_api_key_guard_auth,
    _raw_api_key_guard_provider,
    _raw_guard_has_header_only_auth,  # noqa: F401  (module attribute asserted by tests)
    _request_local_openai_headers,
    _require_litellm_interface,
    _resolve_bedrock_mantle_bearer_token,  # noqa: F401  (module attribute asserted by tests)
    _sdk_request_headers,
    _SDKHeaderLoggingProxy,  # noqa: F401  (module attribute asserted by tests)
    _SDKHeaderSnapshot,  # noqa: F401  (module attribute asserted by tests)
    _sign_bedrock_mantle_request,  # noqa: F401  (module attribute asserted by tests)
    _snapshot_cloud_sdk_project,
    _uses_openai_responses_transport,
    _uses_openai_text_completion_transport,  # noqa: F401  (module attribute asserted by tests)
    _uses_provider_api_key,
    _vertex_aws_credentials_from_snapshot,  # noqa: F401  (module attribute asserted by tests)
    _vertex_project_from_environment,
    _vertex_request_active,
    _vertex_request_aws_environment,
    _vertex_request_credentials,
    _vertex_request_default_adc,
)
from pr_agent.algo.ai_handlers.litellm_helpers import (
    EmptyTruncatedResponseError,
    _close_stream,
    _get_azure_ad_credential,
    _get_azure_ad_token,
    _handle_streaming_response,
    _process_litellm_extra_body,
    _response_field,
    get_repetition_penalty,
)
from pr_agent.algo.ai_handlers.openrouter_model_info import MODEL_CONTEXT_TIMEOUT, fetch_model_context
from pr_agent.algo.instruction_context import append_protected_system_instructions
from pr_agent.algo.prompt_fragments import render_skills_prefix
from pr_agent.algo.run_details import _as_decimal_cost, record_ai_call
from pr_agent.algo.run_output import get_version
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.skills_loader import get_skills_context
from pr_agent.algo.token_budget import _gpt6_budget_model
from pr_agent.algo.url_safety import with_safe_redirects
from pr_agent.algo.utils import ReasoningEffort
from pr_agent.config_loader import get_settings, get_verbosity_level, global_settings
from pr_agent.log import get_logger


def _message_logging_disabled(settings) -> bool:
    """Do not let repository settings weaken a deployment-level logging opt-out."""
    key = "LITELLM.TURN_OFF_MESSAGE_LOGGING"
    return (
        _as_bool_setting(global_settings.get(key, False), setting_name=key)
        or (context.exists() and context.get("_pr_agent_host_message_logging_disabled", False))
        or _as_bool_setting(settings.get(key, False), setting_name=key)
    )


MODEL_RETRIES = 2
DEFAULT_NUM_RETRIES = 4
# Longest Retry-After honored; a longer one waits with jitter instead.
MAX_RETRY_AFTER_SECONDS = 30
# Lowest config.max_output_tokens honored; Bedrock Claude with thinking needs this much to answer.
MIN_MAX_OUTPUT_TOKENS = 4096
# Session id for requests without PR context; random so no repository data is sent.
_PROCESS_SESSION_ID = f"pr-agent-{uuid.uuid4().hex}"
_IMAGE_HEAD_TIMEOUT_SECONDS = 5
_IMAGE_NOT_ALIVE_MESSAGE = (
    "The image link is not [alive](img_path).\n"
    "Please repost the original image as a comment, and send the question again with 'quote reply' "
    "(see [instructions](https://docs.pr-agent.ai/commands/ask/#ask-on-images))."
)
OPENAI_DEFAULT_API_BASE = "https://api.openai.com/v1"
# LiteLLM 1.110's JSON-defined Sarvam provider defaults to the v1 base URL, which
# serves only the retired sarvam-m. Every current Sarvam chat model is served on /v2.
SARVAM_DEFAULT_API_BASE = "https://api.sarvam.ai/v2"
# Sarvam's GLM models accept only "low", "high" and "max"; its other models accept every level.
SARVAM_GLM_REASONING_EFFORT_MAP = {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}
# Accepted reasoning ladders for the Sarvam models with a finite set. The handler maps
# a level outside the set to the nearest accepted one. qwen38-27b is absent because it
# accepts every level and only `none` changes the request.
SARVAM_REASONING_EFFORT_LEVELS = {
    "sarvam/sarvam-105b": ("none", "low", "medium", "high"),
    "sarvam/glm5.3": ("low", "high", "max"),
    "sarvam/glm5.3-flash": ("low", "high", "max"),
    "sarvam/gemma4": ("none", "low", "high", "max"),
    "sarvam/deepseekv4.1-flash-1017": ("none", "low", "high", "max"),
    "sarvam/deepseekv4.1-flash-1017-interactive": ("none", "low", "high", "max"),
    "sarvam/deepseekv4.1-flash-1214": ("none", "low", "high", "max"),
}
# Sarvam models that take reasoning_effort. LiteLLM's bundled cost map only knows
# sarvam-m, so the generic metadata probe misses these and the GLM mapping never runs.
SARVAM_REASONING_MODELS = frozenset({
    "sarvam/sarvam-105b",
    "sarvam/glm5.3",
    "sarvam/glm5.3-flash",
    "sarvam/gemma4",
    "sarvam/deepseekv4.1-flash-1017",
    "sarvam/deepseekv4.1-flash-1017-interactive",
    "sarvam/deepseekv4.1-flash-1214",
    "sarvam/qwen38-27b",
})
# Sarvam's API defaults to 2048 output tokens when a request omits max_tokens, and
# reasoning counts toward it. Keep each cap well below the context window.
SARVAM_DEFAULT_MAX_TOKENS = {
    "sarvam/sarvam-105b": 16_384,
    "sarvam/sarvam-105b-conversations": 8_192,
    "sarvam/glm5.3": 32_768,
    "sarvam/glm5.3-flash": 32_768,
    "sarvam/gemma4": 32_768,
    "sarvam/deepseekv4.1-flash-1017": 32_768,
    "sarvam/deepseekv4.1-flash-1017-interactive": 32_768,
    "sarvam/deepseekv4.1-flash-1214": 32_768,
    "sarvam/qwen38-27b": 32_768,
}

# Token-count allowances used when estimating the cached prompt prefix for the
# cache_control_injection_points pre-call warning. Mirrors pr_help_message.py.
_CACHE_MESSAGE_FRAMING_ALLOWANCE = 16
_CACHE_REPLY_FRAMING_ALLOWANCE = 16
# Providers that serve Anthropic Claude models and honor cache_control injection.
_ANTHROPIC_CACHE_REQUEST_PROVIDERS = ("anthropic", "bedrock", "bedrock_mantle", "vertex_ai")
# One-time warnings telling the operator when an enabled prompt-cache config cannot take
# effect, keyed by (model, reason) so the same warning is logged once per process. See
# _warn_prompt_cache_conditions.
_ANTHROPIC_CACHE_WARNING_LOG: set[tuple[str, str]] = set()

_OPENROUTER_APP_URL = "https://github.com/the-pr-agent/pr-agent"
_OPENROUTER_APP_TITLE = "PR-Agent"

PROVIDER_SETTING_PATHS = {
    "anthropic": {"api_key": "ANTHROPIC.KEY"},
    "codestral": {"api_key": "CODESTRAL.KEY"},
    "cohere": {"api_key": "COHERE.KEY"},
    "cohere_chat": {"api_key": "COHERE.KEY"},
    "compactifai": {"api_key": "COMPACTIFAI.KEY"},
    "dashscope": {"api_key": "DASHSCOPE.KEY"},
    "databricks": {"api_key": "DATABRICKS.API_KEY", "api_base": "DATABRICKS.API_BASE"},
    "deepinfra": {"api_key": "DEEPINFRA.KEY"},
    "deepseek": {"api_key": "DEEPSEEK.KEY"},
    "gemini": {"api_key": "GOOGLE_AI_STUDIO.GEMINI_API_KEY"},
    "groq": {"api_key": "GROQ.KEY"},
    "huggingface": {"api_key": "HUGGINGFACE.KEY", "api_base": "HUGGINGFACE.API_BASE"},
    "mistral": {"api_key": "MISTRAL.KEY"},
    "moonshot": {"api_key": "MOONSHOT.KEY", "api_base": "MOONSHOT.API_BASE"},
    "ollama": {"api_key": "OLLAMA.API_KEY", "api_base": "OLLAMA.API_BASE"},
    "opencode_go": {"api_key": "OPENCODE_GO.KEY"},
    "openrouter": {"api_key": "OPENROUTER.KEY", "api_base": "OPENROUTER.API_BASE"},
    "replicate": {"api_key": "REPLICATE.KEY"},
    "sambanova": {"api_key": "SAMBANOVA.KEY"},
    "sarvam": {"api_key": "SARVAM.KEY", "api_base": "SARVAM.API_BASE"},
    "text-completion-codestral": {"api_key": "CODESTRAL.KEY"},
    "xai": {"api_key": "XAI.KEY"},
    "xiaomi_mimo": {"api_key": "XIAOMI_MIMO.KEY"},
    "zai": {"api_key": "ZAI.KEY"},
}


AZURE_AD_TOKEN_ENV_VARS = ("AZURE_AD_TOKEN", "AZURE_OPENAI_AD_TOKEN")
AZURE_OIDC_AUTH_ENV_VARS = ("AZURE_CLIENT_SECRET", "AZURE_USERNAME", "AZURE_PASSWORD")

AWS_PROVIDER_CALL_FALLBACK_MESSAGE = (
    "AWS provider call failed with ambient credentials; retrying with static credentials"
)

def _first_environment_value(environment_variables):
    """Return the first non-empty value among the environment variables, if any."""
    for environment_variable in environment_variables:
        value = os.environ.get(environment_variable)
        if value:
            return value
    return None


def _strip_openai_azure_prefixes(model: str) -> str:
    """Strip stacked OpenAI/Azure routing prefixes, which Azure mode can prepend to a configured one."""
    while model.startswith(("openai/", "azure/")):
        model = model.removeprefix("openai/").removeprefix("azure/")
    return model


def _as_bool(value, default: bool) -> bool:
    """Preserve the old invalid-string fallback while accepting integer flags."""
    return _as_bool_setting(value, default=False if isinstance(value, str) else default)


def _as_list(value) -> list:
    """Parse a config value that may arrive as an list[str] (toml) or a string (env override)."""
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return []


def _coerce_string_list_config(value):
    """Return a list-like config value while accepting env-style strings."""
    if not value:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        stripped_value = value.strip()
        if not stripped_value:
            return []
        if stripped_value.startswith("[") and stripped_value.endswith("]"):
            try:
                parsed_value = json.loads(stripped_value)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed_value, list):
                return parsed_value
            return None
        return [model.strip() for model in stripped_value.split(",") if model.strip()]
    return None


MAX_CONFIG_NUM_RETRIES = 10


def _configured_client_retries():
    """config.num_retries as a non-negative int (unset/invalid = DEFAULT_NUM_RETRIES).

    It is the number of same-model retries of a rejected request (see _is_rejected_request); the
    completion client's own retries are always off, so this handler's retry is the only layer.

    Invalid values are logged and ignored rather than raised: this is read on the request
    path, and a config typo should not fail the run nor be wrapped and retried as an API
    error by the caller's exception handling.
    """
    value = get_settings().config.get("num_retries", None)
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
        get_logger().warning(
            f"Clamping config.num_retries from {parsed} to {MAX_CONFIG_NUM_RETRIES}"
        )
        return MAX_CONFIG_NUM_RETRIES
    return parsed


def _should_retry_same_model(exc: BaseException) -> bool:
    """Whether chat_completion retries the SAME model, before falling back to fallback_models.

    With config.retry_same_model_on_timeout set to false, a timed-out call is handed to the
    fallback-models loop instead of being replayed on the model that just missed the deadline.
    Request validation errors also surface immediately rather than replaying the same request.
    An empty, length-truncated response is deterministic for the same request and cap, so it is
    not replayed unless config.retry_same_model_on_length enables it.
    """
    if isinstance(exc, (
        openai.BadRequestError,
        openai.UnprocessableEntityError,
        openai.AuthenticationError,
        openai.PermissionDeniedError,
    )):
        return False
    if isinstance(exc, openai.APITimeoutError):
        return _as_bool(get_settings().config.get("retry_same_model_on_timeout", True), default=True)
    if isinstance(exc, EmptyTruncatedResponseError):
        return _as_bool(get_settings().config.get("retry_same_model_on_length", False), default=False)
    return isinstance(exc, openai.APIError)


def _is_rejected_request(exc: BaseException) -> bool:
    """A 429, a 5xx answer or a connection error, worth replaying after a wait. A 200 that failed to
    parse also reaches here as a 5xx or APIConnectionError, but with no answer and no transport error."""
    if not isinstance(exc, openai.APIError):
        return False
    if isinstance(exc, (openai.APITimeoutError, MidStreamFallbackError)):
        return False
    if isinstance(exc, openai.RateLimitError):
        return True
    status_code = getattr(exc, "status_code", None)
    answered = getattr(exc, "litellm_response_headers", None) is not None
    if isinstance(status_code, int) and status_code >= 500 and answered:
        return True
    cause = exc.__cause__ or exc.__context__
    while cause is not None:
        if isinstance(cause, httpx.TransportError) and not isinstance(cause, httpx.TimeoutException):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _retry_after_seconds(exc: BaseException) -> float | None:
    """A finite, positive Retry-After of at most MAX_RETRY_AFTER_SECONDS, in seconds, or None."""
    headers = getattr(exc, "litellm_response_headers", None)
    if not headers:
        return None
    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds <= 0 or seconds > MAX_RETRY_AFTER_SECONDS:
        return None
    return seconds


def _stop_same_model_retries(retry_state: RetryCallState) -> bool:
    """Stop after config.num_retries retries of a rejected request, or MODEL_RETRIES attempts otherwise."""
    if _is_rejected_request(retry_state.outcome.exception()):
        return retry_state.attempt_number > _configured_client_retries()
    return retry_state.attempt_number >= MODEL_RETRIES


def _same_model_retry_wait(retry_state: RetryCallState) -> float:
    """Wait the provider's Retry-After, or exponential backoff with jitter, before replaying a rejected
    request. Timeouts and empty responses are replayed at once, as before."""
    exc = retry_state.outcome.exception()
    if not _is_rejected_request(exc):
        return 0
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return retry_after
    return wait_random_exponential(multiplier=1, max=20)(retry_state)


def _log_anthropic_cache_warning(model: str, reason: str) -> None:
    """Log one warning per process for a prompt-cache config that cannot take effect."""
    key = (model, reason)
    if key in _ANTHROPIC_CACHE_WARNING_LOG:
        return
    _ANTHROPIC_CACHE_WARNING_LOG.add(key)
    get_logger().warning(
        f"cache_control_injection_points may not take effect for {model}: {reason}"
    )


class LiteLLMAIHandler(BaseAiHandler):
    """Handle chat completions across supported providers through LiteLLM.

    Request isolation covers PR-Agent settings and captured provider environment values,
    not deployment-owned LiteLLM secret managers. Embedding applications must keep
    process environment and LiteLLM globals stable while requests run; this handler
    is not a sandbox for external code mutating shared authentication or routing state.
    """

    def __init__(self):
        """Initialize provider credentials and request settings from configuration."""
        _require_litellm_interface(
            JSONProviderRegistry, "JSONProviderRegistry", ("list_providers", "get", "exists", "supports_responses_api"),
        )
        settings = get_settings()
        self._azure_ad = bool(settings.get("AZURE_AD.CLIENT_ID", None))
        self._azure_oidc_environment = {name: os.environ.get(name) for name in AZURE_OIDC_ENV_VARS}
        self._azure_oidc_auth_environment = {name: os.environ.get(name) for name in AZURE_OIDC_AUTH_ENV_VARS}
        self._azure_companion_auth = bool(
            self._azure_oidc_environment["AZURE_CLIENT_ID"] and (
                (self._azure_oidc_environment["AZURE_TENANT_ID"]
                 and self._azure_oidc_auth_environment["AZURE_CLIENT_SECRET"])
                or (self._azure_oidc_auth_environment["AZURE_USERNAME"]
                    and self._azure_oidc_auth_environment["AZURE_PASSWORD"])
            )
        )
        self._raw_guard_auth_snapshot = {
            "generic_key": bool(getattr(litellm, "api_key", None)),
            "xai_key": bool(getattr(litellm, "xai_key", None)),
            "azure_key": bool(
                getattr(litellm, "azure_key", None) or os.environ.get("AZURE_OPENAI_API_KEY")
                or os.environ.get("AZURE_API_KEY") or self._azure_ad
                or (settings.get("OPENAI.API_TYPE", None) == "azure" and settings.get("OPENAI.KEY", None))
            ),
            "azure_ad_token": bool(os.environ.get("AZURE_AD_TOKEN")),
            "azure_refresh": getattr(litellm, "enable_azure_ad_token_refresh", False) is True,
            "azure_environment": {**self._azure_oidc_environment, **self._azure_oidc_auth_environment},
        }
        try:
            self._azure_ad_credential = _get_azure_ad_credential(settings) if self._azure_ad else None
        except Exception as e:
            get_logger().error(f"Failed to create Azure AD credential: {type(e).__name__}")
            raise
        self.azure = settings.get("OPENAI.API_TYPE", None) == "azure" or self._azure_ad
        self._openai_api_base_is_azure = settings.get("OPENAI.API_TYPE", None) == "azure" or (
            self._azure_ad and not settings.get("AZURE_AD.API_BASE", None)
        )
        self.repetition_penalty = None
        self._aws_use_imds = False
        self._aws_imds_mode = False
        self._aws_static_creds = None
        self._aws_environment_creds = None
        self._aws_active_creds = {}
        self._aws_environment_credentials_incomplete = False
        self._aws_imds_fell_back = False
        self._aws_boto3_creds = None  # original boto3 credentials object for IMDS refresh
        self._aws_region_name = None
        self._aws_credential_chain_environment = {}
        self._aws_credential_chain_files = {}
        self._aws_bedrock_lock = asyncio.Lock()
        self._aws_refresh_lock = threading.Lock()
        self._vertex_credentials, self._vertex_credentials_error = self._snapshot_vertex_credentials()
        self._vertex_aws_environment = {
            variable: os.environ.get(variable)
            for variable in (
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION",
            )
        }
        self._vertex_default_adc = None
        self._vertex_gac_adc = None
        if (
            self._vertex_credentials is not None
            and not os.environ.get("VERTEXAI_CREDENTIALS")
            and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        ):
            # Non-SDK GAC uses Google's ADC factories, not LiteLLM's explicit
            # Vertex JSON factories. Reuse the captured loader without SDK
            # project discovery or later file/environment fallback.
            snapshot = {
                "source": "gac", "info": None, "error": None,
                "sdk_project": None, "sdk_project_error": None,
                "quota_project": os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT"),
                "gae_runtime": None, "aws_environment": dict(self._vertex_aws_environment),
            }
            try:
                snapshot["info"] = json.loads(self._vertex_credentials)
                if not isinstance(snapshot["info"], dict):
                    raise ValueError("Invalid captured Vertex ADC")
            except (TypeError, ValueError) as error:
                snapshot["error"] = type(error).__name__
            identity = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()
            snapshot["cache_key"] = json.dumps({"_pr_agent_default_adc": identity})
            self._vertex_gac_adc = snapshot
        cloud_sdk = None
        if self._vertex_credentials is None and self._vertex_credentials_error is None:
            cloud_sdk = _google_cloud_sdk()
        if cloud_sdk is not None:
            snapshot = {
                "info": None, "error": None, "sdk_project": None, "sdk_project_error": None,
                "explicit_path": None,
                "quota_project": os.environ.get("GOOGLE_CLOUD_QUOTA_PROJECT"),
                "gae_runtime": os.environ.get("APPENGINE_RUNTIME"),
                "aws_environment": dict(self._vertex_aws_environment),
            }
            try:
                path = cloud_sdk.get_application_default_credentials_path()
                if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") == path:
                    snapshot["explicit_path"] = path
                try:
                    with open(path, encoding="utf-8") as adc_file:
                        snapshot["info"] = json.load(adc_file)
                except FileNotFoundError:
                    pass
                else:
                    if not isinstance(snapshot["info"], dict):
                        raise ValueError("Invalid default Vertex credentials")
                    try:
                        snapshot["sdk_project"] = _snapshot_cloud_sdk_project(os.path.dirname(path))
                    except (OSError, ValueError, configparser.Error) as error:
                        snapshot["sdk_project_error"] = type(error).__name__
            except (OSError, ValueError, configparser.Error) as error:
                snapshot["error"] = type(error).__name__
            identity = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()
            snapshot["cache_key"] = json.dumps({"_pr_agent_default_adc": identity})
            self._vertex_default_adc = snapshot
        if self._vertex_credentials:
            try:
                vertex_info = json.loads(self._vertex_credentials)
            except (ValueError, TypeError):
                vertex_info = None
            if isinstance(vertex_info, dict) and vertex_info.get("type") == "external_account":
                source = vertex_info.get("credential_source", {})
                environment_id = source.get("environment_id", "") if isinstance(source, dict) else ""
                if isinstance(environment_id, str) and "aws" in environment_id:
                    # Separate different AWS identities without growing LiteLLM's
                    # cache for every new handler with the same captured source.
                    vertex_info["_pr_agent_aws_identity"] = hashlib.sha256(
                        json.dumps(self._vertex_aws_environment, sort_keys=True).encode("utf-8"),
                    ).hexdigest()
                    self._vertex_credentials = json.dumps(vertex_info)
        self._provider_request_params = self._snapshot_provider_request_params(settings)
        self._model_context_cache = {}
        self._model_context_failures = {}
        self._model_context_lock = asyncio.Lock()
        self._snowflake_account_id = os.environ.get("SNOWFLAKE_ACCOUNT_ID", "")
        self._provider_environment_api_keys = self._snapshot_provider_environment_api_keys()
        self._volcengine_ark_api_key = os.environ.get("ARK_API_KEY")
        self._request_headers = self._snapshot_request_headers(settings)
        sdk_headers = {}
        for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").split("\n"):
            if ":" not in line:
                continue
            name, value = line.split(":", 1)
            sdk_headers[name.strip()] = value.strip()
        _check_sdk_marker_collision(sdk_headers)
        _check_sdk_marker_collision(self._request_headers)
        self._sdk_header_defaults = {
            "organization": os.environ.get("OPENAI_ORG_ID"),
            "project": os.environ.get("OPENAI_PROJECT_ID"),
            "custom_headers": sdk_headers,
        }
        openrouter_settings = settings.get("openrouter", {}) or {}
        # Credentials and endpoints are isolated in _provider_request_params; keep this snapshot control-only.
        self._openrouter_controls = {
            key: copy.deepcopy(openrouter_settings.get(key))
            for key in (
                "provider_only",
                "provider_order",
                "allow_fallbacks",
                "reasoning_effort",
                "reasoning_max_tokens",
                "max_tokens",
            )
        }
        self._default_reasoning_effort = getattr(settings.config, "reasoning_effort", None)
        self._claude_thinking_controls = {
            key: copy.deepcopy(settings.config.get(key, default))
            for key, default in (
                ("enable_claude_adaptive_thinking", False),
                ("enable_claude_extended_thinking", False),
                ("extended_thinking_budget_tokens", 2048),
                ("extended_thinking_max_output_tokens", 4096),
            )
        }
        self._bedrock_model_id = settings.get("litellm.model_id", None)
        self._configured_model = getattr(settings.config, "model", None)
        self._bedrock_model_ids = dict(settings.get("litellm.model_ids", None) or {})
        self._custom_llm_provider = str(
            getattr(settings.litellm, "custom_llm_provider", "") or ""
        ).strip().lower()
        self._anthropic_auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
        self._request_provider_cache = {}
        self._drop_params = settings.get("LITELLM.DROP_PARAMS", None)

        if global_settings.get("LITELLM.DISABLE_AIOHTTP", False):
            litellm.disable_aiohttp_transport = True
        # LiteLLM prints a "Give Feedback / Get Help" banner to stdout for every mapped provider error.
        if _as_bool_setting(
            global_settings.get("LITELLM.SUPPRESS_DEBUG_INFO", True),
            default=True, setting_name="LITELLM.SUPPRESS_DEBUG_INFO",
        ):
            litellm.suppress_debug_info = True
        self._initialize_aws_request_credentials(settings)
        # LiteLLM callbacks are process globals, so only deployment settings may set them.
        if global_settings.get("LITELLM.SUCCESS_CALLBACK", None):
            litellm.success_callback = normalize_setting_list(global_settings.litellm.success_callback)
        if global_settings.get("LITELLM.FAILURE_CALLBACK", None):
            litellm.failure_callback = normalize_setting_list(global_settings.litellm.failure_callback)
        if global_settings.get("LITELLM.SERVICE_CALLBACK", None):
            litellm.service_callback = normalize_setting_list(global_settings.litellm.service_callback)
        # litellm callbacks attach full prompt and response content unless message logging is disabled.
        if _message_logging_disabled(settings):
            litellm.turn_off_message_logging = True
        # Keep LiteLLM request spans separate from pr-agent command spans when both OTEL layers are enabled.
        if self._litellm_otel_callback_enabled() and _as_bool_setting(
            settings.get("OTEL.IS_ENABLED", False), setting_name="OTEL.IS_ENABLED"
        ):
            os.environ.setdefault("USE_OTEL_LITELLM_REQUEST_SPAN", "true")
        repetition_penalty = get_repetition_penalty()
        if repetition_penalty is not None:
            self.repetition_penalty = repetition_penalty

        # Models that only use user message
        self.user_message_only_models = USER_MESSAGE_ONLY_MODELS

        # Models that must never receive the temperature argument. Support is
        # otherwise derived from litellm's parameter metadata (see
        # _litellm_supports_temperature); this list overrides it for endpoints
        # whose providers reject temperature despite the metadata, and for the
        # deprecated-but-accepted case where the parameter still reaches a model.
        # Matched exactly or through any provider prefix, mirroring
        # additional_reasoning_effort_models.
        no_temperature_models = _coerce_string_list_config(
            get_settings().config.get("no_temperature_models", [])
        )
        if no_temperature_models is None:
            get_logger().warning(
                "Invalid no_temperature_models in config; expected a list of model names. "
                "Ignoring it."
            )
            no_temperature_models = []
        elif no_temperature_models and not all(
            isinstance(model, str) and model.strip() for model in no_temperature_models
        ):
            get_logger().warning(
                "Invalid no_temperature_models in config; "
                "expected a list of model name strings. "
                "Ignoring it."
            )
            no_temperature_models = []
        # Store stripped names so exact-match checks against the model succeed even when the
        # config entries contain surrounding whitespace (validation above already used strip()).
        self.no_temperature_models = [
            model.strip() for model in no_temperature_models
        ]

        # Config-listed models opt endpoints litellm does not know into receiving
        # reasoning_effort. Reasoning support otherwise comes from litellm's own
        # bundled model metadata (see _litellm_supports_reasoning).
        additional_reasoning_models = _coerce_string_list_config(
            get_settings().config.get("additional_reasoning_effort_models", [])
        )
        if additional_reasoning_models is None:
            get_logger().warning(
                "Invalid additional_reasoning_effort_models in config; expected a list of model names. "
                "Ignoring it."
            )
            additional_reasoning_models = []
        elif additional_reasoning_models and not all(
            isinstance(model, str) and model.strip() for model in additional_reasoning_models
        ):
            get_logger().warning(
                "Invalid additional_reasoning_effort_models in config; "
                "expected a list of model name strings. "
                "Ignoring it."
            )
            additional_reasoning_models = []
        # Store stripped names so exact-match checks against the model succeed even when the
        # config entries contain surrounding whitespace (validation above already used strip()).
        self.additional_reasoning_effort_models = [
            model.strip() for model in additional_reasoning_models
        ]

        # Models that support extended thinking (config override replaces the built-in list when non-empty)
        override = self._validated_model_name_list("claude_extended_thinking_models_override")
        self.claude_extended_thinking_models = override or CLAUDE_EXTENDED_THINKING_MODELS

        # Treat configured model ids as additional adaptive-only models. Add opaque Bedrock application
        # inference profile ARNs while preserving built-in detection for named models.
        self.claude_adaptive_thinking_models_override = self._validated_model_name_list(
            "claude_adaptive_thinking_models_override"
        )
        bedrock_overrides = [
            model
            for model in self._validated_model_name_list("claude_adaptive_thinking_models_override", global_settings)
            if model.startswith("bedrock/") or re.match(r"^arn:[^:]+:bedrock:", model)
        ]
        if bedrock_overrides and global_settings.config.get("enable_claude_adaptive_thinking", False):
            litellm.register_model({
                model: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "supports_adaptive_thinking": True,
                }
                for model in bedrock_overrides
            })

        # Models that require streaming
        self.streaming_required_models = STREAMING_REQUIRED_MODELS
        self.force_streaming_provider = str(
            getattr(get_settings().litellm, "force_streaming_custom_llm_provider", "") or ""
        ).strip().lower()
        raw_force_streaming_api_base_substrings = getattr(
            get_settings().litellm, "force_streaming_api_base_substrings", []
        )
        if isinstance(raw_force_streaming_api_base_substrings, (list, tuple, set)):
            self.force_streaming_api_base_substrings = [
                str(value).strip().lower()
                for value in raw_force_streaming_api_base_substrings
                if value is not None and str(value).strip()
            ]
        else:
            if raw_force_streaming_api_base_substrings:
                get_logger().warning(
                    "LITELLM.FORCE_STREAMING_API_BASE_SUBSTRINGS must be a list, tuple, or set. "
                    "Ignoring invalid value."
                )
            self.force_streaming_api_base_substrings = []

    @staticmethod
    def _litellm_otel_callback_enabled() -> bool:
        """True when litellm's built-in OpenTelemetry callback is registered."""
        return any(
            "otel" in (getattr(litellm, name, None) or [])
            for name in ("callbacks", "success_callback", "failure_callback", "service_callback")
        )

    def _snapshot_provider_request_params(self, settings) -> dict:
        """Capture provider credentials and endpoints for this handler instance."""
        provider_params = {}
        for provider, setting_paths in PROVIDER_SETTING_PATHS.items():
            params = {
                parameter: settings.get(setting_path, None)
                for parameter, setting_path in setting_paths.items()
                if settings.get(setting_path, None)
            }
            if params:
                provider_params[provider] = params

        for provider, environment_variables in PROVIDER_API_BASE_ENV_VARS.items():
            if provider_params.get(provider, {}).get("api_base"):
                continue
            api_base = _first_environment_value(environment_variables)
            if api_base:
                provider_params.setdefault(provider, {})["api_base"] = api_base

        if "api_base" not in provider_params.get("cloudflare", {}):
            cloudflare_account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
            if cloudflare_account_id:
                provider_params.setdefault("cloudflare", {})["api_base"] = (
                    f"https://api.cloudflare.com/client/v4/accounts/{cloudflare_account_id}/ai/v1"
                )

        for provider in ("watsonx", "watsonx_text"):
            for parameter, environment_variables in PROVIDER_ROUTING_ENV_VARS[provider].items():
                if provider_params.get(provider, {}).get(parameter):
                    continue
                value = _first_environment_value(environment_variables)
                if value:
                    provider_params.setdefault(provider, {})[parameter] = value

        aws_region = self._resolve_aws_region(settings)
        if aws_region:
            provider_params.setdefault("bedrock", {})["aws_region_name"] = aws_region
        mantle_aws_region = aws_region
        use_imds = os.environ.get("AWS_USE_IMDS", "").strip().lower() in ("1", "true", "yes")
        has_static_credentials = all(settings.get(f"aws.{name}", None) for name in (
            "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION_NAME",
        ))
        if not use_imds and not has_static_credentials:
            # Native Mantle ignores AWS_DEFAULT_REGION. Pin its default too, so
            # the shared AWS credential snapshot cannot change the request region.
            mantle_aws_region = (
                os.environ.get("AWS_REGION_NAME")
                or settings.get("aws.AWS_REGION_NAME", None)
                or os.environ.get("AWS_REGION")
                or "us-east-1"
            )
        bedrock_mantle_region = os.environ.get("BEDROCK_MANTLE_REGION") or mantle_aws_region
        bedrock_mantle_api_base = provider_params.get("bedrock_mantle", {}).get("api_base")
        if bedrock_mantle_api_base and MANTLE_HOST_RE is not None:
            match = MANTLE_HOST_RE.match(bedrock_mantle_api_base.rstrip("/"))
            if match:
                bedrock_mantle_region = match.group(1)
        if bedrock_mantle_region:
            provider_params.setdefault("bedrock_mantle", {})["aws_region_name"] = bedrock_mantle_region

        for provider in JSONProviderRegistry.list_providers():
            provider_config = JSONProviderRegistry.get(provider)
            if provider_config is None or provider_params.get(provider, {}).get("api_base"):
                continue
            api_base_env = getattr(provider_config, "api_base_env", None)
            if not api_base_env:
                continue
            api_base = os.environ.get(api_base_env)
            if api_base:
                provider_params.setdefault(provider, {})["api_base"] = api_base

        openai_params = {
            parameter: value
            for parameter, value in {
                "api_key": settings.get("OPENAI.KEY", None),
                "api_base": (
                    settings.get("OPENAI.API_BASE", None)
                    or os.environ.get("OPENAI_BASE_URL")
                    or os.environ.get("OPENAI_API_BASE")
                ),
                "api_version": api_version_text(settings.get("OPENAI.API_VERSION", None)),
                "organization": settings.get("OPENAI.ORG", None) or os.environ.get("OPENAI_ORGANIZATION"),
            }.items()
            if value
        }
        if openai_params:
            provider_params["openai"] = openai_params

        bedrock_runtime_endpoint = (
            settings.get("aws.AWS_BEDROCK_RUNTIME_ENDPOINT", None)
            or os.environ.get("AWS_BEDROCK_RUNTIME_ENDPOINT")
        )
        if bedrock_runtime_endpoint:
            for provider in ("bedrock", "bedrock_mantle"):
                provider_params.setdefault(provider, {})[
                    "aws_bedrock_runtime_endpoint"
                ] = bedrock_runtime_endpoint

        configured_api_base = settings.get("OPENAI.API_BASE", None)
        configured_api_version = api_version_text(settings.get("OPENAI.API_VERSION", None))
        azure_api_base = os.environ.get("AZURE_API_BASE")
        azure_api_version = os.environ.get("AZURE_API_VERSION")
        azure_ad_api_base = settings.get("AZURE_AD.API_BASE", None) if self._azure_ad else None
        if azure_ad_api_base:
            request_api_base = azure_ad_api_base
            request_api_version = configured_api_version or azure_api_version
        elif self._openai_api_base_is_azure:
            if configured_api_base:
                request_api_base = configured_api_base
                request_api_version = configured_api_version or azure_api_version
            else:
                request_api_base = azure_api_base
                request_api_version = azure_api_version or configured_api_version
        elif azure_api_base:
            request_api_base = azure_api_base
            request_api_version = azure_api_version or configured_api_version
        else:
            request_api_base = configured_api_base
            request_api_version = configured_api_version or azure_api_version

        # The SDK endpoint alias is a fallback, not an override of configured routing.
        request_api_base = request_api_base or os.environ.get("AZURE_OPENAI_ENDPOINT")

        # Cloudflare's key branch lets the SDK read this alias independently.
        self._azure_sdk_ad_token = os.environ.get("AZURE_OPENAI_AD_TOKEN")
        azure_params = {
            parameter: value
            for parameter, value in {
                "api_key": (
                    settings.get("OPENAI.KEY", None)
                    if settings.get("OPENAI.API_TYPE", None) == "azure"
                    else None
                ),
                "api_base": request_api_base,
                "api_version": request_api_version,
                "azure_ad_token": (
                    os.environ.get("AZURE_AD_TOKEN") or self._azure_sdk_ad_token
                ),
            }.items()
            if value
        }
        if azure_params:
            provider_params["azure"] = {key: value for key, value in azure_params.items() if value}

        vertex_params = {
            parameter: value
            for parameter, value in {
                "vertex_project": (
                    settings.get("VERTEXAI.VERTEX_PROJECT", None)
                    or _vertex_project_from_environment()
                ),
                "vertex_location": (
                    settings.get("VERTEXAI.VERTEX_LOCATION", None)
                    or os.environ.get("VERTEXAI_LOCATION")
                    or os.environ.get("VERTEX_LOCATION")
                ),
            }.items()
            if value
        }
        vertex_credentials = self._vertex_credentials
        if self._vertex_gac_adc is not None:
            vertex_params["vertex_credentials"] = self._vertex_gac_adc["cache_key"]
        elif vertex_credentials:
            vertex_params["vertex_credentials"] = vertex_credentials
        elif self._vertex_default_adc is not None:
            vertex_params["vertex_credentials"] = self._vertex_default_adc["cache_key"]
        if vertex_params:
            provider_params.setdefault("vertex_ai", {}).update(vertex_params)

        if settings.get("OPENROUTER.KEY", None) or any(
            os.environ.get(environment_variable)
            for environment_variable in PROVIDER_API_KEY_ENV_VARS["openrouter"]
        ):
            openrouter_api_base = (
                settings.get("OPENROUTER.API_BASE", None)
                or os.environ.get("OPENROUTER_API_BASE")
                or "https://openrouter.ai/api/v1"
            )
            provider_params.setdefault("openrouter", {}).setdefault("api_base", openrouter_api_base)
        return provider_params

    @staticmethod
    def _snapshot_vertex_credentials() -> tuple[str | None, str | None]:
        """Capture explicit Vertex credentials before another request can change their environment."""
        vertex_credentials = os.environ.get("VERTEXAI_CREDENTIALS")
        if vertex_credentials and not os.path.isfile(vertex_credentials):
            try:
                parsed_credentials = json.loads(vertex_credentials)
            except (json.JSONDecodeError, TypeError):
                pass
            else:
                if isinstance(parsed_credentials, dict):
                    return vertex_credentials, None
                return None, "ValueError"

        credentials_path = vertex_credentials or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if not credentials_path:
            return None, None
        cloud_sdk = None if vertex_credentials else _google_cloud_sdk()
        # Match Google Auth's exact-path exception so the captured SDK
        # resource project remains distinct from the billing quota project.
        if cloud_sdk is not None and credentials_path == cloud_sdk.get_application_default_credentials_path():
            return None, None
        try:
            with open(credentials_path, encoding="utf-8") as credentials_file:
                return credentials_file.read(), None
        except OSError as e:
            return None, type(e).__name__

    @staticmethod
    def _snapshot_provider_environment_api_keys() -> dict:
        """Capture native provider API keys without mixing them with configured credentials."""
        provider_api_keys = {}
        for provider, environment_variables in PROVIDER_API_KEY_ENV_VARS.items():
            api_key = _first_environment_value(environment_variables)
            if api_key:
                provider_api_keys[provider] = api_key
        for provider in JSONProviderRegistry.list_providers():
            provider_config = JSONProviderRegistry.get(provider)
            if provider_config is None or provider in provider_api_keys:
                continue
            api_key_env = getattr(provider_config, "api_key_env", None)
            if not api_key_env:
                continue
            api_key = os.environ.get(api_key_env)
            if api_key:
                provider_api_keys[provider] = api_key
        return provider_api_keys

    def _captured_api_key(self, provider: str):
        """Return the API key captured for a provider, preferring configured params over the environment."""
        return (
            getattr(self, "_provider_request_params", {}).get(provider, {}).get("api_key")
            or getattr(self, "_provider_environment_api_keys", {}).get(provider)
        )

    @staticmethod
    def _resolve_aws_region(settings) -> str | None:
        """Resolve the AWS region from the environment and the configured aws settings."""
        return (
            os.environ.get("AWS_REGION_NAME")
            or settings.get("aws.AWS_REGION_NAME", None)
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
        )

    @staticmethod
    def _snapshot_request_headers(settings) -> dict:
        """Capture explicitly configured headers for every request from this handler."""
        raw_headers = settings.get("LITELLM.EXTRA_HEADERS", None)
        if not raw_headers:
            return {}
        try:
            request_headers = json.loads(raw_headers)
        except (json.JSONDecodeError, TypeError) as e:
            raise ValueError(f"LITELLM.EXTRA_HEADERS contains invalid JSON: {str(e)}") from e
        if not isinstance(request_headers, dict):
            raise ValueError("LITELLM.EXTRA_HEADERS must be a JSON object")
        return request_headers

    def _initialize_aws_request_credentials(self, settings) -> None:
        """Capture request-local credentials and synchronously resolve the opted-in AWS provider chain."""
        use_imds = os.environ.get("AWS_USE_IMDS", "").strip().lower() in ("1", "true", "yes")
        self._aws_use_imds = use_imds
        self._aws_credential_chain_environment = {
            variable: os.environ.get(variable)
            for variable in AWS_CREDENTIAL_CHAIN_ENV_VARS
        }
        request_region = self._resolve_aws_region(settings)
        ambient_access_key = os.environ.get("AWS_ACCESS_KEY_ID")
        ambient_secret_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
        if bool(ambient_access_key) != bool(ambient_secret_key):
            self._aws_environment_credentials_incomplete = True
        elif ambient_access_key and ambient_secret_key:
            self._aws_environment_creds = {
                "aws_access_key_id": ambient_access_key,
                "aws_secret_access_key": ambient_secret_key,
                # Prevent LiteLLM from falling back to a later ambient STS token.
                # Only the opted-in boto3 chain recognizes the SECURITY alias;
                # native LiteLLM's explicit keypair path uses SESSION alone.
                "aws_session_token": (
                    (os.environ.get("AWS_SECURITY_TOKEN") or os.environ.get("AWS_SESSION_TOKEN"))
                    if use_imds else os.environ.get("AWS_SESSION_TOKEN")
                ) or "",
            }
            if request_region:
                self._aws_environment_creds["aws_region_name"] = request_region

        static_access_key = settings.get("aws.AWS_ACCESS_KEY_ID", None)
        if static_access_key:
            static_secret_key = settings.get("aws.AWS_SECRET_ACCESS_KEY", None)
            static_region = settings.get("aws.AWS_REGION_NAME", None)
            if not (static_secret_key and static_region):
                if not use_imds:
                    raise ValueError("AWS credentials are incomplete")
                get_logger().warning(
                    "AWS_USE_IMDS is set but configured static AWS credentials are incomplete; "
                    "no static fallback is available"
                )
            if static_secret_key and static_region:
                self._aws_static_creds = {
                    "aws_access_key_id": static_access_key,
                    "aws_secret_access_key": static_secret_key,
                    # LiteLLM falls back to AWS_SESSION_TOKEN only when this value is None.
                    # An empty token keeps long-lived static keys isolated from ambient STS credentials.
                    "aws_session_token": settings.get("aws.AWS_SESSION_TOKEN", None) or "",
                    "aws_region_name": static_region,
                }

        if not use_imds:
            self._aws_active_creds = dict(self._aws_static_creds or self._aws_environment_creds or {})
            return

        if not (ambient_access_key or ambient_secret_key):
            self._aws_credential_chain_files = self._snapshot_aws_credential_chain_files()
        self._aws_region_name = request_region
        self._initialize_aws_imds_credentials()

    def _initialize_aws_imds_credentials(self) -> bool:
        """Resolve ambient AWS credentials during handler initialization without changing process credentials."""
        import boto3
        import botocore.exceptions

        self._validate_aws_credential_chain_environment()
        region = self._aws_region_name
        if self._aws_environment_credentials_incomplete:
            if not self._aws_static_creds:
                raise ValueError("AWS environment credentials are incomplete")
            self._activate_static_aws_fallback()
            get_logger().warning(
                "AWS_USE_IMDS: ambient credentials are incomplete; using static credentials"
            )
            return False
        try:
            session_kwargs = {}
            if self._aws_environment_creds:
                session_kwargs = {
                    "aws_access_key_id": self._aws_environment_creds["aws_access_key_id"],
                    "aws_secret_access_key": self._aws_environment_creds["aws_secret_access_key"],
                }
                if self._aws_environment_creds.get("aws_session_token"):
                    session_kwargs["aws_session_token"] = self._aws_environment_creds["aws_session_token"]
                if region:
                    session_kwargs["region_name"] = region
            elif os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_SECRET_ACCESS_KEY"):
                raise ValueError("Refusing live AWS credential environment fallback")
            session = boto3.Session(**session_kwargs)
            if not self._aws_environment_creds:
                self._bind_aws_workload_token_sources(session)
            if not self._aws_environment_creds and self._aws_profile_uses_credential_process(session):
                if not self._aws_static_creds:
                    raise ValueError("AWS credential_process is incompatible with request isolation")
                self._activate_static_aws_fallback()
                get_logger().warning(
                    "AWS_USE_IMDS: credential_process is incompatible with request isolation; "
                    "using static credentials"
                )
                return False
            if not region:
                try:
                    region = session.region_name
                except Exception as e:
                    get_logger().warning(f"AWS_USE_IMDS: failed to resolve region via boto3: {type(e).__name__}")
            creds = session.get_credentials()
            if creds:
                frozen_credentials = creds.get_frozen_credentials()
                self._validate_aws_credential_chain_environment()
                self._aws_boto3_creds = creds
                self._aws_active_creds = self._aws_request_params_from_frozen(frozen_credentials, region)
                self._aws_imds_mode = True
                get_logger().info("Using ambient AWS credentials from IMDS/task-role/IRSA")
            else:
                get_logger().warning(
                    "AWS_USE_IMDS is set but boto3 found no credentials; falling through to static keys"
                )
        except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError, OSError) as e:
            # Keep provider error text and traceback locals out of credential-resolution logs.
            get_logger().error(
                "AWS_USE_IMDS: failed to resolve credentials via boto3; falling through to static keys: "
                f"{type(e).__name__}"
            )

        if not region:
            get_logger().warning("AWS_USE_IMDS: could not determine AWS region; set AWS_REGION_NAME explicitly")
        if not self._aws_imds_mode and self._aws_static_creds:
            self._activate_static_aws_fallback()
            get_logger().info("AWS_USE_IMDS: IMDS resolution failed; using static credentials")
        return self._aws_imds_mode

    def _bind_aws_workload_token_sources(self, session) -> None:
        """Bind token selectors without freezing deployment-owned token rotation."""
        from botocore.credentials import AssumeRoleWithWebIdentityProvider, ContainerProvider

        environment = {
            key: value for key, value in self._aws_credential_chain_environment.items() if value is not None
        }
        resolver = session._session.get_component("credential_provider")
        # Adapt only this session's botocore providers. Its EcsContainer role
        # sourcer shares the container provider; nested web identity profiles
        # already disable environment selection in botocore 1.43.x.
        for provider in resolver.providers:
            if isinstance(provider, ContainerProvider):
                provider._environ = dict(environment)
            elif isinstance(provider, AssumeRoleWithWebIdentityProvider) and not provider._disable_env_vars:
                values = {
                    key: environment[variable]
                    for key, variable in provider._CONFIG_TO_ENV_VAR.items() if variable in environment
                }

                def get_env_config(key, values=values):
                    return values.get(key)

                provider._get_env_config = get_env_config

    @staticmethod
    def _aws_profile_uses_credential_process(session) -> bool:
        """Return whether the selected boto3 profile chain executes a credential process."""
        profile_name = getattr(session, "profile_name", None)
        botocore_session = getattr(session, "_session", None)
        full_config = getattr(botocore_session, "full_config", None)
        if not isinstance(profile_name, str) or not isinstance(full_config, dict):
            return False

        profiles = full_config.get("profiles", {})
        visited_profiles = set()
        while profile_name and profile_name not in visited_profiles:
            visited_profiles.add(profile_name)
            profile = profiles.get(profile_name, {})
            if not isinstance(profile, dict):
                return False
            if profile.get("credential_process"):
                return True
            profile_name = profile.get("source_profile")
        return False

    @staticmethod
    def _aws_request_params_from_frozen(frozen, region) -> dict:
        """Convert a botocore credential snapshot to LiteLLM request parameters."""
        params = {
            "aws_access_key_id": frozen.access_key,
            "aws_secret_access_key": frozen.secret_key,
            "aws_session_token": frozen.token or "",
        }
        if region:
            params["aws_region_name"] = region
        return params

    def _read_aws_frozen_credentials(self, credentials):
        """Serialize SDK refreshes without modifying handler request state."""
        try:
            with self._aws_refresh_lock:
                self._validate_aws_credential_chain_environment()
                frozen = credentials.get_frozen_credentials()
                self._validate_aws_credential_chain_environment()
                return frozen
        except Exception as error:
            # Keep worker errors observable after cancellation without exposing
            # provider details or replacing SDK errors when logging fails.
            with contextlib.suppress(Exception):
                get_logger().error(f"AWS credential refresh failed: {type(error).__name__}")
            raise

    async def _refresh_aws_imds_credentials(self) -> bool:
        """Refresh ambient AWS credentials from boto3 provider chain. Called before each Bedrock call
        to avoid serving stale credentials from long-lived processes (EC2 roles rotate every ~6h).

        Uses the credentials object stored during initial ambient resolution rather than creating a new boto3.Session.

        Returns True on success, False on failure (caller should trigger static fallback)."""
        import botocore.exceptions
        try:
            if self._aws_boto3_creds is None:
                get_logger().warning("IMDS credential refresh: no boto3 credentials object stored")
                return False
            region = self._aws_active_creds.get("aws_region_name")
            frozen_credentials = await asyncio.to_thread(self._read_aws_frozen_credentials, self._aws_boto3_creds)
            params = self._aws_request_params_from_frozen(frozen_credentials, region)
        except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError, OSError):
            # ClientError (STS/AssumeRole failures) is not a BotoCoreError subclass.
            return False
        # Commit only the uncancelled caller's result under the async lock.
        # Recheck after resumption without turning trust failures into fallback.
        self._validate_aws_credential_chain_environment()
        self._aws_active_creds = params
        return True

    def _activate_static_aws_fallback(self):
        """Select static request credentials instead of the ambient AWS chain.

        Each caller reports its own reason at its own level: the reasons differ per call
        site, and reporting from here would name this helper as the record source.
        """
        self._aws_active_creds = dict(self._aws_static_creds)
        self._aws_imds_fell_back = True

    def _validate_aws_credential_chain_environment(self) -> None:
        """Reject credential-chain selectors changed after this handler was initialized."""
        if any(
            os.environ.get(variable) != value
            for variable, value in self._aws_credential_chain_environment.items()
        ):
            raise ValueError("Refusing changed AWS credential-chain environment")
        if (
            self._aws_credential_chain_files
            and self._snapshot_aws_credential_chain_files() != self._aws_credential_chain_files
        ):
            raise ValueError("Refusing changed AWS credential-chain file")

    def _validate_aws_request_endpoint_environment(self) -> None:
        """Reject AWS request endpoints changed after this handler was initialized."""
        if any(
            os.environ.get(variable) != self._aws_credential_chain_environment.get(variable)
            for variable in AWS_REQUEST_ENDPOINT_ENV_VARS
        ):
            raise ValueError("Refusing changed AWS request endpoint environment")

    @staticmethod
    def _original_ec2_credential_file_path() -> str | None:
        """Return the path that botocore's OriginalEC2Provider would read."""
        if original_ec2_credentials := os.environ.get("AWS_CREDENTIAL_FILE"):
            return os.path.abspath(os.path.expanduser(original_ec2_credentials))
        return None

    @classmethod
    def _aws_credential_chain_file_paths(cls) -> tuple[str, ...]:
        """Return credential files that boto3 may read for this handler."""
        home = os.path.expanduser("~")
        paths = []
        for variable, default_path in (
            ("AWS_SHARED_CREDENTIALS_FILE", os.path.join(home, ".aws", "credentials")),
            ("AWS_CONFIG_FILE", os.path.join(home, ".aws", "config")),
        ):
            configured_path = os.environ.get(variable)
            if configured_path is None:
                paths.append(default_path)
            elif configured_path:
                paths.append(configured_path)
        boto_config = os.environ.get("BOTO_CONFIG")
        if boto_config is None:
            paths.extend(("/etc/boto.cfg", os.path.join(home, ".boto")))
        elif boto_config:
            paths.append(boto_config)
        normalized_paths = [
            os.path.abspath(os.path.expanduser(os.path.expandvars(path)))
            for path in paths
        ]
        if original_ec2_credentials := cls._original_ec2_credential_file_path():
            normalized_paths.append(original_ec2_credentials)
        return tuple(dict.fromkeys(normalized_paths))

    @staticmethod
    def _fingerprint_aws_credential_chain_file(path: str) -> tuple:
        """Return a stable fingerprint without retaining credential file contents."""
        try:
            if not stat.S_ISREG(os.stat(path).st_mode):
                return "nonfile",
            with open(path, "rb") as credential_file:
                return "file", hashlib.file_digest(credential_file, "sha256").hexdigest()
        except FileNotFoundError:
            return "missing",
        except OSError as error:
            return "error", type(error).__name__, error.errno

    @classmethod
    def _snapshot_aws_credential_chain_files(cls) -> dict:
        """Capture fingerprints for boto3 credential-chain files."""
        fingerprints = {
            path: cls._fingerprint_aws_credential_chain_file(path)
            for path in cls._aws_credential_chain_file_paths()
        }
        original_ec2_credentials = cls._original_ec2_credential_file_path()
        if original_ec2_credentials and fingerprints.get(original_ec2_credentials) == ("nonfile",):
            raise ValueError("AWS_CREDENTIAL_FILE must reference a regular file")
        return fingerprints

    @contextlib.asynccontextmanager
    async def _snapshot_aws_request_credentials(self, enabled, stream_cleanup=None):
        """Refresh off-loop and serialize this handler's AWS call and static fallback."""
        try:
            if not enabled:
                yield dict(self._aws_active_creds), False
                return
            async with self._aws_bedrock_lock:
                if not self._aws_imds_fell_back:
                    self._validate_aws_credential_chain_environment()
                    if (self._aws_imds_mode and not await self._refresh_aws_imds_credentials()
                            and self._aws_static_creds):
                        self._activate_static_aws_fallback()
                        get_logger().warning(AWS_PROVIDER_CALL_FALLBACK_MESSAGE)
                can_fallback = self._aws_imds_mode and not self._aws_imds_fell_back and bool(self._aws_static_creds)
                yield dict(self._aws_active_creds), can_fallback
        finally:
            if stream_cleanup is not None:
                # Close any queued stream after releasing the AWS lock; each snapshot dispatches at most one.
                for response in stream_cleanup:
                    await _close_stream(response)

    def _should_use_aws_imds(self, provider: str | None) -> bool:
        """Return whether this request needs SigV4 credentials from the ambient AWS chain."""
        if not getattr(self, "_aws_use_imds", False) or provider not in AWS_REQUEST_PROVIDERS:
            return False
        if provider not in ("bedrock", "bedrock_mantle"):
            return True
        provider_params = getattr(self, "_provider_request_params", {}).get(provider, {})
        provider_environment_api_keys = getattr(self, "_provider_environment_api_keys", {})
        return not (provider_params.get("api_key") or provider_environment_api_keys.get(provider))

    def _resolve_request_provider(self, model: str) -> str | None:
        """Resolve the LiteLLM provider after PR-Agent has normalized the model name."""
        if not isinstance(model, str) or not model:
            return None
        provider_cache = getattr(self, "_request_provider_cache", None)
        if provider_cache is None:
            provider_cache = self._request_provider_cache = {}
        if model in provider_cache:
            return provider_cache[model]
        transport_provider = None
        if "/" in model:
            transport_provider = model.split("/", 1)[0]
            provider = PROVIDER_SETTING_ALIASES.get(transport_provider, transport_provider)
            provider_params = getattr(self, "_provider_request_params", {})
            if (
                provider in provider_params
                or provider in PROVIDER_API_KEY_ENV_VARS
                or provider in AWS_REQUEST_PROVIDERS
                or provider in OPENAI_COMPATIBLE_REQUEST_PROVIDERS
                or _is_openai_compatible_request_provider(provider)
                or provider in getattr(litellm, "provider_list", ())
                or provider in ("azure", "databricks", "openai", "vertex_ai")
            ):
                resolved_provider = provider
            else:
                resolved_provider = None
        else:
            try:
                _, transport_provider, _, _ = litellm.get_llm_provider(model=model)
                resolved_provider = PROVIDER_SETTING_ALIASES.get(transport_provider, transport_provider)
            except litellm.BadRequestError:
                if model.startswith("claude"):
                    resolved_provider = "anthropic"
                elif model.startswith("command"):
                    resolved_provider = "cohere_chat"
                else:
                    resolved_provider = "openai"
                transport_provider = resolved_provider
        provider_cache[model] = resolved_provider
        transport_provider_cache = getattr(self, "_request_transport_provider_cache", None)
        if transport_provider_cache is None:
            transport_provider_cache = self._request_transport_provider_cache = {}
        transport_provider_cache[model] = transport_provider
        return resolved_provider

    def _resolve_configured_request_provider(self, model: str | None, custom_llm_provider: str) -> str | None:
        """Resolve the request provider, preferring an explicit custom provider over model inference."""
        if custom_llm_provider:
            return PROVIDER_SETTING_ALIASES.get(custom_llm_provider, custom_llm_provider)
        return self._resolve_request_provider(model)

    @staticmethod
    def _request_deployment_id(
        routed_model: str, request_provider: str | None, configured_deployment_id: str | None,
    ) -> str | None:
        """Return the Azure deployment ID only for Azure chat requests."""
        if request_provider == "azure" and not routed_model.startswith("azure_text/"):
            return configured_deployment_id
        return None

    def _resolve_request_transport_provider(self, model: str) -> str | None:
        """Resolve the unaliased provider LiteLLM uses to select a transport."""
        self._resolve_request_provider(model)
        return getattr(self, "_request_transport_provider_cache", {}).get(model)

    def _route_model(self, model: str, deployment_id: str | None) -> str:
        """Apply provider routing shared by regular calls and health probes."""
        if model.startswith("azure_text/") and deployment_id:
            return f"azure_text/{deployment_id}"
        if self.azure:
            if "/" not in model:
                return "azure/" + model
            provider, model_name = model.split("/", 1)
            if provider == "azure_text" or provider == "openai" or PROVIDER_SETTING_ALIASES.get(provider) == "openai":
                azure_provider = "azure_text" if provider in ("text-completion-openai", "azure_text") else "azure"
                if azure_provider == "azure_text" and deployment_id:
                    model_name = deployment_id
                return f"{azure_provider}/{model_name}"
        return model

    def _route_model_for_request(
        self,
        model: str,
        custom_llm_provider: str,
        deployment_id: str | None,
    ) -> str:
        """Apply automatic routing while preserving explicit custom-provider model IDs."""
        if not custom_llm_provider:
            model = self._route_model(model, deployment_id)
        elif deployment_id and (custom_llm_provider == "azure_text" or model.startswith("azure_text/")):
            model = f"azure_text/{deployment_id}"
        return normalize_litellm_model(model, custom_llm_provider)

    @staticmethod
    def _canonical_openrouter_model(model: str, provider: str | None) -> str | None:
        """Return an OpenRouter-prefixed model for request-control matching."""
        if provider != "openrouter" or not isinstance(model, str):
            return None
        return model if model.startswith("openrouter/") else f"openrouter/{model}"

    @staticmethod
    def _gpt6_model_name(model: str) -> str | None:
        """Return the supported native GPT-6 model name without changing gateway model IDs."""
        if model.startswith(("azure_ai/", "aiohttp_openai/")):
            provider_model = model.split("/", 1)[1].removesuffix("_thinking")
            return provider_model if provider_model in GPT6_PROVIDER_BRIDGE_MODELS else None
        model = _strip_openai_azure_prefixes(model).removesuffix("_thinking")
        return model if model in GPT6_MODELS else None

    @classmethod
    def _output_token_limit_param(cls, model: str, provider: str | None = None) -> str:
        """Return the completion-limit parameter used by the normalized request model."""
        if provider in ("azure_text", "text-completion-openai"):
            return "max_tokens"
        if (
            provider not in (None, "openai", "azure", "azure_ai", "openrouter")
            and cls._gpt6_model_name(model) in GPT6_PROVIDER_BRIDGE_MODELS
        ):
            return "max_tokens"
        if model.startswith("openrouter/"):
            return (
                "max_completion_tokens"
                if cls._gpt6_model_name(model.removeprefix("openrouter/")) == "gpt-6-astra"
                else "max_tokens"
            )
        return "max_completion_tokens" if cls._gpt6_model_name(model) else "max_tokens"

    @staticmethod
    def _is_gpt5_model(model: str) -> bool:
        """Return whether a routed model belongs to the GPT-5 family."""
        model_base = _strip_openai_azure_prefixes(model.removeprefix("openrouter/"))
        return model_base.startswith("gpt-5")

    def _captured_terra_api_base(self, model: str, custom_llm_provider: str) -> str | None:
        """Use the endpoint selected at initialization, including OpenAI's native default."""
        provider = self._resolve_configured_request_provider(model, custom_llm_provider)
        params = getattr(self, "_provider_request_params", {})
        provider_params = params.get(provider or "openai", {})
        base = provider_params.get("api_base")
        if (
            provider == "openrouter"
            and not provider_params
            and not self._provider_environment_api_keys.get("openrouter")
        ):
            openai_params = {} if self._openai_api_base_is_azure else params.get("openai", {})
            if openai_params.get("api_base") and (
                openai_params.get("api_key") or self._provider_environment_api_keys.get("openai")
            ):
                base = openai_params["api_base"]
        return base or (OPENAI_DEFAULT_API_BASE if provider == "openai" else None)

    def _is_custom_terra_gateway(self, model: str, custom_llm_provider: str) -> bool:
        if custom_llm_provider not in ("", "openai", "aiohttp_openai", "azure", "azure_ai", "openrouter"):
            return False
        candidate = model.rsplit(":", 1)[0] if model.endswith(GPT6_OPENROUTER_ROUTING_SUFFIXES) else model
        if self._gpt6_model_name(candidate.removeprefix("openrouter/")) != "gpt-6.1-terra":
            return False
        model_base, native = _gpt6_budget_model(
            model, get_settings(), custom_llm_provider,
            route_api_base=self._captured_terra_api_base(model, custom_llm_provider),
        )
        return model_base == "gpt-6.1-terra" and not native

    def _normalize_gpt5_model_for_request(self, model: str, user_model: str, custom_llm_provider: str) -> str:
        """Normalize GPT-5/GPT-6 suffixes and prefixes before request parameters are selected."""
        if model.startswith("openrouter/") or custom_llm_provider == "openrouter":
            routed_model = model.removeprefix("openrouter/")
            if routed_model.endswith(GPT6_OPENROUTER_ROUTING_SUFFIXES):
                routed_model = routed_model.rsplit(":", 1)[0]
            gpt6_model = self._gpt6_model_name(routed_model)
            if gpt6_model:
                if custom_llm_provider not in ("", "openrouter") and gpt6_model in GPT6_PROVIDER_BRIDGE_MODELS:
                    return model
                if self._is_custom_terra_gateway(model, custom_llm_provider):
                    return model
                return model.replace("_thinking", "", 1)
            if model.startswith("openrouter/"):
                return model
        if self._is_custom_terra_gateway(model, custom_llm_provider):
            return model
        if custom_llm_provider and (
            custom_llm_provider in ("azure_text", "text-completion-openai")
            or self._resolve_configured_request_provider(model, custom_llm_provider) not in (
                "openai", "azure", "azure_ai"
            )
        ) and self._gpt6_model_name(model) in GPT6_PROVIDER_BRIDGE_MODELS:
            return model
        if (
            model.startswith(("azure_ai/", "aiohttp_openai/"))
            and self._gpt6_model_name(model) in GPT6_PROVIDER_BRIDGE_MODELS
        ):
            return model.replace("_thinking", "")
        model_base = _strip_openai_azure_prefixes(model)
        if not model_base.startswith("gpt-5") and model_base.removesuffix("_thinking") not in GPT6_MODELS:
            return model
        if custom_llm_provider:
            return model.replace("_thinking", "")
        if self.azure or user_model.startswith("azure/"):
            provider_prefix = "azure/"
        else:
            provider_prefix = "openai/"
        return provider_prefix + model_base.replace("_thinking", "")

    def _uses_captured_azure_companion_auth(self, provider):
        if provider not in ("azure", "azure_ai") or not getattr(self, "_azure_companion_auth", False):
            return False
        if provider == "azure_ai":
            # This bridge covers initially tokenless raw companion selection,
            # not another Azure key or AD-token choice in the common validator.
            snapshot = self._raw_guard_auth_snapshot
            return not (snapshot["azure_key"] or snapshot["azure_ad_token"])
        return True

    def _bedrock_model_id_for(self, model):
        """Return litellm.model_id only for the model it was configured for (config.model).

        Fallback models must not be sent to the primary model's inference profile.
        """
        model_ids = getattr(self, "_bedrock_model_ids", None) or {}
        if isinstance(model, str) and model_ids.get(model):
            return model_ids[model]
        model_id = getattr(self, "_bedrock_model_id", None)
        if model_id and model == getattr(self, "_configured_model", None):
            return model_id
        return None

    def _get_provider_request_params(
        self,
        model: str,
        azure_ad_token=None,
        provider=None,
        transport_provider=None,
        transport_model=None,
        aws_request_credentials=None,
    ) -> dict:
        """Return only the credentials and routing parameters for this model's provider."""
        provider = provider or self._resolve_request_provider(model)
        if provider in AWS_REQUEST_PROVIDERS:
            self._validate_aws_request_endpoint_environment()
        if transport_provider is None:
            transport_provider = self._resolve_request_transport_provider(model) or provider
        provider_params = getattr(self, "_provider_request_params", {})
        provider_environment_api_keys = getattr(self, "_provider_environment_api_keys", {})
        openai_api_base_is_azure = getattr(self, "_openai_api_base_is_azure", getattr(self, "azure", False))
        if provider in OPENAI_COMPATIBLE_REQUEST_PROVIDERS:
            openai_params = {} if openai_api_base_is_azure else provider_params.get("openai", {})
            params = {
                key: openai_params[key]
                for key in ("api_key", "api_base")
                if openai_params.get(key)
            }
            native_api_key = provider_environment_api_keys.get(provider)
            if provider == "openai_like" and provider_params.get(provider, {}).get("api_base"):
                params["api_base"] = provider_params[provider]["api_base"]
                if params["api_base"] != openai_params.get("api_base"):
                    params.pop("api_key", None)
            if provider == "openai_like" and native_api_key:
                params["api_key"] = native_api_key
            elif "api_key" not in params and native_api_key:
                params["api_key"] = native_api_key
            if provider == "openai_like" and "api_key" not in params and (
                openai_params.get("api_key")
                or getattr(litellm, "api_key", None)
                or getattr(litellm, "openai_key", None)
                or _has_provider_api_key_global(provider)
                or provider_environment_api_keys.get("openai")
                or _has_live_provider_api_key_environment(provider)
                or os.environ.get("OPENAI_API_KEY")
            ):
                params["api_key"] = DUMMY_LITELLM_API_KEY
            if provider == "custom_openai" and "api_key" not in params:
                params["api_key"] = DUMMY_LITELLM_API_KEY
            if provider == "custom_openai" and "api_base" not in params:
                params["api_base"] = OPENAI_DEFAULT_API_BASE
            request_headers = _request_local_openai_headers(transport_provider, model=transport_model or model)
            if request_headers is not None:
                params["headers"] = request_headers
            return self._finalize_provider_request_params(provider, params)
        if provider is None:
            # OPENAI.API_BASE also configures gateways such as MOSAICO whose model
            # names can retain another provider prefix. Forward only the matching
            # request-local key to that explicitly configured endpoint.
            openai_params = (
                {}
                if openai_api_base_is_azure
                else getattr(self, "_provider_request_params", {}).get("openai", {})
            )
            api_base = openai_params.get("api_base")
            params = {"api_base": api_base} if api_base else {}
            request_api_key = openai_params.get("api_key") or provider_environment_api_keys.get("openai")
            if api_base:
                params["api_key"] = request_api_key or DUMMY_LITELLM_API_KEY
            elif (
                getattr(litellm, "api_key", None)
                or getattr(litellm, "openai_key", None)
                or os.environ.get("OPENAI_API_KEY")
                or getattr(openai, "api_key", None)
            ):
                params["api_key"] = DUMMY_LITELLM_API_KEY
            return self._finalize_provider_request_params(provider, params)
        if provider in MANAGED_AUTH_REQUEST_PROVIDERS:
            params = dict(provider_params.get(provider, {}))
            params["api_key"] = DUMMY_LITELLM_API_KEY
            request_headers = _request_local_openai_headers(transport_provider, model=transport_model or model)
            if request_headers is not None:
                params["headers"] = request_headers
            return self._finalize_provider_request_params(provider, params)
        params = dict(provider_params.get(provider, {}))
        if provider == "gdc":
            api_base = params.get("api_base")
            if not api_base:
                raise ValueError("GDC API base was not resolved for this request; set GDC_API_BASE")
            if "/v1/projects/" not in api_base:
                from litellm.llms.gdc.chat.transformation import GDCGeminiConfig

                routing = {
                    name: provider_params.get("vertex_ai", {}).get(name)
                    for name in ("vertex_project", "vertex_location")
                }
                if not all(routing.values()):
                    raise ValueError("GDC host routing requires captured Vertex project and location")
                # Native dispatch places routing kwargs below process globals.
                # Resolve the full URL first, using the native highest-priority
                # inputs, so authentication and quota headers share this route.
                params["api_base"] = GDCGeminiConfig().get_complete_url(
                    api_base=api_base, api_key=params.get("api_key"), model=transport_model or model,
                    optional_params={}, litellm_params=routing,
                )
        if provider == "vertex_ai":
            if self._vertex_credentials_error:
                raise ValueError(
                    f"Unable to snapshot explicit Vertex credentials: {self._vertex_credentials_error}"
                )
            if self._vertex_credentials is None:
                captured_path = (self._vertex_default_adc or {}).get("explicit_path")
                live_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
                if os.environ.get("VERTEXAI_CREDENTIALS") or (live_path and live_path != captured_path):
                    raise ValueError("Refusing live Vertex credential environment fallback")
        if provider == "openrouter" and not params and not provider_environment_api_keys.get("openrouter"):
            openai_params = {} if openai_api_base_is_azure else provider_params.get("openai", {})
            gateway_api_base = openai_params.get("api_base")
            gateway_api_key = openai_params.get("api_key") or provider_environment_api_keys.get("openai")
            if gateway_api_base and gateway_api_key:
                params.update(api_base=gateway_api_base, api_key=gateway_api_key)
        if provider == "openrouter" and "api_base" not in params and (
            params.get("api_key")
            or provider_environment_api_keys.get("openrouter")
            or _has_live_provider_api_key_environment("openrouter")
        ):
            params["api_base"] = "https://openrouter.ai/api/v1"
        if provider == "sarvam" and "api_base" not in params and (
            params.get("api_key")
            or provider_environment_api_keys.get("sarvam")
            or _has_live_provider_api_key_environment("sarvam")
        ):
            params["api_base"] = SARVAM_DEFAULT_API_BASE
        volcengine_responses = provider == "volcengine" and _uses_openai_responses_transport(
            transport_model or model, transport_provider,
        )
        if volcengine_responses:
            # Native provider resolution prefers VOLCENGINE_API_KEY; only the
            # Responses transport falls back to ARK_API_KEY afterward.
            if "api_key" not in params:
                api_key = provider_environment_api_keys.get(provider) or getattr(self, "_volcengine_ark_api_key", None)
                if api_key:
                    params["api_key"] = api_key
        if (
            _is_openai_compatible_request_provider(provider)
            and not params
            and not provider_environment_api_keys.get(provider)
        ):
            # Use OPENAI.API_BASE only when this provider has no native request
            # identity. This prevents sending provider credentials to a gateway.
            api_base = None if openai_api_base_is_azure else provider_params.get("openai", {}).get("api_base")
            if api_base:
                params["api_base"] = api_base
                params["api_key"] = (
                    provider_params.get("openai", {}).get("api_key")
                    or provider_environment_api_keys.get("openai")
                    or DUMMY_LITELLM_API_KEY
                )
        if volcengine_responses and "api_key" not in params and os.environ.get("ARK_API_KEY"):
            raise ValueError("Refusing Volcengine ARK API key added after handler initialization")
        if provider in ("watsonx", "watsonx_text") and "api_key" not in params and (
            params.get("token") or params.get("zen_api_key")
        ):
            # LiteLLM resolves a Watsonx API key before applying explicit token
            # or Zen authentication. Block that ambient fallback request-locally.
            params["api_key"] = DUMMY_LITELLM_API_KEY
        if "api_key" not in params:
            api_key = provider_environment_api_keys.get(provider)
            if api_key:
                params["api_key"] = api_key
        if provider == "snowflake":
            # Require captured identity before the generic placeholder guard;
            # native Snowflake cannot authenticate a keyless request.
            if not params.get("api_key"):
                raise ValueError("Snowflake JWT was not resolved for this request; set SNOWFLAKE_JWT")
            if not params.get("api_base"):
                account_id = getattr(self, "_snowflake_account_id", "")
                if not account_id:
                    raise ValueError("Snowflake account was not resolved for this request; set SNOWFLAKE_ACCOUNT_ID")
                params["account_id"] = account_id
        if provider in ("hosted_vllm", "lm_studio") and params.get("api_base") and "api_key" not in params:
            params["api_key"] = DUMMY_LITELLM_API_KEY
        # Unlike Mantle, classic Bedrock never consumes litellm.api_key.
        if provider == "bedrock" and "api_key" not in params and _has_live_provider_api_key_environment(provider):
            raise ValueError("Refusing process-wide Bedrock bearer token fallback")
        if provider in ("sagemaker_chat", "sagemaker_nova") and os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
            # LiteLLM's SageMaker signer ignores api_key and can use
            # AWS_BEARER_TOKEN_BEDROCK from the environment instead of SigV4.
            raise ValueError("Refusing Bedrock bearer token fallback for SageMaker")
        if provider == "azure" and getattr(self, "_azure_ad", False):
            if azure_ad_token is None:
                raise ValueError("Azure AD token was not resolved for this request")
            params.pop("api_key", None)
            params["azure_ad_token"] = azure_ad_token
        if provider == "azure" and "azure_ad_token" not in params and any(
            os.environ.get(environment_variable) for environment_variable in AZURE_AD_TOKEN_ENV_VARS
        ):
            raise ValueError("Refusing Azure AD token added after handler initialization")
        if provider == "anthropic" and "api_key" not in params:
            # LiteLLM has no completion parameter for ANTHROPIC_AUTH_TOKEN. The
            # placeholder blocks ambient API keys until the request-local bridge
            # restores Anthropic's keyless state and supplies the bearer token.
            params["api_key"] = DUMMY_LITELLM_API_KEY
        requires_api_key_guard = provider == "bedrock_mantle" or (
            provider not in AWS_REQUEST_PROVIDERS
            and provider != "vertex_ai"
            and (_uses_provider_api_key(provider) or provider in getattr(litellm, "provider_list", ()))
        )
        companion_auth = (
            self._uses_captured_azure_companion_auth(provider)
            and not _is_cloudflare_gateway(params.get("api_base"))
        )
        # Token- or companion-based Azure requests must block even a key that appears only
        # after native dispatch starts, not just an already visible fallback.
        if "api_key" not in params and requires_api_key_guard and (
            (provider == "azure" and params.get("azure_ad_token"))
            or companion_auth
            or getattr(litellm, "api_key", None)
            or _has_provider_api_key_global(provider)
            or (
                _is_openai_compatible_request_provider(provider)
                and (getattr(litellm, "openai_key", None) or provider_environment_api_keys.get("openai"))
            )
            or _has_live_provider_api_key_environment(provider)
        ):
            params["api_key"] = DUMMY_LITELLM_API_KEY
            params["_raw_api_key_guard"] = True
            if provider == "azure" and str(params.get("azure_ad_token") or "").startswith("oidc/"):
                params["_azure_oidc_guard"] = True
            elif provider == "azure" and (params.get("azure_ad_token") or companion_auth):
                params["_azure_ad_guard"] = True
        if provider == "openai" and "api_key" not in params:
            # Do not trust process-wide LiteLLM globals here: another request or
            # embedding may have populated them with a different tenant's key.
            params["api_key"] = DUMMY_LITELLM_API_KEY
        if provider == "openai" and "api_base" not in params:
            params["api_base"] = OPENAI_DEFAULT_API_BASE
        if provider == "gemini":
            # Freeze absence before LiteLLM moves dispatch to an executor, where
            # a later key/base would otherwise replace the native default route.
            params.setdefault("api_key", DUMMY_LITELLM_API_KEY)
            if "api_base" not in params:
                from litellm.llms.vertex_ai.common_utils import _get_gemini_url

                native_model = (transport_model or model).removeprefix("gemini/")
                url, endpoint = _get_gemini_url(mode="chat", model=native_model, stream=False)
                suffix = f"/models/{native_model}:{endpoint}"
                if not url.endswith(suffix) or len(url) == len(suffix):
                    raise RuntimeError("LiteLLM's Gemini default URL is incompatible with request isolation")
                params["api_base"] = url[:-len(suffix)]
        if provider in AWS_REQUEST_PROVIDERS:
            model_region = (
                _get_bedrock_model_region(transport_model or model, self._bedrock_model_id_for(model))
                if provider == "bedrock" else None
            )
            if model_region:
                # Native model regions precede environment/settings regions;
                # capturing credentials must not promote their region above it.
                params["aws_region_name"] = model_region
            uses_bedrock_bearer = (
                provider in ("bedrock", "bedrock_mantle")
                and params.get("api_key") not in (None, DUMMY_LITELLM_API_KEY)
            )
            if not uses_bedrock_bearer:
                if any(os.environ.get(variable) for variable in LITELLM_AWS_CREDENTIAL_SELECTOR_ENV_VARS):
                    # LiteLLM resolves these selectors ahead of explicit
                    # request credentials, which would replace the isolated keys.
                    raise ValueError(f"Refusing ambient LiteLLM AWS credential selector for provider {provider}")
                aws_request_credentials = dict(aws_request_credentials or {})
                if (provider == "bedrock_mantle" or model_region) and params.get("aws_region_name"):
                    aws_request_credentials["aws_region_name"] = params["aws_region_name"]
                if not (
                    aws_request_credentials.get("aws_access_key_id")
                    and aws_request_credentials.get("aws_secret_access_key")
                ):
                    if getattr(self, "_aws_environment_credentials_incomplete", False):
                        raise ValueError("AWS environment credentials are incomplete")
                    raise ValueError("AWS credentials were not resolved for this request")
                if not aws_request_credentials.get("aws_region_name"):
                    raise ValueError(
                        "AWS region was not resolved for this request; set AWS_REGION_NAME, "
                        "aws.AWS_REGION_NAME, AWS_REGION, or AWS_DEFAULT_REGION"
                    )
                params.update(aws_request_credentials)
        request_headers = _request_local_openai_headers(
            transport_provider,
            params.get("organization"),
            transport_model or model,
        )
        if request_headers is not None:
            params["headers"] = request_headers
        return self._finalize_provider_request_params(provider, params)

    @staticmethod
    def _with_openrouter_attribution(headers: dict) -> dict:
        """Attribute OpenRouter requests without overriding explicit headers."""
        normalized = {name.lower(): value for name, value in headers.items()}
        if "http-referer" in normalized:
            site_url = normalized["http-referer"]
        else:
            site_url = litellm.get_secret("OR_SITE_URL") or _OPENROUTER_APP_URL

        if "x-openrouter-title" in normalized:
            title = normalized["x-openrouter-title"]
        elif "x-title" in normalized:
            title = normalized["x-title"]
        else:
            title = litellm.get_secret("OR_APP_NAME") or _OPENROUTER_APP_TITLE

        other_headers = {
            name: value for name, value in headers.items()
            if name.lower() not in ("http-referer", "x-openrouter-title", "x-title")
        }
        return {
            **other_headers,
            "HTTP-Referer": site_url,
            "X-OpenRouter-Title": title,
            "X-Title": title,  # Keep LiteLLM's legacy title consistent.
        }

    def _finalize_provider_request_params(self, provider: str | None, params: dict) -> dict:
        """Merge request-local headers and reject LiteLLM's process-wide header fallback."""
        params = _guard_request_routing_globals(provider, params)
        watsonx_token = params.pop("token", None) if provider in ("watsonx", "watsonx_text") else None
        request_headers = dict(getattr(self, "_request_headers", {}))
        for header, value in (params.get("headers") or {}).items():
            matching_headers = [name for name in request_headers if name.lower() == header.lower()]
            if matching_headers and isinstance(value, openai.Omit):
                value = request_headers[matching_headers[-1]]
            for matching_header in matching_headers:
                del request_headers[matching_header]
            request_headers[header] = value
        authorization_headers = [header for header in request_headers if header.lower() == "authorization"]
        has_authorization = bool(authorization_headers)
        if provider in ("watsonx", "watsonx_text") and has_authorization:
            authorization = request_headers[authorization_headers[-1]]
            for header in authorization_headers:
                del request_headers[header]
            request_headers["Authorization"] = authorization
        if watsonx_token and not has_authorization:
            request_headers["Authorization"] = f"Bearer {watsonx_token}"
            has_authorization = True
        if provider in ("watsonx", "watsonx_text") and has_authorization:
            params.pop("zen_api_key", None)
            params["api_key"] = DUMMY_LITELLM_API_KEY
        if request_headers:
            params["headers"] = request_headers
        elif getattr(litellm, "headers", None):
            raise ValueError(f"Refusing process-wide LiteLLM headers fallback for provider {provider or 'unknown'}")
        if provider == "openrouter":
            params["headers"] = self._with_openrouter_attribution(request_headers)
        return params

    def _requires_streaming(self, model: str) -> bool:
        """Return whether this model requires streaming after OpenAI/Azure routing."""
        normalized_model = _strip_openai_azure_prefixes(model)
        return any(
            _strip_openai_azure_prefixes(candidate) == normalized_model
            for candidate in self.streaming_required_models
        )

    def _force_streaming_for_request(self, custom_llm_provider, api_base) -> bool:
        """Return whether an OpenAI-compatible endpoint requires streaming."""
        custom_llm_provider = str(custom_llm_provider or "").strip().lower()
        api_base = api_base.strip().lower() if isinstance(api_base, str) else ""
        return (
            bool(custom_llm_provider)
            and custom_llm_provider == self.force_streaming_provider
            and bool(self.force_streaming_api_base_substrings)
            and any(substring in api_base for substring in self.force_streaming_api_base_substrings)
        )

    async def _get_provider_request_params_async(
        self,
        model: str,
        provider=None,
        transport_provider=None,
        transport_model=None,
        aws_request_credentials=None,
    ) -> dict:
        """Resolve provider parameters without blocking the event loop on Azure AD refresh."""
        provider = provider or self._resolve_request_provider(model)
        azure_ad_token = None
        if getattr(self, "_azure_ad", False) and provider == "azure":
            azure_ad_token = await asyncio.to_thread(_get_azure_ad_token, self._azure_ad_credential)
        return self._get_provider_request_params(
            model,
            azure_ad_token=azure_ad_token,
            provider=provider,
            transport_provider=transport_provider,
            transport_model=transport_model,
            aws_request_credentials=aws_request_credentials,
        )

    def prepare_logs(self, response, system, user, resp, finish_reason):
        if hasattr(response, "model_dump"):
            response_log = response.model_dump().copy()
        else:
            response_log = response.dict().copy()
        response_log['system'] = system
        response_log['user'] = user
        response_log['output'] = resp
        response_log['finish_reason'] = finish_reason
        if hasattr(self, 'main_pr_language'):
            response_log['main_pr_language'] = self.main_pr_language
        else:
            response_log['main_pr_language'] = 'unknown'
        return response_log

    @staticmethod
    def _record_completion_metadata(response, model=None, display_model=None) -> None:
        """Count a successful call and synchronously collect usage-based cost when possible."""
        usage = _response_field(response, "usage")

        cost_usd = None
        if get_settings().get("config.output_run_cost", False):
            # The guard covers the whole cost block, not just completion_cost:
            # reading inline costs and probing usage call model_dump() on
            # provider-specific objects, and a cost estimate must never fail a
            # call that already succeeded and was billed.
            try:
                cost_usd = LiteLLMAIHandler._read_positive_response_cost(response, usage)
                if cost_usd is None and model and LiteLLMAIHandler._has_priceable_usage(usage):
                    # Preserve LiteLLM's full usage object so completion_cost can price cache,
                    # reasoning, and provider-specific categories. Convert the small completed
                    # stream wrapper to a dictionary while retaining `response.usage`.
                    cost_response = response
                    if not isinstance(response, dict) and not hasattr(response, "model_dump"):
                        cost_response = response.dict()
                    base_models = get_settings().get("litellm.base_models") or {}
                    base_model = base_models.get(model) if isinstance(base_models, dict) else None
                    extra = {"base_model": base_model} if base_model else {}
                    cost_usd = litellm.completion_cost(completion_response=cost_response, model=model, **extra)
            except Exception as e:
                # Treat missing model pricing or insufficient usage as an unavailable call cost.
                # Retain the successful call so the collector marks the aggregate safely.
                get_logger().debug(f"Unable to estimate API cost for model {model}: {type(e).__name__}")

        recorded_model = display_model if display_model is not None else model
        record_ai_call(usage, model=recorded_model, cost_usd=cost_usd)

    @staticmethod
    def _read_positive_response_cost(response, usage):
        """Read a finalized inline cost, rejecting zero placeholders and invalid values."""
        candidates = [
            _response_field(usage, "response_cost"),
            _response_field(usage, "cost"),
        ]

        hidden_params = _response_field(response, "_hidden_params")
        if hasattr(hidden_params, "model_dump"):
            hidden_params = hidden_params.model_dump()
        if isinstance(hidden_params, dict):
            candidates.append(hidden_params.get("response_cost"))

        for candidate in candidates:
            decimal_cost = _as_decimal_cost(candidate)
            if decimal_cost is not None:
                return decimal_cost
        return None

    @staticmethod
    def _has_priceable_usage(usage) -> bool:
        """Return true when finalized usage reports a positive token count.

        Only token counters gate pricing: provider extras such as Groq's timing
        floats (queue_time, prompt_time) are not billable quantities, and letting
        them pass would send zero-token usage to completion_cost, which prices
        it as 0.0 instead of raising.
        """
        if usage is None:
            return False
        return any(
            isinstance(count, int) and not isinstance(count, bool) and count > 0
            for count in (
                _response_field(usage, "prompt_tokens"),
                _response_field(usage, "completion_tokens"),
                _response_field(usage, "total_tokens"),
            )
        )

    @staticmethod
    def _litellm_supports_reasoning(model: str) -> bool:
        """Probe litellm's bundled model metadata for reasoning support.

        The metadata lookup is exact per spelling, so a model id only resolves when
        the queried form is registered. The six Grok ids are registered only under
        the ``xai/`` provider prefix (and are also guaranteed by the caller via the
        GROK_REASONING_EFFORT_LEVELS registry, so they do not depend on map versions)
        and bare o3/o4/Gemini ids resolve directly. To mirror the old
        ``endswith("/<id>")`` membership, probe every suffix of the id (after
        stripping the leading ``openrouter/`` segment, whose provider-prefixed slugs
        can carry metadata for models this handler never routed there) plus the
        ``xai/``-prefixed bare name. Routing suffixes such as ``:nitro`` are stripped
        by the OpenRouter caller before this gate runs; for every other provider the
        full tagged id is kept, so a local ``ollama/o3:latest`` only resolves when its
        exact spelling is registered and does not fall through to the bare ``o3``
        entry. Claude models are excluded by the caller via _is_claude_family_model:
        litellm maps their reasoning_effort to a thinking token budget.

        The bundled cost map is consulted directly rather than via
        ``litellm.supports_reasoning``: that public helper resolves the model through
        ``get_llm_provider`` on every call, and provider resolution must stay out of
        this gate because the api key guard snapshots the resolved provider and its
        key. The map is also what #3475 pins through ``LITELLM_LOCAL_MODEL_COST_MAP``
        (now in every Dockerfile stage), so the reads are deterministic for the model
        ids this gate handles.
        """
        probe = model
        if probe.startswith("openrouter/"):
            probe = probe.removeprefix("openrouter/")
        segments = probe.split("/")
        candidates = []
        for i in range(len(segments)):
            candidates.append("/".join(segments[i:]))
            if i == len(segments) - 1:
                candidates.append(f"xai/{segments[-1]}")
        try:
            return any(
                LiteLLMAIHandler._model_cost_entry_supports_reasoning(candidate)
                for candidate in candidates
            )
        except Exception as e:
            get_logger().warning(
                f"Failed to probe litellm reasoning metadata for {model}: {e}"
            )
            return False

    @classmethod
    def _openrouter_gemini_supports_reasoning(cls, model: str) -> bool:
        """Probe ``gemini/`` and ``vertex_ai/`` metadata for scoped OpenRouter Google models.

        LiteLLM's bundled cost map has no bare, ``google/``, or ``openrouter/``
        entries for Gemini 4 ids; their reasoning metadata lives under ``gemini/``
        and ``vertex_ai/``. Callers invoke this only when the resolved request
        provider is OpenRouter, so non-OpenRouter overrides and bare direct
        Gemini 4 ids stay off the reasoning path.
        """
        if not model.startswith("openrouter/"):
            return False
        segments = model.removeprefix("openrouter/").split("/")
        if (
            len(segments) != 2
            or segments[0] != "google"
            or segments[-1] not in cls._GEMINI_LOW_FLOOR_CEILING
        ):
            return False
        bare = segments[-1]
        try:
            return any(
                cls._model_cost_entry_supports_reasoning(candidate)
                for candidate in (f"gemini/{bare}", f"vertex_ai/{bare}")
            )
        except Exception as e:
            get_logger().warning(
                f"Failed to probe litellm reasoning metadata for {model}: {e}"
            )
            return False

    @staticmethod
    def _litellm_supports_temperature(
        model: str,
        custom_llm_provider: str | None = None,
    ) -> bool:
        """Probe litellm's parameter metadata for temperature support.

        The list returned by ``litellm.get_supported_openai_params`` is the
        provider's canonical parameters, so temperature disappears for providers
        that reject it. Like ``_litellm_supports_reasoning``, the lookup is
        exact per spelling, so every suffix of the id is probed after stripping
        the leading ``openrouter/`` segment, plus the ``xai/``-prefixed bare
        name, to mirror the old ``endswith("/<id>")`` membership. The caller
        passes the api-key-guard-resolved provider when it has one, which skips
        the probe's own bare-model resolution inside ``get_supported_openai_params``
        (openai-compatible providers still map through their own config, but that
        internal step never touches the snapshotted api key). Models litellm
        does not know raise and are treated as not supporting temperature: the
        same safe default as the reasoning gate, so an unknown endpoint never
        receives a parameter that might be rejected.
        """
        probe = model
        if probe.startswith("openrouter/"):
            probe = probe.removeprefix("openrouter/")
        segments = probe.split("/")
        candidates = []
        for i in range(len(segments)):
            candidates.append("/".join(segments[i:]))
            if i == len(segments) - 1:
                candidates.append(f"xai/{segments[-1]}")
        probe_failure = None
        for candidate in candidates:
            try:
                supported_params = litellm.get_supported_openai_params(
                    model=candidate,
                    custom_llm_provider=custom_llm_provider or None,
                ) or []
            except Exception as e:
                if probe_failure is None:
                    probe_failure = e
                continue
            if "temperature" in supported_params:
                return True
        if probe_failure is not None:
            get_logger().warning(
                f"Failed to probe litellm temperature metadata for {model}: {probe_failure}"
            )
        return False

    @staticmethod
    def _model_cost_entry_supports_reasoning(model: str) -> bool:
        """Return whether the bundled cost map flags one exact model id as reasoning-capable.

        Mirrors ``litellm.supports_reasoning``'s field check for an entry that exists:
        only an explicit True counts. Missing entries and absent capability fields do
        not enable the reasoning-effort path; the caller probes every candidate spelling
        so a provider-prefixed model still resolves through its bare or ``xai/`` form.
        """
        entry = litellm.model_cost.get(model)
        return isinstance(entry, dict) and entry.get("supports_reasoning") is True

    @staticmethod
    def _is_claude_family_model(model: str) -> bool:
        """Recognize Claude model ids through any provider prefix.

        Claude reasoning is configured only through the dedicated extended/adaptive
        thinking settings, so the generic reasoning_effort path must not pick these
        models up even though litellm marks claude-sonnet-4-5 and claude-haiku-4-5
        as reasoning-capable: litellm maps reasoning_effort to a thinking token
        budget there, silently enabling thinking for a model not opted in.
        """
        normalized = model.lower().replace("_", "-").replace(".", "-")
        return re.search(r"claude(?:-|$)", normalized) is not None

    _GEMINI_LOW_FLOOR_CEILING: dict[str, str] = {
        "gemini-3.7-flash": "high",
        "gemini-3.8-flash": "high",
        "gemini-4-argon": "high",
        "gemini-4-hydrogen": "xhigh",
    }

    @classmethod
    def _gemini_reasoning_ceiling_for(cls, model: str) -> str | None:
        """Return the highest documented thinking level for a low-floor Gemini model.

        These ids omit ``minimal`` (clamped to ``low`` on the direct path) and
        ``none`` (clamped to ``low`` on the OpenRouter path), and cap upper
        reasoning efforts at the returned ceiling.
        """
        normalized_model = model.rsplit(":", 1)[0] if model.startswith("openrouter/") else model
        for gemini_id, ceiling in cls._GEMINI_LOW_FLOOR_CEILING.items():
            if normalized_model == gemini_id or normalized_model.endswith("/" + gemini_id):
                return ceiling
        return None

    @classmethod
    def _clamp_gemini_reasoning_effort(cls, model: str, reasoning_effort: str) -> str:
        """Clamp unsupported Gemini reasoning efforts to the model's documented bounds."""
        ceiling = cls._gemini_reasoning_ceiling_for(model)
        if ceiling is None:
            return reasoning_effort
        if reasoning_effort == "minimal":
            return "low"
        if reasoning_effort == "max":
            return ceiling
        if reasoning_effort == "xhigh" and ceiling == "high":
            return "high"
        return reasoning_effort

    @staticmethod
    def _grok_reasoning_levels_for(model: str) -> set[str] | None:
        """Return the reasoning-effort levels accepted by a registered Grok model."""
        normalized_model = model.rsplit(":", 1)[0] if model.startswith("openrouter/") else model
        return next(
            (
                levels
                for grok_id, levels in GROK_REASONING_EFFORT_LEVELS.items()
                if normalized_model == grok_id or normalized_model.endswith("/" + grok_id)
            ),
            None,
        )

    @classmethod
    def _clamp_openrouter_reasoning_effort(
        cls, model: str, reasoning_effort: str, reasoning_max_tokens: int = 0
    ) -> str:
        """Apply every OpenRouter-side reasoning-effort clamp and return the level requested.

        Both the request builder and get_output_token_reserve route through this, so a clamp
        added for one model family cannot be missing from the output-token reserve and leave
        it disagreeing with the reasoning object actually sent.
        """
        if not reasoning_effort:
            return reasoning_effort

        if reasoning_effort == ReasoningEffort.MINIMAL.value and reasoning_max_tokens <= 0:
            # Every GPT-6 model page omits "minimal", so PR-Agent corrects an explicit
            # "minimal" to "low". A positive budget still takes precedence below, which is why
            # this is skipped when one is configured.
            gpt6_model = model.removeprefix("openrouter/")
            if gpt6_model.endswith(GPT6_OPENROUTER_ROUTING_SUFFIXES):
                gpt6_model = gpt6_model.rsplit(":", 1)[0]
            if cls._gpt6_model_name(gpt6_model) in GPT6_MODELS:
                get_logger().info(
                    f"{model} does not support reasoning_effort='minimal'; using 'low' instead."
                )
                reasoning_effort = ReasoningEffort.LOW.value

        if reasoning_effort == ReasoningEffort.NONE.value:
            # The pages of GPT6_MODELS_WITHOUT_NONE_EFFORT members omit "none", so PR-Agent
            # corrects an explicit "none" to "low". That branch would otherwise be reached
            # ahead of the token budget and win, discarding the budget, so correcting the value
            # is what lets a configured budget apply. Clamp regardless of budget.
            gpt6_model = model.removeprefix("openrouter/")
            if gpt6_model.endswith(GPT6_OPENROUTER_ROUTING_SUFFIXES):
                gpt6_model = gpt6_model.rsplit(":", 1)[0]
            if cls._gpt6_model_name(gpt6_model) in GPT6_MODELS_WITHOUT_NONE_EFFORT:
                get_logger().info(
                    f"{model} does not support reasoning_effort='none'; using 'low' instead."
                )
                reasoning_effort = ReasoningEffort.LOW.value

        clamped_effort = cls._clamp_grok_reasoning_effort(model, reasoning_effort)
        if clamped_effort != reasoning_effort:
            get_logger().info(
                f"Grok model {model} does not support reasoning_effort="
                f"'{reasoning_effort}'; using '{clamped_effort}' instead."
            )
            reasoning_effort = clamped_effort

        gemini_ceiling = cls._gemini_reasoning_ceiling_for(model)
        if gemini_ceiling is not None:
            if reasoning_effort == "none":
                get_logger().info(
                    f"Gemini model {model} does not support reasoning_effort='none'; using 'low' instead."
                )
                reasoning_effort = "low"
            elif reasoning_effort == "max" or (reasoning_effort == "xhigh" and gemini_ceiling == "high"):
                get_logger().info(
                    f"Gemini model {model} does not support reasoning_effort="
                    f"'{reasoning_effort}'; using '{gemini_ceiling}' instead."
                )
                reasoning_effort = gemini_ceiling
        return reasoning_effort

    @classmethod
    def _clamp_grok_reasoning_effort(cls, model: str, reasoning_effort: str) -> str:
        """Clamp a configured reasoning effort to the closest supported Grok level."""
        grok_levels = cls._grok_reasoning_levels_for(model)
        if not grok_levels or reasoning_effort in grok_levels:
            return reasoning_effort
        try:
            ReasoningEffort(reasoning_effort)
        except (ValueError, TypeError):
            return reasoning_effort
        if reasoning_effort in ("max", "xhigh"):
            return "xhigh" if "xhigh" in grok_levels else "high"
        return "low"

    @staticmethod
    def _sarvam_supports_reasoning(model: str) -> bool:
        """Sarvam models whose reasoning_effort the handler may send.

        LiteLLM's bundled cost map only knows ``sarvam/sarvam-m``, so the generic
        metadata probe misses every current Sarvam model. This registry keeps the
        GLM clamp and the effort field working on Docker, Lambda and CI, where the
        bundled map is pinned.
        """
        return model in SARVAM_REASONING_MODELS

    @staticmethod
    def _clamp_sarvam_reasoning_effort(model: str, reasoning_effort: str) -> str:
        """Map a configured reasoning effort to the closest level the model accepts."""
        if model.startswith("sarvam/glm"):
            return SARVAM_GLM_REASONING_EFFORT_MAP.get(reasoning_effort, reasoning_effort)
        levels = SARVAM_REASONING_EFFORT_LEVELS.get(model)
        if levels is None or reasoning_effort in levels:
            return reasoning_effort
        if reasoning_effort == "minimal":
            return "low"
        if reasoning_effort == "medium":
            return "high"
        if reasoning_effort in ("xhigh", "max"):
            return "max" if "max" in levels else "high"
        return reasoning_effort

    @staticmethod
    def _validate_reasoning_effort(configured_effort) -> str:
        """Normalize a configured reasoning effort, falling back to MEDIUM for an unknown level."""
        try:
            ReasoningEffort(configured_effort)
            return configured_effort
        except (ValueError, TypeError):
            reasoning_effort = ReasoningEffort.MEDIUM.value
            if configured_effort is not None:
                get_logger().warning(
                    f"Invalid reasoning_effort '{configured_effort}' in config. "
                    f"Using default '{reasoning_effort}'. Valid values: {[e.value for e in ReasoningEffort]}"
                )
            return reasoning_effort

    def _resolve_reasoning_effort(self, model: str, configured_effort) -> str:
        """Validate a configured reasoning effort and clamp it to this model's supported levels."""
        reasoning_effort = self._validate_reasoning_effort(configured_effort)
        clamped_effort = self._clamp_grok_reasoning_effort(model, reasoning_effort)
        clamped_effort = self._clamp_gemini_reasoning_effort(model, clamped_effort)
        clamped_effort = self._clamp_sarvam_reasoning_effort(model, clamped_effort)
        if clamped_effort != reasoning_effort:
            get_logger().info(
                f"Model {model} does not support reasoning_effort='{reasoning_effort}'; "
                f"using '{clamped_effort}' instead."
            )
        return clamped_effort

    def _apply_openrouter_request_controls(
        self,
        model: str,
        kwargs: dict,
        inherited_reasoning_effort: str | None = None,
    ) -> dict:
        """Apply handler-local OpenRouter routing, reasoning, and output controls."""
        openrouter_settings = self._openrouter_controls
        extra_body = kwargs.get("extra_body") or {}

        # Normalize operator-controlled config: Dynaconf/env overrides can
        # arrive as strings (AUTO_CAST_FOR_DYNACONF is disabled), so coerce
        # defensively instead of trusting the declared types.
        provider_only = _as_list(openrouter_settings.get("provider_only", []))
        provider_order = _as_list(openrouter_settings.get("provider_order", []))
        if provider_only:
            extra_body.setdefault("provider", {})["only"] = provider_only
        elif provider_order:
            provider = extra_body.setdefault("provider", {})
            provider["order"] = provider_order
            provider["allow_fallbacks"] = _as_bool(openrouter_settings.get("allow_fallbacks", True), default=True)

        reasoning = {}
        effective_reasoning_effort = str(
            openrouter_settings.get("reasoning_effort", "") or ""
        ).strip().lower()
        reasoning_max_tokens = self._coerce_token_value(openrouter_settings.get("reasoning_max_tokens", 0))
        if effective_reasoning_effort:
            try:
                ReasoningEffort(effective_reasoning_effort)
            except (TypeError, ValueError):
                get_logger().warning(
                    f"Ignoring invalid openrouter.reasoning_effort '{effective_reasoning_effort}'. "
                    f"Valid values: {[effort.value for effort in ReasoningEffort]}."
                )
                effective_reasoning_effort = ""
        if not effective_reasoning_effort:
            if reasoning_max_tokens > 0 and inherited_reasoning_effort:
                if inherited_reasoning_effort == "none":
                    get_logger().warning(
                        f"Ignoring config.reasoning_effort='{inherited_reasoning_effort}' because "
                        "openrouter.reasoning_max_tokens takes precedence."
                    )
                else:
                    get_logger().info(
                        "Using openrouter.reasoning_max_tokens over"
                        f" config.reasoning_effort='{inherited_reasoning_effort}'."
                    )
            elif reasoning_max_tokens <= 0:
                effective_reasoning_effort = inherited_reasoning_effort or ""

        if effective_reasoning_effort:
            effective_reasoning_effort = self._clamp_openrouter_reasoning_effort(
                model, effective_reasoning_effort, reasoning_max_tokens
            )

        # Preserve explicit disablement; otherwise keep effort and max_tokens
        # mutually exclusive by preferring the token budget.
        if effective_reasoning_effort == "none":
            if reasoning_max_tokens > 0:
                get_logger().warning(
                    "Ignoring openrouter.reasoning_max_tokens because "
                    "openrouter.reasoning_effort='none' disables reasoning."
                )
            reasoning["enabled"] = False
        elif reasoning_max_tokens > 0:
            if effective_reasoning_effort:
                get_logger().warning(
                    f"Ignoring openrouter.reasoning_effort='{effective_reasoning_effort}' because "
                    "openrouter.reasoning_max_tokens takes precedence."
                )
            reasoning["max_tokens"] = reasoning_max_tokens
        elif effective_reasoning_effort:
            # OpenRouter uses xhigh for the max alias; extra_body bypasses
            # LiteLLM's OpenRouter parameter mapping.
            reasoning["effort"] = "xhigh" if effective_reasoning_effort == "max" else effective_reasoning_effort
        if reasoning:
            get_logger().info(f"Adding OpenRouter reasoning {reasoning} to model {model}.")
            extra_body["reasoning"] = reasoning

        if extra_body:
            kwargs["extra_body"] = extra_body

        max_tokens = self._coerce_token_value(openrouter_settings.get("max_tokens", 0))
        output_limit_param = (
            "max_completion_tokens" if "max_completion_tokens" in kwargs else "max_tokens"
        )
        if max_tokens > 0:
            existing = self._coerce_token_value(kwargs.get(output_limit_param, 0))
            kwargs[output_limit_param] = min(existing, max_tokens) if existing > 0 else max_tokens
        effective_max_tokens = self._coerce_token_value(kwargs.get(output_limit_param, 0))
        effective_reasoning_max_tokens = self._coerce_token_value(reasoning.get("max_tokens", 0))
        effective_reasoning_effort = reasoning.get("effort")
        if (
            model.startswith("openrouter/anthropic/")
            and 0 < effective_max_tokens
            and (
                0 < effective_reasoning_max_tokens >= effective_max_tokens
                or (effective_reasoning_effort and effective_max_tokens <= 1024)
            )
        ):
            minimum_reasoning_tokens = effective_reasoning_max_tokens or 1024
            get_logger().warning(
                f"OpenRouter Anthropic max_tokens ({effective_max_tokens}) must be greater than "
                f"the reasoning budget ({minimum_reasoning_tokens}) to leave output headroom."
            )
        return kwargs

    @staticmethod
    def _coerce_token_value(value) -> int:
        """Mirror the request's permissive integer coercion without conversion failures."""
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return 0

    def _claude_thinking_mode(self, model: str) -> str | None:
        """Return the thinking mode selected by request construction for this model."""
        adaptive_model = self._model_uses_adaptive_thinking(model)
        if adaptive_model and self._claude_thinking_controls["enable_claude_adaptive_thinking"]:
            return "adaptive"
        if (
            model in self.claude_extended_thinking_models
            and self._claude_thinking_controls["enable_claude_extended_thinking"]
        ):
            return "unsupported_extended" if adaptive_model else "extended"
        return None

    def _get_claude_extended_thinking_limits(self) -> tuple[int, int]:
        """Validate and return the snapshotted extended-thinking budget and output cap."""
        extended_thinking_budget_tokens = self._claude_thinking_controls["extended_thinking_budget_tokens"]
        extended_thinking_max_output_tokens = self._claude_thinking_controls["extended_thinking_max_output_tokens"]

        if not isinstance(extended_thinking_budget_tokens, int) or extended_thinking_budget_tokens <= 0:
            raise ValueError(
                f"extended_thinking_budget_tokens must be a positive integer, "
                f"got {extended_thinking_budget_tokens}"
            )
        if not isinstance(extended_thinking_max_output_tokens, int) or extended_thinking_max_output_tokens <= 0:
            raise ValueError(
                f"extended_thinking_max_output_tokens must be a positive integer, "
                f"got {extended_thinking_max_output_tokens}"
            )
        if extended_thinking_max_output_tokens < extended_thinking_budget_tokens:
            raise ValueError(
                f"extended_thinking_max_output_tokens ({extended_thinking_max_output_tokens}) must be greater than "
                f"or equal to extended_thinking_budget_tokens ({extended_thinking_budget_tokens})"
            )
        return extended_thinking_budget_tokens, extended_thinking_max_output_tokens

    @staticmethod
    def _custom_reasoning_model() -> bool:
        """Read config.custom_reasoning_model as a bool, so a string "false" stays off."""
        return _as_bool_setting(
            get_settings().config.custom_reasoning_model, setting_name="CONFIG.CUSTOM_REASONING_MODEL"
        )

    @staticmethod
    def _configured_seed() -> int:
        """Return config.seed as an int; -1 (no seed) when it is not a number."""
        value = get_settings().config.get("seed", -1)
        # int() turns True into 1 and -0.5 into 0, which would switch a fixed seed on
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            get_logger().warning(f"Ignoring invalid config.seed: {value!r}")
            return -1
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            get_logger().warning(f"Ignoring invalid config.seed: {value!r}")
            return -1

    @classmethod
    def _configured_max_output_tokens(cls) -> int:
        """Return config.max_output_tokens, warning about values that would unset or undercut the cap."""
        value = get_settings().config.get("max_output_tokens", 0)
        output_tokens = cls._coerce_token_value(value)
        if value is None or value is False or value == 0 or str(value).strip() in ("", "0"):
            return 0
        if output_tokens == 0:
            get_logger().warning(f"Ignoring invalid config.max_output_tokens: {value!r}")
            return 0
        if output_tokens < 0:
            get_logger().warning(f"Ignoring negative config.max_output_tokens: {output_tokens}")
            return 0
        if output_tokens < MIN_MAX_OUTPUT_TOKENS:
            get_logger().warning(
                f"Raising config.max_output_tokens from {output_tokens} to {MIN_MAX_OUTPUT_TOKENS}: "
                f"smaller caps can leave no room for the answer when reasoning is enabled"
            )
            return MIN_MAX_OUTPUT_TOKENS
        return output_tokens

    def _resolve_output_token_limit(self, model: str, openrouter_model: str | None) -> int:
        """Return the final positive output cap selected by PR-Agent request controls."""
        if self._claude_thinking_mode(model) == "extended":
            _, output_tokens = self._get_claude_extended_thinking_limits()
        else:
            output_tokens = self._configured_max_output_tokens()

        if output_tokens == 0:
            output_tokens = SARVAM_DEFAULT_MAX_TOKENS.get(model, 0)

        if openrouter_model:
            openrouter_output_tokens = self._coerce_token_value(self._openrouter_controls.get("max_tokens", 0))
            if openrouter_output_tokens > 0:
                output_tokens = (
                    min(output_tokens, openrouter_output_tokens)
                    if output_tokens > 0
                    else openrouter_output_tokens
                )
        return max(0, output_tokens)

    def _openrouter_context_route(self, model: str) -> tuple[str, str] | None:
        """Identify the captured official route without promoting gateways or late credentials."""
        if type(self) is not LiteLLMAIHandler:
            return None
        params = getattr(self, "_provider_request_params", {}).get("openrouter", {})
        base = params.get("api_base")
        if not isinstance(base, str) or not re.fullmatch(r"(?ai:https://openrouter\.ai)(?::443)?/api/v1/?", base):
            return None
        provider_setting = self._custom_llm_provider
        routed = self._route_model_for_request(model, provider_setting, self.deployment_id)
        provider = self._resolve_configured_request_provider(routed, provider_setting)
        completion_model = self._normalize_gpt5_model_for_request(routed, model, provider_setting)
        canonical = self._canonical_openrouter_model(completion_model, provider)
        return (base, canonical) if canonical is not None else None

    async def _load_openrouter_context(self, model: str, route: tuple[str, str]) -> int | None:
        from pr_agent.algo.token_budget import _resolve_max_tokens

        base, canonical_model = route
        lookup = partial(
            litellm.get_model_info, custom_llm_provider="openrouter", api_base=base,
            api_key=self._captured_api_key("openrouter"),
        )
        sdk_limit = await asyncio.to_thread(
            _resolve_max_tokens, model, True, custom_llm_provider="openrouter", model_info_lookup=lookup,
            route_api_base=base,
        )
        if sdk_limit is not None:
            return sdk_limit
        return await fetch_model_context(canonical_model.removeprefix("openrouter/"))

    async def prepare_model_token_limits(self, model: str) -> None:
        """Prepare one request-scoped metadata result before synchronous budgeting."""
        from pr_agent.algo.token_budget import FallbackEligibleError, _resolve_max_tokens

        route = self._openrouter_context_route(model)
        if route is None:
            return
        # Caller-specific SDK alias sequences can differ on the same request route.
        cache_key = (*route, model)
        # Built-in, custom and alias priorities remain first and require no metadata request.
        local_limit = _resolve_max_tokens(
            model, True, custom_llm_provider="openrouter", model_info_lookup=lambda _: None,
            route_api_base=route[0],
        )
        if local_limit is not None:
            return
        if cache_key in self._model_context_cache:
            return
        # Share a failed attempt with current waiters, while allowing a later call to retry.
        failure_epoch = self._model_context_failures.get(cache_key, (0, None))[0]
        async with self._model_context_lock:
            if cache_key not in self._model_context_cache:
                latest_epoch, failure = self._model_context_failures.get(cache_key, (0, None))
                if latest_epoch != failure_epoch and failure is not None:
                    raise failure
                try:
                    async with asyncio.timeout(MODEL_CONTEXT_TIMEOUT):
                        window = await self._load_openrouter_context(model, route)
                except (TimeoutError, FallbackEligibleError) as error:
                    self._model_context_failures[cache_key] = (latest_epoch + 1, error)
                    if isinstance(error, TimeoutError):
                        get_logger().info("OpenRouter model context preparation timed out")
                    raise
                self._model_context_cache[cache_key] = window
                self._model_context_failures.pop(cache_key, None)

    def get_model_token_limits(self, model: str, *, ignore_max_model_tokens: bool = False) -> tuple[int, int | None]:
        """Use prepared limits, retaining the legacy SDK lookup for unprepared callers."""
        from pr_agent.algo import token_budget

        route = self._openrouter_context_route(model)
        provider_options = (
            {"custom_llm_provider": "openrouter", "route_api_base": route[0]} if route is not None else {}
        )
        if route is None and token_budget._gpt6_budget_model(
            model, get_settings(), self._custom_llm_provider
        )[0] == "gpt-6.1-terra":
            routed_model = self._route_model_for_request(model, self._custom_llm_provider, self.deployment_id)
            request_provider = self._resolve_configured_request_provider(routed_model, self._custom_llm_provider)
            provider_options = {
                "custom_llm_provider": self._custom_llm_provider or request_provider or "",
                "route_api_base": self._captured_terra_api_base(routed_model, self._custom_llm_provider),
            }
        cache_key = (*route, model) if route is not None else None
        if cache_key is not None and cache_key in self._model_context_cache:
            prepared_window = self._model_context_cache[cache_key]
            # Reuse limit precedence and caps without querying SDK metadata again.
            window = token_budget._resolve_max_tokens(
                model, ignore_max_model_tokens, **provider_options,
                model_info_lookup=lambda _: {"max_input_tokens": prepared_window},
            )
            if window is None:
                token_budget._raise_unresolved_model_limit(model)
        else:
            window = token_budget.get_max_tokens(
                model, ignore_max_model_tokens=ignore_max_model_tokens, **provider_options,
            )
        return window, token_budget.get_max_input_tokens(model, **provider_options)

    def get_output_token_limit(self, model: str) -> int:
        """Return the output cap that this handler will request for the supplied model."""
        custom_llm_provider = self._custom_llm_provider
        configured_deployment_id = self.deployment_id
        routed_model = self._route_model_for_request(model, custom_llm_provider, configured_deployment_id)
        completion_model = self._normalize_gpt5_model_for_request(routed_model, model, custom_llm_provider)
        request_provider = self._resolve_configured_request_provider(routed_model, custom_llm_provider)
        openrouter_model = self._canonical_openrouter_model(completion_model, request_provider)
        return self._resolve_output_token_limit(completion_model, openrouter_model)

    def get_output_token_reserve(self, model: str, default_output_tokens: int) -> int:
        """Return completion headroom to reserve while fitting a request prompt."""
        output_tokens = self.get_output_token_limit(model)
        if output_tokens > 0:
            return output_tokens

        default_output_tokens = self._coerce_token_value(default_output_tokens)
        custom_llm_provider = self._custom_llm_provider
        routed_model = self._route_model_for_request(model, custom_llm_provider, self.deployment_id)
        request_provider = self._resolve_configured_request_provider(routed_model, custom_llm_provider)
        openrouter_model = self._canonical_openrouter_model(
            routed_model, request_provider
        )
        if not openrouter_model:
            return default_output_tokens

        reasoning_tokens = self._coerce_token_value(
            self._openrouter_controls.get("reasoning_max_tokens", 0)
        )
        # Route through the same clamp the request builder uses: if that request will send a
        # reasoning token budget, this reserve has to account for it.
        reasoning_effort = self._clamp_openrouter_reasoning_effort(
            openrouter_model,
            str(self._openrouter_controls.get("reasoning_effort", "") or "").strip().lower(),
            reasoning_tokens,
        )
        if reasoning_effort == "none" or reasoning_tokens <= 0:
            return default_output_tokens
        return default_output_tokens + reasoning_tokens

    @staticmethod
    def normalize_request_prompts(model: str, system_prompt: str, user_prompt: str) -> tuple[str, str]:
        """Return the prompt strings that request construction will send."""
        if 'claude' in model and not system_prompt:
            system_prompt = "No system prompt provided"
        return system_prompt, user_prompt

    def build_request_messages(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        image_path: str | None = None,
    ) -> list[dict]:
        """Build the exact message payload for normalized prompt strings."""
        system_prompt = append_protected_system_instructions(system_prompt)
        combine_prompts = (
            self._uses_user_message_only(model)
            or self._custom_reasoning_model()
        )
        if combine_prompts:
            user_prompt = f"{system_prompt}\n\n\n{user_prompt}"
            content = user_prompt
            if image_path:
                content = [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_path}},
                ]
            return [{"role": "user", "content": content}]

        user_content = user_prompt
        if image_path:
            user_content = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": image_path}},
            ]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _uses_user_message_only(self, model: str) -> bool:
        """Recognize user-only models through any routed provider prefix."""
        return any(
            model == registered_model or model.endswith(f"/{registered_model}")
            for registered_model in self.user_message_only_models
        )

    def _configure_claude_extended_thinking(self, model: str, kwargs: dict) -> dict:
        """
        Configure Claude extended thinking parameters if applicable.

        Args:
            model (str): The AI model being used
            kwargs (dict): The keyword arguments for the model call

        Returns:
            dict: Updated kwargs with extended thinking configuration
        """
        extended_thinking_budget_tokens, extended_thinking_max_output_tokens = (
            self._get_claude_extended_thinking_limits()
        )

        kwargs["thinking"] = {
            "type": "enabled",
            "budget_tokens": extended_thinking_budget_tokens
        }
        if get_verbosity_level() >= 2:
            get_logger().info(
                f"Adding max output tokens {extended_thinking_max_output_tokens} to model {model}, "
                f"extended thinking budget tokens: {extended_thinking_budget_tokens}"
            )
        kwargs["max_tokens"] = extended_thinking_max_output_tokens

        # temperature may only be set to 1 when thinking is enabled
        if get_verbosity_level() >= 2:
            get_logger().info("Temperature may only be set to 1 when thinking is enabled with claude models.")
        kwargs["temperature"] = 1

        return kwargs

    @staticmethod
    def _validated_model_name_list(setting_name: str, settings=None) -> list[str]:
        """Return a stripped config list of model names, or an empty list when malformed."""
        value = (settings or get_settings()).config.get(setting_name, []) or []
        if not value:
            return []
        if not isinstance(value, list) or not all(
            isinstance(model, str) and model.strip() for model in value
        ):
            get_logger().warning(
                f"Invalid {setting_name} in config; expected a list of model name strings. "
                "Ignoring it and using the built-in Claude thinking model detection."
            )
            return []
        return [model.strip() for model in value]

    @staticmethod
    def _is_claude_adaptive_thinking_model(model: str) -> bool:
        """Return whether a Claude model requires the adaptive thinking API."""
        normalized_model = model.lower().replace("_", "-").replace(".", "-")
        return re.search(
            r"claude-(?:opus-4-(?:7|8)|(?:opus|sonnet|fable)-5|haiku-5-5)(?:[^0-9]|$)",
            normalized_model,
        ) is not None

    def _model_uses_adaptive_thinking(self, model: str) -> bool:
        """Return whether a model should receive the adaptive-thinking payload."""
        return (
            isinstance(model, str)
            and model.strip() in self.claude_adaptive_thinking_models_override
        ) or self._is_claude_adaptive_thinking_model(model)

    def _is_claude_model(self, model: str) -> bool:
        """Treat models listed in a Claude thinking override as Claude, for opaque Bedrock ARNs."""
        return isinstance(model, str) and (
            "claude" in model.lower()
            or model.strip() in self.claude_adaptive_thinking_models_override
            or model.strip() in self.claude_extended_thinking_models
        )

    def _configure_claude_adaptive_thinking(self, model: str, kwargs: dict) -> dict:
        """Configure thinking for Claude models that reject token budgets."""
        kwargs["thinking"] = {"type": "adaptive"}
        effort = self._default_reasoning_effort
        if effort in ("low", "medium", "high", "xhigh", "max"):
            kwargs["output_config"] = {"effort": effort}
        get_logger().info(
            f"Using adaptive thinking for model {model}"
            + (f" with output_config effort '{effort}'" if "output_config" in kwargs else "")
        )
        # Adaptive-thinking Claude models have sampling parameters removed, so
        # never send temperature here. This pop is load-bearing rather than
        # defensive: litellm's parameter metadata still reports temperature for
        # these ids, so it would otherwise reach the model. It carries
        # bedrock/anthropic.claude-opus-4-7-v1:0 and
        # bedrock/us.anthropic.claude-opus-4-7 without the two combined, so for
        # bedrock/us.anthropic.claude-opus-4-7-v1:0 this line is the only thing
        # stopping a temperature reaching the model.
        kwargs.pop("temperature", None)
        return kwargs

    @staticmethod
    def _capture_log_context(probe_key: str, message: str) -> dict:
        """Read the command and PR URL of the current request out of the logging context.

        The probe record is matched by identity, so a concurrent request adding
        its own sink at the same time cannot capture this request's context nor
        leak its own into it.
        """
        probe = object()
        captured_extra = []

        def capture_logs(logged_message):
            # Parsing the log message and context
            extra = logged_message.record.get("extra") or {}
            if extra.get(probe_key) is not probe:
                return
            log_entry = {}
            for key in ("command", "pr_url"):
                if extra.get(key) is not None:
                    log_entry[key] = extra[key]

            # Append the captured request context.
            captured_extra.append(log_entry)

        # Adding the custom sink to Loguru
        handler_id = get_logger().add(capture_logs)
        try:
            get_logger().debug(message, **{probe_key: probe})
        finally:
            get_logger().remove(handler_id)

        return captured_extra[0] if len(captured_extra) > 0 else {}

    def add_litellm_callbacks(self, kwargs) -> dict:
        context = self._capture_log_context(
            "litellm_callbacks_probe", "Capturing logs for litellm callbacks",
        )

        command = context.get("command", "unknown")
        pr_url = context.get("pr_url", "unknown")
        git_provider = get_settings().config.git_provider

        metadata = dict()
        callbacks = litellm.success_callback + litellm.failure_callback + litellm.service_callback
        if "langfuse" in callbacks:
            metadata.update({
                "trace_name": command,
                "tags": [git_provider, command, f'version:{get_version()}'],
                "trace_metadata": {
                    "command": command,
                    "pr_url": pr_url,
                },
            })
        if "langsmith" in callbacks:
            metadata.update({
                "run_name": command,
                "tags": [git_provider, command, f'version:{get_version()}'],
                "extra": {
                    "metadata": {
                        "command": command,
                        "pr_url": pr_url,
                    }
                },
            })

        # Adding the captured logs to the kwargs
        kwargs["metadata"] = metadata

        return kwargs

    def _get_request_user_field(self) -> str:
        """
        Build the value for the OpenAI-compatible "user" request field from the current
        logging context: a compact JSON string carrying the command and the PR URL,
        e.g. {"command":"improve","pr_url":"https://..."}. Returns an empty string when
        no context is available.
        """
        context = self._capture_log_context(
            "user_field_probe", "Capturing the request context for the user field",
        )
        if not context:
            return ""
        # Cap the individual values before serialization, so the result stays
        # valid JSON: slicing the serialized string could cut through closing
        # quotes and braces. 30 chars cover every command; 200 chars of
        # pr_url keep the total under 256 with the JSON overhead.
        for key, max_len in (("command", 30), ("pr_url", 200)):
            value = context.get(key)
            if isinstance(value, str) and len(value) > max_len:
                context[key] = value[:max_len]
        return json.dumps(context, separators=(",", ":"))

    def _add_request_session_id(self, kwargs: dict) -> None:
        """Group every command run against the same PR into one LiteLLM session.

        Sends the proxy's session id header and passes the same value as
        litellm_session_id. Explicitly configured headers win, so an operator
        can override the value.
        """
        if not _as_bool_setting(
            get_settings().litellm.get("add_session_id_to_requests", False),
            setting_name="LITELLM.ADD_SESSION_ID_TO_REQUESTS",
        ):
            return
        headers = dict(kwargs.get("headers") or {})
        session_id = next(
            (value for name, value in headers.items() if name.lower() == "x-litellm-session-id"), None,
        )
        if session_id is None:
            session_id = self._get_request_session_id()
            headers["x-litellm-session-id"] = session_id
            kwargs["headers"] = headers
        # The SDK derives provider session headers, such as OpenCode Go's
        # required x-opencode-session, from this parameter, not the proxy header.
        # Reusing an explicit header keeps the proxy and the provider on one session.
        kwargs["litellm_session_id"] = session_id

    def _get_request_session_id(self) -> str:
        """Build a stable LiteLLM session id.

        LiteLLM stores this value in the session_id column of its spend logs, so
        every command run against the same PR shares one session. The header only
        accepts alphanumerics, hyphens and underscores, so the URL is normalized
        to that character set. Without PR context (doctor pings, health probes)
        returns a per-process id, since providers such as OpenCode Go reject
        requests without one.
        """
        context = self._capture_log_context(
            "session_id_probe", "Capturing the request context for the session id",
        )
        pr_url = context.get("pr_url")
        if not isinstance(pr_url, str) or not pr_url:
            return _PROCESS_SESSION_ID
        parsed = urlparse(pr_url)
        raw = f"{parsed.netloc.rpartition('@')[2]}{parsed.path}" if parsed.netloc else pr_url
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", raw)
        slug = re.sub(r"-{2,}", "-", slug).strip("-_").lower()
        if not slug:
            return _PROCESS_SESSION_ID
        # Different URLs can normalize to the same slug, and long repository
        # paths can push the PR number past the cutoff. Append a digest of the
        # raw URL and reserve room for it before truncating the readable part,
        # so unrelated PRs never share a session. The "pr-agent-" prefix also
        # keeps the id above LiteLLM's 8-character minimum.
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        prefix = "pr-agent-"
        slug_budget = 128 - len(prefix) - len(digest) - 1
        slug = slug[:slug_budget].rstrip("-_")
        return f"{prefix}{slug}-{digest}"

    @property
    def deployment_id(self):
        """
        Returns the deployment ID for the OpenAI API.
        """
        return get_settings().get("OPENAI.DEPLOYMENT_ID", None)

    def prompt_cache_active(self, model: str, *, prompt_tokens: int | None = None) -> bool:
        """Whether the shared-prefix prompt cache will apply to this model's calls.

        The chunk runners stagger their first call when it is, so sibling chunks read
        the cache entry the first one writes instead of each writing their own (#4876).
        Uses the same gates as the request path: injection points configured, a model
        that honors them, and — when the caller knows the shared prompt's token count —
        a prefix that clears the model's ``prompt_cache_min_tokens``. Below that
        minimum Anthropic silently does not cache, so staggering would only add
        latency. Best effort like the call-time warning: a missing token count or a
        metadata gap skips the length check, never the call.
        """
        points = self._resolve_cache_control_injection_points()
        # A role: user or index: -1 point caches through the chunk's own diff, so
        # siblings can never read it and the stagger only adds latency; gate on a
        # system point to keep it to the shared prefix.
        if not any(isinstance(point, dict) and point.get("role") == "system" for point in points or []):
            return False
        if not self._is_claude_model(model):
            return False
        if prompt_tokens is not None:
            try:
                min_tokens = litellm.get_model_info(model).get("prompt_cache_min_tokens")
            except Exception:
                return True
            if isinstance(min_tokens, int) and not isinstance(min_tokens, bool) and min_tokens > 0:
                if prompt_tokens < min_tokens:
                    return False
        return True

    @staticmethod
    def _resolve_cache_control_injection_points():
        """Read and validate LITELLM.CACHE_CONTROL_INJECTION_POINTS for Anthropic prompt caching
        via LiteLLM (https://docs.litellm.ai/docs/tutorials/prompt_caching).

        Accepts a native TOML array in the [litellm] section of configuration.toml / .pr_agent.toml,
        e.g. ``cache_control_injection_points = [{location = "message", role = "system"}]``; a
        JSON-string form is also accepted so the value can be supplied via an environment-variable
        override. Returns the parsed list, or None when unset/disabled. Raises ValueError on a
        malformed value so the caller can surface it as a configuration error rather than retrying it.
        """
        cache_control_injection_points = get_settings().get("LITELLM.CACHE_CONTROL_INJECTION_POINTS", None)
        # Only genuinely unset/disabled values short-circuit. Other falsy-but-malformed values
        # (e.g. 0, False, {}) fall through to type validation below and raise ValueError.
        if cache_control_injection_points in (None, "", []):
            return None
        if isinstance(cache_control_injection_points, str):
            try:
                cache_control_injection_points = json.loads(cache_control_injection_points)
            except json.JSONDecodeError as e:
                raise ValueError(f"LITELLM.CACHE_CONTROL_INJECTION_POINTS contains invalid JSON: {str(e)}") from e
        if not isinstance(cache_control_injection_points, list):
            raise ValueError("LITELLM.CACHE_CONTROL_INJECTION_POINTS must be a JSON/TOML array")
        return cache_control_injection_points

    @staticmethod
    def _resolve_bedrock_guardrail_config():
        """Build the Bedrock Converse ``guardrailConfig`` from the [bedrock] settings.

        Returns None when no guardrail is configured. Raises ValueError on an incomplete or invalid
        configuration so it surfaces as a config error instead of being retried.
        """
        identifier = str(get_settings().get("BEDROCK.GUARDRAIL_IDENTIFIER", "") or "").strip()
        version = str(get_settings().get("BEDROCK.GUARDRAIL_VERSION", "") or "").strip()
        trace = str(get_settings().get("BEDROCK.GUARDRAIL_TRACE", "") or "disabled").strip().lower()
        if not identifier and not version:
            return None
        if not identifier or not version:
            raise ValueError("BEDROCK.GUARDRAIL_IDENTIFIER and BEDROCK.GUARDRAIL_VERSION must be set together")
        if trace not in ("enabled", "enabled_full", "disabled"):
            raise ValueError("BEDROCK.GUARDRAIL_TRACE must be one of: enabled, enabled_full, disabled")
        return {"guardrailIdentifier": identifier, "guardrailVersion": version, "trace": trace}

    @staticmethod
    def _check_bedrock_guardrail_route(guardrail_config, model: str, request_provider: str | None) -> None:
        """Fail closed for Bedrock routes that would silently drop the guardrail."""
        if not guardrail_config:
            return
        # Unprefixed Bedrock models fall back to LiteLLM's version-dependent route inference (e.g. InvokeModel).
        if request_provider == "bedrock_mantle" or (
            request_provider == "bedrock" and not model.removeprefix("bedrock/").startswith("converse/")
        ):
            raise ValueError("Bedrock guardrails require the Converse route; use a 'bedrock/converse/' model")

    def _split_system_prompt_for_skills_cache(self, messages: list[dict], model: str, injection_points) -> None:
        """Add a cache breakpoint at the end of the shared skills prefix (#4007).

        The review commands open their system prompts with an identical skills block, so marking
        that block lets Anthropic read one cache entry across /review, /describe and /improve
        instead of writing one per command. The command-specific remainder keeps its own breakpoint
        rather than losing it, so a command that repeats still reads its whole system prompt; the
        price is a second breakpoint slot of the four Anthropic allows, not a smaller cache.
        Only applies to Anthropic Claude models when a configured injection point targets the
        system message and the rendered prefix matches; every other request keeps the plain
        system string. Splitting at the prefix is safe because the two text blocks concatenate
        back to the original content.
        """
        if not injection_points or not self._is_claude_model(model):
            return
        system_point = next(
            (point for point in injection_points if isinstance(point, dict) and point.get("role") == "system"),
            None,
        )
        if system_point is None:
            return
        system_index = next(
            (index for index, message in enumerate(messages) if message.get("role") == "system"),
            None,
        )
        if system_index is None:
            return
        content = messages[system_index].get("content")
        if not isinstance(content, str):
            return
        prefix = render_skills_prefix(skills_context=get_skills_context())
        if not prefix or not content.startswith(prefix):
            return
        control = system_point.get("control") or {"type": "ephemeral"}
        messages[system_index]["content"] = [
            {"type": "text", "text": prefix, "cache_control": control},
            {"type": "text", "text": content[len(prefix):], "cache_control": control},
        ]

    @staticmethod
    def _warn_prompt_cache_conditions(
        model: str, system: str, user: str, injection_points, request_provider: str | None = None
    ) -> None:
        """Warn once per process when an enabled prompt-cache config cannot take effect.

        LiteLLM skips Anthropic prompt caching silently when the model does not support it or
        the cached prefix stays below the model's ``prompt_cache_min_tokens``. Both conditions
        are knowable before the call, so surface them instead of leaving the operator blind.
        Best effort: a metadata gap or estimate failure skips the check, never fails the call.
        """
        if not isinstance(model, str) or not model:
            return
        is_claude_named = "claude" in model.lower()
        is_anthropic_provider = request_provider in _ANTHROPIC_CACHE_REQUEST_PROVIDERS
        if not is_claude_named and not is_anthropic_provider:
            # cache_control_injection_points is an Anthropic-only kwarg; a config pointing at
            # another provider (or a model identifier that cannot resolve as Anthropic) will
            # never attach, so warn instead of silently dropping it in a debug line.
            _log_anthropic_cache_warning(
                model, "the request does not route to an Anthropic Claude model"
            )
            return
        try:
            supports = litellm.utils.supports_prompt_caching(model)
        except Exception:
            return
        if supports is False and is_claude_named:
            # Conclusive only for a model identifier we recognize; a provider-aliased model
            # (e.g. anthropic/my-deployment) may simply be absent from litellm's cost map.
            _log_anthropic_cache_warning(model, "the model does not support prompt caching")
            return
        try:
            min_tokens = litellm.get_model_info(model).get("prompt_cache_min_tokens")
        except Exception:
            return
        if not isinstance(min_tokens, int) or isinstance(min_tokens, bool) or min_tokens <= 0:
            return
        cached_tokens = LiteLLMAIHandler._estimate_cached_prefix_tokens(system, user, injection_points)
        if 0 < cached_tokens < min_tokens:
            _log_anthropic_cache_warning(
                model,
                f"the cached prefix is below the model's {min_tokens} token minimum",
            )

    @staticmethod
    def _estimate_cached_prefix_tokens(system: str, user: str, injection_points) -> int:
        """Estimate the tokens in the prompt segment the injection points will cache.

        A cache_control breakpoint caches everything from the start of the prompt up to the
        targeted message, so the estimate counts the targeted messages plus every message
        before them (system, then user in this handler's call shape). Returns 0 when none of
        the points targets a supported role or the estimate cannot be produced, which skips
        the below-minimum check entirely.
        """
        targets_user = any(
            isinstance(point, dict) and point.get("role") == "user" for point in injection_points
        )
        if not any(isinstance(point, dict) and point.get("role") in ("system", "user")
                   for point in injection_points):
            return 0
        try:
            from pr_agent.algo.token_handler import TokenEncoder

            encoder = TokenEncoder.get_token_encoder("anthropic/claude")
            system_tokens = len(encoder.encode(system or "", disallowed_special=()))
            user_tokens = len(encoder.encode(user or "", disallowed_special=())) if targets_user else 0
        except Exception:
            system_tokens = len(system or "") // 4
            user_tokens = len(user or "") // 4
        cached_tokens = system_tokens + (user_tokens if targets_user else 0)
        cached_framing = _CACHE_MESSAGE_FRAMING_ALLOWANCE * (2 if targets_user else 1) + _CACHE_REPLY_FRAMING_ALLOWANCE
        return cached_tokens + cached_framing

    @staticmethod
    async def _image_url_error(img_path: str) -> str | None:
        """Return an error message when the image URL is unsafe or unreachable, else None.

        The probe is https-only and follows at most MAX_SAFE_REDIRECTS redirects, validating
        every hop against the SSRF guard, so a comment cannot aim PR-Agent at an internal
        address or a long redirect chain.
        """

        async def _status(response, _url):
            return response.status

        try:
            timeout = aiohttp.ClientTimeout(total=_IMAGE_HEAD_TIMEOUT_SECONDS)
            async with (
                asyncio.timeout(_IMAGE_HEAD_TIMEOUT_SECONDS),
                aiohttp.ClientSession(timeout=timeout, trust_env=True) as session,
            ):
                status = await with_safe_redirects(session, img_path, _status, method="HEAD")
        except Exception as e:
            get_logger().error(f"Error fetching image: {img_path}", e)
            return f"Error fetching image: {img_path}"
        if status is None:
            get_logger().error(f"Blocked unsafe or over-redirecting image URL: {img_path}")
            return _IMAGE_NOT_ALIVE_MESSAGE
        if status == 404:
            return _IMAGE_NOT_ALIVE_MESSAGE
        return None

    async def chat_completion(self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str = None):
        configured_deployment_id = self.deployment_id
        return await self._chat_completion_with_retry(
            model,
            system,
            user,
            temperature,
            img_path,
            configured_deployment_id=configured_deployment_id,
        )

    @retry(
        retry=retry_if_exception(_should_retry_same_model),
        stop=_stop_same_model_retries,
        wait=_same_model_retry_wait,
        reraise=True,  # surface the provider's error; RetryError hides the reason
    )
    async def _chat_completion_with_retry(
        self,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.2,
        img_path: str = None,
        *,
        configured_deployment_id: str | None,
    ):
        # This LiteLLM setting must cover PR-Agent's own diagnostics as well as
        # LiteLLM callbacks; otherwise DEBUG logs still contain the full diff.
        hide_message_logs = _message_logging_disabled(get_settings())
        # Validate config-derived kwargs before the try/except below, so a malformed value raises a
        # ValueError config error instead of being wrapped as openai.APIError and retried.
        cache_control_injection_points = self._resolve_cache_control_injection_points()
        bedrock_guardrail_config = self._resolve_bedrock_guardrail_config()
        custom_llm_provider = self._custom_llm_provider
        user_model = model
        routed_model = self._route_model_for_request(user_model, custom_llm_provider, configured_deployment_id)
        completion_model = self._normalize_gpt5_model_for_request(routed_model, user_model, custom_llm_provider)
        request_provider = self._resolve_configured_request_provider(routed_model, custom_llm_provider)
        self._check_bedrock_guardrail_route(bedrock_guardrail_config, completion_model, request_provider)
        deployment_id = self._request_deployment_id(routed_model, request_provider, configured_deployment_id)
        if img_path:
            # Finish external image I/O before validating mutable credential fallbacks.
            image_error = await self._image_url_error(img_path)
            if image_error is not None:
                get_logger().error(image_error)
                return image_error, "error"

        _aws_imds = self._should_use_aws_imds(request_provider)
        stream_cleanup = [] if _aws_imds else None
        fallback_kwargs = None
        async with self._snapshot_aws_request_credentials(_aws_imds, stream_cleanup=stream_cleanup) as (
            aws_request_credentials,
            aws_can_fallback,
        ):
            # Resolve credentials before the retry-wrapped inference block. In
            # particular, Azure AD refresh failures are authentication errors and
            # should not be converted to retryable OpenAI API errors below.
            provider_request_params = await self._get_provider_request_params_async(
                routed_model,
                provider=request_provider,
                transport_provider=custom_llm_provider or None,
                transport_model=deployment_id or completion_model,
                aws_request_credentials=aws_request_credentials,
            )
            try:
                resp, finish_reason = None, None
                # Azure mode rewrites only OpenAI models. Explicit non-OpenAI provider
                # prefixes must remain intact in multi-provider configurations.
                model = completion_model
                openrouter_model = self._canonical_openrouter_model(model, request_provider)
                family_model = openrouter_model.rsplit(":", 1)[0] if openrouter_model else model
                capability_model = (
                    family_model
                    if openrouter_model and openrouter_model.endswith((":nitro", ":floor"))
                    else openrouter_model or model
                )
                normalized_system, user = self.normalize_request_prompts(model, system, user)
                if normalized_system != system:
                    get_logger().warning(
                        "Empty system prompt for claude model. Adding a newline character to prevent OpenAI API error.")
                system = normalized_system
                messages = self.build_request_messages(
                    model,
                    system,
                    user,
                    image_path=img_path,
                )
                self._split_system_prompt_for_skills_cache(messages, model, cache_control_injection_points)

                thinking_kwargs_gpt5 = None
                openrouter_reasoning_effort = None
                # Detect GPT-5 family regardless of provider prefix(es) on the model name.
                # Users sometimes put a provider prefix in config (e.g. "openai/gpt-5.1-codex-max"),
                # and Azure mode auto-prepends "azure/", which together can produce stacked prefixes
                # like "azure/openai/gpt-5...". Without normalization the GPT-5 path is skipped and
                # litellm rejects the request with UnsupportedParamsError for temperature=0.2.
                gpt6_model = self._gpt6_model_name(family_model.removeprefix("openrouter/"))
                preserved_gpt6_alias = (
                    bool(openrouter_model) and family_model.endswith("_thinking")
                    and gpt6_model in GPT6_PROVIDER_BRIDGE_MODELS
                )
                bridge_model = gpt6_model or family_model.rsplit("/", 1)[-1].removesuffix("_thinking")
                terra_gateway_route = self._is_custom_terra_gateway(family_model, custom_llm_provider)
                non_native_gpt6_model = (
                    (request_provider not in ("openai", "azure", "azure_ai", "openrouter")
                     or custom_llm_provider in ("azure_text", "text-completion-openai")
                     or family_model.startswith(("azure_text/", "text-completion-openai/"))
                     or terra_gateway_route)
                    and bridge_model in GPT6_PROVIDER_BRIDGE_MODELS
                )
                if non_native_gpt6_model or preserved_gpt6_alias:
                    gpt6_model = None
                is_gpt6_model = gpt6_model is not None
                is_gpt5_model = self._is_gpt5_model(family_model)
                if is_gpt5_model or is_gpt6_model:
                    # Use configured reasoning_effort or default to MEDIUM.
                    effort = self._validate_reasoning_effort(self._default_reasoning_effort)
                    lookup_model = _strip_openai_azure_prefixes(
                        family_model.removeprefix("openrouter/")
                    ).removesuffix("_thinking")

                    if is_gpt6_model and (
                        effort == ReasoningEffort.MINIMAL.value
                        or (gpt6_model in GPT6_MODELS_WITHOUT_NONE_EFFORT and effort == ReasoningEffort.NONE.value)
                    ):
                        get_logger().info(
                            f"{gpt6_model} does not support reasoning_effort='{effort}'; using 'low'"
                        )
                        effort = ReasoningEffort.LOW.value
                    elif gpt6_model in GPT6_PROVIDER_BRIDGE_MODELS and request_provider in ("azure", "azure_ai") and (
                        effort == ReasoningEffort.MAX.value
                    ):
                        get_logger().info(f"{gpt6_model} on Azure Chat Completions uses 'xhigh' instead of 'max'")
                        effort = ReasoningEffort.XHIGH.value
                    elif not is_gpt6_model and effort == ReasoningEffort.MAX.value:
                        # 'max' is this project's own alias for "the most reasoning available",
                        # already translated on the Grok and OpenRouter paths. GPT-5.2 and later
                        # name that level 'xhigh'; litellm reports supports_xhigh_reasoning_effort
                        # false for gpt-5 and gpt-5.1, so those are clamped to 'high' instead.
                        # Supported GPT-6 models accept 'max' natively and are handled above.
                        try:
                            supports_xhigh = litellm.get_model_info(lookup_model).get(
                                "supports_xhigh_reasoning_effort"
                            )
                        except Exception:
                            # An unknown model is not evidence that 'xhigh' is unsupported; keep it.
                            get_logger().debug(
                                f"litellm.get_model_info could not resolve model '{lookup_model}'"
                            )
                            supports_xhigh = None
                        if supports_xhigh is False:
                            effort = ReasoningEffort.HIGH.value
                            get_logger().info(
                                f"{lookup_model} does not support reasoning_effort='xhigh'; "
                                "using 'high' for reasoning_effort='max'"
                            )
                        else:
                            effort = ReasoningEffort.XHIGH.value
                            get_logger().info(
                                "GPT-5 models name their top reasoning level 'xhigh'; "
                                "using 'xhigh' for reasoning_effort='max'"
                            )
                    elif not is_gpt6_model and effort == ReasoningEffort.MINIMAL.value:
                        # From LiteLLM 1.102.0 the bundled model map marks 'minimal' unsupported
                        # for gpt-5.1, gpt-5.2, gpt-5.4 and newer base models (bare gpt-5 still
                        # takes it), and litellm raises UnsupportedParamsError for that value. Clamp
                        # to 'low' only when the metadata says so; unknown models keep 'minimal'.
                        # GPT-6 Astra is clamped to 'low' in the first branch.
                        try:
                            supports_minimal = litellm.get_model_info(lookup_model).get(
                                "supports_minimal_reasoning_effort"
                            )
                        except Exception:
                            get_logger().debug(
                                f"litellm.get_model_info could not resolve model '{lookup_model}'"
                            )
                            supports_minimal = None
                        if supports_minimal is False:
                            effort = ReasoningEffort.LOW.value
                            get_logger().info(
                                f"{lookup_model} does not support reasoning_effort='minimal'; "
                                "using 'low'"
                            )

                    if openrouter_model:
                        openrouter_reasoning_effort = effort
                    elif (
                        (gpt6_model in GPT6_XHIGH_EXTRA_BODY_MODELS and effort == ReasoningEffort.XHIGH.value)
                        or (gpt6_model in GPT6_PROVIDER_BRIDGE_MODELS
                            and request_provider in ("azure", "azure_ai")
                            and effort == ReasoningEffort.NONE.value)
                    ):
                        # LiteLLM's bundled fallback map lacks these models and rejects xhigh/azure-none.
                        thinking_kwargs_gpt5 = {"extra_body": {"reasoning_effort": effort}}
                    else:
                        thinking_kwargs_gpt5 = {
                            "reasoning_effort": effort,
                            "allowed_openai_params": ["reasoning_effort"],
                        }
                    model_family = "GPT-6" if is_gpt6_model else "GPT-5"
                    get_logger().info(f"Using reasoning_effort='{effort}' for {model_family} model")
                # Currently, some models do not support a separate system and user prompts
                if self._uses_user_message_only(model) or self._custom_reasoning_model():
                    user = f"{system}\n\n\n{user}"
                    system = ""
                    get_logger().info(f"Using model {model}, combining system and user prompts")

                # Build request kwargs after normalizing the model and messages so credentials and
                # endpoints can be selected for the provider that will actually receive this call.
                kwargs = {
                    "model": model,
                    "messages": messages,
                    "timeout": get_settings().config.ai_timeout,
                }
                if deployment_id:
                    kwargs["deployment_id"] = deployment_id
                kwargs.update(provider_request_params)

                # The completion client's own retries (LiteLLM's and the OpenAI SDK's) would multiply
                # this handler's attempts, so they are always off; config.num_retries applies here.
                kwargs["num_retries"] = 0
                kwargs["max_retries"] = 0

                # Add temperature only if the model supports it. Support comes from
                # litellm's parameter metadata (probed over suffix forms, mirroring the
                # reasoning_effort gate) and config.no_temperature_models as the operator
                # override for endpoints litellm does not know or providers that reject
                # temperature despite the metadata. Adaptive-thinking Claude models
                # (Opus 4.7/4.8, Opus/Sonnet/Fable 5.x and Haiku 5.5) never receive it, matching the
                # sampling-parameter removal of _configure_claude_adaptive_thinking.
                # OpenRouter :nitro/:floor routing shortcuts are ignored for temperature
                # capability checks; model retains the routed id for the actual request.
                # The probe receives the api-key-guard-resolved provider so it skips the
                # probe's own bare-model resolution; the api key snapshot itself is
                # untouched (see the guard tests).
                if (
                    not self._custom_reasoning_model()
                    and not any(
                        candidate == no_temp_model or candidate.endswith("/" + no_temp_model)
                        for candidate in (model, capability_model)
                        for no_temp_model in self.no_temperature_models
                    )
                    and not self._model_uses_adaptive_thinking(model)
                    and self._litellm_supports_temperature(
                        capability_model,
                        request_provider or custom_llm_provider or None,
                    )
                ):
                    # get_logger().info(f"Adding temperature with value {temperature} to model {model}.")
                    kwargs["temperature"] = temperature

                if thinking_kwargs_gpt5:
                    kwargs.update(thinking_kwargs_gpt5)
                if is_gpt5_model or is_gpt6_model:
                    kwargs.pop('temperature', None)

                reasoning_model = openrouter_model if preserved_gpt6_alias else family_model
                # Add reasoning_effort if the model supports it. Support comes from
                # litellm's bundled model metadata (probed over suffix forms so bare,
                # provider-prefixed, and OpenRouter :nitro/:floor variants all resolve),
                # the GROK_REASONING_EFFORT_LEVELS registry (source of truth for the Grok
                # ids, which older bundled maps do not all list), and
                # config.additional_reasoning_effort_models as the operator escape hatch
                # for endpoints litellm does not know. Claude models are excluded because
                # their reasoning is driven by the dedicated
                # enable_claude_extended/adaptive_thinking settings. Skip supported GPT-5/GPT-6
                # models here so a config-registered model cannot overwrite the
                # reasoning_effort normalization of its dedicated branch.
                reasoning_aliases = (
                    (reasoning_model, reasoning_model.removesuffix("_thinking"))
                    if non_native_gpt6_model and not preserved_gpt6_alias else (reasoning_model,)
                )
                terra_reasoning_support = None
                if non_native_gpt6_model and bridge_model == "gpt-6.1-terra":
                    legacy_completion_route = (
                        request_provider in ("azure_text", "text-completion-openai")
                        or custom_llm_provider in ("azure_text", "text-completion-openai")
                        or (not custom_llm_provider and family_model.startswith((
                            "azure_text/", "text-completion-openai/",
                        )))
                    )
                    if legacy_completion_route:
                        terra_reasoning_support = False
                    else:
                        routed_alias = (reasoning_model.rsplit(":", 1)[0]
                                        if reasoning_model.endswith(GPT6_OPENROUTER_ROUTING_SUFFIXES)
                                        else reasoning_model)
                        alias_provider = custom_llm_provider or request_provider
                        provider_alias = (
                            routed_alias if not alias_provider or routed_alias.startswith(f"{alias_provider}/")
                            else f"{alias_provider}/{routed_alias}"
                        )
                        aliases = (reasoning_model, routed_alias, provider_alias)
                        if alias_provider and not reasoning_model.startswith(f"{alias_provider}/"):
                            aliases = (provider_alias, *aliases)
                        terra_reasoning_support = False
                        for alias in dict.fromkeys(aliases):
                            # A gateway's capabilities cannot be inferred from native Terra metadata.
                            if alias in (
                                "gpt-6.1-terra", "openai/gpt-6.1-terra", "azure/gpt-6.1-terra",
                                "azure_ai/gpt-6.1-terra", "openrouter/gpt-6.1-terra",
                                "openrouter/openai/gpt-6.1-terra",
                            ):
                                continue
                            entry = litellm.model_cost.get(alias)
                            if isinstance(entry, dict) and "supports_reasoning" in entry:
                                terra_reasoning_support = entry["supports_reasoning"] is True
                                break
                if not (is_gpt5_model or is_gpt6_model) and (
                    self._grok_reasoning_levels_for(reasoning_model) is not None
                    or not (non_native_gpt6_model and bridge_model in GPT6_SOL_TIER_MODELS)
                    and (not preserved_gpt6_alias or terra_reasoning_support is True)
                    and not self._is_claude_family_model(reasoning_model)
                    and (
                        (
                            self._litellm_supports_reasoning(reasoning_model)
                            or self._sarvam_supports_reasoning(reasoning_model)
                            or (
                                bool(openrouter_model)
                                and self._openrouter_gemini_supports_reasoning(reasoning_model)
                            )
                        )
                        if terra_reasoning_support is None else terra_reasoning_support
                    )
                    or any(
                        candidate == m or candidate.endswith("/" + m)
                        for candidate in reasoning_aliases for m in self.additional_reasoning_effort_models
                    )
                ):
                    config_effort = self._default_reasoning_effort
                    reasoning_effort = self._resolve_reasoning_effort(openrouter_model or model, config_effort)

                    if openrouter_model:
                        # LiteLLM rejects top-level reasoning_effort for some OpenRouter
                        # model IDs it does not mark as reasoning-capable; defer to
                        # OpenRouter's unified reasoning object below.
                        openrouter_reasoning_effort = reasoning_effort
                    else:
                        get_logger().info(f"Adding reasoning_effort with value {reasoning_effort} to model {model}.")
                        kwargs["reasoning_effort"] = reasoning_effort
                        if non_native_gpt6_model and bridge_model == "gpt-6.1-terra":
                            kwargs.pop("temperature", None)
                        # Whitelist reasoning_effort through allowed_openai_params when
                        # LiteLLM omits it from the params it reports for unknown or
                        # OpenAI-compatible gateway-prefixed model IDs. Merge into any
                        # existing allowed_openai_params instead of overwriting it.
                        try:
                            supported_params = litellm.get_supported_openai_params(
                                model=model,
                                custom_llm_provider=custom_llm_provider or None,
                            ) or []
                        except Exception:
                            supported_params = []
                        if "reasoning_effort" not in supported_params:
                            allowed_params = kwargs.get("allowed_openai_params") or []
                            if "reasoning_effort" not in allowed_params:
                                kwargs["allowed_openai_params"] = [*allowed_params, "reasoning_effort"]

                # https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking
                adaptive_thinking_enabled = self._claude_thinking_controls["enable_claude_adaptive_thinking"]
                extended_thinking_enabled = self._claude_thinking_controls["enable_claude_extended_thinking"]
                claude_thinking_mode = self._claude_thinking_mode(model)
                if claude_thinking_mode == "adaptive":
                    kwargs = self._configure_claude_adaptive_thinking(model, kwargs)
                elif claude_thinking_mode == "extended":
                    kwargs = self._configure_claude_extended_thinking(model, kwargs)
                elif claude_thinking_mode == "unsupported_extended":
                    get_logger().warning(
                        f"Skipping extended thinking for {model}: adaptive-only models reject "
                        f"budget_tokens. Enable config.enable_claude_adaptive_thinking instead."
                    )
                elif adaptive_thinking_enabled or extended_thinking_enabled:
                    message = (
                        f"No thinking configuration applied for model {model}: adaptive thinking "
                        f"requires a recognized claude 5 model name in the id and extended "
                        f"thinking requires exact membership in claude_extended_thinking_models."
                    )
                    if "arn:aws:bedrock:" in model:
                        message += (
                            " For a Bedrock inference profile, add the ARN to "
                            "config.claude_adaptive_thinking_models_override."
                        )
                    get_logger().warning(message)

                # Optional output token limit; 0 = unset. Without max_tokens some
                # providers apply a low service-side default (Bedrock Converse: 4096,
                # which reasoning can fully consume, returning empty content).
                # setdefault keeps the extended-thinking limit authoritative.
                max_output_tokens = self._resolve_output_token_limit(model, openrouter_model)
                if max_output_tokens > 0:
                    output_limit_provider = (
                        custom_llm_provider
                        if custom_llm_provider in ("azure_text", "text-completion-openai")
                        else request_provider
                    )
                    kwargs.setdefault(
                        "max_tokens" if terra_gateway_route else self._output_token_limit_param(
                            capability_model, output_limit_provider
                        ), max_output_tokens
                    )

                if _as_bool_setting(
                    get_settings().litellm.get("enable_callbacks", False), setting_name="LITELLM.ENABLE_CALLBACKS"
                ):
                    kwargs = self.add_litellm_callbacks(kwargs)

                seed = self._configured_seed()
                if temperature > 0 and seed >= 0:
                    raise ValueError(f"Seed ({seed}) is not supported with temperature ({temperature}) > 0")
                elif seed >= 0:
                    get_logger().info(f"Using fixed seed of {seed}")
                    kwargs["seed"] = seed

                if self.repetition_penalty:
                    kwargs["repetition_penalty"] = self.repetition_penalty

                # Support for custom OpenAI body fields (e.g., Flex Processing)
                kwargs = _process_litellm_extra_body(kwargs)

                # Optional provider-side request attribution: when config.add_user_to_requests
                # is enabled, send the current command and PR URL in the OpenAI-compatible
                # "user" field, so provider logs and usage exports can be attributed to a
                # specific PR without timestamp correlation (OpenRouter shows it as
                # "external_user" and includes it in the activity export). Disabled by
                # default: it shares request-attribution data with the model provider.
                if _as_bool_setting(
                    get_settings().config.get("add_user_to_requests", False),
                    setting_name="CONFIG.ADD_USER_TO_REQUESTS",
                ):
                    request_user = self._get_request_user_field()
                    if request_user:
                        if openrouter_model:
                            # LiteLLM's OpenRouter transformation does not forward the
                            # standard "user" parameter; extra_body reaches the
                            # OpenAI-compatible request body verbatim.
                            user_extra_body = kwargs.get("extra_body") or {}
                            user_extra_body["user"] = request_user
                            kwargs["extra_body"] = user_extra_body
                        else:
                            user_param_provider = (
                                custom_llm_provider
                                or self._resolve_request_transport_provider(routed_model)
                                or request_provider
                                or None
                            )
                            user_param_model = (
                                model.removeprefix(f"{user_param_provider}/")
                                if user_param_provider and model.startswith(f"{user_param_provider}/")
                                else model
                            )
                            try:
                                supported_params = litellm.get_supported_openai_params(
                                    model=user_param_model,
                                    custom_llm_provider=user_param_provider,
                                ) or []
                            except Exception:
                                supported_params = []
                            if "user" in supported_params:
                                kwargs["user"] = request_user
                            else:
                                # Providers whose parameter mapping does not accept "user"
                                # (e.g. gemini, deepseek) would reject the request when
                                # litellm.drop_params is off: skip the field instead of
                                # breaking the call.
                                get_logger().debug(
                                    f"add_user_to_requests: user field unsupported for {model}, skipped")

                # Anthropic prompt caching via LiteLLM's cache_control_injection_points. The value
                # is validated before the try/except (see above) so a malformed config surfaces as
                # a ValueError instead of being retried. The kwarg is Anthropic-specific (Claude via
                # the Anthropic API, Bedrock or Vertex), so gate the forwarding on the model to
                # avoid passing an unsupported param to other providers when litellm.drop_params is
                # off. The pre-call warning runs for every configured model instead, so an operator
                # who misconfigures an aliased or non-Anthropic model gets a signal rather than a
                # silently skipped debug line. setdefault guards against overwriting a value already
                # merged into kwargs.
                if cache_control_injection_points:
                    if self._is_claude_model(model):
                        kwargs.setdefault("cache_control_injection_points", cache_control_injection_points)
                    self._warn_prompt_cache_conditions(
                        model, system, user, cache_control_injection_points, request_provider=request_provider
                    )

                # Classic `bedrock/` calls use model_id for Bedrock Runtime inference profiles.
                # Bedrock Mantle uses Projects, so `bedrock_mantle/` intentionally omits it.
                bedrock_model_id = self._bedrock_model_id_for(model)
                if bedrock_model_id and request_provider == "bedrock":
                    kwargs["model_id"] = bedrock_model_id
                    get_logger().info(f"Using Bedrock custom inference profile: {bedrock_model_id}")

                if bedrock_guardrail_config:
                    if request_provider == "bedrock":
                        kwargs["guardrailConfig"] = bedrock_guardrail_config
                    else:
                        get_logger().debug(
                            f"Bedrock guardrail configured but not applied: {model} is not a Bedrock model"
                        )

                # OpenRouter provider routing, reasoning control and output cap.
                # Registered reasoning models inherit config.reasoning_effort when
                # no OpenRouter-specific effort or token budget is configured.
                if openrouter_model:
                    kwargs = self._apply_openrouter_request_controls(
                        openrouter_model,
                        kwargs,
                        openrouter_reasoning_effort,
                    )

                if not hide_message_logs:
                    get_logger().debug("Prompts", artifact={"system": system, "user": user})

                    if get_verbosity_level() >= 2:
                        get_logger().info(f"\nSystem prompt:\n{system}")
                        get_logger().info(f"\nUser prompt:\n{user}")

                # Optional fixed provider override, so a raw hosted model id reaches the
                # provider unchanged instead of being rewritten by LiteLLM's prefix inference.
                if custom_llm_provider:
                    kwargs["custom_llm_provider"] = custom_llm_provider

                # Get completion with automatic streaming detection
                resp, finish_reason, response_obj = await self._get_completion(
                    _stream_cleanup=stream_cleanup, **kwargs,
                )

            except openai.RateLimitError as e:
                get_logger().error(f"Rate limit error during LLM inference: {e}")
                raise
            except openai.APIError as e:
                if aws_can_fallback and isinstance(
                    e, (openai.AuthenticationError, openai.PermissionDeniedError),
                ):
                    if not self._aws_imds_fell_back:
                        self._activate_static_aws_fallback()
                        get_logger().warning(f"{AWS_PROVIDER_CALL_FALLBACK_MESSAGE}: {type(e).__name__}")
                    fallback_credentials = dict(self._aws_active_creds)
                    request_region = kwargs.get("aws_region_name")
                    for key in AWS_REQUEST_CREDENTIAL_KEYS:
                        kwargs.pop(key, None)
                    kwargs.update(fallback_credentials)
                    if request_region and (
                        request_provider == "bedrock_mantle"
                        or (request_provider == "bedrock" and _get_bedrock_model_region(
                            kwargs["model"], kwargs.get("model_id"),
                        ))
                    ):
                        kwargs["aws_region_name"] = request_region
                    fallback_kwargs = kwargs
                else:
                    get_logger().warning(f"Error during LLM inference: {e}")
                    raise
            except Exception as e:
                get_logger().warning(f"Unknown error during LLM inference: {e}")
                raise openai.APIError(
                    str(e),
                    request=httpx.Request("POST", model),
                    body=None,
                ) from e

        if fallback_kwargs is not None:
            fallback_stream_cleanup = []
            async with self._snapshot_aws_request_credentials(
                _aws_imds, stream_cleanup=fallback_stream_cleanup,
            ):
                resp, finish_reason, response_obj = await self._get_completion(
                    _stream_cleanup=fallback_stream_cleanup, **fallback_kwargs,
                )

        # Bedrock returns a successful response whose content is the guardrail's block message.
        if bedrock_guardrail_config and request_provider == "bedrock" and finish_reason == "content_filter":
            raise ValueError(
                f"Bedrock guardrail {bedrock_guardrail_config['guardrailIdentifier']} "
                f"(version {bedrock_guardrail_config['guardrailVersion']}) blocked the {user_model} request"
            )

        # Post-response bookkeeping happens outside the Bedrock IMDS lock above: it
        # touches no os.environ credentials, and in IMDS mode the lock serializes
        # every concurrent call, so holding it through logging and cost pricing
        # would make each waiting coroutine pay for them serially.
        if not hide_message_logs:
            get_logger().debug(f"\nAI response:\n{resp}")

            # Log the full response only when diagnostic message logging is enabled.
            response_log = self.prepare_logs(response_obj, system, user, resp, finish_reason)
            get_logger().debug("Full_response", artifact=response_log)

            # for CLI debugging
            if get_verbosity_level() >= 2:
                get_logger().info(f"\nAI response:\n{resp}")
        elif (
            context.exists()
            and context.get("_pr_agent_cli_invocation", False)
            and get_verbosity_level() >= 2
            and not _as_bool_setting(
                get_settings().config.get("publish_output", True), default=True,
                setting_name="CONFIG.PUBLISH_OUTPUT",
            )
        ):
            # Keep trusted local CLI output separate from diagnostic logging sinks.
            print(f"\nAI response:\n{resp}")

        self._record_completion_metadata(response_obj, model=model, display_model=user_model)

        return resp, finish_reason

    async def probe_completion(self, model: str, *, max_tokens: int = 10, timeout: int = 10, _completion=None) -> None:
        """Preserve the single-call health probe using request-local credentials."""
        bedrock_guardrail_config = self._resolve_bedrock_guardrail_config()
        custom_llm_provider = self._custom_llm_provider
        configured_deployment_id = self.deployment_id
        routed_model = self._route_model_for_request(model, custom_llm_provider, configured_deployment_id)
        request_provider = self._resolve_configured_request_provider(routed_model, custom_llm_provider)
        self._check_bedrock_guardrail_route(bedrock_guardrail_config, routed_model, request_provider)
        deployment_id = self._request_deployment_id(routed_model, request_provider, configured_deployment_id)
        use_aws_imds = self._should_use_aws_imds(request_provider)
        stream_cleanup = [] if use_aws_imds else None
        async with self._snapshot_aws_request_credentials(
            use_aws_imds, stream_cleanup=stream_cleanup,
        ) as (
            aws_request_credentials,
            _,
        ):
            completion_model = self._normalize_gpt5_model_for_request(
                routed_model, model, custom_llm_provider
            )
            capability_model = self._canonical_openrouter_model(completion_model, request_provider) or completion_model
            if request_provider == "openrouter" and capability_model.endswith((":nitro", ":floor")):
                capability_model = capability_model.rsplit(":", 1)[0]
            output_limit_param = (
                "max_tokens" if self._is_custom_terra_gateway(capability_model, custom_llm_provider)
                else self._output_token_limit_param(
                    capability_model,
                    custom_llm_provider
                    if custom_llm_provider in ("azure_text", "text-completion-openai")
                    else request_provider,
                )
            )
            kwargs = {
                "model": completion_model,
                "messages": [{"role": "system", "content": "Say ping"}],
                output_limit_param: max_tokens,
                "timeout": timeout,
            }
            if deployment_id:
                kwargs["deployment_id"] = deployment_id
            kwargs.update(await self._get_provider_request_params_async(
                routed_model,
                provider=request_provider,
                transport_provider=custom_llm_provider or None,
                transport_model=deployment_id or kwargs["model"],
                aws_request_credentials=aws_request_credentials,
            ))
            if custom_llm_provider:
                kwargs["custom_llm_provider"] = custom_llm_provider
            probe_model_id = self._bedrock_model_id_for(model)
            if probe_model_id and request_provider == "bedrock":
                kwargs["model_id"] = probe_model_id
            if bedrock_guardrail_config and request_provider == "bedrock":
                kwargs["guardrailConfig"] = bedrock_guardrail_config
            streaming = self._requires_streaming(kwargs["model"]) or self._force_streaming_for_request(
                custom_llm_provider, kwargs.get("api_base")
            )
            if streaming:
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}
            kwargs["model"] = normalize_litellm_model(kwargs["model"], custom_llm_provider)
            response = await self._acompletion(_completion=_completion, **kwargs)
            if streaming or hasattr(response, "__aiter__"):
                try:
                    async for _ in response:
                        pass
                finally:
                    if stream_cleanup is None:
                        await _close_stream(response)
                    else:
                        stream_cleanup.append(response)

    async def _get_completion(self, *, _stream_cleanup=None, **kwargs):
        """
        Wrapper that automatically handles streaming for required models.
        """
        model = kwargs["model"]
        custom_llm_provider = str(kwargs.get("custom_llm_provider") or "").strip().lower()
        # Double the prefix so LiteLLM strips its provider prefix but preserves
        # OpenRouter's native router ID; leave other explicit providers unchanged.
        kwargs["model"] = normalize_litellm_model(model, custom_llm_provider)
        force_streaming = self._force_streaming_for_request(custom_llm_provider, kwargs.get("api_base"))

        # Some OpenAI-compatible endpoints can return an empty-string
        # finish_reason on non-streaming responses, which LiteLLM rejects during
        # response normalization. Streaming avoids that conversion path.
        if self._requires_streaming(model) or force_streaming:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
            if force_streaming and not self._requires_streaming(model):
                get_logger().info(
                    f"Using streaming mode for model {model} "
                    "due to OpenAI-compatible endpoint compatibility"
                )
            else:
                get_logger().info(f"Using streaming mode for model {model}")
            response = await self._acompletion(**kwargs)
            if _stream_cleanup is None:
                return await _handle_streaming_response(response, model=model)
            return await _handle_streaming_response(response, model=model, stream_cleanup=_stream_cleanup)
        else:
            response = await self._acompletion(**kwargs)
            if response is None or len(response["choices"]) == 0:
                raise openai.APIError(
                    f"No choices in model response from {model}",
                    request=httpx.Request("POST", model),
                    body=None,
                )
            content = response["choices"][0]['message']['content']
            finish_reason = response["choices"][0]["finish_reason"]
            if not content or (isinstance(content, str) and content.isspace()):
                get_logger().warning(
                    f"Empty content in model response, finish_reason: {finish_reason}")
                error_message = f"Empty content in model response (finish_reason: {finish_reason})"
                error_request = httpx.Request("POST", model)
                if finish_reason == "length":
                    raise EmptyTruncatedResponseError(
                        error_message,
                        request=error_request,
                        body=None,
                    )
                raise openai.APIError(
                    error_message,
                    request=error_request,
                    body=None,
                )
            return content, finish_reason, response

    async def _acompletion(
        self, _completion=None, _azure_oidc_guard=False, _azure_ad_guard=False, _raw_api_key_guard=False, **kwargs,
    ):
        """Call LiteLLM with any provider compatibility context scoped to this task."""
        _completion = _completion or acompletion
        # Every completion, including health probes and doctor pings, passes here.
        self._add_request_session_id(kwargs)
        if getattr(self, "_drop_params", None):
            kwargs.setdefault("drop_params", self._drop_params)
        custom_llm_provider = str(kwargs.get("custom_llm_provider") or "").strip().lower()
        provider = self._resolve_configured_request_provider(kwargs.get("model"), custom_llm_provider)
        transport = (
            custom_llm_provider
            or self._resolve_request_transport_provider(kwargs.get("model"))
            or provider
        )
        transport_model = kwargs.get("deployment_id") or kwargs.get("model")
        azure_ad_token = kwargs.get("azure_ad_token")
        oidc_selector = (
            azure_ad_token
            if isinstance(azure_ad_token, str) and azure_ad_token.startswith("oidc/")
            else None
        )
        companion_auth = (
            self._uses_captured_azure_companion_auth(provider)
            and not _is_cloudflare_gateway(kwargs.get("api_base"))
        )
        if provider == "azure_ai" and companion_auth:
            native_transport, native_model = _azure_ai_native_transport(transport, transport_model)
            if native_transport == "azure":
                # Keep Azure AI's captured credentials and public kwargs; only
                # select the bridge matching LiteLLM's downstream transport.
                provider = transport = native_transport
                transport_model = native_model
                _azure_ad_guard = _azure_ad_guard or _raw_api_key_guard
        ordinary_sdk_auth = (
            provider == "azure" and (azure_ad_token or companion_auth) and not oidc_selector
            and not _is_cloudflare_gateway(kwargs.get("api_base"))
            and _request_local_openai_headers(transport, model=transport_model) is not None
        )
        if provider == "azure" and azure_ad_token and kwargs.get("api_key") is not None:
            captured_key = self._captured_api_key("azure")
            model = kwargs.get("model", "")
            headers = dict(kwargs.get("headers") or {})
            guard_key = kwargs.get("api_key") == DUMMY_LITELLM_API_KEY and (self._azure_ad or not captured_key)
            cloudflare_key_branch = _is_cloudflare_gateway(kwargs.get("api_base"))
            if (
                (guard_key or cloudflare_key_branch)
                and (not oidc_selector or not _azure_oidc_guard or cloudflare_key_branch)
                and not (ordinary_sdk_auth and _azure_ad_guard)
                and (cloudflare_key_branch or (transport != "azure_text" and not model.startswith("azure_text/")))
                and not _uses_openai_responses_transport(transport_model, transport)
            ):
                for canonical in ("Authorization", "api-key"):
                    matches = [name for name in headers if name.lower() == canonical.lower()]
                    if matches:
                        value = headers[matches[-1]]
                        for name in matches:
                            del headers[name]
                        headers[canonical] = value
                if cloudflare_key_branch and (not guard_key or "api-key" in headers):
                    # Preserve the initial SDK alias/key choice, including its
                    # absent header; a later alias must not replace this identity.
                    sdk_token = self._azure_sdk_ad_token
                    headers.setdefault("Authorization", f"Bearer {sdk_token}" if sdk_token else openai.Omit())
                    headers.setdefault("api-key", openai.Omit() if sdk_token else kwargs["api_key"])
                elif guard_key:
                    # Azure v1 and Cloudflare can prefer the guard key over AD
                    # auth. Keep the guard, but choose auth through SDK headers.
                    if "Authorization" not in headers:
                        if azure_ad_token.startswith("oidc/"):
                            # Keep LiteLLM's pinned OIDC exchange/cache semantics;
                            # the selector must never become a Bearer credential.
                            azure_ad_token = await asyncio.to_thread(
                                _exchange_azure_oidc_token,
                                azure_ad_token,
                                dict(self._azure_oidc_environment),
                            )
                            kwargs["azure_ad_token"] = azure_ad_token
                        headers["Authorization"] = f"Bearer {azure_ad_token}"
                    headers.setdefault("api-key", openai.Omit())
                kwargs["headers"] = headers
        anthropic_token = None
        vertex_token = None
        vertex_active_token = None
        vertex_aws_token = None
        vertex_default_token = None
        databricks_token = None
        if provider == "vertex_ai":
            _install_vertex_executable_guard()
            adc_snapshot = self._vertex_gac_adc or self._vertex_default_adc
            if adc_snapshot is not None:
                _install_vertex_default_adc_bridge()
                kwargs.setdefault("vertex_credentials", adc_snapshot["cache_key"])
            vertex_credentials = kwargs.get("vertex_credentials")
            if adc_snapshot is not None and vertex_credentials == adc_snapshot["cache_key"]:
                vertex_credentials = adc_snapshot["info"]
            if isinstance(vertex_credentials, str):
                try:
                    vertex_credentials = json.loads(vertex_credentials)
                except (ValueError, TypeError):
                    vertex_credentials = None
            if isinstance(vertex_credentials, dict):
                source = vertex_credentials.get("credential_source")
                if (
                    vertex_credentials.get("type") == "external_account"
                    and isinstance(source, dict)
                    and "executable" in source
                ):
                    raise ValueError("Vertex executable credentials are incompatible with request isolation")
                _install_vertex_impersonated_credentials_bridge()
                if vertex_credentials.get("type") == "external_account":
                    _install_vertex_wif_project_bridge()
                vertex_token = _vertex_request_credentials.set(vertex_credentials)
            vertex_active_token = _vertex_request_active.set(True)
            vertex_aws_token = _vertex_request_aws_environment.set(self._vertex_aws_environment)
            vertex_default_token = _vertex_request_default_adc.set(adc_snapshot)
        if provider == "databricks":
            captured_key = self._captured_api_key("databricks")
            keyless = kwargs.get("api_key") == DUMMY_LITELLM_API_KEY and not captured_key
            if keyless:
                _install_databricks_keyless_bridge()
            databricks_token = _databricks_request_keyless.set(keyless)
        if provider == "anthropic":
            _install_anthropic_auth_token_bridge()
            captured_key = self._captured_api_key("anthropic")
            anthropic_token = _anthropic_request_auth_token.set({
                "auth_token": getattr(self, "_anthropic_auth_token", None),
                "generated_guard": kwargs.get("api_key") == DUMMY_LITELLM_API_KEY and not captured_key,
            })
        sdk_token = None
        if _request_local_openai_headers(transport, model=transport_model) is not None:
            if kwargs.get("client") is not None:
                raise ValueError("Externally supplied SDK clients cannot guarantee request header isolation")
            _install_sdk_header_bridge()
            explicit_headers = _merge_sdk_headers(kwargs.get("headers") or {}, kwargs.get("extra_headers") or {})
            _check_sdk_marker_collision(explicit_headers)
            sdk_token = _sdk_request_headers.set({
                **self._sdk_header_defaults,
                "provider": provider,
                "explicit_headers": explicit_headers,
            })
        oidc_context = None
        ad_responses_context = None
        raw_key_context = None
        raw_auth_context = None
        try:
            # A tokenless context must not match an unrelated nested None token.
            oidc_context = _azure_oidc_request.set(None)
            ad_responses_context = _azure_ad_responses_request.set(None)
            raw_key_provider = None
            if provider == "azure_ai" and companion_auth and _raw_api_key_guard:
                _install_raw_api_key_guard_override_bridge(transport)
                raw_key_provider = transport
            if _raw_api_key_guard and any(
                name.lower() == "authorization" for name in (kwargs.get("headers") or {})
            ):
                _install_raw_api_key_guard_bridge()
                _install_raw_api_key_guard_override_bridge(transport)
                raw_key_provider = transport
                snapshot = getattr(self, "_raw_guard_auth_snapshot", {})
                if (
                    kwargs.get("api_key") == DUMMY_LITELLM_API_KEY
                    and not snapshot.get("generic_key", True)
                    and JSONProviderRegistry.supports_responses_api(transport)
                    and _uses_openai_responses_transport(transport_model, transport)
                ):
                    headers = dict(kwargs["headers"])
                    authorization = [name for name in headers if name.lower() == "authorization"]
                    if len(authorization) == 1:
                        # Native JSON Responses merges explicit headers after
                        # creating its guard header, using case-sensitive keys.
                        headers["Authorization"] = headers.pop(authorization[0])
                        kwargs["headers"] = headers
            # A nested non-guard call must not inherit an outer guard's provenance.
            raw_key_context = _raw_api_key_guard_provider.set(raw_key_provider)
            raw_auth_context = _raw_api_key_guard_auth.set(
                getattr(self, "_raw_guard_auth_snapshot", None) if raw_key_provider else None
            )
            if (
                provider == "azure" and (azure_ad_token or companion_auth) and not oidc_selector
                and _uses_openai_responses_transport(transport_model, transport)
            ) or (provider == "azure_ai" and companion_auth):
                _install_azure_oidc_bridge()
                environment = dict(self._azure_oidc_environment)
                _azure_ad_responses_request.set({
                    "dispatch_token": azure_ad_token,
                    "generated_guard": _azure_ad_guard or (provider == "azure_ai" and _raw_api_key_guard),
                    "companion": companion_auth,
                    "environment": environment,
                    "auth_environment": {**environment, **self._azure_oidc_auth_environment},
                    "selector_hash": hashlib.sha256(azure_ad_token.encode()).hexdigest()
                    if isinstance(azure_ad_token, str) else None,
                    "identity_hash": hashlib.sha256(
                        json.dumps(
                            {**environment, **self._azure_oidc_auth_environment}, sort_keys=True
                        ).encode()
                    ).hexdigest(),
                })
            if provider == "azure" and (oidc_selector or ordinary_sdk_auth):
                _install_azure_oidc_bridge()
                environment = dict(self._azure_oidc_environment)
                if set(environment) != set(AZURE_OIDC_ENV_VARS):
                    raise RuntimeError("Azure OIDC exchange snapshot is incomplete")
                auth_environment = {**environment, **self._azure_oidc_auth_environment}
                # A missing selector scopes ordinary AD to SDK identity/cache
                # handling without entering the OIDC exchange or resolver.
                _azure_oidc_request.set({
                    "selector": oidc_selector,
                    "dispatch_token": azure_ad_token,
                    "generated_guard": _azure_oidc_guard or _azure_ad_guard,
                    "environment": environment,
                    "auth_environment": auth_environment,
                    "selector_hash": hashlib.sha256(azure_ad_token.encode()).hexdigest()
                    if isinstance(azure_ad_token, str) else None,
                    "identity_hash": hashlib.sha256(json.dumps(auth_environment, sort_keys=True).encode()).hexdigest(),
                })
            if provider != "bedrock_mantle":
                return await _completion(**kwargs)
            request_credentials = {
                key: kwargs[key]
                for key in BEDROCK_MANTLE_REQUEST_CONTEXT_KEYS
                if key in kwargs
            }
            guard_generic_api_key = kwargs.get("api_key") == DUMMY_LITELLM_API_KEY
            if not request_credentials and not guard_generic_api_key:
                return await _completion(**kwargs)
            if BedrockMantleAuthMixin is None:
                raise RuntimeError("The installed LiteLLM version does not provide the Bedrock Mantle signer bridge")
            # LiteLLM stores aws_* completion kwargs in litellm_params, while the
            # Bedrock Mantle signer only receives optional_params. Install the bridge
            # only when this provider is used, then scope credentials to this task.
            _install_bedrock_mantle_signer_bridge()
            credentials_token = _bedrock_mantle_request_credentials.set(request_credentials)
            block_bearer_token = _bedrock_mantle_block_bearer.set(guard_generic_api_key)
            try:
                return await _completion(**kwargs)
            finally:
                _bedrock_mantle_block_bearer.reset(block_bearer_token)
                _bedrock_mantle_request_credentials.reset(credentials_token)
        finally:
            if raw_auth_context is not None:
                _raw_api_key_guard_auth.reset(raw_auth_context)
            if raw_key_context is not None:
                _raw_api_key_guard_provider.reset(raw_key_context)
            if ad_responses_context is not None:
                _azure_ad_responses_request.reset(ad_responses_context)
            if oidc_context is not None:
                _azure_oidc_request.reset(oidc_context)
            if sdk_token is not None:
                _sdk_request_headers.reset(sdk_token)
            if databricks_token is not None:
                _databricks_request_keyless.reset(databricks_token)
            if vertex_default_token is not None:
                _vertex_request_default_adc.reset(vertex_default_token)
            if vertex_aws_token is not None:
                _vertex_request_aws_environment.reset(vertex_aws_token)
            if vertex_active_token is not None:
                _vertex_request_active.reset(vertex_active_token)
            if vertex_token is not None:
                _vertex_request_credentials.reset(vertex_token)
            if anthropic_token is not None:
                _anthropic_request_auth_token.reset(anthropic_token)
