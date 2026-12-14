"""Provider configuration paths and ordered environment aliases for model requests."""

import json
from collections.abc import Callable, Mapping

from pr_agent.algo.ai_handlers.base_ai_handler import api_version_text

# Lowest config.max_output_tokens honored; Bedrock Claude with thinking needs this much to answer.
MIN_MAX_OUTPUT_TOKENS = 4096
# The literal an API key must not be: LiteLLM's request-local guard against its process-wide key fallbacks.
DUMMY_LITELLM_API_KEY = "dummy_key"

PROVIDER_SETTING_ALIASES = {
    "aiohttp_openai": "openai",
    "anthropic_text": "anthropic",
    "azure_text": "azure",
    "ollama_chat": "ollama",
    "text-completion-inception": "inception",
    "text-completion-openai": "openai",
    "vertex_ai_beta": "vertex_ai",
}
# Keep chat-completion endpoint aliases in LiteLLM's precedence order.
# Native completion masks BASETEN_API_BASE, MISTRAL_API_BASE and ARK_API_BASE;
# VERTEX_API_BASE belongs to embedding, not chat. Do not promote them to explicit routing.
PROVIDER_API_BASE_ENV_VARS = {
    "a2a": ("A2A_API_BASE",),
    "ai21": ("AI21_API_BASE",),
    "ai21_chat": ("AI21_API_BASE",),
    "aiml": ("AIML_API_BASE",),
    "aleph_alpha": ("ALEPH_ALPHA_API_BASE",),
    "amazon_nova": ("AMAZON_NOVA_API_BASE",),
    "anthropic": ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"),
    "anyscale": ("ANYSCALE_API_BASE",),
    "azure_ai": ("AZURE_AI_API_BASE",),
    "bedrock_mantle": ("BEDROCK_MANTLE_API_BASE",),
    "cerebras": ("CEREBRAS_API_BASE",),
    "chatgpt": ("CHATGPT_API_BASE", "OPENAI_CHATGPT_API_BASE"),
    "cloudflare": ("CLOUDFLARE_API_BASE",),
    "codestral": ("CODESTRAL_API_BASE",),
    "text-completion-codestral": ("CODESTRAL_API_BASE",),
    "cohere": ("COHERE_API_BASE",),
    "cohere_chat": ("COHERE_API_BASE",),
    "cometapi": ("COMETAPI_API_BASE",),
    "dashscope": ("DASHSCOPE_API_BASE",),
    "databricks": ("DATABRICKS_API_BASE",),
    "datarobot": ("DATAROBOT_ENDPOINT",),
    "deepinfra": ("DEEPINFRA_API_BASE",),
    "deepseek": ("DEEPSEEK_API_BASE",),
    "docker_model_runner": ("DOCKER_MODEL_RUNNER_API_BASE",),
    "empower": ("EMPOWER_API_BASE",),
    "featherless_ai": ("FEATHERLESS_AI_API_BASE", "FEATHERLESS_API_BASE"),
    "fireworks_ai": ("FIREWORKS_API_BASE",),
    "friendliai": ("FRIENDLI_API_BASE",),
    "galadriel": ("GALADRIEL_API_BASE",),
    "gdc": ("GDC_API_BASE",),
    "gemini": ("GEMINI_API_BASE",),
    "github": ("GITHUB_API_BASE",),
    "github_copilot": ("GITHUB_COPILOT_API_BASE",),
    "gigachat": ("GIGACHAT_API_BASE",),
    "gradient_ai": ("GRADIENT_AI_AGENT_ENDPOINT",),
    "groq": ("GROQ_API_BASE",),
    "heroku": ("HEROKU_API_BASE",),
    "hosted_vllm": ("HOSTED_VLLM_API_BASE",),
    "huggingface": ("HF_API_BASE", "HUGGINGFACE_API_BASE"),
    "hyperbolic": ("HYPERBOLIC_API_BASE",),
    "inception": ("INCEPTION_API_BASE",),
    "lambda_ai": ("LAMBDA_API_BASE",),
    "langflow": ("LANGFLOW_API_BASE",),
    "langgraph": ("LANGGRAPH_API_BASE",),
    "lemonade": ("LEMONADE_API_BASE",),
    "litellm_proxy": ("LITELLM_PROXY_API_BASE",),
    "llamafile": ("LLAMAFILE_API_BASE",),
    "lm_studio": ("LM_STUDIO_API_BASE",),
    "manus": ("MANUS_API_BASE",),
    "maritalk": ("MARITALK_API_BASE",),
    "meta_llama": ("LLAMA_API_BASE",),
    "minimax": ("MINIMAX_API_BASE",),
    "mistral": ("MISTRAL_AZURE_API_BASE",),
    "modelscope": ("MODELSCOPE_API_BASE",),
    "moonshot": ("MOONSHOT_API_BASE",),
    "morph": ("MORPH_API_BASE",),
    "nebius": ("NEBIUS_API_BASE",),
    "novita": ("NOVITA_API_BASE",),
    "nscale": ("NSCALE_API_BASE",),
    "nvidia_nim": ("NVIDIA_NIM_API_BASE",),
    "nvidia_riva": ("NVIDIA_RIVA_API_BASE",),
    "nlp_cloud": ("NLP_CLOUD_API_BASE",),
    "ollama": ("OLLAMA_API_BASE",),
    "openai_like": ("OPENAI_LIKE_API_BASE",),
    "opencode_go": ("OPENCODE_GO_API_BASE",),
    "openrouter": ("OPENROUTER_API_BASE",),
    "ovhcloud": ("OVHCLOUD_API_BASE",),
    "perplexity": ("PERPLEXITY_API_BASE",),
    "predibase": ("PREDIBASE_API_BASE",),
    "ragflow": ("RAGFLOW_API_BASE",),
    "replicate": ("REPLICATE_API_BASE",),
    "sambanova": ("SAMBANOVA_API_BASE",),
    "tencent": ("TENCENT_API_BASE",),
    "together_ai": ("TOGETHER_AI_API_BASE",),
    "v0": ("V0_API_BASE",),
    "vercel_ai_gateway": ("VERCEL_AI_GATEWAY_API_BASE",),
    "vertex_ai": ("VERTEXAI_API_BASE",),
    "volcengine": ("VOLCENGINE_API_BASE",),
    "wandb": ("WANDB_API_BASE",),
    "xai": ("XAI_API_BASE",),
    "xinference": ("XINFERENCE_API_BASE",),
    "zai": ("ZAI_API_BASE",),
}

_WATSONX_ROUTING_ENV_VARS = {
    "api_base": ("WATSONX_API_BASE", "WATSONX_URL", "WX_URL", "WML_URL"),
    "project_id": ("WATSONX_PROJECT_ID", "WX_PROJECT_ID", "PROJECT_ID"),
    "space_id": ("WATSONX_DEPLOYMENT_SPACE_ID", "WATSONX_SPACE_ID", "WX_SPACE_ID", "SPACE_ID"),
    "region_name": ("WATSONX_REGION", "WX_REGION", "REGION"),
    "token": ("WATSONX_TOKEN",),
    "zen_api_key": ("WATSONX_ZENAPIKEY",),
}

PROVIDER_ROUTING_ENV_VARS = {
    "azure": {
        "api_base": ("AZURE_API_BASE", "AZURE_OPENAI_ENDPOINT"),
        "api_version": ("AZURE_API_VERSION",),
    },
    "bedrock": {
        "aws_bedrock_runtime_endpoint": ("AWS_BEDROCK_RUNTIME_ENDPOINT",),
        "aws_region_name": ("AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION"),
    },
    "bedrock_mantle": {
        "aws_bedrock_runtime_endpoint": ("AWS_BEDROCK_RUNTIME_ENDPOINT",),
        "aws_region_name": ("BEDROCK_MANTLE_REGION", "AWS_REGION_NAME", "AWS_REGION", "AWS_DEFAULT_REGION"),
    },
    "cloudflare": {
        "api_base": ("CLOUDFLARE_API_BASE", "CLOUDFLARE_ACCOUNT_ID"),
    },
    "openai": {
        "organization": ("OPENAI_ORGANIZATION",),
    },
    "openrouter": {"api_base": ("OPENROUTER_API_BASE",)},
    "vertex_ai": {
        "vertex_project": ("VERTEXAI_PROJECT", "GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"),
        "vertex_location": ("VERTEXAI_LOCATION", "VERTEX_LOCATION"),
    },
    "watsonx": dict(_WATSONX_ROUTING_ENV_VARS),
    "watsonx_text": dict(_WATSONX_ROUTING_ENV_VARS),
}

# Keep API key aliases in LiteLLM's precedence order.
PROVIDER_API_KEY_ENV_VARS = {
    "ai21": ("AI21_API_KEY",),
    "ai21_chat": ("AI21_API_KEY",),
    "aiml": ("AIML_API_KEY",),
    "aleph_alpha": ("ALEPH_ALPHA_API_KEY", "ALEPHALPHA_API_KEY"),
    "amazon_nova": ("AMAZON_NOVA_API_KEY",),
    "anyscale": ("ANYSCALE_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "azure": ("AZURE_OPENAI_API_KEY", "AZURE_API_KEY"),
    "azure_ai": ("AZURE_AI_API_KEY",),
    "baseten": ("BASETEN_API_KEY",),
    "bedrock": ("AWS_BEARER_TOKEN_BEDROCK",),
    "bedrock_mantle": ("BEDROCK_MANTLE_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"),
    "bytez": ("BYTEZ_API_KEY",),
    "cerebras": ("CEREBRAS_API_KEY",),
    "clarifai": ("CLARIFAI_API_KEY",),
    "cloudflare": ("CLOUDFLARE_API_KEY",),
    "codestral": ("CODESTRAL_API_KEY",),
    "cohere": ("COHERE_API_KEY", "CO_API_KEY"),
    "cohere_chat": ("COHERE_API_KEY", "CO_API_KEY"),
    "cometapi": ("COMETAPI_KEY",),
    "compactifai": ("COMPACTIFAI_API_KEY",),
    "custom_openai": ("OPENAI_API_KEY",),  # Preserve the existing OpenAI-compatible fallback.
    "dashscope": ("DASHSCOPE_API_KEY",),
    "databricks": ("DATABRICKS_API_KEY",),
    "datarobot": ("DATAROBOT_API_TOKEN",),
    "deepinfra": ("DEEPINFRA_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "docker_model_runner": ("DOCKER_MODEL_RUNNER_API_KEY",),
    "empower": ("EMPOWER_API_KEY",),
    "featherless_ai": ("FEATHERLESS_AI_API_KEY", "FEATHERLESS_API_KEY"),
    "fireworks_ai": (
        "FIREWORKS_API_KEY",
        "FIREWORKS_AI_API_KEY",
        "FIREWORKSAI_API_KEY",
        "FIREWORKS_AI_TOKEN",
    ),
    "friendliai": ("FRIENDLIAI_API_KEY", "FRIENDLI_TOKEN"),
    "galadriel": ("GALADRIEL_API_KEY",),
    "gdc": ("GDC_API_KEY",),
    "gemini": ("GOOGLE_API_KEY", "GEMINI_API_KEY", "PALM_API_KEY"),
    "github": ("GITHUB_API_KEY",),
    "gigachat": ("GIGACHAT_API_KEY", "GIGACHAT_CREDENTIALS"),
    "gradient_ai": ("GRADIENT_AI_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "heroku": ("HEROKU_API_KEY",),
    "hosted_vllm": ("HOSTED_VLLM_API_KEY",),
    "huggingface": ("HF_TOKEN", "HUGGINGFACE_API_KEY"),
    "hyperbolic": ("HYPERBOLIC_API_KEY",),
    "inception": ("INCEPTION_API_KEY",),
    "lambda_ai": ("LAMBDA_API_KEY",),
    "langflow": ("LANGFLOW_API_KEY",),
    "langgraph": ("LANGGRAPH_API_KEY",),
    "lemonade": ("LEMONADE_API_KEY",),
    "litellm_proxy": ("LITELLM_PROXY_API_KEY",),
    "llamafile": ("LLAMAFILE_API_KEY",),
    "lm_studio": ("LM_STUDIO_API_KEY",),
    "manus": ("MANUS_API_KEY",),
    "maritalk": ("MARITALK_API_KEY",),
    "meta_llama": ("LLAMA_API_KEY",),
    "minimax": ("MINIMAX_API_KEY",),
    "mistral": ("MISTRAL_AZURE_API_KEY", "MISTRAL_API_KEY"),
    "modelscope": ("MODELSCOPE_API_KEY",),
    "moonshot": ("MOONSHOT_API_KEY",),
    "morph": ("MORPH_API_KEY",),
    "nebius": ("NEBIUS_API_KEY",),
    "novita": ("NOVITA_API_KEY",),
    "nscale": ("NSCALE_API_KEY",),
    "nvidia_nim": ("NVIDIA_NIM_API_KEY",),
    "nlp_cloud": ("NLP_CLOUD_API_KEY",),
    "ollama": ("OLLAMA_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "openai_like": ("OPENAI_LIKE_API_KEY",),
    "opencode_go": ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY", "OR_API_KEY"),
    "ovhcloud": ("OVHCLOUD_API_KEY",),
    "perplexity": ("PERPLEXITYAI_API_KEY", "PERPLEXITY_API_KEY"),
    "predibase": ("PREDIBASE_API_KEY",),
    "ragflow": ("RAGFLOW_API_KEY",),
    "replicate": ("REPLICATE_API_KEY", "REPLICATE_API_TOKEN"),
    "sambanova": ("SAMBANOVA_API_KEY",),
    "sap": ("AICORE_SERVICE_KEY",),
    "snowflake": ("SNOWFLAKE_JWT",),
    "tencent": ("TENCENT_API_KEY",),
    "text-completion-codestral": ("CODESTRAL_API_KEY",),
    "together_ai": (
        "TOGETHER_API_KEY",
        "TOGETHER_AI_API_KEY",
        "TOGETHERAI_API_KEY",
        "TOGETHER_AI_TOKEN",
    ),
    "v0": ("V0_API_KEY",),
    "vercel_ai_gateway": ("VERCEL_AI_GATEWAY_API_KEY", "VERCEL_OIDC_TOKEN"),
    "volcengine": ("VOLCENGINE_API_KEY",),
    "wandb": ("WANDB_API_KEY",),
    "watsonx": ("WATSONX_APIKEY", "WATSONX_API_KEY", "WX_API_KEY", "WATSONX_ZENAPIKEY"),
    "watsonx_text": ("WATSONX_APIKEY", "WATSONX_API_KEY", "WX_API_KEY"),
    "xai": ("XAI_API_KEY",),
    "xiaomi_mimo": ("XIAOMI_MIMO_API_KEY",),
    "xinference": ("XINFERENCE_API_KEY",),
    "zai": ("ZAI_API_KEY",),
}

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
    "text-completion-codestral": {"api_key": "CODESTRAL.KEY"},
    "xai": {"api_key": "XAI.KEY"},
    "xiaomi_mimo": {"api_key": "XIAOMI_MIMO.KEY"},
    "zai": {"api_key": "ZAI.KEY"},
}


def capture_openai_request_options(settings, environment: Mapping[str, str]) -> dict:
    """Capture request-owned OpenAI key, endpoint, version and organization."""
    return {
        parameter: value
        for parameter, value in {
            "api_key": settings.get("OPENAI.KEY", None),
            "api_base": (
                settings.get("OPENAI.API_BASE", None)
                or environment.get("OPENAI_BASE_URL")
                or environment.get("OPENAI_API_BASE")
            ),
            "api_version": api_version_text(settings.get("OPENAI.API_VERSION", None)),
            "organization": settings.get("OPENAI.ORG", None) or environment.get("OPENAI_ORGANIZATION"),
        }.items()
        if value
    }


def capture_azure_request_options(
    settings, environment: Mapping[str, str], *, azure_ad: bool, openai_api_base_is_azure: bool,
) -> tuple[dict, str | None]:
    """Capture Azure settings and the separate SDK Entra token alias."""
    configured_api_base = settings.get("OPENAI.API_BASE", None)
    configured_api_version = api_version_text(settings.get("OPENAI.API_VERSION", None))
    azure_api_base = environment.get("AZURE_API_BASE")
    azure_api_version = environment.get("AZURE_API_VERSION")
    azure_ad_api_base = settings.get("AZURE_AD.API_BASE", None) if azure_ad else None
    if azure_ad_api_base:
        request_api_base = azure_ad_api_base
        request_api_version = configured_api_version or azure_api_version
    elif openai_api_base_is_azure:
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
    request_api_base = request_api_base or environment.get("AZURE_OPENAI_ENDPOINT")

    # Cloudflare's key branch lets the SDK read this alias independently.
    sdk_ad_token = environment.get("AZURE_OPENAI_AD_TOKEN")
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
                environment.get("AZURE_AD_TOKEN") or sdk_ad_token
            ),
        }.items()
        if value
    }
    return azure_params, sdk_ad_token


def configured_request_seed(value, *, warn: Callable[[str], None]) -> int:
    """Return the integer seed or disable it after reporting an invalid setting."""
    # int() turns True into 1 and -0.5 into 0, which would switch a fixed seed on.
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        warn(f"Ignoring invalid config.seed: {value!r}")
        return -1
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        warn(f"Ignoring invalid config.seed: {value!r}")
        return -1


def coerce_string_list_config(value):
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


def coerce_request_tokens(value) -> int:
    """Mirror permissive integer coercion without conversion failures."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def configured_request_output_cap(
    value, *, warn: Callable[[str], None], coerce: Callable[[object], int] = coerce_request_tokens,
    minimum: int = MIN_MAX_OUTPUT_TOKENS,
) -> int:
    """Apply the configured cap and its minimum for reasoning headroom."""
    output_tokens = coerce(value)
    if value is None or value is False or value == 0 or str(value).strip() in ("", "0"):
        return 0
    if output_tokens == 0:
        warn(f"Ignoring invalid config.max_output_tokens: {value!r}")
        return 0
    if output_tokens < 0:
        warn(f"Ignoring negative config.max_output_tokens: {output_tokens}")
        return 0
    if output_tokens < minimum:
        warn(
            f"Raising config.max_output_tokens from {output_tokens} to {minimum}: "
            "smaller caps can leave no room for the answer when reasoning is enabled"
        )
        return minimum
    return output_tokens


def capture_cache_control_injection_points(value) -> list | None:
    """Validate configured prompt-cache injection points, accepting the JSON-string form of an environment override."""
    # Only genuinely unset or disabled values short-circuit; other falsy values fail type validation below.
    if value in (None, "", []):
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(f"LITELLM.CACHE_CONTROL_INJECTION_POINTS contains invalid JSON: {str(e)}") from e
    if not isinstance(value, list):
        raise ValueError("LITELLM.CACHE_CONTROL_INJECTION_POINTS must be a JSON/TOML array")
    return value


def capture_streaming_settings(
    get_settings: Callable, *, warn: Callable[[str], None],
) -> tuple[str, list[str]]:
    """Capture the provider and endpoint fragments that require streaming."""
    provider = str(getattr(get_settings().litellm, "force_streaming_custom_llm_provider", "") or "").strip().lower()
    raw = getattr(get_settings().litellm, "force_streaming_api_base_substrings", [])
    if isinstance(raw, (list, tuple, set)):
        return provider, [str(value).strip().lower() for value in raw if value is not None and str(value).strip()]
    if raw:
        warn("LITELLM.FORCE_STREAMING_API_BASE_SUBSTRINGS must be a list, tuple, or set. Ignoring invalid value.")
    return provider, []


def capture_request_headers(settings) -> dict:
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


_SDK_HEADER_MARKER = "x-pr-agent-sdk-header-snapshot"


def _check_sdk_marker_collision(headers):
    if any(name.lower() == _SDK_HEADER_MARKER for name in headers):
        raise ValueError("Request headers contain a reserved SDK isolation header")


def experimental_openai_raw_http_enabled(environment: Mapping[str, str]) -> bool:
    return environment.get("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "").strip().lower() == "true"


def capture_openai_header_defaults(
    environment: Mapping[str, str], request_headers: Mapping[str, object], *,
    validate: Callable[[Mapping], None] = _check_sdk_marker_collision,
) -> dict:
    """Snapshot OpenAI SDK organization, project, and custom headers after marker validation."""
    sdk_headers = {}
    for line in environment.get("OPENAI_CUSTOM_HEADERS", "").split("\n"):
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        sdk_headers[name.strip()] = value.strip()
    validate(sdk_headers)
    validate(request_headers)
    return {
        "organization": environment.get("OPENAI_ORG_ID"),
        "project": environment.get("OPENAI_PROJECT_ID"),
        "custom_headers": sdk_headers,
    }
