"""Preflight checks that catch a broken deployment before a full run (#4320).

`pr-agent doctor` reports, without touching any git provider, whether the active
configuration can actually reach a model: the model is set, any required static
API key is present, and a completion succeeds. Ambient authentication and custom
endpoints defer to the completion. The exit code is 0 only when every check
passes, so CI setups can gate on it. Enabled output sinks receive an
additional basic settings check, without constructing sinks or probing their destinations.
"""

import sys
from collections.abc import Mapping

from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler
from pr_agent.algo.ai_handlers.completion_errors import MissingCredentialError
from pr_agent.algo.output_sinks import _check_output_sinks
from pr_agent.config_loader import get_settings

_PING_SYSTEM = "You are a health check probe. Reply with exactly: ok"
_PING_USER = "ping"

def _check_config(model: str) -> tuple[bool, str]:
    if model:
        return True, f"config.model = {model}"
    return False, "config.model is empty; set it in configuration.toml or CONFIG__MODEL"


async def _check_model(model: str) -> list[tuple[bool, str]]:
    try:
        handler = AgentAIHandler.from_settings()
    except MissingCredentialError as error:
        state = "placeholder" if error.placeholder else "missing"
        sources = " or ".join(error.sources)
        return [
            (False, f"credential for '{error.provider}' is {state}; set {sources}"),
            (False, "model completion skipped"),
        ]
    except Exception as error:
        return [
            (False, f"model configuration could not be loaded ({type(error).__name__})"),
            (False, "model completion skipped"),
        ]

    credential_check = True, "model and credential configuration accepted"
    try:
        await handler.chat_completion(model, _PING_SYSTEM, _PING_USER)
    except Exception as error:
        return [credential_check, (False, f"model completion failed ({type(error).__name__})")]
    return [credential_check, (True, "model completion succeeded")]


def _check_renamed_settings(settings) -> tuple[bool, str] | None:
    legacy = settings.get("LITELLM", None)
    if not legacy:
        return None
    retained = {
        "ADD_SESSION_ID_TO_REQUESTS", "BASE_MODELS", "CACHE_CONTROL_INJECTION_POINTS",
        "CALLBACK_TIMEOUT_SECONDS", "CUSTOM_LLM_PROVIDER", "ENABLE_CALLBACKS", "EXTRA_BODY", "EXTRA_HEADERS",
        "FAILURE_CALLBACK", "FORCE_STREAMING_API_BASE_SUBSTRINGS", "FORCE_STREAMING_CUSTOM_LLM_PROVIDER",
        "MODEL_ID", "MODEL_IDS", "SERVICE_CALLBACK", "SUCCESS_CALLBACK", "TURN_OFF_MESSAGE_LOGGING",
    }
    retired = {"SUPPRESS_DEBUG_INFO", "USE_CLIENT"}
    keys = {str(key).upper() for key in legacy} if isinstance(legacy, Mapping) else set()
    changes = [f"LITELLM.{key} → AI.{key}" for key in sorted(keys & retained)]
    changes.extend(f"remove LITELLM.{key}" for key in sorted(keys & retired))
    hint = "; ".join(changes) if changes else "review the legacy [litellm] settings"
    return False, f"migrate to [ai] and AI__* before running the model check ({hint})"


def _print_report(report: str) -> None:
    try:
        print(report)
    except UnicodeEncodeError:
        # A redirected stdout uses the locale encoding (cp1252 on Windows), which cannot
        # encode the check marks; emit UTF-8 bytes instead of losing the report.
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is None:
            raise
        sys.stdout.flush()
        buffer.write((report + "\n").encode("utf-8"))
        buffer.flush()


async def run_doctor_checks() -> int:
    """Run every check, print one line per check, and return the process exit code."""
    settings = get_settings()
    model = str(settings.config.get("model", "") or "")
    results = [_check_config(model)]
    migration = _check_renamed_settings(settings)
    if migration is not None:
        results.extend([migration, (False, "model completion skipped")])
    elif model:
        results.extend(await _check_model(model))
    else:
        results.extend([(False, "model configuration could not be loaded"), (False, "model completion skipped")])
    try:
        sink_result = _check_output_sinks(settings.get("push_outputs", {}) or {})
    except Exception:
        # Settings operations can include secret-bearing values in their exceptions.
        sink_result = False, "push_outputs configuration could not be checked"
    if sink_result is not None:
        results.append(sink_result)

    lines = []
    for ok, detail in results:
        lines.append(f"{'✓' if ok else '✗'} {detail}")
    passed = sum(1 for ok, _ in results if ok)
    lines.append(f"{passed} of {len(results)} checks passed")
    _print_report("\n".join(lines))
    return 0 if passed == len(results) else 1
