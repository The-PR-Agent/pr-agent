from starlette_context import context

from pr_agent.algo.setting_utils import _as_bool_setting

MESSAGE_LOGGING_DISABLED_SETTINGS = ("AI.TURN_OFF_MESSAGE_LOGGING", "LITELLM.TURN_OFF_MESSAGE_LOGGING")
HOST_MESSAGE_LOGGING_DISABLED_CONTEXT_KEY = "_pr_agent_host_message_logging_disabled"


def message_logging_disabled(settings, *, host_settings) -> bool:
    """Honor a request opt-out without letting it weaken host policy."""
    return (
        (context.exists() and context.get(HOST_MESSAGE_LOGGING_DISABLED_CONTEXT_KEY, False))
        or any(
            _as_bool_setting(source.get(key, False), setting_name=key)
            for source in (host_settings, settings)
            for key in MESSAGE_LOGGING_DISABLED_SETTINGS
        )
    )
