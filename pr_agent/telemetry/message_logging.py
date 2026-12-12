from starlette_context import context

from pr_agent.algo.setting_utils import _as_bool_setting

MESSAGE_LOGGING_DISABLED_SETTING = "LITELLM.TURN_OFF_MESSAGE_LOGGING"
HOST_MESSAGE_LOGGING_DISABLED_CONTEXT_KEY = "_pr_agent_host_message_logging_disabled"


def message_logging_disabled(settings, *, host_settings) -> bool:
    """Honor a request opt-out without letting it weaken host policy."""
    key = MESSAGE_LOGGING_DISABLED_SETTING
    return (
        _as_bool_setting(host_settings.get(key, False), setting_name=key)
        or (context.exists() and context.get(HOST_MESSAGE_LOGGING_DISABLED_CONTEXT_KEY, False))
        or _as_bool_setting(settings.get(key, False), setting_name=key)
    )
