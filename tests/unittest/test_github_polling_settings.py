import asyncio
import copy
import os
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest

from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.servers import github_polling


@pytest.fixture(autouse=True)
def fresh_global_settings():
    """Restore global_settings afterwards so a failing isolation test cannot
    pollute the rest of the suite with the very leak it is asserting against."""
    snapshot = copy.deepcopy(global_settings.as_dict())
    yield
    for section in set(global_settings.as_dict().keys()) - set(snapshot.keys()):
        global_settings.unset(section)
    for section, contents in snapshot.items():
        global_settings.unset(section)
        global_settings.set(section, copy.deepcopy(contents), merge=False)


def test_consecutive_comments_do_not_share_state():
    tickets_before = global_settings.get("related_tickets", None)
    seen = []

    async def fake_async_handle_request(pr_url, rest_of_comment, comment_id):
        settings = get_settings()
        seen.append(settings.get("related_tickets", None))
        settings.set("related_tickets", [{"ticket_id": 1, "pr": pr_url}])
        return True

    with (
        patch.object(github_polling, "async_handle_request", side_effect=fake_async_handle_request),
        patch.object(github_polling, "litellm_callbacks_registered", return_value=False),
    ):
        github_polling.process_comment_sync("https://example/pr/1", "/review", 1)
        github_polling.process_comment_sync("https://example/pr/2", "/review", 2)

    # Neither comment saw the other's tickets, and the base settings kept their prior value.
    assert seen == [tickets_before, tickets_before]
    assert global_settings.get("related_tickets", None) == tickets_before


@pytest.mark.parametrize("native, request_text, label, budget", [
    (False, "/ask", None, 7), (True, "/ask", None, 7), (True, '"/Review"', "review", 0), (True, "/nope", "unknown", 7),
])
@pytest.mark.parametrize("outcome", [True, RequestOutcome.SKIPPED, RuntimeError("boom"), asyncio.CancelledError()])
def test_polled_comment_scopes_callback_ownership_and_settings(native, request_text, label, budget, outcome, tmp_path):
    provider, agent, drain, factory, scope = MagicMock(), MagicMock(), AsyncMock(), Mock(return_value="h"), MagicMock()
    host_tracing, settings_before = Mock(return_value=scope), get_settings()

    async def handle(pr_url, command, notify):
        settings = get_settings()
        getter.assert_not_called()
        assert host_tracing.call_count == factory.call_count == int(native) and settings is not global_settings
        assert settings.get("CONFIG.PUBLISH_OUTPUT_PROGRESS") is False
        assert settings.get("pr_description.publish_description_as_comment") is True
        settings.set("config.leaky_test_key", "from-another-pr")
        notify()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    agent.handle_request = AsyncMock(side_effect=handle)
    host_file = tmp_path / "host.toml"
    host_file.write_text('plain = 1\n[litellm]\nenable_callbacks = true\ncallback_timeout_seconds = 0\n')
    global_settings.update({"config.git_provider": "github", "config.extra_config_url": not budget and str(host_file),
                            "litellm.callback_timeout_seconds": 7, "litellm.enable_callbacks": label == "unknown"})
    with (
        patch.object(github_polling, "get_git_provider", side_effect=AssertionError("eager provider")),
        patch.object(github_polling, "get_git_provider_with_context", return_value=provider) as getter,
        patch.object(github_polling, "PRAgent", return_value=agent) as pr_agent,
        patch.object(github_polling, "litellm_callbacks_registered", return_value=True),
        patch.object(github_polling, "drain_litellm_callbacks", drain),
        patch.object(github_polling, "get_version", return_value="1.2.3"),
        patch("pr_agent.telemetry.attempt_tracing.host_attempt_tracing", host_tracing),
    ):
        with pytest.raises(type(outcome)) if isinstance(outcome, asyncio.CancelledError) else nullcontext():
            github_polling.process_comment_sync("https://example/pr/6", request_text, 6,
                                                native_handler=factory if native else None)

    getter.assert_called_once_with("https://example/pr/6")
    provider.add_eyes_reaction.assert_called_once_with(6)
    # request_cycle_context has no try/finally, so a failure or BaseException must still leave the scope reset.
    assert get_settings() is settings_before
    assert global_settings.get("config.leaky_test_key", None) is None
    assert drain.await_args_list == ([] if native else [call(7)])
    assert host_tracing.call_count == scope.__aexit__.await_count == int(native)
    if native:
        labels = {"run_name": label, "tags": ("github", label, "version:1.2.3")} if label else {}
        (env, host), opts = host_tracing.call_args
        assert env is os.environ and host is global_settings and opts == dict(callback_timeout_seconds=budget, **labels)
        factory.assert_called_once_with(scope.__aenter__.return_value)
        pr_agent.assert_called_once_with(ai_handler="h")
    else:
        pr_agent.assert_called_once_with()


def test_native_comment_without_host_destinations_builds_its_handler_without_tracing():
    factory, agent = Mock(return_value="handler"), MagicMock(handle_request=AsyncMock(return_value=True))
    with patch.dict(os.environ, clear=True), patch.object(github_polling, "PRAgent", return_value=agent):
        github_polling.process_comment_sync("https://example/pr/7", "/review", 7, native_handler=factory)

    factory.assert_called_once_with(None)
    agent.handle_request.assert_awaited_once()


@pytest.mark.parametrize("base_url, expected", [
    (None, "https://api.github.com/notifications"),
    ("https://github.example.com/api/v3/", "https://github.example.com/api/v3/notifications"),
    ("https://api.octo.ghe.com", "https://api.octo.ghe.com/notifications"),
])
def test_notifications_url_follows_github_base_url(base_url, expected):
    if base_url is None:
        global_settings.unset("github.base_url")
    else:
        global_settings.set("github.base_url", base_url)
    assert github_polling._notifications_url() == expected


@pytest.mark.asyncio
async def test_mark_notification_as_read_uses_github_base_url():
    global_settings.set("github.base_url", "https://api.octo.ghe.com")
    response = MagicMock(status=205)
    session = MagicMock()
    session.patch.return_value.__aenter__ = AsyncMock(return_value=response)
    session.patch.return_value.__aexit__ = AsyncMock(return_value=False)

    await github_polling.mark_notification_as_read({"Authorization": "Bearer t"}, {"id": "42"}, session)

    session.patch.assert_called_once_with("https://api.octo.ghe.com/notifications/threads/42",
                                          headers={"Authorization": "Bearer t"})
