"""GitLab webhook user identity is forwarded on LiteLLM requests.

When config.add_user_to_requests is enabled, the GitLab user that triggered a
merge request or note event is forwarded to LiteLLM as X-GitLab-User-Id,
X-GitLab-Username and X-GitLab-User-Name. The identity is carried through the
logging context set by the GitLab webhook so every LLM call made for that
command inherits it. Missing identity values are skipped.
"""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_handler
from pr_agent.log import get_logger

PR_URL = "https://gitlab.example.com/group/project/-/merge_requests/171"


def _make_settings(add_user_to_requests):
    return type("Settings", (), {
        "config": type("Config", (), {
            "ai_timeout": 30,
            "custom_reasoning_model": False,
            "max_model_tokens": 32000,
            "verbosity_level": 0,
            "seed": -1,
            "reasoning_effort": None,
            "get": lambda self, key, default=None: (
                add_user_to_requests if key == "add_user_to_requests" else default
            ),
        })(),
        "litellm": type("LiteLLM", (), {
            "custom_llm_provider": "",
            "get": lambda self, key, default=None: default,
        })(),
        "get": lambda self, key, default=None: default,
    })()


def _mock_response():
    mock = MagicMock()
    response = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    mock.__getitem__.side_effect = response.__getitem__
    mock.dict.return_value = response
    return mock


async def _run(monkeypatch, add_user_to_requests, log_context=None):
    monkeypatch.setattr(litellm_handler, "get_settings",
                        lambda: _make_settings(add_user_to_requests))
    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
               new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        handler = litellm_handler.LiteLLMAIHandler()
        if log_context:
            with get_logger().contextualize(**log_context):
                await handler.chat_completion(model="gpt-4o", system="sys", user="usr")
        else:
            await handler.chat_completion(model="gpt-4o", system="sys", user="usr")
    return mock_call.call_args[1]


class TestGitLabUserIdentityHeaders:

    @pytest.mark.asyncio
    async def test_identity_headers_are_forwarded_when_enabled(self, monkeypatch):
        kwargs = await _run(monkeypatch, True, log_context={
            "command": "review",
            "pr_url": PR_URL,
            "gitlab_user_id": 42,
            "gitlab_username": "alice",
            "gitlab_user_name": "Alice Doe",
        })
        headers = kwargs["headers"]
        assert headers["X-GitLab-User-Id"] == "42"
        assert headers["X-GitLab-Username"] == "alice"
        assert headers["X-GitLab-User-Name"] == "Alice Doe"

    @pytest.mark.asyncio
    async def test_user_field_payload_is_unchanged(self, monkeypatch):
        kwargs = await _run(monkeypatch, True, log_context={
            "command": "review",
            "pr_url": PR_URL,
            "gitlab_user_id": 42,
            "gitlab_username": "alice",
            "gitlab_user_name": "Alice Doe",
        })
        assert json.loads(kwargs["user"]) == {"command": "review", "pr_url": PR_URL}

    @pytest.mark.asyncio
    async def test_headers_are_not_sent_when_disabled(self, monkeypatch):
        kwargs = await _run(monkeypatch, False, log_context={
            "command": "review",
            "pr_url": PR_URL,
            "gitlab_user_id": 42,
            "gitlab_username": "alice",
            "gitlab_user_name": "Alice Doe",
        })
        assert not any(name.lower().startswith("x-gitlab-") for name in kwargs.get("headers", {}))

    @pytest.mark.asyncio
    async def test_missing_identity_is_skipped(self, monkeypatch):
        kwargs = await _run(monkeypatch, True, log_context={
            "command": "review",
            "pr_url": PR_URL,
            "gitlab_user_id": 42,
        })
        headers = kwargs["headers"]
        assert headers["X-GitLab-User-Id"] == "42"
        assert "X-GitLab-Username" not in headers
        assert "X-GitLab-User-Name" not in headers

    @pytest.mark.asyncio
    async def test_no_identity_does_not_add_headers(self, monkeypatch):
        kwargs = await _run(monkeypatch, True, log_context={
            "command": "review",
            "pr_url": PR_URL,
        })
        assert not any(name.lower().startswith("x-gitlab-") for name in kwargs.get("headers", {}))


def _note_event():
    return {
        "object_kind": "note",
        "event_type": "note",
        "user": {"id": 42, "username": "alice", "name": "Alice Doe"},
        "object_attributes": {"id": 7, "note": "/review", "type": "Note"},
        "merge_request": {"url": PR_URL},
    }


@pytest.mark.asyncio
async def test_gitlab_webhook_puts_actor_identity_into_request_context(monkeypatch):
    import pr_agent.servers.gitlab_webhook as webhook

    monkeypatch.setattr(webhook, "is_bot_user", lambda data: False)
    monkeypatch.setattr(webhook, "apply_host_settings", lambda: None)
    monkeypatch.setattr(
        webhook, "get_git_provider_with_context",
        lambda pr_url: SimpleNamespace(add_eyes_reaction=lambda comment_id: None),
    )
    captured = {}

    async def handle_request(api_url, body, log_context, sender_id, notify=None):
        captured.update(log_context)
        return True

    monkeypatch.setattr(webhook, "handle_request", handle_request)

    await webhook.process_gitlab_event(_note_event(), {})

    assert captured["gitlab_user_id"] == 42
    assert captured["gitlab_username"] == "alice"
    assert captured["gitlab_user_name"] == "Alice Doe"


@pytest.mark.asyncio
async def test_gitlab_webhook_identity_reaches_the_llm_request(monkeypatch):
    import pr_agent.servers.gitlab_webhook as webhook

    monkeypatch.setattr(webhook, "is_bot_user", lambda data: False)
    monkeypatch.setattr(webhook, "apply_host_settings", lambda: None)
    monkeypatch.setattr(
        webhook, "get_git_provider_with_context",
        lambda pr_url: SimpleNamespace(
            add_eyes_reaction=lambda comment_id: None,
            set_command_actor=lambda sender_id: None,
        ),
    )
    monkeypatch.setattr(litellm_handler, "get_settings", lambda: _make_settings(True))

    class FakeAgent:
        async def handle_request(self, api_url, body, notify=None):
            handler = litellm_handler.LiteLLMAIHandler()
            await handler.chat_completion(model="gpt-4o", system="sys", user="usr")
            return True

    monkeypatch.setattr(webhook, "PRAgent", lambda: FakeAgent())
    with patch("pr_agent.algo.ai_handlers.litellm_ai_handler.acompletion",
               new_callable=AsyncMock) as mock_call:
        mock_call.return_value = _mock_response()
        await webhook.process_gitlab_event(_note_event(), {})
    kwargs = mock_call.call_args[1]
    assert kwargs["headers"]["X-GitLab-User-Id"] == "42"
    assert kwargs["headers"]["X-GitLab-Username"] == "alice"
    assert kwargs["headers"]["X-GitLab-User-Name"] == "Alice Doe"


@pytest.mark.asyncio
async def test_merge_request_event_uses_actor_not_author_identity(monkeypatch):
    import pr_agent.servers.gitlab_webhook as webhook

    monkeypatch.setattr(webhook, "is_bot_user", lambda data: False)
    monkeypatch.setattr(webhook, "revoke_auto_approval_on_push", lambda data: None)
    monkeypatch.setattr(webhook, "load_host_settings_for_webhook", AsyncMock())
    monkeypatch.setattr(webhook, "host_settings_unavailable", lambda: False)
    monkeypatch.setattr(webhook, "shared_should_process_pr_logic", lambda *args, **kwargs: True)
    monkeypatch.setattr(webhook, "apply_new_mr_repo_settings", AsyncMock())
    captured = {}

    async def perform(commands_conf, agent, api_url, log_context, data):
        captured.update(log_context)

    monkeypatch.setattr(webhook, "_perform_commands_gitlab", perform)
    payload = {
        "object_kind": "merge_request",
        "user": {"id": 42, "username": "alice", "name": "Alice Doe"},
        "object_attributes": {"action": "open", "url": PR_URL, "author_id": 99},
    }

    await webhook.process_gitlab_event(payload, {})

    assert captured["gitlab_user_id"] == 42
    assert captured["gitlab_username"] == "alice"
    assert captured["gitlab_user_name"] == "Alice Doe"
