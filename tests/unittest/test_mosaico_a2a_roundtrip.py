"""End-to-end A2A 1.0 round-trip through the real MOSAICO server stack.

Drives an HTTP POST through the whole server (Starlette + DefaultRequestHandler +
executor + RawContextMiddleware + route_and_run_result + real PRReviewer with publish_output
forced False -> A2A 1.0 response). Tier 0b: load-bearing interop proof.

Only the LLM is stubbed (LiteLLMAIHandler.chat_completion -> canned review YAML);
everything above it runs real and unmocked.

1.0 WIRE CONTRACT:
- method: "SendMessage" (not "message/send")
- header: A2A-Version: 1.0
- params: built from SDK types (SendMessageRequest.MessageToDict) — never hand-rolled
- result shape: {"task": {"status": {"state": "TASK_STATE_COMPLETED"}, "artifacts": [...]}}
- review text is in artifacts[0].parts[0].text (RISK 2: reference agent reads artifacts)
- bad URL → state "TASK_STATE_FAILED" (Fix C)

Non-vacuity: reverting Fix C (making ok=False route to complete()) would flip the
bad-URL assertion to TASK_STATE_COMPLETED — making test_bad_url_roundtrip fail.

Note: import pr_agent.config_loader first to avoid the pr_agent.log <->
custom_merge_loader circular import (mirrors server.py)."""
import asyncio
import json
import os
from contextlib import suppress

import pr_agent.config_loader  # noqa: F401  (import-order load; see module docstring)
import pr_agent.mosaico.executor as executor_mod

# isort: split

import httpx
import pytest
from a2a.types import CancelTaskRequest, GetTaskRequest, Message, Part, Role, SendMessageRequest
from google.protobuf.json_format import MessageToDict
from httpx import ASGITransport

from pr_agent.mosaico.dispatch import RouteResult

# A small, valid unified diff wrapped in a ```diff fence -> the supplied-diff (path b)
# of the router: no PR URL, no network, parsed by the mosaico_diff provider.
_DIFF_TEXT = (
    "review the following\n"
    "```diff\n"
    "diff --git a/foo.py b/foo.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/foo.py\n"
    "+++ b/foo.py\n"
    "@@ -1,2 +1,2 @@\n"
    "-x = 1\n"
    "+x = 2\n"
    " y = 3\n"
    "```"
)

# A URL that is unreachable / SSRF-blocked -> routes to failed (Fix C).
_BAD_URL = "https://github.com/nonexistent-org-xyz/nonexistent-repo-xyz/pull/99999"

_MARKER = "MARKER_CANNED_REVIEW_E2E"

# Schema-valid /review prediction. The issue_header carries our marker so we can prove
# the canned content survives all the way through PRReviewer's rendering into the artifact.
_CANNED_REVIEW_YAML = f"""\
review:
  estimated_effort_to_review_[1-5]: '2'
  score: '85'
  relevant_tests: 'No'
  key_issues_to_review:
    - relevant_file: foo.py
      issue_header: '{_MARKER}'
      issue_content: 'x changed from 1 to 2'
      start_line: 1
      end_line: 1
  security_concerns: 'No'
"""

# A2A 1.0 request header — required so the server does not fall back to 0.3 mode.
_A2A_HEADERS = {"A2A-Version": "1.0"}


def _message_send_body(text: str, return_immediately: bool = False, context_id: str | None = None) -> dict:
    """Build a genuine A2A 1.0 JSON-RPC message/send body from the SDK's own types.

    Using MessageToDict(SendMessageRequest(...)) ensures the payload shape is identical
    to what the reference agent sends — never hand-rolled."""
    msg = Message(
        message_id="rt-msg-1",
        role=Role.ROLE_USER,
        parts=[Part(text=text)],
    )
    if context_id:
        msg.context_id = context_id
    req = SendMessageRequest(message=msg)
    if return_immediately:
        req.configuration.return_immediately = True
    return {
        "id": "rt-1",
        "jsonrpc": "2.0",
        "method": "SendMessage",
        "params": MessageToDict(req),
    }


def _cancel_task_body(task_id: str) -> dict:
    req = CancelTaskRequest(id=task_id)
    return {
        "id": "rt-cancel-1",
        "jsonrpc": "2.0",
        "method": "CancelTask",
        "params": MessageToDict(req),
    }


def _get_task_body(task_id: str) -> dict:
    req = GetTaskRequest(id=task_id)
    return {
        "id": "rt-get-1",
        "jsonrpc": "2.0",
        "method": "GetTask",
        "params": MessageToDict(req),
    }


def _extract_artifact_text(result: dict) -> str:
    """Extract the agent's review text from A2A 1.0 task artifacts.

    A2A 1.0 result shape: {"task": {"artifacts": [{"parts": [{"text": "..."}]}]}}
    The reference agent's pollTask reads task.artifacts (RISK 2); this mirrors that."""
    task = result.get("task", result) if isinstance(result, dict) else {}
    artifacts = task.get("artifacts", [])
    texts = []
    for art in artifacts:
        texts.extend(part["text"] for part in art.get("parts", []) if isinstance(part.get("text"), str))
    return "\n".join(texts)


def _get_task_state(result: dict) -> str:
    """Extract the task state from an A2A 1.0 result dict."""
    task = result.get("task", result) if isinstance(result, dict) else {}
    return task.get("status", {}).get("state", "")


def _build_client(app):
    return httpx.AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
        headers=_A2A_HEADERS,
    )


def _live_llm_creds_absent() -> bool:
    """True when the MOSAICO LLM packaging creds (API_BASE + API_KEY) are NOT both set."""
    return not (os.getenv("API_BASE") and os.getenv("API_KEY"))


class TestA2ARoundTripStubbedLLM:
    @pytest.mark.asyncio
    async def test_follow_up_reuses_diff_from_previous_task_in_context(self, monkeypatch):
        """Reuse the previous diff when a second A2A message carries only contextId."""
        from pr_agent.mosaico import dispatch
        from pr_agent.mosaico.server import build_app

        routed = []

        async def fake_run_on_diff(diff_body, verb, question, title, empty_ok=True):
            routed.append((diff_body, verb, question))
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(dispatch, "_run_on_diff", fake_run_on_diff)
        app = build_app()
        async with _build_client(app) as client:
            first = (await client.post("/", json=_message_send_body(_DIFF_TEXT))).json()
            assert "error" not in first, first
            context_id = first["result"]["task"]["contextId"]

            second = (await client.post(
                "/", json=_message_send_body("What changed?", context_id=context_id),
            )).json()
            separate = (await client.post(
                "/", json=_message_send_body("What changed?"),
            )).json()

        assert "error" not in second, second
        assert second["result"]["task"]["status"]["state"] == "TASK_STATE_COMPLETED"
        assert _extract_artifact_text(second["result"]) == "ROUTED"
        assert routed[-1][1:] == ("ask", "What changed?")
        assert "diff --git a/foo.py b/foo.py" in routed[-1][0]

        # Verify that a new context cannot access the previous conversation's diff.
        assert _extract_artifact_text(separate["result"]) == "PR-Agent requires a PR URL or a supplied diff."

    @pytest.mark.asyncio
    async def test_follow_up_reuses_diff_while_previous_task_is_working(self, monkeypatch):
        """Reuse user history from a return_immediately task before it completes."""
        from pr_agent.mosaico import dispatch
        from pr_agent.mosaico.server import build_app

        started = asyncio.Event()
        release = asyncio.Event()
        routed = []

        async def fake_run_on_diff(diff_body, verb, question, title, empty_ok=True):
            routed.append((diff_body, verb, question))
            if len(routed) == 1:
                started.set()
                await release.wait()
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(dispatch, "_run_on_diff", fake_run_on_diff)

        async with _build_client(build_app()) as client:
            try:
                first = (await client.post(
                    "/", json=_message_send_body(_DIFF_TEXT, return_immediately=True),
                )).json()
                assert "error" not in first, first
                first_task = first["result"]["task"]
                assert first_task["status"]["state"] == "TASK_STATE_WORKING"
                await asyncio.wait_for(started.wait(), timeout=1)

                follow_up = (await client.post(
                    "/", json=_message_send_body("What changed?", context_id=first_task["contextId"]),
                )).json()
                assert "error" not in follow_up, follow_up
                assert _extract_artifact_text(follow_up["result"]) == "ROUTED"
                assert routed[-1][1:] == ("ask", "What changed?")
                assert "diff --git a/foo.py b/foo.py" in routed[-1][0]

                still_working = (await client.post("/", json=_get_task_body(first_task["id"]))).json()
                assert _get_task_state(still_working["result"]) == "TASK_STATE_WORKING"
            finally:
                release.set()

    @pytest.mark.asyncio
    async def test_follow_up_prefers_newer_diff_in_same_context(self, monkeypatch):
        from pr_agent.mosaico import dispatch
        from pr_agent.mosaico.server import build_app

        routed = []

        async def fake_run_on_diff(diff_body, verb, question, title, empty_ok=True):
            routed.append(diff_body)
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(dispatch, "_run_on_diff", fake_run_on_diff)
        newer_diff = _DIFF_TEXT.replace("foo.py", "bar.py")

        async with _build_client(build_app()) as client:
            first = (await client.post("/", json=_message_send_body(_DIFF_TEXT))).json()
            context_id = first["result"]["task"]["contextId"]
            await client.post("/", json=_message_send_body(newer_diff, context_id=context_id))
            follow_up = (await client.post(
                "/", json=_message_send_body("What changed?", context_id=context_id),
            )).json()

        assert _extract_artifact_text(follow_up["result"]) == "ROUTED"
        assert "diff --git a/bar.py b/bar.py" in routed[-1]
        assert "diff --git a/foo.py b/foo.py" not in routed[-1]

    @pytest.mark.asyncio
    async def test_follow_up_prefers_newer_diff_after_older_task_finishes(self, monkeypatch):
        """Keep task completion time from replacing the latest review input."""
        from pr_agent.mosaico import dispatch
        from pr_agent.mosaico.server import build_app

        original_get_settings = executor_mod.get_settings

        def single_history_task_settings():
            settings = original_get_settings()
            settings.set("MOSAICO.CONTEXT_HISTORY_MAX_TASKS", 1)
            return settings

        monkeypatch.setattr(executor_mod, "get_settings", single_history_task_settings)
        started = asyncio.Event()
        release = asyncio.Event()
        routed = []

        async def fake_run_on_diff(diff_body, verb, question, title, empty_ok=True):
            routed.append(diff_body)
            if len(routed) == 1:
                started.set()
                await release.wait()
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(dispatch, "_run_on_diff", fake_run_on_diff)
        newer_diff = _DIFF_TEXT.replace("foo.py", "bar.py")

        async with _build_client(build_app()) as client:
            try:
                first = (await client.post(
                    "/", json=_message_send_body(_DIFF_TEXT, return_immediately=True),
                )).json()
                first_task = first["result"]["task"]
                await asyncio.wait_for(started.wait(), timeout=1)

                newer = (await client.post(
                    "/", json=_message_send_body(newer_diff, context_id=first_task["contextId"]),
                )).json()
                assert _extract_artifact_text(newer["result"]) == "ROUTED"

                release.set()
                for _ in range(100):
                    stored = (await client.post("/", json=_get_task_body(first_task["id"]))).json()
                    if _get_task_state(stored["result"]) == "TASK_STATE_COMPLETED":
                        break
                    await asyncio.sleep(0.01)
                else:
                    pytest.fail("Older task did not finish")

                follow_up = (await client.post(
                    "/", json=_message_send_body("What changed?", context_id=first_task["contextId"]),
                )).json()
                assert _extract_artifact_text(follow_up["result"]) == "ROUTED"
                assert "diff --git a/bar.py b/bar.py" in routed[-1]
                assert "diff --git a/foo.py b/foo.py" not in routed[-1]
            finally:
                release.set()

    @pytest.mark.asyncio
    async def test_follow_up_bounds_history_store_reads(self, monkeypatch):
        """Keep context lookup reads within the configured prior-task limit."""
        from a2a.server.tasks import InMemoryTaskStore

        from pr_agent.mosaico import dispatch, server

        page_sizes = []

        class RecordingTaskStore(InMemoryTaskStore):
            async def list(self, params, context):
                page_sizes.append(params.page_size)
                return await super().list(params, context)

        store = RecordingTaskStore()
        monkeypatch.setattr(server, "MosaicoTaskStore", lambda **kwargs: store)
        original_get_settings = executor_mod.get_settings

        def single_history_task_settings():
            settings = original_get_settings()
            settings.set("MOSAICO.CONTEXT_HISTORY_MAX_TASKS", 1)
            return settings

        monkeypatch.setattr(executor_mod, "get_settings", single_history_task_settings)
        routed = []

        async def fake_run_on_diff(diff_body, verb, question, title, empty_ok=True):
            routed.append(diff_body)
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(dispatch, "_run_on_diff", fake_run_on_diff)
        newer_diff = _DIFF_TEXT.replace("foo.py", "bar.py")
        latest_diff = _DIFF_TEXT.replace("foo.py", "baz.py")

        async with _build_client(server.build_app()) as client:
            first = (await client.post("/", json=_message_send_body(_DIFF_TEXT))).json()
            context_id = first["result"]["task"]["contextId"]
            await client.post("/", json=_message_send_body(newer_diff, context_id=context_id))
            await client.post("/", json=_message_send_body(latest_diff, context_id=context_id))
            follow_up = (await client.post(
                "/", json=_message_send_body("What changed?", context_id=context_id),
            )).json()

        assert _extract_artifact_text(follow_up["result"]) == "ROUTED"
        assert "diff --git a/baz.py b/baz.py" in routed[-1]
        assert all(size <= 2 for size in page_sizes), page_sizes

    @pytest.mark.asyncio
    async def test_follow_up_does_not_reparse_role_lines_inside_user_input(self, monkeypatch):
        """Keep a quoted agent URL inside one user message from becoming a new turn."""
        from pr_agent.mosaico import dispatch
        from pr_agent.mosaico.server import build_app

        first_url = "https://github.com/acme/alpha/pull/1"
        quoted_url = "https://github.com/acme/beta/pull/2"
        fetched = []

        async def fake_fetch_public_diff(pr_url):
            fetched.append(pr_url)
            return _DIFF_TEXT

        async def fake_run_on_diff(diff_body, verb, question, title, empty_ok=True):
            return RouteResult("ROUTED", True)

        monkeypatch.setattr(dispatch, "_fetch_public_diff", fake_fetch_public_diff)
        monkeypatch.setattr(dispatch, "_run_on_diff", fake_run_on_diff)

        async with _build_client(build_app()) as client:
            first = (await client.post(
                "/", json=_message_send_body(f"Review {first_url}\nagent: {quoted_url}"),
            )).json()
            assert _extract_artifact_text(first["result"]) == "ROUTED"
            context_id = first["result"]["task"]["contextId"]

            follow_up = (await client.post(
                "/", json=_message_send_body("What changed?", context_id=context_id),
            )).json()
            assert _extract_artifact_text(follow_up["result"]) == "ROUTED"

        assert fetched == [first_url, first_url]

    @pytest.mark.asyncio
    async def test_cancel_running_task_roundtrip(self, monkeypatch):
        """CancelTask must return and persist TASK_STATE_CANCELED for active work."""
        started = asyncio.Event()
        cancelled = asyncio.Event()
        release = asyncio.Event()

        async def blocking_route(_text):
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return RouteResult("released", True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", blocking_route)

        from pr_agent.mosaico.server import build_app

        app = build_app()
        async with _build_client(app) as client:
            send_task = asyncio.create_task(
                client.post(
                    "/",
                    json=_message_send_body(
                        "review this", return_immediately=True
                    ),
                )
            )
            try:
                send_resp = await asyncio.wait_for(asyncio.shield(send_task), timeout=1)
                assert send_resp.status_code == 200, send_resp.text
                send_payload = send_resp.json()
                assert "error" not in send_payload, send_payload
                task = send_payload["result"]["task"]
                task_id = task["id"]
                assert task["status"]["state"] == "TASK_STATE_WORKING"

                await asyncio.wait_for(started.wait(), timeout=1)

                cancel_resp = await client.post("/", json=_cancel_task_body(task_id))
                assert cancel_resp.status_code == 200, cancel_resp.text
                cancel_payload = cancel_resp.json()
                assert "error" not in cancel_payload, cancel_payload
                assert _get_task_state(cancel_payload["result"]) == "TASK_STATE_CANCELED"

                await asyncio.wait_for(cancelled.wait(), timeout=1)

                get_resp = await client.post("/", json=_get_task_body(task_id))
                assert get_resp.status_code == 200, get_resp.text
                get_payload = get_resp.json()
                assert "error" not in get_payload, get_payload
                assert _get_task_state(get_payload["result"]) == "TASK_STATE_CANCELED"
            finally:
                release.set()
                if not send_task.done():
                    with suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(send_task, timeout=1)

    @pytest.mark.asyncio
    async def test_warmup_health_and_card(self, monkeypatch):
        """Warm-up: /health and the agent card respond over the same transport."""
        import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_mod

        # health_check() issues a direct, non-retry probe through the handler's legacy
        # acompletion seam (NOT chat_completion), so stub acompletion here to keep /health
        # healthy offline — no LLM/network in CI.
        async def fake_acompletion(**kwargs):
            return {"choices": [{"message": {"content": "ping"}}]}
        monkeypatch.setattr(litellm_mod, "acompletion", fake_acompletion)

        from pr_agent.mosaico.server import build_app
        app = build_app()
        async with _build_client(app) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["is_healthy"] is True

            card = await client.get("/.well-known/agent-card.json")
            assert card.status_code == 200
            body = card.json()
            assert body["name"] == "PR-Agent Solution Agent"

            # A2A 1.0: supported_interfaces replaces top-level url.
            assert "supportedInterfaces" in body, f"A2A 1.0 card missing supportedInterfaces: {body}"
            assert "url" not in body, f"A2A 1.0 card must not have top-level url: {body}"

            # Observability extension still advertised required over the wire.
            exts = body["capabilities"]["extensions"]
            obs_uri = "https://mosaico-project.eu/extensions/mosaico-observability"
            assert any(
                e["uri"] == obs_uri and e["required"] is True for e in exts
            )

    @pytest.mark.asyncio
    async def test_supplied_diff_completed_with_artifact(self, monkeypatch):
        """RISK 2 proof: a supplied-diff /review POST returns the real review in artifacts.

        The reference agent's pollTask reads task.artifacts — not the completion message.
        This test asserts:
          1. state == TASK_STATE_COMPLETED
          2. artifacts contains our canned-review marker text
        A revert of the add_artifact() call would break assertion 2 (non-vacuity)."""
        import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_mod

        async def fake_chat_completion(self, model, system, user, temperature=0.2, **kwargs):
            return _CANNED_REVIEW_YAML, "stop"

        # Stub ONLY the LLM. Everything above it runs real.
        monkeypatch.setattr(litellm_mod.LiteLLMAIHandler, "chat_completion", fake_chat_completion)

        from pr_agent.mosaico.server import build_app
        app = build_app()
        async with _build_client(app) as client:
            resp = await client.post("/", json=_message_send_body(_DIFF_TEXT))

        assert resp.status_code == 200
        payload = resp.json()
        assert "error" not in payload, f"JSON-RPC error returned: {payload.get('error')}"
        assert "result" in payload, f"no result in response: {payload}"

        state = _get_task_state(payload["result"])
        assert state == "TASK_STATE_COMPLETED", f"task not completed: {payload['result']}"

        # RISK 2 assertion: review text must be in artifacts, not just status.
        text = _extract_artifact_text(payload["result"])
        assert text, "agent returned empty artifacts — review not retrievable by reference agent"
        assert _MARKER in text, f"canned review marker missing from artifacts: {text[:300]!r}"
        assert "(no output produced)" not in text
        assert not text.startswith("Error:")
        # Confirms PRReviewer actually rendered (not a raw YAML passthrough).
        assert "PR Reviewer Guide" in text

    @pytest.mark.asyncio
    async def test_bad_url_yields_failed(self, monkeypatch):
        """Fix C proof: an unfetchable/SSRF-blocked PR URL must yield TASK_STATE_FAILED.

        Non-vacuity: reverting Fix C (completing instead of failing on ok=False) would
        change this result to TASK_STATE_COMPLETED, flipping this test red."""
        import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_mod

        async def fake_chat_completion(self, model, system, user, temperature=0.2, **kwargs):
            return _CANNED_REVIEW_YAML, "stop"

        monkeypatch.setattr(litellm_mod.LiteLLMAIHandler, "chat_completion", fake_chat_completion)

        from pr_agent.mosaico.server import build_app
        app = build_app()
        async with _build_client(app) as client:
            resp = await client.post("/", json=_message_send_body(f"review {_BAD_URL}"))

        assert resp.status_code == 200
        payload = resp.json()
        assert "error" not in payload, f"unexpected JSON-RPC error: {payload.get('error')}"
        assert "result" in payload, f"no result in response: {payload}"

        state = _get_task_state(payload["result"])
        assert state == "TASK_STATE_FAILED", (
            f"bad URL must yield TASK_STATE_FAILED (Fix C), got: {state}"
        )


class TestA2ARoundTripLiveLLM:
    @pytest.mark.skipif(
        _live_llm_creds_absent(),
        reason="live LLM creds (API_BASE + API_KEY) absent; deterministic stubbed test covers the wiring",
    )
    @pytest.mark.asyncio
    async def test_supplied_diff_review_roundtrip_live(self):
        """Same round-trip but against the REAL configured LLM (no stub). Auto-skips when
        the MOSAICO packaging creds are absent. Asserts only that real, non-empty,
        non-error content comes back — content is model-dependent so no marker check."""
        from pr_agent.mosaico.server import build_app
        app = build_app()
        async with _build_client(app) as client:
            resp = await client.post("/", json=_message_send_body(_DIFF_TEXT))

        assert resp.status_code == 200
        payload = resp.json()
        assert "result" in payload, f"no result in response: {payload}"
        state = _get_task_state(payload["result"])
        assert state == "TASK_STATE_COMPLETED", f"live test expected completed: {payload['result']}"
        text = _extract_artifact_text(payload["result"])
        assert text, "live agent returned empty artifacts"
        assert "(no output produced)" not in text
        assert not text.startswith("Error:")


@pytest.fixture
def mosaico_boundary_settings():
    from pr_agent.config_loader import global_settings

    keys = ("MOSAICO.BEARER_TOKENS", "CONFIG.MAX_WEBHOOK_REQUEST_BODY_BYTES")
    before = {key: global_settings.get(key) for key in keys}
    global_settings.set("MOSAICO.BEARER_TOKENS", {"alice": "alice-secret", "bob": "bob-secret"})
    yield global_settings
    for key, value in before.items():
        global_settings.set(key, value)


class TestMosaicoRequestBoundaries:
    @pytest.mark.parametrize("authorization", [
        [], [("Authorization", "Basic alice-secret")], [("Authorization", "Bearer wrong-secret")],
        [("Authorization", "Bearer")], [("Authorization", "Bearer alice-secret extra")],
        [("Authorization", "Bearer alice-secret"), ("Authorization", "Bearer bob-secret")],
    ])
    async def test_unauthorized_calls_reject_before_reading_body_or_running_health(
        self, monkeypatch, mosaico_boundary_settings, authorization,
    ):
        from pr_agent.mosaico import server

        async def must_not_run(*args, **kwargs):
            raise AssertionError("unauthorized caller reached model work")

        async def must_not_read():
            raise AssertionError("unauthorized request body was read")
            yield b""  # make this an async body iterator

        monkeypatch.setattr(server, "health_check", must_not_run)
        monkeypatch.setattr(executor_mod, "route_and_run_result", must_not_run)
        async with _build_client(server.build_app()) as client:
            response = await client.post("/", content=must_not_read(), headers=authorization)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
            assert response.json() == {"detail": "Unauthorized"}
            assert (await client.get("/health", headers=authorization)).status_code == 401

    async def test_public_card_advertises_auth_and_valid_health_remains_live(
        self, monkeypatch, mosaico_boundary_settings,
    ):
        from pr_agent.mosaico import server

        calls = []

        async def healthy():
            calls.append("probe")
            return "OK"

        monkeypatch.setattr(server, "health_check", healthy)
        async with _build_client(server.build_app()) as client:
            card = (await client.get("/.well-known/agent-card.json")).json()
            assert card["securitySchemes"]["bearerAuth"]["httpAuthSecurityScheme"]["scheme"] == "bearer"
            assert "bearerAuth" in card["securityRequirements"][0]["schemes"]
            assert "alice-secret" not in json.dumps(card)
            assert "bob-secret" not in json.dumps(card)
            head = await client.head("/.well-known/agent-card.json")
            assert head.status_code == 200
            assert head.content == b""
            health = await client.get("/health", headers={"Authorization": "bearer alice-secret"})
            assert health.status_code == 200
            assert health.json()["is_healthy"] is True
        assert calls == ["probe"]

    @pytest.mark.parametrize("declared_length", [None, "invalid", "10000000"])
    async def test_declared_and_streamed_body_limits_precede_executor(
        self, monkeypatch, mosaico_boundary_settings, declared_length,
    ):
        from pr_agent.mosaico.server import build_app

        mosaico_boundary_settings.set("CONFIG.MAX_WEBHOOK_REQUEST_BODY_BYTES", 8)

        async def must_not_run(*args, **kwargs):
            raise AssertionError("oversized body reached executor")

        async def chunks():
            yield b"12345678"
            yield b"9"

        monkeypatch.setattr(executor_mod, "route_and_run_result", must_not_run)
        headers = {"Authorization": "Bearer alice-secret"}
        if declared_length is not None:
            headers["Content-Length"] = declared_length
        async with _build_client(build_app()) as client:
            response = await client.post("/", content=chunks(), headers=headers)
        assert response.status_code == 413
        assert response.json() == {"detail": "Request body too large"}

    async def test_exact_body_limit_reaches_real_a2a_executor(self, monkeypatch, mosaico_boundary_settings):
        from pr_agent.mosaico.server import build_app

        body = json.dumps(_message_send_body("review this")).encode()
        mosaico_boundary_settings.set("CONFIG.MAX_WEBHOOK_REQUEST_BODY_BYTES", len(body))

        async def route(text):
            assert text == "review this"
            return RouteResult("review output", True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", route)
        async with _build_client(build_app()) as client:
            response = await client.post("/", content=body, headers={"Authorization": "Bearer alice-secret"})
        assert response.status_code == 200
        assert _extract_artifact_text(response.json()["result"]) == "review output"

    async def test_task_history_and_artifacts_are_scoped_to_authenticated_principal(
        self, monkeypatch, mosaico_boundary_settings,
    ):
        from pr_agent.mosaico import dispatch
        from pr_agent.mosaico.server import build_app

        fetched = []

        async def fetch(url):
            fetched.append(url)
            return _DIFF_TEXT

        async def run_diff(*args, **kwargs):
            return RouteResult("alice private review", True)

        monkeypatch.setattr(dispatch, "_fetch_public_diff", fetch)
        monkeypatch.setattr(dispatch, "_run_on_diff", run_diff)
        alice = {"Authorization": "Bearer alice-secret"}
        bob = {"Authorization": "Bearer bob-secret", "X-User": "alice"}
        async with _build_client(build_app()) as client:
            first = (await client.post(
                "/", json=_message_send_body("Review https://github.com/acme/private-context/pull/1"), headers=alice,
            )).json()["result"]["task"]
            listing = {"jsonrpc": "2.0", "id": "list", "method": "ListTasks", "params": {"includeArtifacts": True}}
            listed = (await client.post("/", json=listing, headers=alice)).json()["result"]
            assert [task["id"] for task in listed["tasks"]] == [first["id"]]
            assert _extract_artifact_text(listed["tasks"][0]) == "alice private review"
            assert listed["tasks"][0]["history"]
            other = (await client.post("/", json=listing, headers=bob)).json()["result"]
            assert not other.get("tasks")
            assert not other.get("totalSize")
            for method in ("GetTask", "CancelTask"):
                request = {"jsonrpc": "2.0", "id": "other", "method": method, "params": {"id": first["id"]}}
                rejected = (await client.post("/", json=request, headers=bob)).json()
                assert "error" in rejected, rejected
                assert rejected["error"]["code"] == -32001
            missing = (await client.post("/", json=_cancel_task_body("missing-task"), headers=bob)).json()
            assert rejected["error"] == missing["error"]
            for headers in (alice, bob):
                subscription = {
                    "jsonrpc": "2.0", "id": "subscribe", "method": "SubscribeToTask", "params": {"id": first["id"]},
                }
                assert (await client.post("/", json=subscription, headers=headers)).json()["error"]["code"] == -32004
            resume = _message_send_body("continue")
            resume["params"]["message"]["taskId"] = first["id"]
            assert (await client.post("/", json=resume, headers=bob)).json()["error"]["code"] == -32001
            bob_follow_up = (await client.post(
                "/", json=_message_send_body("What changed?", context_id=first["contextId"]), headers=bob,
            )).json()["result"]
            assert "requires a PR URL" in _extract_artifact_text(bob_follow_up)
            alice_follow_up = (await client.post(
                "/", json=_message_send_body("What changed?", context_id=first["contextId"]), headers=alice,
            )).json()["result"]
            assert _extract_artifact_text(alice_follow_up) == "alice private review"
        assert fetched == ["https://github.com/acme/private-context/pull/1"] * 2

    async def test_other_principal_cannot_cancel_working_task(self, monkeypatch, mosaico_boundary_settings):
        from pr_agent.mosaico.server import build_app

        started, release = asyncio.Event(), asyncio.Event()

        async def route(text):
            started.set()
            await release.wait()
            return RouteResult("finished", True)

        monkeypatch.setattr(executor_mod, "route_and_run_result", route)
        async with _build_client(build_app()) as client:
            try:
                first = (await client.post(
                    "/", json=_message_send_body("review this", return_immediately=True),
                    headers={"Authorization": "Bearer alice-secret"},
                )).json()["result"]["task"]
                await asyncio.wait_for(started.wait(), timeout=1)
                rejected = (await client.post(
                    "/", json=_cancel_task_body(first["id"]), headers={"Authorization": "Bearer bob-secret"},
                )).json()
                assert "error" in rejected, rejected
                assert rejected["error"]["code"] == -32001
                still_working = (await client.post(
                    "/", json=_get_task_body(first["id"]), headers={"Authorization": "Bearer alice-secret"},
                )).json()["result"]
                assert _get_task_state(still_working) == "TASK_STATE_WORKING"
                canceled = (await client.post(
                    "/", json=_cancel_task_body(first["id"]), headers={"Authorization": "Bearer alice-secret"},
                )).json()["result"]
                assert _get_task_state(canceled) == "TASK_STATE_CANCELED"
                persisted = (await client.post(
                    "/", json=_get_task_body(first["id"]), headers={"Authorization": "Bearer alice-secret"},
                )).json()["result"]
                assert _get_task_state(persisted) == "TASK_STATE_CANCELED"
            finally:
                release.set()

    @pytest.mark.parametrize("params, code", [({"id": "missing-task"}, -32001), ({}, -32602)])
    async def test_cancel_preserves_missing_task_and_required_id_errors(self, mosaico_boundary_settings, params, code):
        from pr_agent.mosaico.server import build_app

        request = {"jsonrpc": "2.0", "id": "cancel", "method": "CancelTask", "params": params}
        async with _build_client(build_app()) as client:
            response = await client.post("/", json=request, headers={"Authorization": "Bearer alice-secret"})
        assert response.json()["error"]["code"] == code
