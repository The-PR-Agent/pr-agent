import copy
import json
from contextlib import contextmanager
from functools import partial
from unittest.mock import AsyncMock, Mock

import httpx
import openai
import pytest
from starlette_context import request_cycle_context

from pr_agent.agent.pr_agent import PRAgent, parse_command
from pr_agent.algo.ai_handlers import agent_ai_handler
from pr_agent.algo.ai_handlers.agent_ai_handler import AgentAIHandler, _request_seed
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.provider_settings import PROVIDER_API_KEY_ENV_VARS
from pr_agent.algo.ai_handlers.request_attribution import PROCESS_SESSION_ID
from pr_agent.algo.review_json_output import review_json_output_path
from pr_agent.algo.run_details import command_failed, get_run_details
from pr_agent.algo.token_budget import AttemptTokenBudget
from pr_agent.algo.token_handler import TokenHandler
from pr_agent.algo.url_safety import IMAGE_NOT_ALIVE_MESSAGE
from pr_agent.commands import ticket_pr_compliance_check as tickets_module
from pr_agent.commands.pr_questions import NO_ANALYZABLE_FILES_NOTE, PRQuestions
from pr_agent.config_loader import _find_repository_root, get_settings
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.plain_diff_provider import PlainDiffGitProvider
from pr_agent.log import get_logger

# Diff-mode settings keys these tests mutate on the process-wide singleton.
_SETTINGS_KEYS = ["plain_diff.content", "plain_diff.output_path", "plain_diff.json_output_path",
                  "config.git_provider", "config.publish_output"]


@pytest.fixture(autouse=True)
def cfg():
    """Restore all diff-mode settings keys after each test (autouse) and expose a
    setter so tests mutate settings through the fixture rather than bare set()
    calls. Keeps the process-wide settings singleton from leaking between tests."""
    s = get_settings()
    saved = {k: s.get(k, None) for k in _SETTINGS_KEYS}

    def _set(key, value):
        s.set(key, value)

    yield _set
    for key, value in saved.items():
        s.set(key, value)


def test_find_repository_root_supports_git_worktree_file(tmp_path, monkeypatch):
    repo_root = tmp_path / "worktree"
    nested = repo_root / "src"
    nested.mkdir(parents=True)
    (repo_root / ".git").write_text("gitdir: /tmp/main/.git/worktrees/worktree\n")
    monkeypatch.chdir(nested)

    assert _find_repository_root() == repo_root


DIFF = """diff --git a/foo.py b/foo.py
index 1111111..2222222 100644
--- a/foo.py
+++ b/foo.py
@@ -1,3 +1,3 @@
 line1
-line2
+line2-changed
 line3
"""


@contextmanager
def _local_diff_request(diff, overrides):
    with request_cycle_context({"settings": copy.deepcopy(get_settings())}):
        for key, value in {
            "config.git_provider": "plain-diff",
            "config.model": "gpt-4o-mini",
            "config.model_weak": "gpt-4o-mini",
            "config.fallback_models": [],
            "config.repo_context_files": [],
            "config.extra_config_url": "",
            "plain_diff.content": diff,
            "plain_diff.output_path": None,
            "plain_diff.json_output_path": None,
            "push_outputs.enable": False,
            **overrides,
        }.items():
            get_settings().set(key, value)
        yield


class _StubAiHandler(BaseAiHandler):
    def __init__(self):
        pass

    @property
    def deployment_id(self):
        return "fake"


def test_provider_end_to_end_files_and_output(cfg, capsys):
    cfg("plain_diff.content", DIFF)
    cfg("plain_diff.output_path", None)
    provider = PlainDiffGitProvider(None)

    # files parsed and content reconstructed where working tree is absent
    files = provider.get_diff_files()
    assert files[0].filename == "foo.py"
    # The causal condition: head_file is empty because foo.py is not on disk
    assert files[0].head_file == ""
    # Consequence: base_file is also empty (patch-only fallback, no reconstruction)
    assert files[0].base_file == ""  # foo.py not on disk -> patch-only fallback

    # output reaches stdout
    provider.publish_comment("## PR Review\n- finding one")
    assert "finding one" in capsys.readouterr().out


def test_provider_writes_structured_review(cfg, tmp_path):
    output = tmp_path / "review.json"
    other_output = tmp_path / "pr-review.json"
    cfg("plain_diff.content", DIFF)
    cfg("plain_diff.output_path", None)
    cfg("plain_diff.json_output_path", str(output))
    provider = PlainDiffGitProvider(None)

    token = review_json_output_path.set(str(other_output))
    try:
        provider.publish_structured_review({"review": {"key_issues_to_review": []}, "usage": {}})
    finally:
        review_json_output_path.reset(token)

    assert json.loads(output.read_text()) == {
        "review": {"key_issues_to_review": []},
        "usage": {},
    }
    assert not other_output.exists()


@pytest.mark.parametrize(("name", "disk", "diff", "head", "base", "marker", "subdir"), (
    ("foo.py", "unrelated working-tree content\n", DIFF, "", "", "+line2-changed", "."),
    ("new.py", "hello\n", "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+hello\n", "hello\n", "", "+hello", "."),
    # An empty working-tree file was read successfully; it is not missing.
    ("foo.py", "", "--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +0,0 @@\n-line1\n-line2\n", "", "line1\nline2\n", "-line1",
     "."),
    *(("foo.py", "line1\nline2-changed\nline3\n", DIFF, "line1\nline2-changed\nline3\n", "line1\nline2\nline3\n",
       "+line2-changed", subdir) for subdir in (".", "pkg/sub")),
))
def test_working_tree_context_for_patch(cfg, tmp_path, monkeypatch, name, disk, diff, head, base, marker, subdir):
    (tmp_path / ".git").mkdir()
    (tmp_path / name).write_text(disk, encoding="utf-8")
    (tmp_path / subdir).mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path / subdir)
    cfg("plain_diff.content", diff)
    cfg("plain_diff.output_path", None)

    file = PlainDiffGitProvider(None).get_diff_files()[0]

    assert (file.filename, file.head_file, file.base_file) == (name, head, base)
    assert marker in file.patch


@pytest.mark.asyncio
@pytest.mark.parametrize("command,filename,response,expected_output", [
    ("/ask What changed?", "foo.py", "The second line changed.", "The second line changed."),
    ("/review", "foo.py", "review:\n  estimated_effort_to_review_[1-5]: 1\n"
                         "  relevant_tests: \"No\"\n  security_concerns: \"No\"\n"
                         "  key_issues_to_review: []\n", "No major issues detected"),
    pytest.param(
        "/review", "build.gradle",
        "review:\n  estimated_effort_to_review_[1-5]: 1\n"
        "  relevant_tests: \"No\"\n  security_concerns: \"No\"\n  key_issues_to_review: []\n",
        "No major issues detected",
        id="review-gradle-build-script",
    ),
    ("/describe", "foo.py", "title: Update the second line\ndescription: The second line changed.\n"
                  "type: [Enhancement]\npr_files: []\n", "The second line changed."),
    pytest.param(
        "/describe", "foo.py",
        "title: Update the second line\ndescription: The second line changed.\n"
        "type: [Enhancement, null]\npr_files:\n- filename: foo.py\n"
        "  changes_title: Update the second line\n  changes_summary: The second line changed.\n"
        "  label: enhancement\n",
        "### **PR Type**\nEnhancement\n",
        id="describe-mixed-type-with-file-summary",
    ),
    pytest.param(
        "/describe --pr_description.publish_labels=true", "foo.py",
        "title: Update the second line\ndescription: The second line changed.\n"
        "type: [Enhancement]\nlabels: [Enhancement, null, {name: Enhancement}, 123, false]\npr_files: []\n",
        "### **Labels**\nEnhancement\n",
        id="describe-mixed-labels-with-publishing-enabled",
    ),
])
async def test_commands_through_diff_provider_mocked_llm(
    tmp_path, monkeypatch, capsys, command, filename, response, expected_output
):
    """Exercise command dispatch, prompt budgeting and final output with only the model stubbed."""
    monkeypatch.chdir(tmp_path)
    calls = []

    class FakeAiHandler(_StubAiHandler):
        async def chat_completion(self, model: str, system: str, user: str,
                                  temperature: float = 0.2, img_path: str = None):
            calls.append({"system": system, "user": user})
            return response, "stop"

    with _local_diff_request(DIFF.replace("foo.py", filename), {
        "config.publish_output": True,
        "pr_reviewer.publish_output_no_suggestions": True,
        "pr_description.use_description_markers": False,
        "pr_description.enable_pr_description": True,
    }):
        assert await PRAgent(ai_handler=FakeAiHandler).handle_request("local_diff", command) is True
        assert command_failed() is False

    assert len(calls) == 1
    assert filename in calls[0]["user"]
    assert "line2-changed" in calls[0]["user"]
    assert expected_output in capsys.readouterr().out


@pytest.mark.parametrize("image", (False, True))
@pytest.mark.parametrize(("tier", "attribution", "headers", "seed"), (
    (None, False, None, -1), ("flex", True, None, "42"), (None, "true", '{"X-LiteLLM-Session-ID": "operator"}', 0),
    ("flex", False, '{"x-litellm-session-id": "operator"}', "abc"),
))
@pytest.mark.parametrize("effort", (None, "medium", "none", "minimal", "bogus"))
async def test_injected_agent_answers_local_diff(
    tmp_path, monkeypatch, capsys, effort, tier, attribution, headers, seed, image,
):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    from langsmith import Client, tracing_context

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "true")
    configured, logger, on = effort is not None, Mock(), bool(attribution)
    image, url, probe = image and configured, "https://example.test/screenshot.png", AsyncMock(return_value=200)
    monkeypatch.setattr("pr_agent.algo.url_safety.with_safe_redirects", probe)
    monkeypatch.setattr("pr_agent.algo.ai_handlers.agent_ai_handler.get_logger", lambda: logger)
    trace_client, requests, clients = Mock(spec=Client), [], []
    model, served = ("openai/gpt-6.1-sol", "gpt-6-luna") if configured else ("openai/gpt-4o", "gpt-4o")
    base = "https://api.openai.com/v1" if configured else "https://agent.invalid/v1"

    def send(request):
        requests.append(request)
        if configured and len(requests) == 1:
            return httpx.Response(400, json={"error": {"message": "fixture", "type": "invalid_request_error"}})
        return httpx.Response(200, json={
            "model": served, "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
            "choices": [{"message": {"role": "assistant", "content": "  The second line changed.  "},
                         "finish_reason": "stop"}],
        })

    def client():
        clients.append(httpx.AsyncClient(transport=httpx.MockTransport(send)))
        return clients[-1]

    factory = partial(AgentAIHandler.from_settings, http_client_factory=client) if configured else partial(
        AgentAIHandler, model=model, base_url=base, api_key="test-key", timeout=15, http_client_factory=client,
    )
    with _local_diff_request(DIFF, {
        "config.model": model, "config.model_weak": model, "config.reasoning_effort": effort,
        "litellm.extra_body": json.dumps({"service_tier": tier}) if tier else None,
        "config.add_user_to_requests": attribution, "litellm.add_session_id_to_requests": attribution,
        "litellm.extra_headers": headers, "config.seed": seed, "config.output_run_cost": image,
        "config.temperature": 0 if configured and seed in ("42", 0) else 0.2,
        "config.fallback_models": [served] if configured else [], "config.publish_output": True,
        **({"openai.key": "test-key", "openai.api_base": base, "config.ai_timeout": 15} if configured else {}),
        "config.system_instructions": "Protected test instructions.",
    }), tracing_context(enabled=True, client=trace_client):
        command = "/ask What changed?" + (f" ![image]({url})" if image else "")
        assert await PRAgent(ai_handler=factory).handle_request("local_diff", command) is True
        run = get_run_details()
        assert (run.num_ai_calls, run.prompt_tokens, run.completion_tokens, run.total_tokens) == (1, 1, 2, 3)
        assert run.fallback_used is configured
        assert run.cost_status == ("complete" if image else "unavailable")

    assert not trace_client.method_calls
    assert len(clients) == len(requests) and all(client.is_closed for client in clients)
    models = [model.removeprefix("openai/"), served] if configured else [served]
    expected = {None: [None], "none": ["low", "none"], "minimal": ["low"] * 2}.get(effort, ["medium"] * 2)
    wire_user = '{"command":"ask","pr_url":"local_diff"}' if configured and on else None
    sid = "operator" if headers else "pr-agent-local_diff-9bf64587beca635b"
    session = [sid] if configured and (on or headers) else []
    wire_seed = {"42": 42, 0: 0}.get(seed) if configured else None  # the explicit constructor ignores config.seed
    for request, wire_model, wire_effort in zip(requests, models, expected, strict=True):
        payload = json.loads(request.content)
        wire = (payload["model"], *map(payload.get, ("reasoning_effort", "service_tier", "user", "seed")))
        assert wire == (wire_model, wire_effort, tier if configured else None, wire_user, wire_seed)
        assert ("seed" in payload, payload.get("temperature")) == (wire_seed is not None, None if configured else 0.2)
        assert request.headers.get_list("x-litellm-session-id") == session
        assert str(request.url) == f"{base}/chat/completions"
        assert request.headers.get_list("authorization") == ["Bearer test-key"]
        assert request.extensions["timeout"]["read"] == 15
        system, user = payload["messages"]
        assert system["role"] == "system" and "Protected test instructions." in system["content"]
        parts = user["content"] if image else [{"text": user["content"]}]
        assert user["role"] == "user" and "line2-changed" in parts[0]["text"]
        assert parts[1:] == ([{"type": "image_url", "image_url": {"url": url}}] if image else [])
    assert [call.args[1] for call in probe.await_args_list] == ([url] * len(requests) if image else [])  # per attempt
    assert "The second line changed." in capsys.readouterr().out
    assert ("Invalid reasoning_effort 'bogus'" in str(logger.warning.call_args_list)) is (effort == "bogus")
    logs = str(logger.method_calls)  # one log per model attempt, none at construction or for the explicit constructor
    assert logs.count("Ignoring invalid config.seed") == 2 * (configured and seed == "abc")
    assert logs.count("Using fixed seed") == 2 * (configured and seed in ("42", 0))


@pytest.mark.parametrize(("version", "model"), ((None, "gpt-6.1-sol"), ("2024-06-01", "gpt-4o"), ("v1", "gpt-4o")))
@pytest.mark.parametrize(("flag", "sent"), (("FALSE", False), ("yes", True), ("maybe", False)))
@pytest.mark.parametrize("pr_url", (None, "https://synthetic:fixture-token@github.com/owner/repo/pull/123"))
async def test_configured_agent_reads_string_attribution_flags(flag, sent, pr_url, version, model):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    reply = {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    send = Mock(return_value=httpx.Response(200, json={"choices": [reply]}))
    with _local_diff_request(DIFF, {
        "config.model": model, "config.model_weak": None, "config.fallback_models": [],
        "openai.key": "test-key", "config.add_user_to_requests": flag, "litellm.add_session_id_to_requests": flag,
        "config.seed": 42, **({"openai.api_type": "azure", "openai.api_version": version,
                               "openai.api_base": "https://azure.invalid", "openai.deployment_id": "blue"}
                              if version else {}),
    }), get_logger().contextualize(command="ask" if pr_url else None, pr_url=pr_url):
        handler = AgentAIHandler.from_settings(lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)))
        await handler.chat_completion(model, "system", "user", 0)
        await handler.probe_completion(model)
        assert not version or handler.get_model_token_limits(model) == (128_000, None)
    chat, probe = [json.loads(record.args[0].content) for record in send.call_args_list]
    assert (chat["seed"], "seed" in probe) == (42, False)
    assert chat["model"] == probe["model"] == ("blue" if version else model)
    user = {"command": "ask", "pr_url": "https://github.com/owner/repo/pull/123"} if sent and pr_url else None
    assert ("user" in chat, "user" in probe, json.loads(chat.get("user", "null"))) == (user is not None, False, user)
    session = "pr-agent-github-com-owner-repo-pull-123-b065a0b1d1c7b721" if pr_url else PROCESS_SESSION_ID
    session_headers = [record.args[0].headers.get("x-litellm-session-id") for record in send.call_args_list]
    assert session_headers == [session if sent else None] * 2


@pytest.mark.parametrize(("version", "path", "token"), (
    ("2025-04-01-preview", "/openai/responses", None), ("v1", "/openai/v1/responses", "entra-token"),
))
async def test_configured_agent_sends_azure_responses_text_only(monkeypatch, version, path, token):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    text = {"type": "output_text", "text": "ok", "annotations": []}
    done = {"id": "r", "object": "response", "created_at": 0, "model": "gpt-4o", "status": "completed", "output": [
        {"id": "m", "type": "message", "role": "assistant", "status": "completed", "content": [text]}]}
    send = Mock(side_effect=[httpx.Response(400, json={"error": {"message": "x"}}),
                             httpx.Response(200, json=done), httpx.Response(200, json=done)])
    monkeypatch.setenv("AZURE_AD_TOKEN", token or "")
    model = "azure/responses/gpt-4o"
    base = {"config.model": model, "config.model_weak": None, "config.fallback_models": [],
            "openai.api_type": "azure", "openai.api_version": version, "openai.api_base": "https://azure.invalid",
            "config.custom_model_max_tokens": 128_000, "openai.key": None if token else "test-key"}
    with _local_diff_request(DIFF, base):
        handler = AgentAIHandler.from_settings(lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)))
        with pytest.raises(openai.BadRequestError):
            await handler.chat_completion(model, "system", "user", 0)
        assert (await handler.chat_completion(model, "system", "user", 0))[0] == "ok"
        assert handler.get_model_token_limits(model) == (128_000, None)
        await handler.probe_completion(model)
    _, chat, probe = (call.args[0] for call in send.call_args_list)
    for request in (chat, probe):
        assert str(request.url) == f"https://azure.invalid{path}?api-version={version}"
        assert request.headers["authorization" if token else "api-key"] == (f"Bearer {token}" if token else "test-key")
    chat_body = json.loads(chat.content)
    assert (chat_body["model"], chat_body["instructions"]) == ("gpt-4o", "system")
    assert json.loads(probe.content) == {"model": "gpt-4o", "max_output_tokens": 16, "input": [
        {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "Say ping"}]},
    ]}
    for override in ({"openai.deployment_id": "blue"}, {"openai.api_base": "https://azure.invalid/other"}):
        with _local_diff_request(DIFF, {**base, **override}), pytest.raises(ValueError, match="Azure"):
            AgentAIHandler.from_settings()


@pytest.mark.parametrize(("version", "status"), (("2024-06-01", 200), ("v1", 200), ("v1", 400)))
async def test_configured_agent_exchanges_azure_oidc_assertion(monkeypatch, version, status):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    reply = {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    send = Mock(side_effect=lambda r: httpx.Response(status, json={"access_token": "entra", "expires_in": 3600})
                if "oauth2" in r.url.path else httpx.Response(200, json={"choices": [reply]}))
    env = {"AZURE_AD_TOKEN": "oidc/env/OIDC", "OIDC": f"assertion-{version}-{status}", "AZURE_CLIENT_ID": "client",
           "AZURE_TENANT_ID": "tenant", "AZURE_AUTHORITY_HOST": "https://entra.invalid"}
    [monkeypatch.setenv(name, value) for name, value in env.items()]
    [monkeypatch.delenv(name, raising=False) for name in ("AZURE_CLIENT_SECRET", "AZURE_USERNAME", "AZURE_SCOPE")]
    base = {"config.model": "gpt-4o", "config.model_weak": None, "config.fallback_models": [], "openai.key": None,
            "openai.api_type": "azure", "openai.api_version": version, "openai.api_base": "https://azure.invalid"}
    with _local_diff_request(DIFF, base):
        handler = AgentAIHandler.from_settings(lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)))
        if status == 400:
            with pytest.raises(openai.BadRequestError, match="Azure OIDC token exchange failed"):
                await handler.chat_completion("gpt-4o", "system", "user", 0)
            send.assert_called_once()
            return
        assert (await handler.chat_completion("gpt-4o", "system", "user", 0))[0] == "ok"
        await handler.probe_completion("gpt-4o")
    exchange, *models = (call.args[0] for call in send.call_args_list)
    assert (str(exchange.url), f"assertion-{version}-{status}".encode() in exchange.content) == (
        "https://entra.invalid/tenant/oauth2/v2.0/token", True)
    assert [m.headers["authorization"] for m in models] == ["Bearer entra"] * 2
    for name, value in (("AZURE_CLIENT_SECRET", "s"), ("AZURE_AD_TOKEN", "oidc/file/x"),
                        ("AZURE_AD_TOKEN", "oidc/env/")):
        monkeypatch.setenv(name, value)
        with _local_diff_request(DIFF, base), pytest.raises(ValueError, match="Azure"):
            AgentAIHandler.from_settings()


async def test_configured_agent_stops_on_dead_image_and_explicit_agent_stays_text_only(monkeypatch):
    pytest.importorskip("langchain.agents")
    pytest.importorskip("langchain_openai")
    url, seen = "https://example.test/a.png", []
    monkeypatch.setattr("pr_agent.algo.url_safety.with_safe_redirects", AsyncMock(return_value=404))

    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(lambda request: seen.append(request)))

    with _local_diff_request(DIFF, {
        "config.model": "gpt-6.1-sol", "config.model_weak": None, "config.fallback_models": [],
        "openai.key": "test-key",
    }):
        configured = AgentAIHandler.from_settings(factory)
    explicit = AgentAIHandler(
        model="gpt-4o", base_url="https://agent.invalid/v1", api_key="test-key", timeout=5, http_client_factory=factory,
    )
    assert await configured.chat_completion("gpt-6.1-sol", "s", "u", img_path=url) == (IMAGE_NOT_ALIVE_MESSAGE, "error")
    with pytest.raises(ValueError, match="text prompts"):
        await explicit.chat_completion("gpt-4o", "s", "u", img_path=url)
    assert not seen and explicit.build_request_messages("gpt-4o", "s", "u", image_path=url)[1]["content"] == "u"


@pytest.mark.parametrize(("setting", "temperature", "seed"), (
    ("42", 0, 42), (0, -0.3, 0), (-5, 0.2, None), ("abc", 0.2, None), (True, 0.0, None),
    ("42", 0.2, "legacy"), (0, 1, "legacy"), (7, 1e-9, "legacy"),
))
def test_configured_seed_follows_legacy(setting, temperature, seed):
    if seed != "legacy":
        assert _request_seed(setting, temperature, "gpt-6.1-sol") == seed
        return
    with pytest.raises(openai.APIError, match=r"Seed \(\d+\) is not supported with temperature") as raised:
        _request_seed(setting, temperature, "gpt-6.1-sol")
    assert isinstance(raised.value.__cause__, ValueError)


@pytest.fixture
def ask_with_stubbed_ticket_source(tmp_path, monkeypatch):
    """Use local diff input; replace remote ticket retrieval and the model, not Ask's processing."""
    monkeypatch.chdir(tmp_path)
    calls = []
    source = AsyncMock(return_value=[])
    monkeypatch.setattr(tickets_module, "extract_tickets", source)

    class FakeAiHandler(_StubAiHandler):
        def get_output_token_reserve(self, model, default):
            return 1600

        def build_request_messages(self, model, system_prompt, user_prompt, *, image_path=None):
            messages = super().build_request_messages(model, system_prompt, user_prompt)
            if image_path:
                messages[1]["content"] = [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_path}},
                ]
            return messages

        async def chat_completion(self, model, system, user, temperature=0.2, img_path=None):
            calls.append({"model": model, "system": system, "user": user, "image": img_path})
            if model == "gpt-4o":
                raise TimeoutError("Primary model unavailable")
            return "The change implements the requirement.", "stop"

    with _local_diff_request(DIFF, {
        "config.publish_output": True,
        "config.image_input_token_allowance": 4096,
        "pr_reviewer.require_ticket_analysis_review": False,
        "related_tickets": [],
    }):
        yield PRAgent(ai_handler=FakeAiHandler), calls, source


@pytest.mark.parametrize("enabled", [None, "false", True], ids=["default-off", "string-false", "opt-in"])
async def test_ask_ticket_context_is_opt_in(ask_with_stubbed_ticket_source, enabled, capsys):
    agent, calls, source = ask_with_stubbed_ticket_source
    ticket = {
        "ticket_url": "https://example.test/issues/123",
        "title": "Linked requirement",
        "body": "The ticket body specifies an acceptance criterion.",
        "requirements": "A separately supplied requirement.",
    }
    source.return_value = [ticket]
    foreign_ticket = {
        "ticket_url": "u/foreign", "title": "Another PR's ticket", "body": "Unrelated cached requirement."
    }
    get_settings().set("related_tickets", [foreign_ticket])
    command = "/ask Which requirement does this change implement?"
    if enabled is not None:
        get_settings().set("pr_questions.use_ticket_context", enabled)

    assert await agent.handle_request("local_diff", command) is True
    assert command_failed() is False
    assert len(calls) == 1
    assert "line2-changed" in calls[0]["user"]
    for value in ticket.values():
        assert (value in calls[0]["user"]) is (enabled is True)
    assert foreign_ticket["body"] not in calls[0]["user"]
    assert get_settings().get("related_tickets") == [foreign_ticket]
    assert source.await_count == int(enabled is True)
    assert "The change implements the requirement." in capsys.readouterr().out


async def test_ask_comment_cannot_enable_ticket_lookups(ask_with_stubbed_ticket_source):
    agent, calls, source = ask_with_stubbed_ticket_source

    assert await agent.handle_request(
        "local_diff", "/ask What changed? --pr_questions.use_ticket_context=true"
    ) is False
    source.assert_not_awaited()
    assert calls == []


async def test_ask_ticket_fetch_failure_preserves_diff_answer(ask_with_stubbed_ticket_source):
    agent, calls, source = ask_with_stubbed_ticket_source
    get_settings().set("pr_questions.use_ticket_context", True)
    get_settings().set("config.model_weak", "gpt-4o")
    get_settings().set("config.fallback_models", ["gpt-4o-mini"])
    source.side_effect = RuntimeError("Ticket source unavailable")

    assert await agent.handle_request("local_diff", "/ask What changed?") is True
    assert command_failed() is False
    assert [call["model"] for call in calls] == ["gpt-4o", "gpt-4o-mini"]
    assert all("line2-changed" in call["user"] for call in calls)
    assert all("Linked ticket context" not in call["user"] for call in calls)
    assert source.await_count == 1


@pytest.mark.parametrize("has_tickets", [True, False], ids=["bounded-tickets", "unavailable-tickets"])
async def test_ask_ticket_context_preserves_diff_across_image_fallback(
    ask_with_stubbed_ticket_source, monkeypatch, has_tickets
):
    agent, calls, source = ask_with_stubbed_ticket_source
    limits = {"gpt-4o": 20000, "gpt-4o-mini": 11000}
    monkeypatch.setattr("pr_agent.algo.token_budget.get_max_tokens", lambda model, **_: limits[model])
    monkeypatch.setattr(
        PRQuestions, "_load_conversation_history", lambda self: "1. Reviewer: Keep the original contract."
    )
    get_settings().set("config.model_weak", "gpt-4o")
    get_settings().set("config.fallback_models", ["gpt-4o-mini"])
    get_settings().set("plain_diff.content", "--- /dev/null\n+++ b/foo.py\n@@ -0,0 +1,200 @@\n" + "".join(
        f"+value_{index} = compute_requirement({index})\n" for index in range(200)
    ))
    source.return_value = [
        {"ticket_url": "u/1", "title": "Short ticket", "body": "Retain this acceptance criterion."},
        {"ticket_url": "u/2", "title": "Remaining-budget ticket", "body": "remaining_budget_requirement " * 500},
        {"ticket_url": "u/3", "title": "Long ticket", "body": "important_requirement " * 750},
    ] if has_tickets else []
    original_tickets = copy.deepcopy(source.return_value)
    command = "/ask Does the change meet the requirements? ![image](https://example.test/screenshot.png)"

    assert await agent.handle_request("local_diff", command) is True
    assert command_failed() is False
    baseline = list(calls)
    calls.clear()
    get_settings().set("pr_questions.use_ticket_context", True)
    assert await agent.handle_request("local_diff", command) is True
    assert command_failed() is False

    assert [call["model"] for call in calls] == ["gpt-4o", "gpt-4o-mini"]
    assert source.await_count == 1
    assert source.return_value == original_tickets
    for before, after in zip(baseline, calls, strict=True):
        assert after["image"] == "https://example.test/screenshot.png"
        assert after["system"] == before["system"]
        # All original context precedes the optional ticket section.
        assert after["user"].split("\n\nLinked ticket context")[0].split("\n\nResponse to")[0] == (
            before["user"].split("\n\nResponse to")[0]
        )
        assert "value_199" in after["user"]
        assert "Keep the original contract." in after["user"]
    if has_tickets:
        assert "Long ticket" in calls[0]["user"]
        assert "Short ticket" in calls[1]["user"]
        assert "Remaining-budget ticket" in calls[1]["user"]
        assert "Long ticket" not in calls[1]["user"]
        assert "1 additional related ticket(s) were omitted" in calls[1]["user"]
    else:
        assert calls == baseline
    assert get_settings().get("related_tickets") == []


async def test_ask_skips_ticket_source_without_analyzable_diff(ask_with_stubbed_ticket_source, capsys):
    agent, calls, source = ask_with_stubbed_ticket_source
    get_settings().set("plain_diff.content", DIFF.replace("foo.py", "package-lock.json"))

    get_settings().set("pr_questions.use_ticket_context", True)
    assert await agent.handle_request("local_diff", "/ask What changed?") is True

    source.assert_not_awaited()
    assert calls == []
    assert NO_ANALYZABLE_FILES_NOTE in capsys.readouterr().out


async def test_ask_keeps_answer_when_ticket_omission_notice_cannot_fit(ask_with_stubbed_ticket_source, monkeypatch):
    agent, calls, source = ask_with_stubbed_ticket_source
    monkeypatch.setattr("pr_agent.algo.token_budget.get_max_tokens", lambda model, **_: 5000)
    # Custom templates can make even the zero-ticket omission notice too large.
    get_settings().set("pr_questions_prompt.user", get_settings().pr_questions_prompt.user.replace(
        "Context notice:", "omission detail " * 5000 + "Context notice:"
    ))
    source.return_value = [{"ticket_url": "u/1", "title": "Large ticket", "body": "requirement " * 10000}]
    command = "/ask What changed?"
    assert await agent.handle_request("local_diff", command) is True
    baseline = list(calls)
    calls.clear()

    get_settings().set("pr_questions.use_ticket_context", True)
    assert await agent.handle_request("local_diff", command) is True

    assert command_failed() is False
    source.assert_awaited_once()
    assert calls == baseline


async def test_ask_keeps_ticket_prefix_when_full_context_exactly_fills_budget(
    ask_with_stubbed_ticket_source, monkeypatch
):
    agent, calls, source = ask_with_stubbed_ticket_source
    source.return_value = [
        {"ticket_url": "u/1", "title": "First requirement", "body": "Keep this useful requirement."},
        {"ticket_url": "u/2", "title": "Large requirement", "body": "requirement " * 2000},
    ]
    get_settings().set("pr_questions.use_ticket_context", True)
    command = "/ask What changed?"
    assert await agent.handle_request("local_diff", command) is True
    counter = AttemptTokenBudget.for_attempt("gpt-4o-mini", TokenHandler(None, {}, "", "", model="gpt-4o-mini"))
    exact_limit = counter.count_request_tokens(calls[0]["system"], calls[0]["user"]) + 1600
    monkeypatch.setattr("pr_agent.algo.token_budget.get_max_tokens", lambda model, **_: exact_limit)
    calls.clear()

    assert await agent.handle_request("local_diff", command) is True

    assert command_failed() is False
    assert len(calls) == 1
    assert "First requirement" in calls[0]["user"]
    assert "Large requirement" not in calls[0]["user"]
    assert "1 additional related ticket(s) were omitted" in calls[0]["user"]


@pytest.mark.asyncio
@pytest.mark.parametrize("command,response,description", [
    ("/ask What changed?", "The approval threshold changed.",
     "Invoices above the limit need manager approval."),
    ("/review", "review:\n  estimated_effort_to_review_[1-5]: 1\n"
                "  relevant_tests: 'No'\n  security_concerns: 'No'\n  key_issues_to_review: []\n",
     "Invoices above the limit need manager approval."),
    pytest.param(
        "/review", "review:\n  estimated_effort_to_review_[1-5]: 1\n"
                   "  relevant_tests: 'No'\n  security_concerns: 'No'\n  key_issues_to_review: []\n",
        "Require displaying the label File Walkthrough in the UI",
        id="review-preserves-literal-file-walkthrough",
    ),
    ("/describe", "title: Generated title\ndescription: Approval now required.\n"
                  "type: [Enhancement]\npr_files: []\n",
     "### **Description**\nInvoices above the limit need manager approval."),
])
async def test_plain_diff_cli_context_reaches_command_prompts(tmp_path, monkeypatch, command, response, description):
    """Command settings must reach prompts even after the provider has been cached."""
    monkeypatch.chdir(tmp_path)
    prompts = []

    class FakeAiHandler(_StubAiHandler):
        async def chat_completion(self, model: str, system: str, user: str,
                                  temperature: float = 0.2, img_path: str = None):
            prompts.append(system + "\n" + user)
            return response, "stop"

    with _local_diff_request(DIFF, {
        "plain_diff.title": None,
        "plain_diff.description": None,
        "pr_description.use_description_markers": False,
        "pr_description.enable_pr_description": True,
    }):
        cached_provider = get_git_provider_with_context("local_diff")
        assert cached_provider.pr.title == "Local diff review"
        request = [*parse_command(command),
                   f'--plain_diff.title={json.dumps("Require approval for invoices")}',
                   f'--plain_diff.description={json.dumps(description)}']

        assert await PRAgent(ai_handler=FakeAiHandler).handle_request("local_diff", request) is True
        assert cached_provider.pr.title == "Require approval for invoices"

    assert len(prompts) == 1
    assert "Require approval for invoices" in prompts[0]
    assert description in prompts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("command,partial,complete,partial_marker,complete_marker", [
    (
        "/describe",
        "type: [Enhancement]\ntitle: Increment\ndescription: TRUNCATED_DESCRIPTION",
        "type: [Enhancement]\ntitle: Increment\ndescription: COMPLETE_DESCRIPTION\npr_files: []\n",
        "TRUNCATED_DESCRIPTION", "COMPLETE_DESCRIPTION",
    ),
    (
        "/add_docs",
        'Code Documentation:\n- relevant file: foo.py\n  relevant line: 1\n  doc placement: after\n'
        '  documentation: |\n    """\n    TRUNCATED_DOCSTRING\n',
        'Code Documentation:\n- relevant file: foo.py\n  relevant line: 1\n  doc placement: after\n'
        '  documentation: |\n    """\n    COMPLETE_DOCSTRING\n    """\n',
        "TRUNCATED_DOCSTRING", "COMPLETE_DOCSTRING",
    ),
    (
        "/generate_labels", "labels: [Enhancement]\n", "labels: [Bug fix]\n",
        "## PR Labels:\nEnhancement", "## PR Labels:\nBug fix",
    ),
    (
        "/update_changelog", "### Fixed\n- TRUNCATED_CHANGELOG", "### Fixed\n- COMPLETE_CHANGELOG\n",
        "TRUNCATED_CHANGELOG", "COMPLETE_CHANGELOG",
    ),
], ids=["describe", "add-docs", "generate-labels", "update-changelog"])
@pytest.mark.parametrize("finish_reasons", [
    pytest.param(["stop"], id="complete-primary"),
    pytest.param(["length", "stop"], id="complete-fallback"),
    pytest.param(["length", "length"], id="fallback-exhausted"),
])
async def test_publishing_commands_reject_truncated_responses(
    tmp_path, monkeypatch, capsys, command, partial, complete, partial_marker, complete_marker, finish_reasons,
):
    """Keep parseable truncated output out of publication through the real command flow."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".git").mkdir()
    head = "def increment(x):\n    return x + 1\n"
    (tmp_path / "foo.py").write_text(head, encoding="utf-8")
    diff = (
        "diff --git a/foo.py b/foo.py\n--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +1,2 @@\n"
        " def increment(x):\n-    return x\n+    return x + 1\n"
    )
    calls = []

    class FakeAiHandler(_StubAiHandler):
        async def chat_completion(self, model, system, user, temperature=0.2, img_path=None):
            reason = finish_reasons[len(calls)]
            calls.append((model, user))
            return (partial if reason == "length" else complete), reason

    succeeded = finish_reasons[-1] == "stop"
    with _local_diff_request(diff, {
        "config.fallback_models": ["gpt-4o"],
        "config.publish_output": True,
        "config.publish_output_progress": False,
        "config.propagate_command_errors": False,
        "config.enable_custom_labels": False,
        "pr_description.use_description_markers": False,
        "pr_description.enable_pr_description": True,
        "pr_description.enable_semantic_files_types": True,
    }):
        result = await PRAgent(ai_handler=FakeAiHandler).handle_request("local_diff", command)
        if succeeded:
            assert result is True
            assert command_failed() is False
        else:
            assert result is False or command_failed()

    assert [model for model, _ in calls] == ["gpt-4o-mini", "gpt-4o"][:len(finish_reasons)]
    assert all("return x + 1" in user for _, user in calls)
    output = capsys.readouterr().out
    assert partial_marker not in output
    assert (complete_marker in output) is succeeded
    if command == "/add_docs" and succeeded:
        suggestion = output.split("```suggestion\n", 1)[1].split("\n```", 1)[0]
        compile(suggestion + "\n" + head.split("\n", 1)[1], "foo.py", "exec")


_COMPLETE_REVIEW = (
    "review:\n  estimated_effort_to_review_[1-5]: '1'\n  score: '90'\n  relevant_tests: 'No'\n"
    "  key_issues_to_review: []\n  security_concerns: 'No'\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("response,finish_reason,expected_failure", [
    pytest.param(_COMPLETE_REVIEW, "stop", False, id="complete"),
    pytest.param(_COMPLETE_REVIEW, "length", True, id="truncated-complete-looking"),
    pytest.param(
        "review:\n  key_issues_to_review:\n  - relevant_file: foo.py\n    issue_header: Bug\n"
        "    issue_content: |\n      The call fails because",
        "length",
        True,
        id="truncated-parseable-yaml",
    ),
])
async def test_improve_alias_rejects_truncated_responses_through_diff_provider(
    tmp_path, monkeypatch, capsys, response, finish_reason, expected_failure
):
    """Verify /improve, which runs /review, rejects truncated output even when YAML parses."""
    monkeypatch.chdir(tmp_path)
    calls = []

    class FakeAiHandler(_StubAiHandler):
        async def chat_completion(self, model: str, system: str, user: str,
                                  temperature: float = 0.2, img_path: str = None):
            calls.append(user)
            return response, finish_reason

    with _local_diff_request(DIFF, {
        "config.publish_output": True,
        "config.publish_output_progress": False,
        "config.propagate_command_errors": False,
        "config.is_auto_command": False,
        "pr_reviewer.publish_review_failure_comment": True,
    }):
        assert await PRAgent(ai_handler=FakeAiHandler).handle_request("local_diff", "/improve") is True
        assert command_failed() is expected_failure

    assert len(calls) == 1
    assert "line2-changed" in calls[0]
    output = capsys.readouterr().out
    assert ("Failed to review PR" in output) is expected_failure


_ROUTES = {  # model: (provider, the environment variable that supplies its credential); no provider is a deferral
    "gpt-6.1-sol": ("openai", "OPENAI_API_KEY"), "openai/responses/gpt-6.1-sol": ("openai", "OPENAI_API_KEY"),
    "gpt-4o": ("azure", "AZURE_API_KEY"), "anthropic/claude-sonnet-5": ("anthropic", "ANTHROPIC_API_KEY"),
    "gemini/gemini-2.5-pro": ("gemini", "GEMINI_API_KEY"), "openrouter/auto": ("openrouter", "OPENROUTER_API_KEY"),
    "mistral/mistral-small-latest": ("mistral", "MISTRAL_API_KEY"), "xai/grok-4.6": ("xai", "XAI_API_KEY"),
    "deepseek/deepseek-v4-pro": ("deepseek", "DEEPSEEK_API_KEY"),
    "cerebras/gpt-oss-120b": ("cerebras", "CEREBRAS_API_KEY"),
    "together_ai/meta-models/Muse-Glimmer-30B": ("together_ai", "TOGETHER_API_KEY"),
    "fireworks_ai/accounts/fireworks/models/gpt-oss-120b": ("fireworks_ai", "FIREWORKS_API_KEY"),
    "vercel_ai_gateway/gpt-4o": ("vercel_ai_gateway", "VERCEL_OIDC_TOKEN"),
    "bedrock_mantle/openai.gpt-oss-120b": ("bedrock_mantle", "BEDROCK_MANTLE_API_KEY"),
    "bedrock/converse/anthropic.claude-3-5-sonnet-20240620-v1:0": ("bedrock", "AWS_ACCESS_KEY_ID"),
    "ollama/qwen3.8:27b": (None, None), "vertex_ai/gemini-2.5-pro": (None, None), "gpt-5": (None, None),
}


@pytest.mark.parametrize("model", _ROUTES)
def test_native_capture_reports_a_missing_or_placeholder_credential_by_constant_names(monkeypatch, model):
    provider, name = _ROUTES[model]
    names = {*sum(PROVIDER_API_KEY_ENV_VARS.values(), ()), "AWS_ACCESS_KEY_ID", "OPENAI_BASE_URL", "AZURE_AD_TOKEN",
             "ANTHROPIC_AUTH_TOKEN"}
    [monkeypatch.delenv(variable, raising=False) for variable in names]
    azure = {"openai.api_type": "azure", "openai.api_base": "https://azure.invalid"} if provider == "azure" else {}
    monkeypatch.setattr(httpx.AsyncClient, "__init__", client := Mock(return_value=None))
    with _local_diff_request(DIFF, {"config.model": model, "config.model_weak": None, "openai.key": None, **azure}):
        for placeholder in (False, True):
            if placeholder and provider:
                monkeypatch.setenv(name, "dummy_key")
            status = agent_ai_handler.missing_credential()
            assert (status and (status.provider, status.placeholder)) == ((provider, placeholder) if provider else None)
            if status:
                assert status.__traceback__ is None and name in status.sources and "dummy_key" not in str(status)
    client.assert_not_called()


@pytest.mark.parametrize("streaming", [False, True])
async def test_configured_openai_provider_accepts_mosaico_model_spelling(monkeypatch, streaming):
    from pr_agent.mosaico.env_bridge import apply_mosaico_env
    from tests.unittest.test_litellm_api_key_guard import _sdk_chat_event, _sdk_chat_response

    model = "gpt-6.1-sol"
    monkeypatch.setenv("MODEL_NAME", model)
    monkeypatch.setenv("API_BASE", "https://api.openai.com/v1")
    monkeypatch.setenv("API_KEY", "fixture-key")
    sent = []

    def send(request):
        sent.append(request)
        if streaming:
            data = _sdk_chat_event({"role": "assistant", "content": "ok"}, "stop", model=model)
            return httpx.Response(200, content=data + b"data: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})
        return _sdk_chat_response(request, model=model)

    with _local_diff_request(DIFF, {
        "config.model_weak": None, "litellm.custom_llm_provider": "openai",
        "litellm.force_streaming_custom_llm_provider": "openai",
        "litellm.force_streaming_api_base_substrings": ["api.openai.com"] if streaming else [],
    }):
        apply_mosaico_env()
        configured_model = get_settings().config.model
        assert configured_model == f"openai/{model}"
        handler = AgentAIHandler.from_settings(lambda: httpx.AsyncClient(transport=httpx.MockTransport(send)))
        assert await handler.chat_completion(configured_model, "system", "user") == ("ok", "stop")

    assert len(sent) == 1 and str(sent[0].url) == "https://api.openai.com/v1/chat/completions"
    payload = json.loads(sent[0].content)
    assert payload["model"] == model and payload.get("stream", False) is streaming
