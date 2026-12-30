"""Regression tests for provider-independent /help behavior."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pr_agent.commands import pr_help_message as pr_help_message_module
from pr_agent.commands.pr_help_message import PRHelpMessage
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.bitbucket_provider import BitbucketProvider
from pr_agent.git_providers.bitbucket_server_provider import BitbucketServerProvider
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

INTERACTIVE_MARKER = "Trigger Interactively"
PLAIN_TABLE_MARKER = "| Command  | Description |"
UNSUPPORTED_MARKER = "requires gfm markdown"
CURRENT_DOCS_URL = "https://docs.pr-agent.ai"
RETIRED_DOCS_HOSTS = ("qodo-merge-docs.qodo.ai", "pr-agent-docs.codium.ai")


class StubProvider:
    """A provider that is none of the concrete classes the command used to branch on."""

    def __init__(self, gfm_markdown: bool, markdown_tables: bool = False, checkbox_commands: bool = False):
        self.pr_url = "https://example.com/org/repo/pull/1"
        self._gfm_markdown = gfm_markdown
        self._markdown_tables = markdown_tables
        self._checkbox_commands = checkbox_commands
        self.published = []

    def is_supported(self, capability: str) -> bool:
        return self._gfm_markdown if capability == "gfm_markdown" else True

    def supports_markdown_tables(self) -> bool:
        return self._markdown_tables

    def supports_checkbox_commands(self) -> bool:
        return self._checkbox_commands

    def publish_comment(self, pr_comment: str, is_temporary: bool = False):
        self.published.append(pr_comment)


class StubAiHandler:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def chat_completion(self, *, model, temperature, system, user):
        self.calls.append({"model": model, "system": system, "user": user})
        if self.error:
            raise self.error
        return self.response, "stop"


class StubTokenHandler:
    @staticmethod
    def count_tokens(text):
        return len(text)


async def run_walkthrough(provider) -> str:
    command = PRHelpMessage.__new__(PRHelpMessage)
    command.git_provider = provider
    command.question_str = ""
    command.return_as_string = False
    await command.run()
    assert len(provider.published) == 1
    return provider.published[0]


def build_question_command(tmp_path, monkeypatch, handler):
    package_root = tmp_path / "package"
    docs_path = package_root / "docs" / "docs"
    review_doc = docs_path / "commands" / "review.md"
    review_doc.parent.mkdir(parents=True)
    review_doc.write_text("# Automatic review\n\nEnable automatic review in the repository settings.", encoding="utf-8")

    source_path = package_root / "pr_agent" / "commands" / "pr_help_message.py"
    monkeypatch.setattr(pr_help_message_module, "Path", lambda _: source_path)

    command = PRHelpMessage.__new__(PRHelpMessage)
    command.git_provider = StubProvider(gfm_markdown=True)
    command.ai_handler = handler
    command.question_str = "How do I configure automatic reviews?"
    command.return_as_string = False
    command.vars = {"question": command.question_str, "snippets": ""}
    command.token_handler = StubTokenHandler()
    return command


@pytest.fixture
def published_output():
    snapshot = snapshot_settings(["config.bot_display_name", "config.publish_output", "config.disable_checkboxes"])
    get_settings().set("config.publish_output", True)
    yield
    restore_settings(snapshot)


@pytest.mark.asyncio
async def test_static_help_renders_without_initializing_ai_handler(published_output, monkeypatch):
    provider = StubProvider(gfm_markdown=True)
    monkeypatch.setattr(pr_help_message_module, "get_git_provider_with_context", lambda _: provider)
    handler_factory = MagicMock(side_effect=ValueError("Invalid AI handler settings"))

    command = PRHelpMessage(provider.pr_url, ai_handler=handler_factory)
    await command.run()

    handler_factory.assert_not_called()
    assert len(provider.published) == 1
    assert "## PR Agent Walkthrough" in provider.published[0]
    assert f"{CURRENT_DOCS_URL}/commands/review/" in provider.published[0]


@pytest.mark.asyncio
async def test_static_help_and_help_snippets_use_configured_bot_display_name(published_output, monkeypatch):
    from pr_agent.servers.help import HelpMessage

    get_settings().set("config.bot_display_name", "Acme Bot")
    provider = StubProvider(gfm_markdown=True)
    monkeypatch.setattr(pr_help_message_module, "get_git_provider_with_context", lambda _: provider)

    command = PRHelpMessage(provider.pr_url, ai_handler=MagicMock())
    await command.run()

    assert len(provider.published) == 1
    assert "## Acme Bot Walkthrough 🤖" in provider.published[0]
    assert "Welcome to the Acme Bot," in provider.published[0]
    assert "interact with the Acme Bot:" in provider.published[0]
    assert "PR Agent" not in provider.published[0]
    assert "To invoke the Acme Bot," in HelpMessage.get_general_bot_help_text()
    assert "More Acme Bot commands" in HelpMessage.get_describe_usage_guide()


def test_help_question_initializes_provided_ai_handler_once(monkeypatch):
    provider = StubProvider(gfm_markdown=True)
    monkeypatch.setattr(pr_help_message_module, "get_git_provider_with_context", lambda _: provider)
    handler = StubAiHandler()
    handler_factory = MagicMock(return_value=handler)

    command = PRHelpMessage(
        provider.pr_url, args=["How", "do", "I", "configure", "reviews?"], ai_handler=handler_factory
    )

    handler_factory.assert_called_once_with()
    assert command.ai_handler is handler
    assert command.vars == {"question": "How do I configure reviews?", "snippets": ""}


@pytest.fixture
def non_openai_question_settings():
    keys = [
        "config.model",
        "config.fallback_models",
        "config.propagate_command_errors",
        "model_routing.enable",
        "openai.key",
        "openai.deployment_id",
    ]
    snapshot = snapshot_settings(keys)
    settings = get_settings()
    settings.set("config.model", "anthropic/claude-sonnet-4-6")
    settings.set("config.fallback_models", [])
    settings.set("model_routing.enable", False)
    settings.set("openai.key", None)
    settings.set("openai.deployment_id", None)
    yield
    restore_settings(snapshot)


async def test_question_reaches_configured_handler_without_openai_key(
    published_output, non_openai_question_settings, tmp_path, monkeypatch
):
    handler = StubAiHandler(
        response=(
            "response: Enable automatic review in the repository settings.\n"
            "relevant_sections:\n"
            "  - file_name: /commands/review.md\n"
            "    relevant_section_header_string: Automatic review\n"
        )
    )
    command = build_question_command(tmp_path, monkeypatch, handler)

    await command.run()

    assert [call["model"] for call in handler.calls] == ["anthropic/claude-sonnet-4-6"]
    assert command.question_str in handler.calls[0]["user"]
    assert "Enable automatic review in the repository settings." in handler.calls[0]["user"]
    assert "Enable automatic review in the repository settings." in command.git_provider.published[0]
    assert "requires an OpenAI API key" not in command.git_provider.published[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("propagate_command_errors", [False, True])
async def test_question_uses_configured_handler_error_path_without_openai_key(
    published_output, non_openai_question_settings, tmp_path, monkeypatch, propagate_command_errors
):
    get_settings().set("config.propagate_command_errors", propagate_command_errors)
    handler = StubAiHandler(error=RuntimeError("provider credentials missing"))
    command = build_question_command(tmp_path, monkeypatch, handler)

    if propagate_command_errors:
        with pytest.raises(RuntimeError) as exc_info:
            await command.run()
        assert exc_info.value is handler.error
    else:
        assert await command.run() == ""

    assert [call["model"] for call in handler.calls] == ["anthropic/claude-sonnet-4-6"]
    assert command.git_provider.published == []


@pytest.mark.asyncio
async def test_question_skips_malformed_sources_without_discarding_answer(
    published_output, non_openai_question_settings, tmp_path, monkeypatch
):
    handler = StubAiHandler(
        response=(
            "response: Enable automatic review in the repository settings.\n"
            "relevant_sections:\n"
            "  - file_name: /commands/review.md\n"
            "    relevant_section_header_string: Automatic review\n"
            "  - file_name: commands/review.md\n"
            "    relevant_section_header_string:\n"
            "  - relevant_section_header_string: Missing file name\n"
            "  - not a mapping\n"
            "  - file_name: ../../review.md\n"
            "    relevant_section_header_string: Automatic review\n"
            "  - file_name: https://example.com/review.md\n"
            "    relevant_section_header_string: Automatic review\n"
            "  - file_name: /commands/review.md?draft=true\n"
            "    relevant_section_header_string: Automatic review\n"
            "  - file_name: ' /commands/review.md '\n"
            "    relevant_section_header_string: Automatic review\n"
        )
    )
    command = build_question_command(tmp_path, monkeypatch, handler)

    await command.run()

    assert len(command.git_provider.published) == 1
    comment = command.git_provider.published[0]
    assert "Enable automatic review in the repository settings." in comment
    assert f"> - {CURRENT_DOCS_URL}/commands/review/#automatic-review\n" in comment
    assert f"> - {CURRENT_DOCS_URL}/commands/review/\n" in comment
    assert comment.count("> - ") == 2
    assert "example.com" not in comment
    assert "draft=true" not in comment


@pytest.mark.parametrize(
    "relevant_sections",
    [
        "  - relevant_section_header_string: Missing file name\n",
        "  file_name: /commands/review.md\n  relevant_section_header_string: Automatic review\n",
    ],
    ids=["all-invalid-rows", "non-list-value"],
)
@pytest.mark.asyncio
async def test_question_preserves_answer_when_no_valid_sources_remain(
    published_output, non_openai_question_settings, tmp_path, monkeypatch, relevant_sections
):
    handler = StubAiHandler(
        response=(
            "response: Enable automatic review in the repository settings.\n"
            "relevant_sections:\n"
            f"{relevant_sections}"
        )
    )
    command = build_question_command(tmp_path, monkeypatch, handler)

    await command.run()

    assert len(command.git_provider.published) == 1
    comment = command.git_provider.published[0]
    assert "Enable automatic review in the repository settings." in comment
    assert "Relevant Sources" not in comment
    assert CURRENT_DOCS_URL not in comment


@pytest.mark.asyncio
async def test_question_does_not_link_to_document_that_failed_to_load(
    published_output, non_openai_question_settings, tmp_path, monkeypatch
):
    unreadable_doc = tmp_path / "package" / "docs" / "docs" / "faq.md"
    handler = StubAiHandler(
        response=(
            "response: Enable automatic review in the repository settings.\n"
            "relevant_sections:\n"
            "  - file_name: /faq.md\n"
            "    relevant_section_header_string: FAQ\n"
        )
    )
    command = build_question_command(tmp_path, monkeypatch, handler)
    unreadable_doc.write_text("# FAQ", encoding="utf-8")
    real_read_text = Path.read_text

    def fail_unreadable_doc(document, *args, **kwargs):
        if document == unreadable_doc:
            raise OSError("unreadable test document")
        return real_read_text(document, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_unreadable_doc)

    await command.run()

    assert len(command.git_provider.published) == 1
    comment = command.git_provider.published[0]
    assert "Enable automatic review in the repository settings." in comment
    assert "Relevant Sources" not in comment
    assert f"{CURRENT_DOCS_URL}/faq/" not in comment


@pytest.mark.parametrize(
    "capabilities, expected, unexpected",
    [
        # gfm markdown plus checkbox commands is the only combination that offers the checkboxes
        (dict(gfm_markdown=True, checkbox_commands=True), INTERACTIVE_MARKER, PLAIN_TABLE_MARKER),
        (dict(gfm_markdown=True), "<table>", INTERACTIVE_MARKER),
        # without gfm markdown, a provider that renders pipe tables gets the basic table
        (dict(gfm_markdown=False, markdown_tables=True), PLAIN_TABLE_MARKER, "<table>"),
        (dict(gfm_markdown=False), UNSUPPORTED_MARKER, "<table>"),
    ],
)
async def test_rendering_follows_capabilities(published_output, capabilities, expected, unexpected):
    comment = await run_walkthrough(StubProvider(**capabilities))
    assert expected in comment
    assert unexpected not in comment


@pytest.mark.asyncio
@pytest.mark.parametrize("publish_output", [False, True])
async def test_unsupported_help_notice_obeys_publish_output(monkeypatch, publish_output):
    saved = snapshot_settings(["config.publish_output"])
    try:
        get_settings().set("config.publish_output", publish_output)
        provider = StubProvider(gfm_markdown=False, markdown_tables=False)
        command = PRHelpMessage.__new__(PRHelpMessage)
        command.git_provider = provider
        command.question_str = ""
        command.return_as_string = False
        logger = MagicMock()
        monkeypatch.setattr(pr_help_message_module, "get_logger", lambda: logger)

        await command.run()

        if publish_output:
            assert len(provider.published) == 1
            assert UNSUPPORTED_MARKER in provider.published[0]
        else:
            assert provider.published == []
            assert any(UNSUPPORTED_MARKER in str(call.args[0]) for call in logger.info.call_args_list)
    finally:
        restore_settings(saved)


async def test_checkboxes_stay_disabled_by_configuration(published_output):
    get_settings().set("config.disable_checkboxes", True)
    comment = await run_walkthrough(StubProvider(gfm_markdown=True, checkbox_commands=True))
    assert INTERACTIVE_MARKER not in comment
    assert "<table>" in comment


@pytest.mark.parametrize("checkbox_commands", [False, True], ids=["without-checkboxes", "with-checkboxes"])
async def test_walkthrough_uses_current_documentation_site(published_output, checkbox_commands):
    comment = await run_walkthrough(StubProvider(gfm_markdown=True, checkbox_commands=checkbox_commands))

    assert (INTERACTIVE_MARKER in comment) is checkbox_commands
    assert f"{CURRENT_DOCS_URL}/commands/review/" in comment
    assert f"{CURRENT_DOCS_URL}/usage-guide/automations_and_usage/" in comment
    assert not any(host in comment for host in RETIRED_DOCS_HOSTS)


@pytest.mark.parametrize(
    ("file_name", "header", "expected"),
    [
        ("/index.md", "", f"{CURRENT_DOCS_URL}/"),
        ("/commands/review.md", "Automatic review", f"{CURRENT_DOCS_URL}/commands/review/#automatic-review"),
        ("/faq/index.md", "Frequently asked questions", f"{CURRENT_DOCS_URL}/faq/#frequently-asked-questions"),
        # Pages needing JSX are stored as '.mdx'. The suffix must not leak into the
        # URL, and '/index.mdx' must still collapse to the site root.
        ("/commands/improve.mdx", "Overview", f"{CURRENT_DOCS_URL}/commands/improve/#overview"),
        ("/index.mdx", "", f"{CURRENT_DOCS_URL}/"),
        ("/faq/index.mdx", "", f"{CURRENT_DOCS_URL}/faq/"),
        (
            "/installation/gitlab.md",
            "### Step 2: Configure CI/CD variables\n",
            f"{CURRENT_DOCS_URL}/installation/gitlab/#step-2-configure-cicd-variables",
        ),
        (
            "/faq/index.md",
            '#### Answer:<span style="display:none;">1</span>',
            f"{CURRENT_DOCS_URL}/faq/#answer1",
        ),
        (
            "/commands/describe.md",
            "## Flowchart Support {#sequence-diagram-support}",
            f"{CURRENT_DOCS_URL}/commands/describe/#sequence-diagram-support",
        ),
        (
            "/usage-guide/configuration_reference.md",
            "## `[otel]` {#otel-export spans}",
            f"{CURRENT_DOCS_URL}/usage-guide/configuration_reference/#otel-export%20spans",
        ),
    ],
)
def test_question_source_urls_use_canonical_documentation_paths(file_name, header, expected):
    command = PRHelpMessage.__new__(PRHelpMessage)

    assert command.format_docs_url(file_name, header) == expected


def test_question_system_prompt_identifies_the_open_source_pr_agent_project():
    system_prompt, _ = PRHelpMessage._render_prompts({"question": "What is PR-Agent?", "snippets": ""})

    assert "the open-source PR-Agent project" in system_prompt
    assert "recently renamed" not in system_prompt.lower()


@pytest.mark.parametrize(
    "provider_class, checkbox_commands, markdown_tables",
    [
        (GithubProvider, True, False),
        (GitLabProvider, False, False),
        (BitbucketProvider, False, False),
        (BitbucketServerProvider, False, True),
    ],
)
def test_providers_declare_the_capabilities_the_command_reads(provider_class, checkbox_commands, markdown_tables):
    provider = provider_class.__new__(provider_class)
    assert provider.supports_checkbox_commands() is checkbox_commands
    assert provider.supports_markdown_tables() is markdown_tables
