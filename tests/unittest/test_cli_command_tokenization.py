import shlex
from unittest.mock import AsyncMock, Mock

import pytest

from pr_agent import cli
from pr_agent.agent import pr_agent as agent_module


@pytest.mark.parametrize(
    ("command", "expected_command", "expected_args"),
    [
        (
            "/review --pr_reviewer.extra_instructions='be concise please'",
            "review",
            ['--pr_reviewer.extra_instructions="be concise please"'],
        ),
        (
            '/review --pr_reviewer.extra_instructions="true"',
            "review",
            ['--pr_reviewer.extra_instructions="true"'],
        ),
        ('/ask "What changed here?"', "ask", ["What changed here?"]),
    ],
)
def test_run_command_preserves_quoted_arguments(monkeypatch, command, expected_command, expected_args):
    run = Mock(return_value=0)
    monkeypatch.setattr(cli, "run", run)
    pr_url = "https://example.com/org/repo/pull/1?label=needs%20review&sort=asc"

    assert cli.run_command(pr_url, command) == 0

    run.assert_called_once()
    args = run.call_args.kwargs["args"]
    assert args.pr_url == pr_url
    assert args.command == expected_command
    assert args.rest == expected_args


@pytest.mark.parametrize(
    ("command", "expected_args"),
    [
        (
            "/review --ignore.glob=\"['*.py', '*.lock']\"",
            ["--ignore.glob=['*.py', '*.lock']"],
        ),
        (
            "/review --pr_reviewer.extra_instructions='be concise please'",
            ['--pr_reviewer.extra_instructions="be concise please"'],
        ),
    ],
)
def test_parse_command_keeps_quoted_lists_as_lists(command, expected_args):
    parsed = agent_module.parse_command(command)
    assert parsed[0].lstrip("/") == "review"
    assert parsed[1:] == expected_args


def test_prepare_command_applies_quoted_list_as_list(settings_snapshot):
    agent_module.prepare_command("/review --ignore.glob=\"['*.py', '*.lock']\"")
    assert settings_snapshot.get("ignore.glob") == ["*.py", "*.lock"]


def test_run_command_rejects_unclosed_quote_before_dispatch(monkeypatch):
    run = Mock()
    monkeypatch.setattr(cli, "run", run)

    with pytest.raises(ValueError, match="No closing quotation"):
        cli.run_command("https://example.com/org/repo/pull/1", '/ask "unfinished')

    run.assert_not_called()


def _tokenize_like_string_request(command):
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.quotes = '"'
    lexer.commenters = ''
    action, *args = list(lexer)
    return action, agent_module._reencode_quoted_setting_args(command, args)


@pytest.mark.parametrize(
    ("command", "path"),
    [
        ('/ask_line --file_name="on"', "on"),
        ("/ask_line --file_name='null'", "null"),
        ('/ask_line --file_name="\'null\'"', "'null'"),
    ],
)
def test_quoted_command_filename_preserves_literal_path(command, path):
    assert agent_module.parse_command(command) == ["/ask_line", f"--file_name={path}"]
    assert _tokenize_like_string_request(command) == ("/ask_line", [f"--file_name={path}"])


@pytest.mark.parametrize(
    ("command", "expected_args"),
    [
        (
            '/review --pr_reviewer.extra_instructions="Note: be strict"',
            ['--pr_reviewer.extra_instructions="Note: be strict"'],
        ),
        (
            '/review --pr_reviewer.extra_instructions="true"',
            ['--pr_reviewer.extra_instructions="true"'],
        ),
        (
            '/review --pr_reviewer.extra_instructions="Be \\"strict\\": x"',
            ['--pr_reviewer.extra_instructions="Be \\"strict\\": x"'],
        ),
        (
            '/review --pr_reviewer.extra_instructions="yes, be strict"',
            ["--pr_reviewer.extra_instructions=yes, be strict"],
        ),
        (
            "/review --pr_reviewer.num_max_findings=3",
            ["--pr_reviewer.num_max_findings=3"],
        ),
        (
            '/ask what does "#123" do?',
            ["what", "does", "#123", "do?"],
        ),
        (
            '/review --pr_reviewer.extra_instructions="true" --pr_reviewer.extra_instructions=true',
            ['--pr_reviewer.extra_instructions="true"', '--pr_reviewer.extra_instructions=true'],
        ),
        (
            '/review --pr_reviewer.extra_instructions=true --pr_reviewer.extra_instructions="true"',
            ['--pr_reviewer.extra_instructions=true', '--pr_reviewer.extra_instructions="true"'],
        ),
        (
            "/review --pr_reviewer.extra_instructions='be strict' --pr_reviewer.extra_instructions=\"true\"",
            ["--pr_reviewer.extra_instructions='be", "strict'", '--pr_reviewer.extra_instructions="true"'],
        ),
    ],
)
def test_string_request_preserves_quoted_setting_values(command, expected_args):
    action, args = _tokenize_like_string_request(command)
    assert action.lstrip("/") in {"review", "ask"}
    assert args == expected_args


def _ask_args_like_string_request(command):
    """Mirror the string-request path in PRAgent._run_command for /ask."""
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.quotes = '"'
    lexer.commenters = ''
    action, *raw_args = list(lexer)
    args = agent_module._reencode_quoted_setting_args(command, raw_args)
    return action, agent_module._preserve_ask_question(command, action, raw_args, args)


def _decode_ask_args(args):
    from pr_agent.algo.utils import decode_user_text_args, update_settings_from_args

    return decode_user_text_args(update_settings_from_args(args))


ASK_SNIPPET_INDENTED = """/ask Is finish() called when ready is false?
```python
if ready:
    process()
    finish()
```"""

ASK_SNIPPET_DEDENTED = """/ask Is finish() called when ready is false?
```python
if ready:
    process()
finish()
```"""


@pytest.mark.parametrize(
    ("command", "expected_question"),
    [
        (
            ASK_SNIPPET_INDENTED,
            "Is finish() called when ready is false?\n```python\nif ready:\n    process()\n    finish()\n```",
        ),
        (
            ASK_SNIPPET_DEDENTED,
            "Is finish() called when ready is false?\n```python\nif ready:\n    process()\nfinish()\n```",
        ),
    ],
)
def test_ask_preserves_code_block_indentation(command, expected_question):
    action, args = _ask_args_like_string_request(command)
    assert action.lstrip("/") == "ask"
    assert _decode_ask_args(args) == expected_question


def test_ask_code_block_indentation_distinguishes_snippets():
    _, args_a = _ask_args_like_string_request(ASK_SNIPPET_INDENTED)
    _, args_b = _ask_args_like_string_request(ASK_SNIPPET_DEDENTED)
    question_a = _decode_ask_args(args_a)
    question_b = _decode_ask_args(args_b)
    assert question_a != question_b
    assert "    finish()" in question_a
    assert "\nfinish()" in question_b
    assert "    finish()" not in question_b


def test_ask_preserves_quoted_question():
    _, args = _ask_args_like_string_request('/ask "What changed here?"')
    assert _decode_ask_args(args) == "What changed here?"


def test_ask_preserves_hash_and_code_block():
    command = """/ask what does #123 do?
```python
if ready:
    process()
```"""
    _, args = _ask_args_like_string_request(command)
    assert _decode_ask_args(args) == "what does #123 do?\n```python\nif ready:\n    process()\n```"


@pytest.mark.parametrize(
    "command",
    [
        """/ask Is this ok?
```python
if ready:
    process()
```
--config.publish_output=false""",
        """/ask --config.publish_output=false Is this ok?
```python
if ready:
    process()
```""",
    ],
)
def test_ask_settings_args_still_apply(command):
    from pr_agent.config_loader import get_settings

    settings = get_settings()
    previous = settings.config.get("publish_output", True)
    try:
        _, args = _ask_args_like_string_request(command)
        question = _decode_ask_args(args)
        assert settings.config.get("publish_output") is False
        assert question == "Is this ok?\n```python\nif ready:\n    process()\n```"
    finally:
        settings.set("config.publish_output", previous)


def test_ask_keeps_bare_dash_dash_word_in_question():
    # A bare --word is question text, not a setting: it used to be stripped
    # from the question entirely (the-pr-agent-bot review on PR #5301).
    _, args = _ask_args_like_string_request("/ask Why use --force here?")
    assert _decode_ask_args(args) == "Why use --force here?"


def test_ask_bare_dash_dash_word_with_setting():
    from pr_agent.config_loader import get_settings

    settings = get_settings()
    previous = settings.config.get("publish_output", True)
    try:
        _, args = _ask_args_like_string_request("/ask --config.publish_output=false Why use --force here?")
        question = _decode_ask_args(args)
        assert settings.config.get("publish_output") is False
        assert question == "Why use --force here?"
    finally:
        settings.set("config.publish_output", previous)


async def test_ask_handle_request_preserves_code_block_indentation(monkeypatch):
    from pr_agent.algo.utils import decode_user_text_args

    ask = Mock(return_value=AsyncMock())

    async def run_sync(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(agent_module, "enforce_request_policy", lambda pr_url: None)
    # Keep telemetry cleanup off the thread pool so the test loop can close promptly.
    monkeypatch.setattr(agent_module, "flush_telemetry", lambda: None)
    monkeypatch.setattr(agent_module.asyncio, "to_thread", run_sync)
    monkeypatch.setitem(agent_module.command2class, "ask", ask)

    questions = []
    for command in (ASK_SNIPPET_INDENTED, ASK_SNIPPET_DEDENTED):
        assert await agent_module.PRAgent().handle_request("https://github.com/org/repo/pull/1", command) is True
        passed_args = ask.call_args.kwargs["args"]
        questions.append(decode_user_text_args(passed_args))

    assert questions[0] != questions[1]
    assert "    finish()" in questions[0]
    assert "\nfinish()" in questions[1]
    assert "    finish()" not in questions[1]


@pytest.fixture
def settings_snapshot():
    from pr_agent.config_loader import get_settings

    settings = get_settings()
    keys = ["pr_reviewer.extra_instructions", "pr_reviewer.num_max_findings", "ignore.glob"]
    saved = {key: settings.get(key, None) for key in keys}
    yield settings
    for key, value in saved.items():
        settings.set(key, value)


@pytest.mark.parametrize(
    ("argument", "key", "expected"),
    [
        ('--pr_reviewer.extra_instructions="Note: be strict"', "pr_reviewer.extra_instructions", "Note: be strict"),
        ('--pr_reviewer.extra_instructions="true"', "pr_reviewer.extra_instructions", "true"),
        ('--pr_reviewer.extra_instructions="no"', "pr_reviewer.extra_instructions", "no"),
        ('--pr_reviewer.extra_instructions="Be \\"strict\\": x"', "pr_reviewer.extra_instructions", 'Be "strict": x'),
        ("--ignore.glob=\"['*.py']\"", "ignore.glob", ["*.py"]),
        ("'twas", "pr_reviewer.num_max_findings", 3),
    ],
)
async def test_string_request_applies_quoted_overrides(monkeypatch, settings_snapshot, argument, key, expected):
    review = Mock(return_value=AsyncMock())

    async def run_sync(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(agent_module, "enforce_request_policy", lambda pr_url: None)
    # Keep telemetry cleanup off the thread pool so the test loop can close promptly.
    monkeypatch.setattr(agent_module, "flush_telemetry", lambda: None)
    monkeypatch.setattr(agent_module.asyncio, "to_thread", run_sync)
    monkeypatch.setitem(agent_module.command2class, "review", review)

    command = f"/review {argument} --pr_reviewer.num_max_findings=3"
    assert await agent_module.PRAgent().handle_request("https://github.com/org/repo/pull/1", command) is True

    review.assert_called_once()
    assert settings_snapshot.get(key) == expected
    assert settings_snapshot.get("pr_reviewer.num_max_findings") == 3
