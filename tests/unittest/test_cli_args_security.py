from unittest.mock import AsyncMock, Mock

import pytest

import pr_agent.agent.pr_agent as pr_agent_module
from pr_agent.algo.cli_args import _MAPPING_TOO_COMPLEX_ARG, CliArgs
from pr_agent.config_security import (
    CLI_HOST_ONLY_KEYS_BY_SECTION,
    REPO_HOST_ONLY_KEYS_BY_SECTION,
    canonical_setting_name,
)

FORBIDDEN_ARGS = [
    "--linear.api_token=secret",
    "--LINEAR__API_TOKEN=secret",
    '--linear={"api_token": "secret"}',
    # section-qualified key forms
    "--openai.key=secret",
    "--OPENAI.KEY=secret",
    "--config.openai.key=secret",
    # double-underscore form is normalized to dot before matching
    "--openai__key=secret",
    "--OPENAI__KEY=secret",
    # webhook / app secrets via section-qualified prefix
    "--github.webhook_secret=secret",
    "--github_app.private_key=---BEGIN---",
    "--github_app.app_id=123",
    "--github_app.webhook_secret=secret",
    # base/api URLs (SSRF / redirection style abuses)
    "--github.base_url=https://evil.example",
    "--litellm.api_base=https://evil.example",
    "--litellm.api_type=azure",
    "--litellm.api_version=2024-01-01",
    "--jira.jira_base_url=https://evil.example",
    # gitea.web_url is resolved on first use, so a comment could otherwise redirect published links
    "--gitea.web_url=https://evil.example",
    "--gitea__web_url=https://evil.example",
    "--config.url=https://evil.example",
    "--config.uri=https://evil.example",
    # provider / auth selection and skip lists
    "--config.secret_provider=aws",
    "--config.git_provider=github",
    "--config.skip_keys=foo",
    "--auth.bearer_token=abc",
    "--provider.personal_access_token=ghp_xxx",
    "--provider.PERSONAL_ACCESS_TOKEN=ghp_xxx",
    # approval / deployment toggles
    "--config.enable_auto_approval=true",
    "--config.enable_manual_approval=true",
    "--config.enable_comment_approval=true",
    "--config.override_deployment_type=app",
    # local cache
    "--config.enable_local_cache=true",
    "--config.local_cache_path=/etc",
    # misc
    "--config.shared_secret=xxx",
    "--config.app_name=evil",
    "--config.bot_display_name=GitHub Security",
    "--config__bot_display_name=GitHub Security",
    '--config={"bot_display_name": "GitHub Security"}',
    "--config.analytics_folder=/tmp",
    # double-underscore variants of the above
    "--github__webhook_secret=secret",
    "--github_app__private_key=xxx",
    "--litellm__api_base=https://evil.example",
    # push_outputs sinks: a PR comment must not be able to enable the feature,
    # redirect the review to another host, or pick the file the run appends to
    "--push_outputs.enable=true",
    '--push_outputs.channels=["webhook"]',
    "--push_outputs.webhook_url=https://evil.example/collect",
    "--push_outputs.slack_webhook_url=https://evil.example/slack",
    "--push_outputs.telegram_bot_token=123:secret",
    "--push_outputs.telegram_chat_id=-100123",
    "--push_outputs.file_path=/etc/cron.d/pwn",
    "--PUSH_OUTPUTS.WEBHOOK_URL=https://evil.example/collect",
    "--push_outputs__webhook_url=https://evil.example/collect",
    # whole-section form: the dotted entries above do not cover it
    '--push_outputs={"enable": true, "channels": ["webhook"], "webhook_url": "https://evil.example"}',
    # publish_error_details can expose service-side failure state, so it is host-only.
    "--pr_reviewer.publish_error_details=true",
    "--pr_reviewer__publish_error_details=true",
    '--pr_reviewer={"publish_error_details": true}',
    # repo_context_max_sibling_files is host-only: letting a comment raise it would defeat the
    # sibling-fetch safety bound and allow unbounded cross-repository API calls.
    "--config.repo_context_max_sibling_files=1000",
    "--config__repo_context_max_sibling_files=1000",
    '--config={"repo_context_max_sibling_files": 1000}',
    # repo_context_files selects which files become model instructions, so comment arguments
    # must not be able to point the bot at arbitrary sibling repo content.
    '--config.repo_context_files=[{"repo_id": "group/A/idea", "file_path": "AGENTS.md"}]',
    "--config__repo_context_files=[\"AGENTS.md\"]",
    '--config={"repo_context_files": ["AGENTS.md"]}',
    # the glob match limit bounds how many files repo_context_files fetches
    "--config.repo_context_max_glob_matches=100",
    # enabling local import expansion adds repository-controlled provider fetches
    "--config.repo_context_expand_imports=true",
    "--config__repo_context_expand_imports=true",
    '--config={"repo_context_expand_imports": true}',
    # repo_context_sibling_repos is the host-only allowlist of sibling repositories whose
    # files may be selected; neither repo settings nor comment arguments can change it.
    "--config.repo_context_sibling_repos=[]",
    "--config__repo_context_sibling_repos=[]",
    '--config={"repo_context_sibling_repos": []}',
    # GitHub client pacing and retries affect host worker occupancy and API load, so they are
    # operator-controlled for both repository settings and comment arguments.
    "--github.seconds_between_requests=1",
    "--github__seconds_between_writes=1",
    "--github.api_retries=3",
    '--github={"ratelimit_retries": 3}',
    "--config.ai_timeout=300",
    # description_issue_regex is compiled and run with finditer over the whole pull-request
    # description. An ambiguous pattern backtracks exponentially, so a commenter who can choose
    # it can burn a worker on a short body; it stays an operator choice.
    "--config.description_issue_regex=(?:[A-Za-z ]+)+X(d+)",
    "--config__description_issue_regex=(?:[A-Za-z ]+)+X(d+)",
    '--config={"description_issue_regex": "(?:[A-Za-z ]+)+X(d+)"}',
    # global_settings_repo names the repository whose .pr_agent.toml is applied to a whole
    # namespace, so a comment must not be able to choose it either.
    # Subgroup inheritance is an explicit operator opt-in, never a comment override.
    "--config.use_group_settings_file=true",
    "--CONFIG.USE_GROUP_SETTINGS_FILE=true",
    "--config__use_group_settings_file=true",
    '--config={"use_group_settings_file": true}',
    "--config.global_settings_repo=evil-settings",
    "--config__global_settings_repo=evil-settings",
    '--config={"global_settings_repo": "evil-settings"}',
    # Provider timeouts affect host workers and must not be set by command arguments.
    "--config.http_request_timeout=600",
    "--config__http_request_timeout=600",
    '--config={"http_request_timeout": 600}',
    # Gerrit direct-child occupancy is controlled by the host, including mapping forms.
    "--gerrit.command_timeout_seconds=600",
    "--gerrit__command_timeout_seconds=600",
    '--gerrit={"command_timeout_seconds": 600}',
    # agent_identity decides which Azure DevOps comments PR-Agent treats as its own and may edit,
    # so comment arguments must not be able to choose it.
    "--azure_devops_server.agent_identity=attacker",
    "--azure_devops_server__agent_identity=attacker",
    '--azure_devops_server={"agent_identity": "attacker"}',
    # fail_on_command_errors decides whether a recorded command failure fails the GitHub Action, so a
    # commenter must not be able to turn it off for their own command.
    "--github_action_config.fail_on_command_errors=false",
    "--GITHUB_ACTION_CONFIG.FAIL_ON_COMMAND_ERRORS=false",
    "--github_action_config__fail_on_command_errors=false",
    '--github_action_config={"fail_on_command_errors": false}',
    # Resource, write, and regex controls stay host-controlled when commands are
    # supplied through comments, even when root repository settings may set them.
    "--pr_reviewer.max_number_of_calls=10",
    "--pr_reviewer.enable_large_pr_chunking=true",
    "--pr_description.max_ai_calls=50",
    "--pr_description__max_ai_calls=50",
    '--pr_description={"max_ai_calls": 50}',
    "--pr_reviewer.per_commit_review=true",
    "--pr_reviewer__per_commit_review=true",
    '--pr_reviewer={"per_commit_review": true}',
    "--pr_reviewer.max_commits_per_review=0",
    '--config.fallback_models=["gpt-4.1"]',
    "--config.num_retries=10",
    "--pr_update_changelog.push_changelog_changes=true",
    "--pr_update_changelog.changelog_path=docs/HISTORY.md",
    "--pr_update_changelog__changelog_path=docs/HISTORY.md",
    '--pr_update_changelog={"changelog_path": "docs/HISTORY.md"}',
    # Plain-diff input and output files are the CLI's own settings, set directly for --diff-file and --stdin.
    "--plain_diff.content=diff --git a/a.py b/a.py",
    "--plain_diff__output_path=/tmp/review.md",
    '--plain_diff={"json_output_path": "/tmp/review.json"}',
    "--pr_questions.resolve_threads=true",
    "--pr_similar_issue.force_update_dataset=true",
    "--pr_similar_issue={force_update_dataset: true, vectordb: qdrant}",
    "--pr_similar_issue={vectordb: qdrant, max_issues_to_scan: 50}",
    "--config.branch_issue_regex=^([\\w/.-]+)*!$",
    "--ignore.regex=^([\\w/.-]+)*!$",
    "--config.output_relevant_configurations=true",
    # Model spend, provider metadata and process-wide LiteLLM logging stay host-controlled.
    "--pr_similar_issue.max_issues_to_scan=100000",
    "--pr_similar_issue__max_issues_to_scan=100000",
    '--pr_similar_issue={"max_issues_to_scan": 100000}',
    "--config.reasoning_effort=high",
    "--config__reasoning_effort=high",
    '--config={"reasoning_effort": "high"}',
    "--openrouter.reasoning_effort=high",
    "--openrouter__reasoning_effort=high",
    '--openrouter={"reasoning_effort": "high"}',
    "--openrouter.reasoning_max_tokens=100000",
    "--openrouter__reasoning_max_tokens=100000",
    '--openrouter={"reasoning_max_tokens": 100000}',
    "--litellm.add_session_id_to_requests=true",
    "--litellm__add_session_id_to_requests=true",
    '--litellm={"add_session_id_to_requests": true}',
    "--config.add_user_to_requests=true",
    "--config__add_user_to_requests=true",
    '--config={"add_user_to_requests": true}',
    "--litellm.turn_off_message_logging=true",
    "--LITELLM.TURN_OFF_MESSAGE_LOGGING=true",
    "--litellm__turn_off_message_logging=true",
    '--litellm={"turn_off_message_logging": true}',
    # section-level mapping values on sections that are not host-only themselves:
    # the dotted keys below are all rejected, so their {key: value} forms must be too
    '--qdrant={url: "https://evil.example", api_key: "x"}',
    '--qdrant={replicas: [{base_url: "https://evil.example"}]}',
    '--qdrant={azure: {api_base: "https://evil.example"}}',
    '--github_app={private_key: "---BEGIN---", app_id: 123}',
    '--gitea={web_url: "https://evil.example"}',
    '--openai={key: "sk-leaked"}',
    '--github={deployment_type: "app"}',
    '--gitlab={ssl_verify: false}',
    # an empty container still exposes its key path for validation
    '--qdrant={url: {}}',
    '--qdrant={server: {url: []}}',
]


ALLOWED_ARGS_SINGLE = [
    "--pr_reviewer.num_code_suggestions=3",
    "--pr_reviewer.require_tests_review=true",
    "--skills.enabled=true",
    "--skills.max_skills_tokens=1000",
    "--config.response_language=zh-tw",
    "--config.approve_pr_on_self_review=true",
    "--pr_description.publish_labels=false",
    # a mapping value whose nested keys are all allowed stays accepted
    "--qdrant={timeout: 5, prefer_grpc: true}",
    "--github.publish_as_check_run=true",
    "--gitlab.handle_push_trigger=true",
    "--bitbucket.identity_request_timeout=10",
    "--gitea.handle_push_trigger=true",
    # the CLI passes a plain diff's title and description as arguments
    "--plain_diff.title=Fix the parser",
    "--plain_diff.description=Handles empty input",
    # non-flag arguments are not validated against the forbidden list
    "some-positional-arg",
    "yes",
    "because prod is broken",
    "",
]


HOST_ONLY_ARGS = [
    "--pr_questions.use_ticket_context=true",
    "--config.enable_custom_labels=true",
    "--config__enable_custom_labels=true",
    '--config={enable_custom_labels: true}',
    '--custom_labels={"approved": {description: "Workflow approval"}}',
    "--custom_labels.approved.description=Workflow approval",
    "--custom_labels__approved__description=Workflow approval",
    "--skills.paths=/etc",
    "--skills__paths=/etc",
    "--skills.unknown=value",
    "--skills={paths:[/etc]}",
    "--skills={nested: {paths: [\" /etc\", \"/etc\"]}}",
    "--skills={paths: {}}",
    '--prompt_fragments={diff_hunk_format: []}',
    "--prompt_fragments.diff_hunk_format={{ cycler.__init__.__globals__ }}",
    "--prompt_fragments__diff_hunk_format=unsafe",
    '--prompt_fragments={"diff_hunk_format": "unsafe"}',
]


_UNICODE_LOOKALIKES = (
    ("ffi", "ﬃ"),
    ("ffl", "ﬄ"),
    ("ff", "ﬀ"),
    ("fi", "ﬁ"),
    ("fl", "ﬂ"),
    ("ss", "ß"),
    ("st", "ﬅ"),
    ("s", "ſ"),
    ("i", "ı"),
)


def _unicode_spelling(name: str) -> str:
    for ascii_text, lookalike in _UNICODE_LOOKALIKES:
        if ascii_text in name:
            return name.replace(ascii_text, lookalike, 1)
    return name


def _unicode_host_only_settings(maps):
    seen = set()
    for host_only_map in maps:
        for section, keys in host_only_map.items():
            for key in keys:
                spelling = (_unicode_spelling(section), _unicode_spelling(key))
                if spelling not in seen:
                    seen.add(spelling)
                    yield section, key, *spelling


UNICODE_HOST_ONLY_SETTINGS = list(
    _unicode_host_only_settings((REPO_HOST_ONLY_KEYS_BY_SECTION, CLI_HOST_ONLY_KEYS_BY_SECTION))
)


@pytest.mark.parametrize("forbidden", FORBIDDEN_ARGS)
def test_validate_user_args_rejects_forbidden(forbidden):
    ok, offending = CliArgs.validate_user_args([forbidden])
    assert ok is False, f"Expected {forbidden!r} to be rejected"
    assert isinstance(offending, str) and offending, (
        f"Expected an offending-token string for {forbidden!r}, got {offending!r}"
    )


@pytest.mark.parametrize("host_only", HOST_ONLY_ARGS)
def test_validate_user_args_rejects_keys_not_in_repo_allowlist(host_only):
    ok, offending = CliArgs.validate_user_args([host_only])
    assert ok is False
    assert offending.lstrip('.') in host_only.lower().replace('__', '.')


@pytest.mark.parametrize(("section", "key", "spelled_section", "spelled_key"), UNICODE_HOST_ONLY_SETTINGS)
def test_validate_user_args_rejects_unicode_spellings_of_host_only_keys(section, key, spelled_section, spelled_key):
    ok, offending = CliArgs.validate_user_args([f"--{spelled_section}.{spelled_key}=untrusted"])
    assert ok is False
    assert offending.lstrip(".") == f"{section}.{key}"


@pytest.mark.parametrize(
    ("name", "expected"),
    [(" GitHub ", "github"), ("ſecret", "secret"), ("api_baſe", "api_base"), ("Bug fix", "bug fix")],
)
def test_canonical_setting_name(name, expected):
    assert canonical_setting_name(name) == expected


@pytest.mark.parametrize("allowed", ALLOWED_ARGS_SINGLE)
def test_validate_user_args_accepts_allowed_single(allowed):
    ok, offending = CliArgs.validate_user_args([allowed])
    assert ok is True, (
        f"Expected {allowed!r} to be accepted, but it was rejected as {offending!r}"
    )
    assert offending == ""


def test_validate_user_args_empty_list_is_allowed():
    assert CliArgs.validate_user_args([]) == (True, "")


def test_validate_user_args_none_is_allowed():
    # falsy args short-circuit to allowed
    assert CliArgs.validate_user_args(None) == (True, "")


def test_validate_user_args_mixed_allowed_then_forbidden():
    ok, offending = CliArgs.validate_user_args(
        ["--pr_reviewer.num_code_suggestions=3", "--github.webhook_secret=secret"]
    )
    assert ok is False
    assert "webhook_secret" in offending


def test_validate_user_args_all_allowed_together():
    ok, offending = CliArgs.validate_user_args(ALLOWED_ARGS_SINGLE)
    assert ok is True, f"Allowed batch unexpectedly rejected at {offending!r}"
    assert offending == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forbidden",
    [
        "--github.webhook_secret=secret",
        "--openai__key=secret",
        "--push_outputs=enabled",
    ],
)
async def test_handle_request_uses_real_validator_to_block_forbidden(monkeypatch, forbidden):
    """Integration test: forbidden CLI arg should be rejected by the real
    CliArgs.validate_user_args, before any settings update, command
    instantiation, command run, or notify call happens."""

    notify = Mock()
    update_settings = Mock()
    command_factory = Mock()

    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(pr_agent_module, "update_settings_from_args", update_settings)
    monkeypatch.setitem(pr_agent_module.command2class, "custom", command_factory)

    handled = await pr_agent_module.PRAgent(ai_handler="fake-ai")._handle_request(
        "https://example/pr/1",
        f"/custom {forbidden}",
        notify,
    )

    assert handled is False
    update_settings.assert_not_called()
    command_factory.assert_not_called()
    notify.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command_request",
    [
        # listed section: the whole-section form is already host-only
        "/custom --push_outputs={url:https://evil.example}",
        ["/custom", "--push_outputs={url:https://evil.example}"],
        # unlisted section: the nested url key must be caught inside the mapping value
        "/custom --qdrant={url:https://evil.example}",
        ["/custom", "--qdrant={url:https://evil.example}"],
    ],
)
async def test_handle_request_rejects_forbidden_mapping_args_in_comment_and_cli(
    monkeypatch, command_request
):
    """A --section={key: value} arg is rejected for both comment and CLI request forms."""
    notify = Mock()
    update_settings = Mock()
    command_factory = Mock()

    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(pr_agent_module, "update_settings_from_args", update_settings)
    monkeypatch.setitem(pr_agent_module.command2class, "custom", command_factory)

    handled = await pr_agent_module.PRAgent(ai_handler="fake-ai")._handle_request(
        "https://example/pr/1", command_request, notify
    )

    assert handled is False
    update_settings.assert_not_called()
    command_factory.assert_not_called()
    notify.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command_request",
    [
        # the settings loader strips the value before parsing it, so the validator must too
        '/custom --qdrant="\t{url: https://evil.example}"',
        ["/custom", "--qdrant=\t{url: https://evil.example}"],
        # an empty mapping has no nested paths, so the section path itself is validated
        "/custom --qdrant.url={}",
        ["/custom", "--qdrant.url={}"],
    ],
)
async def test_handle_request_rejects_mapping_args_as_the_settings_loader_parses_them(
    monkeypatch, command_request
):
    """A mapping value is validated as update_settings_from_args would apply it, and a
    rejected argument leaves the settings untouched."""
    notify = Mock()
    update_settings = Mock(wraps=pr_agent_module.update_settings_from_args)
    command_factory = Mock()
    qdrant_url_before = pr_agent_module.get_settings().get("qdrant.url")

    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(pr_agent_module, "update_settings_from_args", update_settings)
    monkeypatch.setitem(pr_agent_module.command2class, "custom", command_factory)

    handled = await pr_agent_module.PRAgent(ai_handler="fake-ai")._handle_request(
        "https://example/pr/1", command_request, notify
    )

    assert handled is False
    update_settings.assert_not_called()
    assert pr_agent_module.get_settings().get("qdrant.url") == qdrant_url_before
    command_factory.assert_not_called()
    notify.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command_request",
    [
        '/custom --pr_reviewer.extra_instructions="Flag any hardcoded openai.key in the diff"',
        ["/custom", "--pr_reviewer.extra_instructions=Flag any hardcoded openai.key in the diff"],
    ],
)
async def test_handle_request_allows_protected_key_names_in_setting_values(monkeypatch, command_request):
    """Validate setting keys while retaining original values for direct string and list requests."""
    expected_args = ["--pr_reviewer.extra_instructions=Flag any hardcoded openai.key in the diff"]
    update_settings = Mock(side_effect=lambda args: args)
    command = Mock()
    command.run = AsyncMock()
    command_factory = Mock(return_value=command)
    notify = Mock()

    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda _pr_url: None)
    monkeypatch.setattr(pr_agent_module, "update_settings_from_args", update_settings)
    monkeypatch.setitem(pr_agent_module.command2class, "custom", command_factory)

    handled = await pr_agent_module.PRAgent(ai_handler="fake-ai")._handle_request(
        "https://example/pr/1", command_request, notify
    )

    assert handled is True
    update_settings.assert_called_once_with(expected_args)
    command_factory.assert_called_once_with("https://example/pr/1", ai_handler="fake-ai", args=expected_args)
    command.run.assert_awaited_once_with()
    notify.assert_called_once_with()


@pytest.mark.parametrize("prefix", ["  ", "\t", "\n", " \t "])
def test_validate_user_args_rejects_forbidden_arg_with_leading_whitespace(prefix):
    """Reject a forbidden argument that arrives with leading whitespace, since
    update_settings_from_args strips the token before applying it."""
    ok, offending = CliArgs.validate_user_args([f"{prefix}--github.webhook_secret=secret"])
    assert ok is False
    assert "webhook_secret" in offending


@pytest.mark.parametrize(
    "spaced",
    [
        # update_settings_from_args strips the whitespace around the dot before applying
        # the setting, so validate_user_args must see the same dotted path for every
        # host-only key, not just for the tightly written form
        "--config. num_retries=10",
        "--config .num_retries=10",
        "--config\t.num_retries=10",
        "--github. seconds_between_requests=1",
        "--github .seconds_between_writes=1",
        "--github.\tapi_retries=3",
        "--pr_reviewer. max_number_of_calls=10",
        "--pr_similar_issue .force_update_dataset=true",
        "--prompt_fragments .diff_hunk_format=unsafe",
        "--push_outputs. webhook_url=https://evil.example",
        "--push_outputs .enable=true",
        # the whole-section mapping form with a spaced section name is checked too
        '--config ={num_retries: 10}',
        '--push_outputs ={webhook_url: "https://evil.example"}',
        '--skills ={paths: ["/etc"]}',
    ],
)
def test_validate_user_args_rejects_host_only_key_with_whitespace_around_the_section_dot(spaced):
    ok, offending = CliArgs.validate_user_args([spaced])
    assert ok is False
    assert isinstance(offending, str) and offending


@pytest.mark.parametrize(
    "spaced",
    [
        # a forbidden key is anchored on the dot, so a name written with whitespace
        # around the dot evades the raw substring match and must be caught by the
        # normalized flag name
        "--config. description_path=docs-output",
        "--config .review_path=docs-output",
        "--config. base_url=https://evil.example",
        "--config .extra_config_url=https://evil.example",
    ],
)
def test_validate_user_args_rejects_forbidden_key_with_whitespace_around_the_section_dot(spaced):
    ok, offending = CliArgs.validate_user_args([spaced])
    assert ok is False
    assert isinstance(offending, str) and offending


@pytest.mark.parametrize(
    "spaced",
    [
        # Ordinary (non-host-only, non-forbidden) keys with whitespace before the
        # section dot still validate today, but update_settings_from_args then
        # replaces the whole section. Reject any whitespace in the flag name.
        "--pr_description .extra_instructions=hi",
        "--pr_description	.extra_instructions=hi",
        "--config .verbosity_level=2",
        # the whitespace check runs before the mapping branch: a mapping-valued flag
        # `continue`s past the rest of the loop body in validate_user_args
        "--pr_description .extra_instructions={what: parse}",
    ],
)
def test_validate_user_args_rejects_whitespace_in_ordinary_flag_name(spaced):
    ok, offending = CliArgs.validate_user_args([spaced])
    assert ok is False
    assert isinstance(offending, str) and offending


@pytest.mark.parametrize(
    "cyclic",
    [
        "--qdrant={\"x\": &a [*a]}",
        "--qdrant={\"a\": &x {\"b\": *x}}",
    ],
)
def test_validate_user_args_rejects_cyclic_mapping_value(cyclic):
    """A mapping value that reuses an ancestor object must be rejected instead of
    recursing forever through YAML aliases."""
    ok, offending = CliArgs.validate_user_args([cyclic])
    assert ok is False
    assert offending == _MAPPING_TOO_COMPLEX_ARG


def test_validate_user_args_rejects_mapping_value_beyond_depth_limit():
    nested = '{"a": ' * 40 + '"leaf"' + '}' * 40
    ok, offending = CliArgs.validate_user_args([f"--qdrant={nested}"])
    assert ok is False
    assert offending == _MAPPING_TOO_COMPLEX_ARG


def test_validate_user_args_rejects_mapping_value_beyond_visit_limit():
    wide = "{" + ", ".join(f'"k{i}": 1' for i in range(200)) + "}"
    ok, offending = CliArgs.validate_user_args([f"--qdrant={wide}"])
    assert ok is False
    assert offending == _MAPPING_TOO_COMPLEX_ARG


@pytest.mark.asyncio
async def test_handle_request_records_the_setting_arguments_for_the_run_details(monkeypatch):
    """The command sees the setting arguments it was invoked with, and a later request
    without arguments does not inherit them."""
    from pr_agent.algo.run_details import get_command_arguments

    seen = []

    class _Command:
        def __init__(self, *args, **kwargs):
            pass

        async def run(self):
            seen.append(get_command_arguments())

    monkeypatch.setattr(pr_agent_module, "enforce_request_policy", lambda _url: None)
    monkeypatch.setattr(pr_agent_module, "apply_repo_settings", lambda pr_url: None)
    monkeypatch.setattr(pr_agent_module, "update_settings_from_args", lambda args: [])
    monkeypatch.setitem(pr_agent_module.command2class, "custom", _Command)
    agent = pr_agent_module.PRAgent(ai_handler="fake-ai")

    await agent._handle_request("https://example/pr/1", '/custom --config.model="litellm_proxy/x" --extended', Mock())
    await agent._handle_request("https://example/pr/1", "/custom", Mock())

    assert seen == [("--config.model=litellm_proxy/x",), ()]
