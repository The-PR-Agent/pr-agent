import asyncio
import copy
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import dynaconf
from starlette_context import context

from pr_agent.agent.pr_agent import (
    PRAgent,
    _normalize_boolean_settings,
    parse_command,
    publish_incomplete_files_comment,
    response_language_instructions,
)
from pr_agent.agent.request_policy import RequestOutcome, enforce_request_policy
from pr_agent.algo.ai_handlers.litellm_helpers import (
    DEFAULT_CALLBACK_TIMEOUT_SECONDS,
    drain_litellm_callbacks,
    litellm_callbacks_registered,
)
from pr_agent.algo.artifacts import inject_artifact_context as _inject_artifact_context
from pr_agent.algo.run_details import command_failed, init_run_details
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.commands.pr_description import PRDescription
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings, safe_request_cycle_context
from pr_agent.doctor import PROVIDER_AUTH_CORRECTIONS, missing_provider_key_env_vars
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.github_provider import IncompletePullRequestFilesError
from pr_agent.git_providers.utils import apply_host_settings, apply_repo_settings
from pr_agent.log import get_logger, setup_logger
from pr_agent.servers.github_common import (
    _reformat_quote_ask_command,
    handle_file_question_comment,
    handle_line_comments,
    matches_review_state,
    pushed_base_branch_merge,
    revoke_auto_approval_on_push,
)
from pr_agent.servers.utils import dedupe_review_commands, is_ask_command_comment


@dataclass
class _ActionStatus:
    failed: bool = False


_action_status: ContextVar[_ActionStatus | None] = ContextVar("pr_agent_action_status", default=None)


def is_true(value: str | bool | int, default: bool = False, setting_name: str | None = None) -> bool:
    return _as_bool_setting(value, default=default, setting_name=setting_name)


def _auto_feedback_disabled() -> bool:
    """Whether config.disable_auto_feedback stops automatic GitHub Action commands."""
    disable_auto_feedback = get_setting_or_env("CONFIG.DISABLE_AUTO_FEEDBACK", None)
    if disable_auto_feedback is None:
        disable_auto_feedback = get_settings().get("CONFIG.DISABLE_AUTO_FEEDBACK", False)
    return is_true(
        disable_auto_feedback,
        default=True,
        setting_name="config.disable_auto_feedback",
    )


def get_setting_or_env(key: str, default: str | bool | None = None) -> str | bool | None:
    try:
        value = get_settings().get(key, default)
    except AttributeError:  # TBD still need to debug why this happens on GitHub Actions
        value = os.getenv(key, None) or os.getenv(key.upper(), None) or os.getenv(key.lower(), None) or default
    return value


_WRITE_ACCESS_ROLES = frozenset({"admin", "maintain", "write"})


def _commenter_has_write_access(event_payload, github_token) -> bool:
    """Whether the comment author may run comment commands in this repository.

    Comment commands spend the workflow owner's model key and can rewrite the PR
    description, so by default only admin/maintain/write collaborators may run
    them. Owners who want the old behaviour set
    github_action_config.allow_comment_commands_without_write_access=true in the
    workflow env. Any failure to verify permission refuses the command.
    """
    if is_true(
        get_setting_or_env(
            "GITHUB_ACTION_CONFIG.ALLOW_COMMENT_COMMANDS_WITHOUT_WRITE_ACCESS", False
        ),
        setting_name="github_action_config.allow_comment_commands_without_write_access",
    ):
        return True
    comment = event_payload.get("comment") or {}
    login = (comment.get("user") or {}).get("login") or (event_payload.get("sender") or {}).get("login")
    repository = (event_payload.get("repository") or {}).get("full_name")
    if not repository:
        # Replay/synthetic payloads may omit repository; recover owner/repo from
        # the API url of the issue or pull request the comment belongs to.
        for url in (
            (event_payload.get("issue") or {}).get("url"),
            comment.get("pull_request_url"),
            (event_payload.get("pull_request") or {}).get("url"),
        ):
            if isinstance(url, str) and "/repos/" in url:
                parts = url.split("/repos/", 1)[1].split("/")
                if len(parts) >= 2 and parts[0] and parts[1]:
                    repository = f"{parts[0]}/{parts[1]}"
                    break
    if not login or not repository or "/" not in repository or not github_token:
        get_logger().info("Skipping comment command: cannot verify commenter write access")
        return False
    owner, repo = repository.split("/", 1)
    base_url = (
        os.environ.get("GITHUB_API_URL")
        or get_settings().get("GITHUB.BASE_URL", "https://api.github.com")
        or "https://api.github.com"
    ).rstrip("/")
    permission_url = (
        f"{base_url}/repos/{urllib.parse.quote(owner, safe='')}/{urllib.parse.quote(repo, safe='')}"
        f"/collaborators/{urllib.parse.quote(str(login), safe='')}/permission"
    )
    request = urllib.request.Request(
        permission_url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {github_token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        get_logger().info("Skipping comment command: commenter permission check failed")
        return False
    # A custom repository role based on write reports its custom name in
    # role_name and "write" in permission, so accept either field showing
    # write access instead of letting role_name shadow the effective level.
    roles = {
        str(payload.get(field) or "").strip().lower()
        for field in ("permission", "role_name")
    }
    if not roles & _WRITE_ACCESS_ROLES:
        get_logger().info("Skipping comment command: commenter does not have write access")
        return False
    return True


def get_list_setting_or_env(key, fallback=None):
    value = get_setting_or_env(key, None)
    if value is None:
        value = fallback
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
    return normalize_setting_list(value)


def _refresh_shared_provider(pr_url):
    """Give each command of the run the view of the PR a provider of its own would give it.

    Reset the diff state, as the webhook servers do between automatic commands, and re-read the PR, so that
    a label, the title or a head that changed since the previous command is seen. Raise when the PR cannot be
    read, as a provider of its own would, so no command runs on a snapshot that may be stale.
    """
    provider = context.get("git_provider", {}).get(pr_url) if context.exists() else None
    for hook_name in ("reset_diff_cache_for_command", "refresh_pr_for_command"):
        hook = getattr(provider, hook_name, None)
        if callable(hook):
            hook()


async def _handle_request(url, body, notify=None):
    # Install a fresh collector so `command_failed()` below cannot read a verdict left
    # behind by a previous command; the command replaces it with its own on entry.
    init_run_details()
    try:
        _refresh_shared_provider(url)
    except Exception:
        # PRAgent.handle_request fails a command whose PR cannot be read instead of raising; do the same.
        get_logger().exception("Failed to refresh the pull request, not running the command.")
        _mark_action_failed()
        return
    result = await PRAgent().handle_request(url, body, notify=notify)
    if result is RequestOutcome.SKIPPED:
        return RequestOutcome.SKIPPED
    if result is False:
        _mark_action_failed()
    _fail_on_recorded_command_error()


async def _handle_configured_command(url, command):
    try:
        command_args = parse_command(command) if isinstance(command, str) else command
        if not command_args:
            raise ValueError("Empty configured command")
    except ValueError:
        get_logger().error("Failed to parse a configured command; skipping it.")
        _mark_action_failed()
        return
    return await _handle_request(url, command_args)


def _mark_action_failed():
    status = _action_status.get()
    if status is not None:
        status.failed = True


def _settings_pr_url(event_payload, event_name):
    """The PR url repo-level settings load from, whatever shape the event has.

    PR events carry it top-level; comment events under "issue"; workflow_run only
    resolves it for pull-request-originated runs, like its own branch below. It is the
    API url the commands use, so one provider serves the settings, the policy
    check and the commands.
    """
    pull_request = (
        event_payload.get("pull_request")
        or event_payload.get("issue", {}).get("pull_request")
        or {}
    )
    pr_url = pull_request.get("url") or pull_request.get("html_url")
    if event_name == "workflow_run":
        workflow_run = event_payload.get("workflow_run", {})
        if workflow_run.get("event") in ("pull_request", "pull_request_target"):
            pr_url = (workflow_run.get("pull_requests") or [{}])[0].get("url")
    return pr_url


def _fail_on_recorded_command_error():
    # Fail the Action on a failure the command recorded but swallowed (propagate_command_errors=false),
    # so a PR that got no review is not reported green (#3705). The operator opts out with
    # GITHUB_ACTION_CONFIG.FAIL_ON_COMMAND_ERRORS=false; comment arguments cannot change it.
    if not is_true(get_setting_or_env("GITHUB_ACTION_CONFIG.FAIL_ON_COMMAND_ERRORS", True)):
        return
    if command_failed():
        get_logger().warning("Command reported success but recorded a failure; failing the action")
        _mark_action_failed()


async def _run_auto_command(command_class, pr_url):
    """Run a direct auto command while preserving GitHub Action failure semantics."""
    # Install a fresh collector so `command_failed()` below cannot read a verdict left
    # behind by a previous command; the command replaces it with its own on entry.
    init_run_details()
    _refresh_shared_provider(pr_url)
    _normalize_boolean_settings()
    try:
        # Like PRAgent.handle_request: the LiteLLM handler reads pr_url from the log
        # context to build the session id.
        with response_language_instructions(), get_logger().contextualize(pr_url=pr_url):
            result = await command_class(pr_url).run()
    except IncompletePullRequestFilesError as error:
        await asyncio.to_thread(publish_incomplete_files_comment, pr_url, error)
        raise
    if result is False:
        _mark_action_failed()
    _fail_on_recorded_command_error()


async def _run_review_commands(event_payload):
    action = event_payload.get("action")
    if action != "submitted":
        get_logger().info(f"Skipping pull_request_review action: {action}")
        return
    if event_payload.get("sender", {}).get("type") == "Bot":
        get_logger().info("Skipping pull_request_review event from a bot sender")
        return

    pull_request = event_payload.get("pull_request", {})
    pr_url = pull_request.get("url")
    if not pr_url:
        get_logger().info("Skipping pull_request_review: pull_request.url is missing")
        return

    review = event_payload.get("review", {})
    review_state = review.get("state", "") if isinstance(review, dict) else ""
    review_author_type = ""
    if isinstance(review, dict):
        review_author = review.get("user", {})
        if isinstance(review_author, dict):
            review_author_type = str(review_author.get("type", "")).strip().lower()
    review_author_types = get_list_setting_or_env(
        "GITHUB_ACTION_CONFIG.REVIEW_AUTHOR_TYPES",
        get_settings().get("GITHUB_APP.REVIEW_AUTHOR_TYPES", ["User"]),
    )
    review_author_types = {
        str(author_type).strip().lower() for author_type in review_author_types if str(author_type).strip()
    }
    if review_author_type not in review_author_types:
        get_logger().info(
            f"Skipping pull_request_review from {review_author_type=}: author type is not configured"
        )
        return
    review_states = get_list_setting_or_env(
        "GITHUB_ACTION_CONFIG.REVIEW_STATES",
        get_settings().get("GITHUB_APP.REVIEW_STATES", ["changes_requested"]),
    )
    if not matches_review_state(review_state, review_states):
        get_logger().info(f"Skipping pull_request_review with {review_state=}: state is not configured")
        return

    review_commands = dedupe_review_commands(
        get_list_setting_or_env(
            "GITHUB_ACTION_CONFIG.REVIEW_COMMANDS",
            get_settings().get("GITHUB_APP.REVIEW_COMMANDS", []),
        )
    )
    if not review_commands:
        get_logger().info("No review_commands configured, skipping pull_request_review")
        return

    feedback_on_draft = get_setting_or_env("GITHUB_ACTION_CONFIG.FEEDBACK_ON_DRAFT_PR", None)
    if feedback_on_draft is None:
        feedback_on_draft = get_settings().get("GITHUB_APP.FEEDBACK_ON_DRAFT_PR", False)
    if pull_request.get("draft", True) and not is_true(feedback_on_draft):
        get_logger().info(f"Skipping draft PR for pull_request_review: {pr_url=}")
        return

    if _auto_feedback_disabled():
        get_logger().info(f"Auto feedback is disabled, skipping pull_request_review: {pr_url=}")
        return

    _inject_artifact_context()
    get_settings().config.is_auto_command = True
    get_settings().pr_description.final_update_message = False
    get_logger().info(f"Running review commands: {review_commands}")
    for command in review_commands:
        if await _handle_configured_command(pr_url, command) is RequestOutcome.SKIPPED:
            return


async def run_action():
    # Get environment variables
    GITHUB_EVENT_NAME = os.environ.get('GITHUB_EVENT_NAME')
    GITHUB_EVENT_PATH = os.environ.get('GITHUB_EVENT_PATH')
    OPENAI_KEY = os.environ.get('OPENAI_KEY') or os.environ.get('OPENAI.KEY')
    OPENAI_ORG = os.environ.get('OPENAI_ORG') or os.environ.get('OPENAI.ORG')
    GITHUB_TOKEN = os.environ.get('GITHUB_TOKEN')
    # get_settings().set("CONFIG.PUBLISH_OUTPUT_PROGRESS", False)

    # Check if required environment variables are set
    if not GITHUB_EVENT_NAME:
        print("GITHUB_EVENT_NAME not set")
        return
    if not GITHUB_EVENT_PATH:
        print("GITHUB_EVENT_PATH not set")
        return

    # Set the environment variables in the settings
    if OPENAI_KEY:
        get_settings().set("OPENAI.KEY", OPENAI_KEY)
    if OPENAI_ORG:
        get_settings().set("OPENAI.ORG", OPENAI_ORG)
    get_settings().set("GITHUB.USER_TOKEN", GITHUB_TOKEN)
    get_settings().set("GITHUB.DEPLOYMENT_TYPE", "user")
    enable_output = get_setting_or_env("GITHUB_ACTION_CONFIG.ENABLE_OUTPUT", True)
    if isinstance(enable_output, str) and not enable_output.strip():
        enable_output = False
    else:
        enable_output = _as_bool_setting(enable_output, default=True)
    get_settings().set("GITHUB_ACTION_CONFIG.ENABLE_OUTPUT", enable_output)

    # Load the event payload. GitHub writes it as UTF-8; read it that way instead of
    # with the runner's locale encoding, which would fail on a non-ASCII PR title or
    # comment on a cp1252 runner.
    try:
        with open(GITHUB_EVENT_PATH, encoding="utf-8") as f:
            event_payload = json.load(f)
    except json.decoder.JSONDecodeError as e:
        print(f"Failed to parse JSON: {e}")
        return

    # Skip ignored comments before loading repository settings or checking a model API key.
    if GITHUB_EVENT_NAME in ("issue_comment", "pull_request_review_comment"):
        if event_payload.get("action") not in ("created", "edited"):
            return
        # Skip comments authored by bots (including pr-agent's own
        # "Preparing review..." messages), which would otherwise re-fire
        # the action and be parsed as a command, causing a feedback loop.
        # Mirrors the `if: github.event.sender.type != 'Bot'` workflow
        # guard so users don't have to add it themselves. See issue #2398.
        if event_payload.get("sender", {}).get("type") == "Bot":
            get_logger().info("Skipping comment event from a bot sender to avoid a feedback loop")
            return
        comment_body = event_payload.get("comment", {}).get("body")
        if not comment_body:
            return
        # Skip comments that are not commands, mirroring the webhook guard
        # in github_app.py. Otherwise a plain comment is lexed as an unknown
        # command, PRAgent.handle_request returns False and the action exits 1.
        if isinstance(comment_body, str) and not comment_body.lstrip().startswith("/"):
            reformatted = _reformat_quote_ask_command(comment_body) if "/ask" in comment_body else None
            if reformatted is not None:
                comment_body = reformatted
                get_logger().info(f"Reformatting comment_body so command is at the beginning: {comment_body}")
            else:
                get_logger().info("Ignoring comment not starting with /")
                return

    pr_url = _settings_pr_url(event_payload, GITHUB_EVENT_NAME)
    if not GITHUB_TOKEN:
        issue_url = event_payload.get("issue", {}).get("url") if GITHUB_EVENT_NAME == "issue_comment" else None
        if pr_url or issue_url:
            raise SystemExit("GITHUB_TOKEN not set; provide it in this workflow's env before running PR-Agent.")
        return

    # Comment commands are opt-in for non-collaborators: verify write access
    # before loading repository settings or spending the model key. Automatic
    # pull_request/pull_request_target commands are unaffected.
    if GITHUB_EVENT_NAME in ("issue_comment", "pull_request_review_comment"):
        if not _commenter_has_write_access(event_payload, GITHUB_TOKEN):
            return

    if GITHUB_EVENT_NAME in ("pull_request", "pull_request_target"):
        revoke_auto_approval_on_push(event_payload)

    settings_provider = None
    try:
        get_logger().info("Applying repo settings")
        if pr_url:
            settings_provider = apply_repo_settings(pr_url)
            get_logger().info(f"enable_custom_labels: {get_settings().config.enable_custom_labels}")
    except Exception as e:
        get_logger().info(f"github action: failed to apply repo settings: {e}")
    if GITHUB_EVENT_NAME not in ("pull_request", "pull_request_target", "workflow_run"):
        settings_provider = None

    if (
        GITHUB_EVENT_NAME in ("pull_request", "pull_request_target", "workflow_run", "pull_request_review")
        and _auto_feedback_disabled()
    ):
        get_logger().info(f"Auto feedback is disabled, skipping {GITHUB_EVENT_NAME}: {pr_url=}")
        return

    # Gate on the active provider's key after repo settings are applied (a repo-level
    # .pr_agent.toml can select a different provider) but before model-backed commands run: carrying
    # on with the placeholder only fails every call a full run later (#4195, #4324).
    # Keyless providers defer to the run, as in `pr-agent doctor`; so do events with no
    # PR, which have no repo settings to judge from. Bare static commands need no model key.
    static_comment_command = (
        GITHUB_EVENT_NAME in ("issue_comment", "pull_request_review_comment")
        and isinstance(comment_body, str)
        and comment_body.strip().lower() in {"/help", "/config", "/settings"}
    )
    missing_key = missing_provider_key_env_vars() if pr_url and not static_comment_command else None
    if missing_key is not None:
        # Skip ignored automatic PR batches before enforcing a model key they do not need.
        if (GITHUB_EVENT_NAME in ("pull_request", "pull_request_target", "workflow_run")
                and enforce_request_policy(pr_url, provider=settings_provider) is False):
            return
        _provider, env_var_names = missing_key
        # Raised, not printed, and rendered only from constant-table env var names and
        # static text: CodeQL's clear-text-logging sinks (logging/print/stderr) never
        # see anything derived near key handling, and the raise is not a sink itself.
        correction = PROVIDER_AUTH_CORRECTIONS.get(env_var_names)
        if correction is not None:
            raise SystemExit(
                f"Stopping before any command runs: {correction} 'pr-agent doctor' preflights the same check by hand."
            )
        key_hint = (
            f"Set {' or '.join(env_var_names)} in this workflow's env."
            if env_var_names
            else "Replace the placeholder key in provider settings or workflow env."
        )
        raise SystemExit(
            "Stopping before any command runs: no usable API key for the active model's provider. "
            f"{key_hint} "
            "'pr-agent doctor' preflights the same check by hand."
        )

    # Handle pull request opened event
    if GITHUB_EVENT_NAME == "pull_request" or GITHUB_EVENT_NAME == "pull_request_target":
        # Inject artifact context here so it runs after apply_repo_settings above
        _inject_artifact_context()
        action = event_payload.get("action")

        # Retrieve the list of actions from the configuration
        pr_actions = normalize_setting_list(
            get_settings().get(
                "GITHUB_ACTION_CONFIG.PR_ACTIONS", ["opened", "reopened", "ready_for_review", "review_requested"]
            ),
            split_commas=True,
        )

        # Handle synchronize first so it is not captured by pr_actions
        if action == "synchronize":
            push_trigger = get_settings().get(
                "github_action_config.handle_push_trigger",
                get_settings().get("github_app.handle_push_trigger", False),
            )
            if is_true(push_trigger):
                pr_url = event_payload.get("pull_request", {}).get("url")
                if not pr_url:
                    return
                before_sha = event_payload.get("before")
                after_sha = event_payload.get("after")
                if before_sha is not None and before_sha == after_sha:
                    return
                ignore_merge_commits = get_settings().get(
                    "github_action_config.push_trigger_ignore_merge_commits",
                    get_settings().get("github_app.push_trigger_ignore_merge_commits", True),
                )
                if is_true(
                    ignore_merge_commits,
                    default=True,
                    setting_name="github_action_config.push_trigger_ignore_merge_commits",
                ) and pushed_base_branch_merge(settings_provider, before_sha, after_sha):
                    get_logger().info("Skipping synchronize: the push only merged the base branch")
                    return
                sender_type = event_payload.get("sender", {}).get("type")
                ignore_bot_commits = get_settings().get(
                    "github_action_config.push_trigger_ignore_bot_commits",
                    get_settings().get("github_app.push_trigger_ignore_bot_commits", True),
                )
                if is_true(
                    ignore_bot_commits,
                    default=True,
                    setting_name="github_action_config.push_trigger_ignore_bot_commits",
                ) and sender_type == "Bot":
                    get_logger().info("Skipping synchronize: bot commit detected")
                    return
                push_commands = get_settings().get(
                    "github_action_config.push_commands",
                    get_settings().get("github_app.push_commands", []),
                )
                push_commands = dedupe_review_commands(normalize_setting_list(push_commands))
                if not push_commands:
                    get_logger().info("No push_commands configured, skipping synchronize")
                    return
                get_settings().config.is_auto_command = True
                get_settings().pr_description.final_update_message = False
                get_logger().info(f"Running push commands: {push_commands}")
                del settings_provider
                for command in push_commands:
                    if await _handle_configured_command(pr_url, command) is RequestOutcome.SKIPPED:
                        return
                return
        if action in pr_actions:
            pull_request = event_payload.get("pull_request") or {}
            created_at = pull_request.get("created_at")
            if (
                action == "review_requested"
                and "opened" in pr_actions
                and created_at
                and created_at == pull_request.get("updated_at")
            ):
                # The configured opened event already runs the initial automatic command batch.
                get_logger().info("Skipping initial review_requested event")
                return
            pr_url = pull_request.get("url")
            if pr_url:
                allowed = enforce_request_policy(pr_url, provider=settings_provider)
                del settings_provider
                if allowed is False:
                    return
                # legacy - supporting both GITHUB_ACTION and GITHUB_ACTION_CONFIG
                auto_review = get_setting_or_env("GITHUB_ACTION.AUTO_REVIEW", None)
                if auto_review is None:
                    auto_review = get_setting_or_env("GITHUB_ACTION_CONFIG.AUTO_REVIEW", None)
                auto_describe = get_setting_or_env("GITHUB_ACTION.AUTO_DESCRIBE", None)
                if auto_describe is None:
                    auto_describe = get_setting_or_env("GITHUB_ACTION_CONFIG.AUTO_DESCRIBE", None)
                auto_improve = get_setting_or_env("GITHUB_ACTION.AUTO_IMPROVE", None)
                if auto_improve is None:
                    auto_improve = get_setting_or_env("GITHUB_ACTION_CONFIG.AUTO_IMPROVE", None)

                # Set the configuration for auto actions
                get_settings().config.is_auto_command = True  # Set the flag to indicate that the command is auto
                # No final update message when auto_describe is enabled
                get_settings().pr_description.final_update_message = False
                get_logger().info(
                    f"Running auto actions: "
                    f"auto_describe={auto_describe}, auto_review={auto_review}, auto_improve={auto_improve}")

                # invoke by default describe and review
                if auto_describe is None or is_true(auto_describe):
                    await _run_auto_command(PRDescription, pr_url)
                # /improve runs /review, so either flag runs the one review.
                if auto_review is None or is_true(auto_review) or is_true(auto_improve):
                    await _run_auto_command(PRReviewer, pr_url)
        else:
            get_logger().info(f"Skipping action: {action}")

    # Handle submitted pull request review event
    elif GITHUB_EVENT_NAME == "pull_request_review":
        return await _run_review_commands(event_payload)

    # Handle issue comment event
    elif GITHUB_EVENT_NAME == "issue_comment" or GITHUB_EVENT_NAME == "pull_request_review_comment":
        action = event_payload.get("action")
        if action in ["created", "edited"]:
            try:
                if GITHUB_EVENT_NAME == "pull_request_review_comment":
                    if is_ask_command_comment(comment_body):
                        comment_body = (handle_file_question_comment(event_payload, comment_body)
                                        or handle_line_comments(event_payload, comment_body))
            except Exception as e:
                get_logger().error(f"Failed to handle line comments: {e}")
                return
            if comment_body:
                is_pr = False
                disable_eyes = False
                # check if issue is pull request
                if event_payload.get("issue", {}).get("pull_request"):
                    url = event_payload.get("issue", {}).get("pull_request", {}).get("url")
                    is_pr = True
                elif event_payload.get("comment", {}).get("pull_request_url"):  # for 'pull_request_review_comment
                    url = event_payload.get("comment", {}).get("pull_request_url")
                    is_pr = True
                    disable_eyes = True
                else:
                    url = event_payload.get("issue", {}).get("url")

                if url:
                    # handle_line_comments returns an argv list for /ask line
                    # comments to bypass shell-style tokenization; otherwise it
                    # returns the raw comment string. Only normalize when the
                    # payload is a string, otherwise the argv list would be
                    # passed through .strip().lower() and raise AttributeError.
                    if isinstance(comment_body, str):
                        body = comment_body.strip()
                    else:
                        body = comment_body
                    comment_id = event_payload.get("comment", {}).get("id")
                    if is_pr and not disable_eyes:
                        provider = get_git_provider_with_context(url)
                    if is_pr:
                        _inject_artifact_context()
                        await _handle_request(
                            url,
                            body,
                            notify=None if disable_eyes else lambda: provider.add_eyes_reaction(
                                comment_id, disable_eyes=disable_eyes
                            ),
                        )
                    else:
                        await _handle_request(url, body)

    # Handle workflow_run event (triggered after another workflow completes, e.g. after a terraform plan)
    elif GITHUB_EVENT_NAME == "workflow_run":
        workflow_run = event_payload.get("workflow_run", {})
        if workflow_run.get("event") not in ("pull_request", "pull_request_target"):
            get_logger().info(
                f"Skipping workflow_run: originating event is '{workflow_run.get('event')}', "
                "not 'pull_request' or 'pull_request_target'"
            )
            return

        pull_requests = workflow_run.get("pull_requests", [])
        if not pull_requests:
            get_logger().info("Skipping workflow_run: no pull_requests found in payload (fork PRs are not supported)")
            return

        pr_url = pull_requests[0].get("url")
        if not pr_url:
            get_logger().info("Skipping workflow_run: pull_requests[0] has no url")
            return

        # Repo settings were already applied before the key gate, which judges the
        # provider they select.
        allowed = enforce_request_policy(pr_url, provider=settings_provider)
        del settings_provider
        if allowed is False:
            return

        # Inject artifact context after repo settings are applied for workflow_run
        _inject_artifact_context()
        _inject_ci_conclusion(workflow_run.get("conclusion"))

        auto_review = get_setting_or_env("GITHUB_ACTION.AUTO_REVIEW", None)
        if auto_review is None:
            auto_review = get_setting_or_env("GITHUB_ACTION_CONFIG.AUTO_REVIEW", None)
        auto_describe = get_setting_or_env("GITHUB_ACTION.AUTO_DESCRIBE", None)
        if auto_describe is None:
            auto_describe = get_setting_or_env("GITHUB_ACTION_CONFIG.AUTO_DESCRIBE", None)
        auto_improve = get_setting_or_env("GITHUB_ACTION.AUTO_IMPROVE", None)
        if auto_improve is None:
            auto_improve = get_setting_or_env("GITHUB_ACTION_CONFIG.AUTO_IMPROVE", None)

        get_settings().config.is_auto_command = True
        get_settings().pr_description.final_update_message = False
        get_logger().info(
            f"Running auto actions for workflow_run: auto_describe={auto_describe}, "
            f"auto_review={auto_review}, auto_improve={auto_improve}"
        )

        if auto_describe is None or is_true(auto_describe):
            await _run_auto_command(PRDescription, pr_url)
        # /improve runs /review, so either flag runs the one review.
        if auto_review is None or is_true(auto_review) or is_true(auto_improve):
            await _run_auto_command(PRReviewer, pr_url)


def _inject_ci_conclusion(conclusion):
    """Tell the model how the workflow that triggered this run finished.

    Adds the workflow conclusion to the reviewer's extra instructions so a
    review running after CI knows a failed or cancelled run without config
    changes or new prompt variables.
    """
    if not conclusion:
        return
    text = (
        "CI status\n"
        "=====\n"
        f"The workflow run that triggered this review concluded: {conclusion}.\n"
        "=====\n"
        "Treat any conclusion other than 'success' as CI not having passed cleanly, "
        "and mention it rather than implying the change is clean."
    )
    separator = "\n======\n\n"
    default_target_commands = ["pr_reviewer", "pr_description", "pr_code_suggestions"]
    target_commands = get_settings().get("ARTIFACTS.TARGET_COMMANDS", default_target_commands)
    if isinstance(target_commands, str):
        target_commands = [t.strip() for t in target_commands.split(",") if t.strip()]
    elif not isinstance(target_commands, (list, set, tuple)):
        target_commands = default_target_commands
    target_commands = {str(t).lower() for t in target_commands}
    for key in get_settings():
        setting = get_settings().get(key)
        if isinstance(setting, dynaconf.DataDict):
            if key.lower() in target_commands:
                if hasattr(setting, "extra_instructions"):
                    extra_instructions = str(setting.extra_instructions or "")
                    if text not in extra_instructions:
                        setting.extra_instructions = (
                            extra_instructions + separator + text if extra_instructions else text
                        )


@contextmanager
def _action_settings_scope():
    """Scope a copy of the settings to the run and reset it on any exit, even when the run raises."""
    with safe_request_cycle_context({}):
        # Apply the trusted host layer (CONFIG.EXTRA_CONFIG_URL) to the process-wide settings the copy is taken
        # from, so the options LiteLLM reads from them keep seeing it. Doing so inside the scope lets the run's
        # apply_repo_settings() calls reuse the fetched payload; repository overrides stay in the copy.
        try:
            apply_host_settings()
        except Exception as e:  # run_action() handles the same failure for the events that need these settings
            get_logger().warning(f"github action: failed to apply host settings: {type(e).__name__}")
        context["settings"] = copy.deepcopy(get_settings())
        yield


async def _run_action_and_drain():
    """
    Run the action, then flush litellm's deferred callbacks before the loop closes.

    Wrapping here rather than at the end of run_action() covers its many early
    returns too, and keeps run_action() itself free of teardown concerns.
    """
    status = _ActionStatus()
    token = _action_status.set(status)

    try:
        # One request scope per run, as in the webhook servers and CLI, lets the run's commands share the
        # GitHub provider and its PR, commit and file-content caches instead of rebuilding them per command.
        with _action_settings_scope():
            try:
                await run_action()
            finally:
                if litellm_callbacks_registered():
                    await drain_litellm_callbacks(
                        get_settings().litellm.get(
                            "callback_timeout_seconds",
                            DEFAULT_CALLBACK_TIMEOUT_SECONDS,
                        )
                    )
    finally:
        _action_status.reset(token)

    if status.failed:
        raise SystemExit(1)


def main():
    # github_app is no longer imported here, so its JSON logging setup does not
    # run; configure logging explicitly so the level and analytics filter work.
    setup_logger(level=get_settings().get("CONFIG.LOG_LEVEL", "INFO"))
    asyncio.run(_run_action_and_drain())


if __name__ == '__main__':
    main()
