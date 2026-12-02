import asyncio
import copy
import hashlib
import hmac
import secrets
import time
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import HTTPException
from starlette_context import context

from pr_agent.algo.command_words import split_command_words
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.user_regex import UserRegexBudget, compile_user_regex
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

# custom_merge_loader bypasses Dynaconf token expansion, so TOML references such as
# @get would remain strings. Keep the shared profiles immutable and copy only defaults.
_STANDARD_PR_COMMANDS = (
    "/describe --pr_description.final_update_message=false",
    "/review",
)
_PLAIN_PR_COMMANDS = ("/describe", "/review")
_COMMITTABLE_PR_COMMANDS = (
    "/describe --pr_description.final_update_message=false",
    "/review --pr_code_suggestions.committable_code_suggestions=true",
)
_DEFAULT_PR_COMMANDS_BY_PROVIDER = {
    "github_app": _STANDARD_PR_COMMANDS,
    "gitlab": _STANDARD_PR_COMMANDS,
    "gitea": _PLAIN_PR_COMMANDS,
    "azure_devops_server": _PLAIN_PR_COMMANDS,
    "bitbucket_app": _COMMITTABLE_PR_COMMANDS,
    "bitbucket_server": _COMMITTABLE_PR_COMMANDS,
}
_MISSING = object()


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _ignore_patterns(value):
    """Keep a scalar ignore setting as one pattern rather than its characters.

    An environment value such as CONFIG__IGNORE_PR_LABELS=123 arrives as a number, so numbers
    (including zero) are kept as their text, like config.include_pr_labels.
    """
    if _is_number(value):
        return [str(value)]
    return [str(pattern) if _is_number(pattern) else pattern for pattern in normalize_setting_list(value)]


def _matches_any(patterns, string, budget, setting) -> bool:
    """Search ``string`` with each settings pattern within the shared time budget."""
    return any(budget.run(compile_user_regex(pattern), "search", string, setting) for pattern in patterns)


def get_include_pr_labels() -> list[str]:
    """Keep numeric label names (including zero) active when read from environment settings."""
    value = get_settings().get("CONFIG.INCLUDE_PR_LABELS", [])
    if value is None or value == "" or value == []:
        return []
    return [str(label) for label in value] if isinstance(value, (list, tuple, set)) else [str(value)]


def pin_host_settings_source_for_webhook() -> bool:
    """Remember the trusted source before an earlier host load can change its URL."""
    if not context.exists():
        # Background work without an isolated request must not modify global settings.
        return False
    if context.get("automatic_host_settings_source"):
        return True
    source = get_settings().get("CONFIG.EXTRA_CONFIG_URL")
    if not isinstance(source, str):
        if source is not None and source is not False:
            context["invalid_host_settings_source"] = True
        return False
    if not source.strip():
        return False

    # Some webhook entry points create a request context without preloading
    # settings. Never merge external host TOML into process-wide settings.
    if context.get("settings") is None:
        context["settings"] = copy.deepcopy(get_settings(use_context=False))
    # Remember the selected trusted source even when its first read fails.
    context["automatic_host_settings_source"] = source.strip()
    return True


async def load_host_settings_for_webhook() -> bool:
    """Apply the trusted external host layer before automatic webhook exclusions."""
    if context.exists() and context.get("automatic_host_settings_source"):
        return True
    if not pin_host_settings_source_for_webhook():
        return False

    from pr_agent.git_providers.utils import apply_host_settings

    try:
        await asyncio.to_thread(apply_host_settings)
    except Exception as error:
        # An invalid/unreachable external source must not stop approval revocation.
        # Freeze the failure too, so later repository loads do not hit the same
        # malformed source again or unexpectedly turn a skipped event into an error.
        if context.exists():
            source = context.get("automatic_host_settings_source")
            if source:
                context.setdefault("extra_config_payloads", {})[source] = None
        get_logger().warning(f"Unable to preload Host settings for webhook ({type(error).__name__})")
    return True


def host_settings_unavailable() -> bool:
    """Return True when this webhook's host settings source was pinned but could not be loaded.

    Call it after ``load_host_settings_for_webhook()``. A failed load leaves ``None`` for the
    source in the request's payload cache; a source that was never loaded is not a failure.
    """
    if not context.exists():
        return False
    if context.get("invalid_host_settings_source"):
        return True
    source = context.get("automatic_host_settings_source")
    payloads = context.get("extra_config_payloads") or {}
    return bool(source) and source in payloads and payloads[source] is None


async def preload_host_settings_for_new_automatic_event() -> bool:
    """Preload the external Host source before repository settings for automatic events."""
    source = get_settings().get("CONFIG.EXTRA_CONFIG_URL")
    if source is None or source is False:
        return True
    if not isinstance(source, str):
        get_logger().warning("Request ignored: invalid Host settings source")
        return False
    if not source.strip():
        return True
    return await load_host_settings_for_webhook() and not host_settings_unavailable()


def payload_log_summary(data: object, identifying_fields: Sequence[str] = ()) -> dict:
    """Return a webhook payload's top-level keys and identifying string fields, never its values."""
    if not isinstance(data, dict):
        return {"payload_type": type(data).__name__}

    summary = {"payload_keys": sorted(data.keys())}
    for name in identifying_fields:
        value = data.get(name)
        if isinstance(value, str):
            summary[name] = value
    return summary


def is_command_comment(body) -> bool:
    """Return True when a comment body is a slash-command comment.

    A command comment must start with '/' after leading whitespace, matching the
    check the GitHub app and action already apply. Plain sentences that merely
    begin with a command word ("review looks good to me") must not dispatch a
    command, because the dispatcher strips an optional leading slash.
    """
    return isinstance(body, str) and body.lstrip().startswith("/")


def is_ask_command_comment(body) -> bool:
    """Return True when a comment body starts with the /ask command.

    Match the command token, not a bare prefix the way ``str.startswith`` would.
    A line comment such as "/asking about retries" is not an ask command: the
    dispatcher rejects the unknown "/asking" command, but prefix matching would
    instead rewrite the comment into an /ask_line question whose text is
    "ing about retries". "/ask_line" is the generated command name, so it is
    accepted as well. Recognize aliases and case as the dispatcher does.
    """
    if not isinstance(body, str):
        return False
    stripped = body.lstrip()
    if not stripped:
        return False
    return stripped.split(maxsplit=1)[0].lower() in ("/ask", "/ask_question", "/ask_line")


def auto_feedback_disabled() -> bool:
    """Whether config.disable_auto_feedback stops every auto command (pr_commands, push_commands, ...)."""
    return _as_bool_setting(
        get_settings().get("config.disable_auto_feedback", False),
        default=True,
        setting_name="config.disable_auto_feedback",
    )


_REVIEW_COMMAND_NAMES = frozenset({"review", "review_pr", "improve", "improve_code"})


def _review_command_tokens(command) -> list[str]:
    """Words of a /review, /improve or /improve_code entry, quoting kept, or [] for anything else.

    An entry the command parser rejects (an unterminated quote, for instance) stays apart
    instead of swallowing a valid review entry.
    """
    if not isinstance(command, str):
        return []
    try:
        tokens = split_command_words(command)
    except ValueError:
        return []
    return tokens if tokens and tokens[0].lstrip("/").lower() in _REVIEW_COMMAND_NAMES else []


def dedupe_review_commands(commands: Sequence[str]) -> list[str]:
    """Rewrite /improve and /improve_code to /review and keep a single /review entry.

    /improve runs /review, so a list naming both would review twice. The first review entry stays in
    place and takes the arguments of the removed ones, in order, without repeating an identical argument. Other
    commands, and entries that are not strings, pass through untouched and in order.
    """
    result: list = []
    review_tokens: list[str] | None = None
    review_index = -1
    for command in commands:
        tokens = _review_command_tokens(command)
        if not tokens:
            result.append(command)
            continue
        if review_tokens is None:
            slash = "/" if tokens[0].startswith("/") else ""
            review_tokens = [f"{slash}review", *tokens[1:]]
            review_index = len(result)
            result.append(command)
            continue
        review_tokens.extend(token for token in tokens[1:] if token not in review_tokens[1:])
    if review_tokens is not None:
        result[review_index] = " ".join(review_tokens)
    return result


def get_pr_commands(provider: str) -> Sequence[str]:
    """Return an explicit provider override or a fresh copy of its default profile."""
    configured = get_settings().get(f"{provider}.pr_commands", _MISSING)
    if configured is not _MISSING:
        if isinstance(configured, str):
            configured = normalize_setting_list(configured)
        return dedupe_review_commands(configured) if configured else configured
    return list(_DEFAULT_PR_COMMANDS_BY_PROVIDER[provider])


def verify_signature(payload_body, secret_token, signature_header):
    """Verify that the payload was sent from GitHub by validating SHA256.

    Raise and return 403 if not authorized.

    Args:
        payload_body: original request body to verify (request.body())
        secret_token: GitHub app webhook token (WEBHOOK_SECRET)
        signature_header: header received from GitHub (x-hub-signature-256)
    """
    if not signature_header:
        raise HTTPException(status_code=403, detail="x-hub-signature-256 header is missing!")
    hash_object = hmac.new(secret_token.encode('utf-8'), msg=payload_body, digestmod=hashlib.sha256)
    expected_signature = "sha256=" + hash_object.hexdigest()
    if not hmac.compare_digest(expected_signature, signature_header):
        raise HTTPException(status_code=403, detail="Request signatures didn't match!")


def basic_auth_matches(credentials, username, password) -> bool:
    """Compare HTTP basic credentials against the configured pair in constant time.

    The comparison runs on UTF-8 bytes: given `str` arguments, secrets.compare_digest
    accepts ASCII only and raises TypeError otherwise, so a configured username or
    password with a non-ASCII character would turn every authenticated call into a 500.
    Both fields are compared before the result is combined, so a wrong username costs
    the same as a wrong password.
    """
    user_ok = secrets.compare_digest(credentials.username.encode("utf-8"), str(username).encode("utf-8"))
    pass_ok = secrets.compare_digest(credentials.password.encode("utf-8"), str(password).encode("utf-8"))
    return user_ok and pass_ok


class RateLimitExceeded(Exception):
    """Raised when the git provider API rate limit has been exceeded."""
    pass


class DefaultDictWithTimeout(defaultdict):
    """A defaultdict with a time-to-live (TTL)."""

    def __init__(
        self,
        default_factory: Callable[[], Any] | None = None,
        ttl: int | None = None,
        refresh_interval: int = 60,
        update_key_time_on_get: bool = True,
        *args,
        **kwargs,
    ):
        """
        Args:
            default_factory: The default factory to use for keys that are not in the dictionary.
            ttl: The time-to-live (TTL) in seconds.
            refresh_interval: How often to refresh the dict and delete items older than the TTL.
            update_key_time_on_get: Whether to update the access time of a key also on get (or only when set).
        """
        super().__init__(default_factory, *args, **kwargs)
        self.__key_times = dict()
        self.__ttl = ttl
        self.__refresh_interval = refresh_interval
        self.__update_key_time_on_get = update_key_time_on_get
        self.__last_refresh = self.__time() - self.__refresh_interval

    @staticmethod
    def __time():
        return time.monotonic()

    def __refresh(self):
        if self.__ttl is None:
            return
        request_time = self.__time()
        if request_time - self.__last_refresh < self.__refresh_interval:
            return
        to_delete = [key for key, key_time in self.__key_times.items() if request_time - key_time > self.__ttl]
        for key in to_delete:
            del self[key]
        self.__last_refresh = request_time

    def __getitem__(self, __key):
        if self.__update_key_time_on_get:
            self.__key_times[__key] = self.__time()
        self.__refresh()
        try:
            return super().__getitem__(__key)
        except KeyError:
            self.__key_times.pop(__key, None)
            raise

    def __setitem__(self, __key, __value):
        self.__key_times[__key] = self.__time()
        return super().__setitem__(__key, __value)

    def __delitem__(self, __key):
        self.__key_times.pop(__key, None)
        if super().__contains__(__key):
            super().__delitem__(__key)

    def setdefault(self, __key, __default=None):
        self.__refresh()
        if super().__contains__(__key):
            if self.__update_key_time_on_get:
                self.__key_times[__key] = self.__time()
            return super().__getitem__(__key)
        self[__key] = __default
        return __default


@dataclass
class _PushTriggerState:
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    active_tasks: int = 0
    running: bool = False


_push_trigger_states_by_ttl = {}
_active_push_trigger_states = {}


def _get_push_trigger_state(key: str, ttl: int | None) -> _PushTriggerState:
    # TTL changes and cache eviction must never split an active PR's queue.
    if key in _active_push_trigger_states:
        return _active_push_trigger_states[key]
    if ttl not in _push_trigger_states_by_ttl:
        _push_trigger_states_by_ttl[ttl] = DefaultDictWithTimeout(_PushTriggerState, ttl=ttl)
    states = _push_trigger_states_by_ttl[ttl]
    # setdefault expires idle entries before refreshing their access time.
    state = states.setdefault(key)
    if state is None:
        state = states[key] = _PushTriggerState()
    return state


@asynccontextmanager
async def push_trigger_slot(key: str, *, allow_backlog: bool, ttl: int | None) -> AsyncGenerator[bool, None]:
    """Run one push per PR, optionally keeping one delegate for subsequent pushes.

    State is process-local. TTL bounds idle cache retention; active runs and
    waiters retain their state until all reserved slots have been released.
    """
    state = _get_push_trigger_state(key, ttl)
    max_active_tasks = 2 if allow_backlog else 1
    if state.active_tasks >= max_active_tasks:
        get_logger().info(
            f"Skipping push trigger for {key=} because another event already triggered the same processing"
        )
        yield False
        return

    get_logger().info(
        f"Continue processing push trigger for {key=} because there are {state.active_tasks} active tasks"
    )
    _active_push_trigger_states[key] = state
    state.active_tasks += 1
    acquired = False
    try:
        async with state.condition:
            await state.condition.wait_for(lambda: not state.running)
            state.running = True
            acquired = True
        yield True
    finally:
        async with state.condition:
            if acquired:
                state.running = False
            state.active_tasks -= 1
            state.condition.notify(1)
            if state.active_tasks == 0:
                del _active_push_trigger_states[key]


def _extract_pr_metadata(data: dict, provider: str | None = None):
    """Extract standard PR metadata from provider-specific webhook payloads.

    Returns a tuple of (title, sender, repo_full_name, labels, source_branch, target_branch),
    or None if the payload does not represent an MR/PR event (e.g., GitLab non-MR payload).
    """
    title = ""
    sender = ""
    repo_full_name = ""
    labels = []
    source_branch = ""
    target_branch = ""

    if not isinstance(data, dict):
        return title, sender, repo_full_name, labels, source_branch, target_branch

    # 1. GitLab payload
    if provider == "gitlab" or "object_attributes" in data:
        obj_attr = data.get("object_attributes")
        if not obj_attr or not isinstance(obj_attr, dict):
            return None
        title = obj_attr.get("title") or ""
        actor = data.get("user") or {}
        if not isinstance(actor, dict):
            actor = {}
        sender = actor.get("username") or ""
        # The actor on an MR update is not necessarily the MR author.
        if obj_attr.get("author_id") is not None and str(obj_attr["author_id"]) != str(actor.get("id")):
            sender = ""
        repo_full_name = data.get("project", {}).get("path_with_namespace") or ""
        source_branch = obj_attr.get("source_branch") or ""
        target_branch = obj_attr.get("target_branch") or ""
        # GitLab merge request webhooks put labels at the payload root.
        raw_labels = (data.get("labels") if "labels" in data else obj_attr.get("labels")) or []
        if not isinstance(raw_labels, (list, tuple)):
            raw_labels = []
        labels = [
            label.get("title", "") if isinstance(label, dict) else str(label)
            for label in raw_labels
            if label
        ]
        return title, sender, repo_full_name, labels, source_branch, target_branch

    # 2. Bitbucket Cloud payload
    if provider == "bitbucket_app" or ("data" in data and "pullrequest" in data.get("data", {})):
        pr_data = data.get("data", {}).get("pullrequest", {})
        title = pr_data.get("title") or ""
        source_branch = pr_data.get("source", {}).get("branch", {}).get("name") or ""
        target_branch = pr_data.get("destination", {}).get("branch", {}).get("name") or ""
        repo_full_name = pr_data.get("destination", {}).get("repository", {}).get("full_name") or ""
        # The event actor can be a collaborator who pushed to someone else's PR.
        author = pr_data.get("author") or {}
        if isinstance(author, dict):
            sender = author.get("username") or author.get("display_name") or author.get("nickname") or ""
        return title, sender, repo_full_name, labels, source_branch, target_branch

    # 3. Bitbucket Server payload
    if provider == "bitbucket_server" or "pullRequest" in data:
        pr_data = data.get("pullRequest", {})
        title = pr_data.get("title") or ""
        from_ref = pr_data.get("fromRef", {})
        source_branch = from_ref.get("displayId", "") if from_ref else ""
        to_ref = pr_data.get("toRef", {})
        target_branch = to_ref.get("displayId", "") if to_ref else ""
        author = pr_data.get("author", {})
        user = author.get("user", {}) if author else {}
        sender = user.get("name", "") if user else ""
        repository = to_ref.get("repository", {}) if to_ref else {}
        project = repository.get("project", {}) if repository else {}
        project_key = project.get("key", "") if project else ""
        repo_slug = repository.get("slug", "") if repository else ""
        repo_full_name = f"{project_key}/{repo_slug}" if project_key and repo_slug else ""
        return title, sender, repo_full_name, labels, source_branch, target_branch

    # 4. GitHub and Gitea payload
    if provider in ("github", "gitea") or "pull_request" in data:
        pull_request = data.get("pull_request") or {}
        title = pull_request.get("title") or ""
        source_branch = pull_request.get("head", {}).get("ref") or ""
        target_branch = pull_request.get("base", {}).get("ref") or ""
        pr_labels = pull_request.get("labels") or []
        if not isinstance(pr_labels, (list, tuple)):
            pr_labels = []
        labels = [
            label.get("name", "") if isinstance(label, dict) else str(label)
            for label in pr_labels
            if label
        ]
        # The webhook sender may be a collaborator instead of the PR author.
        pr_author = pull_request.get("user") or {}
        sender = (pr_author.get("login") or "") if isinstance(pr_author, dict) else ""
        repo_full_name = data.get("repository", {}).get("full_name") or ""
        return title, sender, repo_full_name, labels, source_branch, target_branch

    return title, sender, repo_full_name, labels, source_branch, target_branch


def should_process_pr_logic(
    data: dict | None = None,
    *,
    provider: str | None = None,
    title: str | None = None,
    sender: str | None = None,
    repo_full_name: str | None = None,
    labels: Sequence[str] | None = None,
    source_branch: str | None = None,
    target_branch: str | None = None,
    repo_labels: Sequence[str] | None = None,
    group_labels: Sequence[str] | None = None,
    check_include_labels: bool = True,
    raise_on_error: bool = False,
) -> bool:
    """Determine whether a pull/merge request should be processed based on configuration.

    Evaluates PR selection and ignore rules configured in settings:
      - CONFIG.INCLUDE_PR_LABELS: require at least one exact matching PR/MR label when nonempty
      - CONFIG.IGNORE_REPOSITORIES: regex match on repo_full_name
      - CONFIG.IGNORE_PR_AUTHORS: regex match on sender/author
      - CONFIG.IGNORE_PR_TITLE: regex match on title (supports str or list[str])
      - CONFIG.IGNORE_PR_LABELS: exact match against any PR/MR label
      - CONFIG.IGNORE_PR_SOURCE_BRANCHES: regex match on source_branch
      - CONFIG.IGNORE_PR_TARGET_BRANCHES: regex match on target_branch
      - CONFIG.IGNORE_REPO_LABELS: exact match against any project label (GitLab)
      - CONFIG.IGNORE_GROUP_LABELS: exact match against any parent-group label (GitLab)

    The repo/group label rules need labels that are not present in the webhook payload, so the
    provider supplies them through ``get_request_policy_metadata`` and they are only evaluated on
    that path (``repo_labels``/``group_labels`` stay empty for the raw-payload path).

    Can be called with a webhook payload dict (`data`), explicit keyword arguments, or both
    (explicit kwargs override extracted payload values).

    Set `check_include_labels=False` only before repository settings have been loaded;
    the caller must recheck the effective policy afterwards.

    When `raise_on_error` is True, exceptions raised during filtering are re-raised so callers
    can distinguish error fallbacks from successful evaluations. Otherwise, returns True.

    Returns True if the PR should be processed, False if it should be ignored.
    """
    try:
        if data is not None:
            extracted = _extract_pr_metadata(data, provider=provider)
            if extracted is None:
                return False
            ext_title, ext_sender, ext_repo, ext_labels, ext_source, ext_target = extracted
            if title is None:
                title = ext_title
            if sender is None:
                sender = ext_sender
            if repo_full_name is None:
                repo_full_name = ext_repo
            if labels is None:
                labels = ext_labels
            if source_branch is None:
                source_branch = ext_source
            if target_branch is None:
                target_branch = ext_target

        title = title or ""
        sender = sender or ""
        repo_full_name = repo_full_name or ""
        labels = labels or []
        source_branch = source_branch or ""
        target_branch = target_branch or ""

        if check_include_labels:
            include_pr_labels = get_include_pr_labels()
            if include_pr_labels:
                if (not isinstance(labels, Sequence) or isinstance(labels, (str, bytes))
                        or not any(label in include_pr_labels for label in labels)):
                    get_logger().info("Skipping PR without a valid label in config.include_pr_labels")
                    return False

        regex_budget = UserRegexBudget()

        # Ignore PRs from specific repositories
        ignore_repos = _ignore_patterns(get_settings().get("CONFIG.IGNORE_REPOSITORIES", []))
        if repo_full_name and ignore_repos:
            if _matches_any(ignore_repos, repo_full_name, regex_budget, "config.ignore_repositories"):
                get_logger().info(
                    f"Ignoring PR from repository '{repo_full_name}' due to 'config.ignore_repositories' setting"
                )
                return False

        # Ignore PRs from specific users
        ignore_pr_users = _ignore_patterns(get_settings().get("CONFIG.IGNORE_PR_AUTHORS", []))
        if sender and ignore_pr_users:
            if _matches_any(ignore_pr_users, sender, regex_budget, "config.ignore_pr_authors"):
                get_logger().info(f"Ignoring PR from user '{sender}' due to 'config.ignore_pr_authors' setting")
                return False

        # Ignore PRs with specific titles
        if title:
            ignore_pr_title_re = _ignore_patterns(get_settings().get("CONFIG.IGNORE_PR_TITLE", []))
            if ignore_pr_title_re and _matches_any(ignore_pr_title_re, title, regex_budget, "config.ignore_pr_title"):
                get_logger().info(f"Ignoring PR with title '{title}' due to config.ignore_pr_title setting")
                return False

        # Ignore PRs with specific labels
        ignore_pr_labels = _ignore_patterns(get_settings().get("CONFIG.IGNORE_PR_LABELS", []))
        if labels and ignore_pr_labels:
            if any(label in ignore_pr_labels for label in labels):
                labels_str = ", ".join(labels)
                get_logger().info(f"Ignoring PR with labels '{labels_str}' due to config.ignore_pr_labels settings")
                return False

        # Ignore PRs whose project carries one of the configured project labels (GitLab only).
        ignore_repo_labels = _ignore_patterns(get_settings().get("CONFIG.IGNORE_REPO_LABELS", []))
        if repo_labels and ignore_repo_labels:
            if any(label in ignore_repo_labels for label in repo_labels):
                labels_str = ", ".join(repo_labels)
                get_logger().info(
                    f"Ignoring PR from a project with labels '{labels_str}' due to config.ignore_repo_labels settings"
                )
                return False

        # Ignore PRs whose parent group carries one of the configured group labels (GitLab only).
        ignore_group_labels = _ignore_patterns(get_settings().get("CONFIG.IGNORE_GROUP_LABELS", []))
        if group_labels and ignore_group_labels:
            if any(label in ignore_group_labels for label in group_labels):
                labels_str = ", ".join(group_labels)
                get_logger().info(
                    f"Ignoring PR from a group with labels '{labels_str}' due to config.ignore_group_labels settings"
                )
                return False

        # Ignore PRs with specific source or target branches
        ignore_pr_source_branches = _ignore_patterns(get_settings().get("CONFIG.IGNORE_PR_SOURCE_BRANCHES", []))
        ignore_pr_target_branches = _ignore_patterns(get_settings().get("CONFIG.IGNORE_PR_TARGET_BRANCHES", []))
        if ignore_pr_source_branches or ignore_pr_target_branches:
            if source_branch and _matches_any(
                    ignore_pr_source_branches, source_branch, regex_budget, "config.ignore_pr_source_branches"):
                get_logger().info(
                    f"Ignoring PR with source branch '{source_branch}' due to config.ignore_pr_source_branches settings"
                )
                return False
            if target_branch and _matches_any(
                    ignore_pr_target_branches, target_branch, regex_budget, "config.ignore_pr_target_branches"):
                get_logger().info(
                    f"Ignoring PR with target branch '{target_branch}' due to config.ignore_pr_target_branches settings"
                )
                return False
    except Exception as e:
        get_logger().error(f"Failed 'should_process_pr_logic': {e}")
        if raise_on_error:
            raise
        # An opt-in allowlist must not be bypassed by malformed webhook metadata.
        if check_include_labels and get_include_pr_labels():
            return False
        return True
    return True


# Re-export should_process_pr_logic for direct server imports
shared_should_process_pr_logic = should_process_pr_logic
