import base64
import hashlib
import os
import re
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import wraps
from typing import Any
from urllib.parse import urlsplit

from starlette_context import context

from pr_agent.algo.comment_identity import (
    MR_TYPE_COMPACT_MARKER,
    MR_TYPE_DOCUMENT_MARKER,
    MR_TYPE_HEADING,
    MR_TYPE_HEADING_MARKER,
    PRCommandNoticeIdentity,
    PRDescriptionHeader,
    PRDescriptionIdentity,
    add_pr_review_identity,
    comment_carries_other_identity,
    comment_matches_identity,
    render_hidden_marker,
)
from pr_agent.algo.i18n import t
from pr_agent.algo.language_handler import build_language_file_matcher, numeric_languages
from pr_agent.algo.types import FilePatchInfo
from pr_agent.algo.utils import process_description
from pr_agent.config_loader import get_bot_display_name, get_settings
from pr_agent.log import get_logger


def cache_languages(get_languages):
    """Cache non-empty language results per provider instance."""
    @wraps(get_languages)
    def wrapper(self):
        if not getattr(self, "_languages", None):
            self._languages = get_languages(self)
        return self._languages
    return wrapper


def get_config_branch() -> str:
    """Return the branch to read the repo `.pr_agent.toml` from, or "" for the provider default branch.

    Prefer CONFIG.CONFIG_BRANCH (set by the CLI `--config-branch` flag) over the
    PR_AGENT_CONFIG_BRANCH environment variable and ignore whitespace-only values.
    """
    settings_branch = get_settings().get("CONFIG.CONFIG_BRANCH", None)
    settings_branch = settings_branch.strip() if isinstance(settings_branch, str) else ""
    env_branch = (os.environ.get("PR_AGENT_CONFIG_BRANCH") or "").strip()
    return settings_branch or env_branch


def format_persistent_update_header(name: str, commit: str) -> str:
    """Return the `#### (... updated until commit ...)` line placed after a persistent comment's identity."""
    if name == "review":
        text = t("review.updated_until_commit", commit=commit)
    else:
        text = f"{name.capitalize()} updated until commit {commit}"
    return f"#### ({text})\n"


def format_persistent_update_notice(name: str, comment_url: str, commit: str) -> str:
    """Return the comment announcing that a persistent comment now covers the latest commit."""
    if name == "review":
        link = f"**[{t('review.persistent_link')}]({comment_url})**"
        return t("review.persistent_updated", link=link, commit=commit)
    return f"**[Persistent {name}]({comment_url})** updated to latest commit {commit}"


MAX_FILES_ALLOWED_FULL = 50

DISCUSSION_CONTEXT_MAX_REPLIES = 10
DISCUSSION_CONTEXT_MAX_MESSAGE_CHARS = 750

# The /describe sections GitProvider.limit_description_characters drops, in this order, and the note it ends a
# body with when it still has to cut the text.
_DESCRIBE_USAGE_GUIDE = "<details> <summary><strong>✨ Describe command usage guide:</strong></summary><hr>"
_FILE_WALKTHROUGH_OPENERS = tuple(
    f"<details{status}> <summary><h3> {PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>"
    for status in ("", " open")
)
_DESCRIPTION_TRUNCATED = " ... (description truncated due to length limit)"


_MR_TYPE_DOCUMENT_RE = re.compile(
    rf"<!--[ \t]*{re.escape(MR_TYPE_DOCUMENT_MARKER.removeprefix('<!-- '))}([0-9a-f]{{24}})[ \t]*-->"
)
_MR_TYPE_HEADING_RE = re.compile(
    rf"\*\*[ \t]*<!--[ \t]*{re.escape(MR_TYPE_HEADING_MARKER.removeprefix('<!-- '))}"
    r"([0-9a-f]{24})[ \t]*-->[ \t\r]*$"
)
_MR_TYPE_COMPACT_RE = re.compile(r"<!--[ \t]*mr-type:([0-9a-f]{8})[ \t]*-->[ \t\r]*$")
_MR_PREAMBLE = "<!-- pr-agent-generated -->"
_DIAGRAM_WALKTHROUGH_HEADING = f"### {PRDescriptionHeader.DIAGRAM_WALKTHROUGH.value.lower()}"
_MR_WALKTHROUGH_OPENERS = tuple(opener.lower() for opener in _FILE_WALKTHROUGH_OPENERS)


@dataclass
class CodeSuggestionThread:
    """One prior code-suggestion thread, as a provider reports it for the /improve discussion context.

    `suggestion` is the raw opener body. `replies` holds (author, message) pairs, oldest first, with
    provider-specific noise (system notes, progress messages) already removed. `authored_by_agent` is
    None when the provider cannot verify who opened the thread.
    """
    thread_id: Any
    status: Any
    file: str | None
    start_line: int | None
    end_line: int | None
    suggestion: str
    replies: list[tuple[str, str]] = field(default_factory=list)
    authored_by_agent: bool | None = None

    def text_replies(self) -> list[tuple[str, str]]:
        """Return the replies that have a non-blank text message, stripped."""
        return [(author, message.strip()) for author, message in self.replies
                if isinstance(message, str) and message.strip()]


class IncompleteProviderPullRequestFilesError(RuntimeError):
    """Provider-neutral base for incomplete-file failures with public notices."""

    notice: str
    notice_marker: str
    notice_template: str

    def __init__(self, *args):
        super().__init__(*args)
        notice_template = getattr(self, "notice_template", None)
        if notice_template is not None:
            self.notice = notice_template.format(bot_name=get_bot_display_name())


class IncompletePullRequestFilesError(IncompleteProviderPullRequestFilesError):
    """Represent an incomplete or inconsistent GitHub pull-request file set."""

    notice_template = (
        "## {bot_name} command was not run\n\n"
        "GitHub returned an incomplete or inconsistent changed-file set for this pull request, so {bot_name} stopped "
        "instead of analyzing only part of it.\n\n"
        "GitHub limits changed-file responses to 3,000 files. If this pull request changes more than 3,000 files, "
        "split it into smaller pull requests and run the command again. Otherwise, retry the command."
    )
    notice = notice_template.format(bot_name="PR-Agent")
    notice_marker = PRCommandNoticeIdentity.INCOMPLETE_GITHUB_FILES.value


class IncompleteBitbucketPullRequestFilesError(IncompleteProviderPullRequestFilesError):
    """Represent Bitbucket aggregate patches that cannot align with its changed-file inventory."""

    notice_template = (
        "## {bot_name} command was not run\n\n"
        "Bitbucket returned an incomplete or inconsistent pull-request diff, so {bot_name} stopped "
        "instead of treating it as an empty change.\n\n"
        "Retry the command and check the pull request's diff in Bitbucket if the problem persists."
    )
    notice = notice_template.format(bot_name="PR-Agent")
    notice_marker = PRCommandNoticeIdentity.INCOMPLETE_BITBUCKET_FILES.value


@dataclass(frozen=True)
class FileContentSnapshot:
    """Capture file contents and existence at one revision for a guarded write.

    The revision is opaque and provider-owned; consumers must not interpret or refresh it.
    """
    contents: str
    exists: bool
    revision: str | None


class ConcurrentFileUpdateError(RuntimeError):
    """Signal that a file no longer matches the snapshot used to prepare its replacement."""


_URL_USERINFO_RE = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]{0,30}://)[^/@\s]+@")
_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization[ \t]*:[ \t]*[A-Za-z][A-Za-z0-9_-]*[ \t]++)"
    r"(?!<redacted>[ \t]*(?:[\r\n]|$))[^\r\n]+"
)
_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?i)((?<![a-z0-9])(?:aws_secret_access_key|aws_session_token|aws_access_key_id|"
    r"secretaccesskey|sessiontoken|accesskeyid|github_token|gitlab_token|ci_job_token|openai_key|openai_api_key|"
    r"user_token|personal_access_token|bearer_token|basic_token|api_token|api_key|pat|client_secret|"
    r"webhook_secret|shared_secret|webhook_password|password|passwd|secret|token)\b[\"']?[ \t]*[:=][ \t]*)"
    r"(\"(?:\\[^\r\n]|[^\"\\\r\n])*(?:\"|\\?(?=[\r\n]|\Z))|"
    r"'(?:\\[^\r\n]|[^'\\\r\n])*(?:'|\\?(?=[\r\n]|\Z))|[^\s\"']+)"
)
_GITLAB_TOKEN_RE = re.compile(r"\bglpat-[A-Za-z0-9_-]+")
_AWS_ACCESS_KEY_RE = re.compile(r"\b(?:A3T[A-Z0-9]|AKIA|ASIA)[A-Z0-9]{16}\b")
# Bare tokens carry no context (no URL, header, or keyword assignment), so they are matched by
# their documented provider formats. Minimum lengths keep ordinary words and short identifiers
# from matching; the shapes follow the providers' published token formats.
_GITHUB_TOKEN_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255}\b")
_GITHUB_FINE_GRAINED_PAT_RE = re.compile(r"\bgithub_pat_[A-Za-z0-9_]{36,255}\b")
_ANTHROPIC_KEY_RE = re.compile(r"\bsk-ant-[A-Za-z0-9_-]{32,255}\b")
_OPENAI_KEY_RE = re.compile(r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{32,255}\b|\bsk-[A-Za-z0-9]{40,255}\b")
_GOOGLE_API_KEY_RE = re.compile(r"\bAIza[A-Za-z0-9_-]{32,42}(?![A-Za-z0-9_-])")
_SLACK_TOKEN_RE = re.compile(r"\bxox[a-z]-[0-9A-Za-z-]{10,255}\b|\bxapp-[0-9A-Za-z-]{10,255}\b")
# Consume the full Stripe payload without backtracking when key lengths vary.
_STRIPE_KEY_RE = re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{24,}+(?![A-Za-z0-9_])")
# Twilio SK values are API key SIDs, not their unprefixed secrets.
_TWILIO_API_KEY_SID_RE = re.compile(r"\bSK[0-9a-fA-F]{32}(?![A-Za-z0-9_])")
_SENDGRID_API_KEY_RE = re.compile(r"\bSG\.[A-Za-z0-9_-]{22}\.[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])")


# The reaction PR-Agent has always added when it picks a comment command up. Used as the
# fallback for `reaction_on_start` so that a deployment whose configuration.toml predates
# these settings keeps acknowledging comments instead of silently going quiet.
DEFAULT_START_REACTION = "eyes"


def get_reaction_setting(name: str, default: str = "") -> str:
    """Read one `config.reaction_*` setting as a stripped string.

    `default` applies only when the key is absent. A key that is present but unusable - empty,
    or not a string - means the operator asked for no reaction, so "" is returned.
    """
    value = get_settings().config.get(name, default)
    return value.strip() if isinstance(value, str) else ""


def _redact_credential_assignment(match: re.Match) -> str:
    value = match.group(2)
    quote = value[0] if value[0] in "\"'" else ""
    closed = bool(quote and len(value) > 1 and value.endswith(quote))
    credential = value[1:-1] if closed else value[1:] if quote else value
    if not credential.strip() or credential.strip().lower() == "<redacted>":
        return match.group(0)
    return match.group(1) + quote + "<redacted>" + (quote if closed else "")


def redact_credentials(text, *, redaction_counts: dict[str, int] | None = None) -> str:
    if not text:
        return ""
    redacted = str(text)
    for kind, pattern, replacement in (
        ("url_userinfo", _URL_USERINFO_RE, lambda m: m.group("scheme")),
        ("authorization_header", _AUTH_HEADER_RE, lambda m: m.group(1) + "<redacted>"),
        ("credential_assignment", _CREDENTIAL_ASSIGNMENT_RE, _redact_credential_assignment),
        # Match the whole SendGrid key before bare-token patterns can match inside it.
        ("sendgrid_api_key", _SENDGRID_API_KEY_RE, "<redacted>"),
        ("gitlab_token", _GITLAB_TOKEN_RE, "<redacted>"),
        ("aws_access_key", _AWS_ACCESS_KEY_RE, "<redacted>"),
        ("github_token", _GITHUB_TOKEN_RE, "<redacted>"),
        ("github_fine_grained_pat", _GITHUB_FINE_GRAINED_PAT_RE, "<redacted>"),
        ("anthropic_key", _ANTHROPIC_KEY_RE, "<redacted>"),
        ("openai_key", _OPENAI_KEY_RE, "<redacted>"),
        ("google_api_key", _GOOGLE_API_KEY_RE, "<redacted>"),
        ("slack_token", _SLACK_TOKEN_RE, "<redacted>"),
        ("stripe_key", _STRIPE_KEY_RE, "<redacted>"),
        ("twilio_api_key_sid", _TWILIO_API_KEY_SID_RE, "<redacted>"),
    ):
        count = 0

        def counted_replacement(match, replacement=replacement):
            nonlocal count
            result = replacement(match) if callable(replacement) else replacement
            if result != match.group(0):
                count += 1
            return result

        redacted = pattern.sub(counted_replacement, redacted)
        if count and redaction_counts is not None:
            redaction_counts[kind] = redaction_counts.get(kind, 0) + count
    return redacted


def _clone_authorization_header(repo_url: str) -> str | None:
    """Build the Authorization header git should send for a token-bearing clone URL.

    Replicates what a plain `git clone https://user[:password]@host/...` would have sent
    via curl so the credential can ride in the environment instead of the `git` or
    `git-remote-http` command lines. Returns None when `repo_url` carries no userinfo.
    """
    parsed = urlsplit(repo_url)
    if parsed.username is None:
        return None
    credentials = f"{parsed.username}:" if parsed.password is None else f"{parsed.username}:{parsed.password}"
    encoded = base64.b64encode(credentials.encode("utf-8")).decode("ascii")
    return f"Authorization: Basic {encoded}"

_GLOBAL_SETTINGS_CACHE: dict = {}
_GLOBAL_SETTINGS_CACHE_TTL_SECONDS = 15 * 60
_GLOBAL_SETTINGS_CACHE_MAX_SIZE = 256
# Only cache reasonably-sized settings blobs; a valid .pr_agent.toml is tiny. This bounds the
# process-wide cache memory (256 entries x this) regardless of the much larger apply-time size cap.
_GLOBAL_SETTINGS_CACHE_MAX_VALUE_BYTES = 1024 * 1024


def get_cached_global_settings(cache_key, fetch_fn):
    """Return the org/group/workspace global .pr_agent.toml via a bounded TTL cache.

    Global settings change rarely, so caching avoids a provider API lookup (and repeated
    403/404 fallbacks) on every webhook event. Empty/"not found" results are cached too, to
    prevent repeated failed lookups. Oversized values are returned but not cached (to bound
    memory). Pass a falsy cache_key to bypass the cache.
    """
    def _fetch_safely():
        # A transient/unexpected fetch failure must NOT be cached, so it is retried instead of
        # disabling global settings for the whole TTL. fetch_fn returns "" for expected "not found".
        try:
            return fetch_fn(), True
        except Exception as e:
            get_logger().warning(f"Failed to load global settings, error: {e}")
            return "", False

    if not cache_key:
        return _fetch_safely()[0]
    now = time.monotonic()
    entry = _GLOBAL_SETTINGS_CACHE.get(cache_key)
    if entry is not None and entry[1] > now:
        return entry[0]
    value, cacheable = _fetch_safely()
    if not cacheable:
        return value
    value_size = len(value) if isinstance(value, (bytes, str)) else 0
    if value_size <= _GLOBAL_SETTINGS_CACHE_MAX_VALUE_BYTES:
        _GLOBAL_SETTINGS_CACHE[cache_key] = (value, now + _GLOBAL_SETTINGS_CACHE_TTL_SECONDS)
        while len(_GLOBAL_SETTINGS_CACHE) > _GLOBAL_SETTINGS_CACHE_MAX_SIZE:
            oldest_key = min(_GLOBAL_SETTINGS_CACHE, key=lambda k: _GLOBAL_SETTINGS_CACHE[k][1])
            _GLOBAL_SETTINGS_CACHE.pop(oldest_key, None)
    return value

def get_git_ssl_env() -> dict[str, str]:
    """
    Get git SSL configuration arguments for per-command use.
    This fixes SSL certificate issues when cloning repos with self-signed certificates.
    Returns the current environment with the addition of SSL config changes if any such SSL certificates exist.
    """
    ssl_cert_file = os.environ.get('SSL_CERT_FILE')
    requests_ca_bundle = os.environ.get('REQUESTS_CA_BUNDLE')
    git_ssl_ca_info = os.environ.get('GIT_SSL_CAINFO')

    chosen_cert_file = ""

    # Try SSL_CERT_FILE first
    if ssl_cert_file:
        if os.path.exists(ssl_cert_file):
            if ((requests_ca_bundle and requests_ca_bundle != ssl_cert_file)
                    or (git_ssl_ca_info and git_ssl_ca_info != ssl_cert_file)):
                get_logger().warning("Found mismatch among: SSL_CERT_FILE, REQUESTS_CA_BUNDLE, GIT_SSL_CAINFO. "
                                     "Using the SSL_CERT_FILE to resolve ambiguity.",
                                  artifact={"ssl_cert_file": ssl_cert_file, "requests_ca_bundle": requests_ca_bundle,
                                            'git_ssl_ca_info': git_ssl_ca_info})
            else:
                get_logger().info("Using SSL certificate bundle for git operations",
                                  artifact={"ssl_cert_file": ssl_cert_file})
            chosen_cert_file = ssl_cert_file
        else:
            get_logger().warning("SSL certificate bundle not found for git operations",
                                 artifact={"ssl_cert_file": ssl_cert_file})

    # Fallback to REQUESTS_CA_BUNDLE
    elif requests_ca_bundle:
        if os.path.exists(requests_ca_bundle):
            if (git_ssl_ca_info and git_ssl_ca_info != requests_ca_bundle):
                get_logger().warning("Found mismatch between: REQUESTS_CA_BUNDLE, GIT_SSL_CAINFO. "
                                     "Using the REQUESTS_CA_BUNDLE to resolve ambiguity.",
                artifact = {"requests_ca_bundle": requests_ca_bundle, 'git_ssl_ca_info': git_ssl_ca_info})
            else:
                get_logger().info("Using SSL certificate bundle from REQUESTS_CA_BUNDLE for git operations",
                                  artifact={"requests_ca_bundle": requests_ca_bundle})
            chosen_cert_file = requests_ca_bundle
        else:
            get_logger().warning("requests CA bundle not found for git operations",
                                 artifact={"requests_ca_bundle": requests_ca_bundle})

    #Fallback to GIT CA:
    elif git_ssl_ca_info:
        if os.path.exists(git_ssl_ca_info):
            get_logger().info("Using git SSL CA info from GIT_SSL_CAINFO for git operations",
                              artifact={"git_ssl_ca_info": git_ssl_ca_info})
            chosen_cert_file = git_ssl_ca_info
        else:
            get_logger().warning("git SSL CA info not found for git operations",
                                 artifact={"git_ssl_ca_info": git_ssl_ca_info})

    else:
        get_logger().warning("Neither SSL_CERT_FILE nor REQUESTS_CA_BUNDLE nor GIT_SSL_CAINFO are defined, "
                             "or they are defined but not found. Returning environment without SSL configuration")

    returned_env = os.environ.copy()
    if chosen_cert_file:
        returned_env.update({"GIT_SSL_CAINFO": chosen_cert_file, "REQUESTS_CA_BUNDLE": chosen_cert_file})
    return returned_env


def _is_line_number(value) -> bool:
    # bool is an int subclass; a string or float would fail the comparisons or
    # break slicing in the providers that apply suggestions themselves.
    return isinstance(value, int) and not isinstance(value, bool)


class GitProvider(ABC):
    uses_merge_request_terminology = False

    # Keep manual-command reuse opt-in because providers can retain PR revision state.
    reuse_for_manual_command = False

    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        """Return policy fields; None means unknown, empty values mean not applicable.

        Omit unavailable fields or return None; only their rules are skipped.
        Read expensive fields (such as labels) only when requested. Lookup errors
        are handled by the policy layer, which allows the request to continue.
        """
        return {}

    @abstractmethod
    def is_supported(self, capability: str) -> bool:
        pass

    def reset_diff_cache_for_command(self) -> None:
        """Reset diff state that should not survive an automatic command boundary.

        A completed diff belongs to the command that computed it: the next command in
        the loop may run under a different scope (a full run after an incremental one,
        different ignore rules), so reset unconditionally rather than only when the
        cached diff is empty. Resets the incremental anchor too, and the request-scoped
        diff cache some providers keep in the starlette context. #3724 introduced this
        for GitHub; the semantics live here so every provider inherits them. Drop the
        latest commit URL too, so the next command can see newly pushed commits.
        """
        self._command_provider_stale = True
        self.diff_files = None
        self._latest_commit_url = None
        if getattr(self, "incremental", None) is not None:
            self.incremental = IncrementalPR(False)
        if hasattr(self, "_incremental_unfiltered_files"):
            self._incremental_unfiltered_files = None
        if hasattr(self, "unreviewed_rename_sources"):
            self.unreviewed_rename_sources = []
        if context.exists():
            context.pop("diff_files", None)


    def supports_code_suggestions_artifact(self) -> bool:
        """Return whether `publish_code_suggestions()` writes a standalone output artifact."""
        return False

    def supports_comment_publish_confirmation(self) -> bool:
        """Return whether `publish_comment()` returns a comment object on success.

        Providers that return a comment object on success and `None` on a permanent
        publication failure report `True`. Providers that publish to local sinks
        (e.g. gerrit, local git, plain-diff) return `None` even after a successful
        publish and report `False`, so callers normalize a `None` return accordingly.
        """
        return True

    def publish_code_suggestions_artifact(
            self, code_suggestions: list, artifact_footer: str = "",
            no_suggestions_message: str = "No code suggestions found for the PR.") -> bool:
        """Publish suggestions to a standalone artifact, optionally with additional context.

        Providers that return True from `supports_code_suggestions_artifact()` should override
        this method when they can preserve the footer in the same artifact. The default keeps
        backward compatibility for providers that only implement `publish_code_suggestions()`.
        """
        return self.publish_code_suggestions(code_suggestions)


    def _iter_code_suggestion_threads(self) -> Iterator[CodeSuggestionThread]:
        """Yield review threads, newest first. Providers with thread state override this.

        /review reads them to learn which findings a human resolved."""
        return iter(())

    def _iter_review_threads(self) -> Iterator[CodeSuggestionThread]:
        """Yield review threads with eligible dismissals reported as `resolved`.

        Default to the existing iterator so GitLab and unsupported providers keep their behavior.
        """
        return self._iter_code_suggestion_threads()

    def supports_threaded_pr_questions(self) -> bool:
        return False

    def supports_line_question_history(self) -> bool:
        return False

    def supports_checkbox_commands(self) -> bool:
        """Whether a published comment renders command checkboxes as checkboxes.

        Providers that render `- [ ]` as a tickable box override this; the default is no
        support, so commands render commands as text instead."""
        return False


    @classmethod
    def supports_issue_indexing(cls) -> bool:
        """Whether `/similar_issue` can read and index this provider's issues.

        Declared on the class rather than on an instance because the command consults it before
        constructing a provider: `PRSimilarIssue` needs to know whether to build one at all.
        The indexing path relies on issue listing, issue bodies and issue comments, so a
        provider that exposes those overrides this; the default is no support, so the command
        reports the command as unsupported instead of failing part-way through.
        """
        return False

    def supports_inline_help_footer(self) -> bool:
        """Whether the `/describe` help footer is rendered as an inline `<li>` list.

        Scoped to that footer's layout, not to HTML lists in general: the changes
        walkthrough already emits `<ul>` and `<li>` for every provider that passes the
        `gfm_markdown` gate. Providers whose `<details>` summary renders a sibling `<li>`
        inline override this; the default falls back to `<br>`-separated bullets."""
        return False

    def supports_changelog_update_review(self) -> bool:
        """Whether a pushed CHANGELOG.md commit can be annotated with a PR review.

        `/update_changelog --push_changelog_changes=true` posts its summary as a review on the
        commit it just pushed. Providers exposing a commit-scoped review API override this;
        the default is no support, so the review is simply skipped.
        """
        return False

    def supports_markdown_tables(self) -> bool:
        """Whether comments render pipe-table markdown.

        Only consulted for providers without `gfm_markdown`, so that commands can degrade to
        a plain table instead of refusing to render. Providers that render Markdown tables
        but not GitHub-flavored markdown override this."""
        return False

    def supports_issue_url_tickets(self) -> bool:
        """Tickets are linked as issue URLs in the PR description or branch name."""
        return False

    def supports_issue_reference_tickets(self) -> bool:
        """Tickets are linked as project-scoped issue references (e.g. group/project#12)."""
        return False

    def supports_linked_work_item_tickets(self) -> bool:
        """Tickets come from work items the platform links to the PR itself."""
        return False

    #Given a url (issues or PR/MR) - get the .git repo url to which they belong.
    #Needs to be implemented by the provider.
    def get_git_repo_url(self, issues_or_pr_url: str) -> str:
        get_logger().warning("Not implemented! Returning empty url")
        return ""

    # Given a git repo url, return prefix and suffix of the provider in order to view a given
    # file belonging to that repo. Needs to be implemented by the provider.
    # For example: For a git: https://git_provider.com/MY_PROJECT/MY_REPO.git and desired branch:
    # <MY_BRANCH> then it should return
    # ('https://git_provider.com/projects/MY_PROJECT/repos/MY_REPO/.../<MY_BRANCH>', '?=<SOME HEADER>')
    # so that to properly view the file: docs/readme.md -> <PREFIX>/docs/readme.md<SUFFIX> ->
    # https://git_provider.com/projects/MY_PROJECT/repos/MY_REPO/<MY_BRANCH>/docs/readme.md?=<SOME HEADER>)
    def get_canonical_url_parts(self, repo_git_url:str, desired_branch:str) -> tuple[str, str]:
        get_logger().warning("Not implemented! Returning empty prefix and suffix")
        return ("", "")


    #Clone related API
    #An object which ensures deletion of a cloned repo, once it becomes out of scope.
    # Example usage:
    #    with TemporaryDirectory() as tmp_dir:
    #            returned_obj: GitProvider.ScopedClonedRepo = self.git_provider.clone(
    #                self.repo_url, tmp_dir, remove_dest_folder=False)
    #            print(returned_obj.path) #Use returned_obj.path.
    #    #From this point, returned_obj.path may be deleted at any point and therefore must not be used.
    class ScopedClonedRepo:
        def __init__(self, dest_folder):
            self.path = dest_folder

        def __del__(self):
            if self.path and os.path.exists(self.path):
                shutil.rmtree(self.path, ignore_errors=True)

    #Method to allow implementors to manipulate the repo url to clone (such as embedding tokens
    #in the url string). Needs to be implemented by the provider.
    def _prepare_clone_url_with_token(self, repo_url_to_clone: str) -> str | None:
        get_logger().warning("Not implemented! Returning None")
        return None

    # Run a shallow, blob-filtered clone in a subprocess so the timeout can terminate the operation.
    # Failures propagate to clone(), which handles and logs them.
    def _clone_inner(self, repo_url: str, dest_folder: str, operation_timeout_in_seconds: int=None) -> None:
        try:
            ssl_env = get_git_ssl_env()
        except Exception as e:
            get_logger().exception(
                "Failed to prepare SSL environment for git operations, falling back to default env",
                artifact={"error": e}
            )
            ssl_env = os.environ.copy()

        # Keep the credential out of every git argv: remove URL userinfo and resend the
        # token as an http.extraHeader through the GIT_CONFIG_* environment. Git applies
        # that config to the subprocesses it spawns (including git-remote-http) without
        # putting the credential on any command line.
        clean_repo_url = _URL_USERINFO_RE.sub(lambda match: match.group("scheme"), repo_url)
        authorization_header = _clone_authorization_header(repo_url)
        if clean_repo_url != repo_url and authorization_header is not None:
            inherited_count = int(ssl_env.get("GIT_CONFIG_COUNT", "0"))
            ssl_env = {
                **ssl_env,
                f"GIT_CONFIG_KEY_{inherited_count}": "http.extraHeader",
                f"GIT_CONFIG_VALUE_{inherited_count}": authorization_header,
                "GIT_CONFIG_COUNT": str(inherited_count + 1),
            }

        subprocess.run([
            "git", "clone",
            "--filter=blob:none",
            "--depth", "1",
            clean_repo_url, dest_folder
        ], env=ssl_env, check=True,  # check=True will raise an exception if the command fails
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=operation_timeout_in_seconds)

    CLONE_TIMEOUT_SEC = 20
    # Clone a given url to a destination folder. If successful, returns an object that wraps the destination folder,
    # deleting it once it is garbage collected. See: GitProvider.ScopedClonedRepo for more details.
    def clone(self, repo_url_to_clone: str, dest_folder: str, remove_dest_folder: bool = True,
              operation_timeout_in_seconds: int=CLONE_TIMEOUT_SEC) -> ScopedClonedRepo|None:
        returned_obj = None
        clone_url = self._prepare_clone_url_with_token(repo_url_to_clone)
        if not clone_url:
            get_logger().error("Clone failed: Unable to obtain url to clone.")
            return returned_obj
        destination_existed = os.path.exists(dest_folder)
        preexisting_git_dir = os.path.isdir(os.path.join(dest_folder, ".git"))
        try:
            if remove_dest_folder and os.path.exists(dest_folder) and os.path.isdir(dest_folder):
                shutil.rmtree(dest_folder)
                destination_existed = False
                preexisting_git_dir = False
            self._clone_inner(clone_url, dest_folder, operation_timeout_in_seconds)
            returned_obj = GitProvider.ScopedClonedRepo(dest_folder)
        except Exception as e:
            # Remove Git metadata created by a failed clone; preserve caller-owned files when remove_dest_folder=False.
            git_dir = os.path.join(dest_folder, ".git")
            if os.path.isdir(git_dir) and not preexisting_git_dir:
                shutil.rmtree(git_dir, ignore_errors=True)
            if not destination_existed and os.path.isdir(dest_folder):
                shutil.rmtree(dest_folder, ignore_errors=True)
            get_logger().error("Clone failed: Could not clone url.",
                artifact={"error": redact_credentials(e), "url": redact_credentials(clone_url),
                          "dest_folder": dest_folder})
        return returned_obj

    @abstractmethod
    def get_files(self) -> list:
        pass

    def get_pr_file_paths(self) -> list:
        """Return every repository-relative path the PR/MR touches, independent of
        incremental review state, preserving rename metadata.

        The default delegates to get_files(). Providers whose get_files() shrinks
        to the unreviewed subset while an incremental review is active must
        override this with a complete file-set listing, so per-directory settings
        discovery does not depend on how much of the PR the review has covered.
        """
        return self.get_files()

    def get_verdict_diff_files(self) -> list | None:
        """Return full, unfiltered diff details when a provider can guarantee completeness."""
        return None

    @abstractmethod
    def get_diff_files(self) -> list[FilePatchInfo]:
        pass

    def get_filtered_diff_file_names(self) -> list[str]:
        """Return changed paths omitted from the diff by file-type filtering."""
        return getattr(self, "filtered_diff_file_names", [])

    def get_incremental_commits(self, is_incremental) -> None:
        return None

    def get_pr_commits(self) -> list["PRCommit"] | None:
        return None

    def set_commit_review_scope(self, commit: "PRCommit", incremental: "IncrementalPR") -> str | None:
        raise NotImplementedError

    @abstractmethod
    def publish_description(self, pr_title: str, pr_body: str) -> None:
        """Publish the pull request title and description.

        Implementations must raise when the remote update fails so callers do
        not continue through a false-success path.
        """
        # pr_title may be None, which means "leave the existing title unchanged"
        # and update only the description. Implementations must not write the
        # title in that case.
        pass

    def validate_description_json_path(self, path: str) -> None:
        """Reject a JSON destination that conflicts with a provider's description file, if any."""
        return None

    def publish_description_comment(self, body: str, *, persistent: bool) -> None:
        if persistent:
            self.publish_persistent_comment(
                body,
                initial_header="## Title",
                update_header=True,
                name="describe",
                final_update_message=False,
                identity_marker=PRDescriptionIdentity.PERSISTENT.value,
                legacy_initial_header="## Title",
                require_agent_authorship=True,
            )
        else:
            self.publish_comment(body)

    def publish_code_suggestions(self, code_suggestions: list) -> bool:
        """Publish code suggestions through provider-specific preparation and payload hooks."""
        post_parameters_list = []
        for suggestion in self._prepare_code_suggestions(code_suggestions):
            suggestion = self._prepare_code_suggestion(suggestion)
            if not suggestion:
                continue
            if not self._is_valid_code_suggestion(suggestion):
                continue
            post_parameters = self._build_code_suggestion_payload(suggestion)
            if not post_parameters:
                continue
            post_parameters_list.append(post_parameters)

        try:
            return bool(self.publish_inline_comments(post_parameters_list))
        except self._code_suggestion_publish_exceptions as e:
            self._log_code_suggestion_publish_error(e)
            return False

    _code_suggestion_publish_exceptions = (Exception,)

    def _prepare_code_suggestions(self, code_suggestions: list) -> list:
        return code_suggestions

    def _prepare_code_suggestion(self, suggestion: dict) -> dict | None:
        return suggestion

    def _is_valid_code_suggestion(self, suggestion: dict) -> bool:
        # .get(): Gitea and CodeCommit anchor on the start line alone, so their
        # suggestions may carry no end line.
        relevant_lines_start = suggestion.get("relevant_lines_start")
        relevant_lines_end = suggestion.get("relevant_lines_end")
        if not _is_line_number(relevant_lines_start) or relevant_lines_start < 1:
            self._log_invalid_code_suggestion(
                f"Failed to publish code suggestion, relevant_lines_start is {relevant_lines_start}"
            )
            return False
        if relevant_lines_end is not None and (
            not _is_line_number(relevant_lines_end) or relevant_lines_end < relevant_lines_start
        ):
            self._log_invalid_code_suggestion(
                f"Failed to publish code suggestion, relevant_lines_end is {relevant_lines_end} and "
                f"relevant_lines_start is {relevant_lines_start}"
            )
            return False
        return True

    def _build_code_suggestion_payload(self, suggestion: dict) -> dict | None:
        raise NotImplementedError

    def _log_invalid_code_suggestion(self, message: str) -> None:
        get_logger().exception(message)

    def _log_code_suggestion_publish_error(self, error: Exception) -> None:
        get_logger().error(f"Failed to publish code suggestion, error: {error}")

    @abstractmethod
    def get_languages(self):
        pass

    @staticmethod
    def _language_percentages(paths: Iterable[str]) -> dict[str, float]:
        """Return {language name: percentage} over the recognised files in `paths`.

        Keys are language NAMES (e.g. "Python"), not raw extensions: the consumer
        sort_files_by_main_languages() maps each name back to its extensions, so
        returning extensions ("py") silently drops every file into the "Other"
        bucket and defeats the hunk prioritisation this exists for. The shared
        configured filename matcher applies the same full-filename,
        multipart-extension, and case-sensitive rules for every provider. Empty
        paths are skipped.
        """
        lang_map = get_settings().get("language_extension_map_org", {}) or {}
        get_language = build_language_file_matcher(lang_map)

        lang_count = Counter()
        for path in paths:
            if not path:
                continue
            language = get_language(path)
            if language:
                lang_count[language] += 1

        total = sum(lang_count.values()) or 1
        return {lang: count / total * 100 for lang, count in lang_count.items()}

    @abstractmethod
    def get_pr_branch(self):
        pass

    @abstractmethod
    def get_user_id(self):
        pass

    @abstractmethod
    def get_pr_description_full(self) -> str:
        pass

    def edit_comment(self, comment, body: str):
        return None

    def reply_to_comment_from_comment_id(self, comment_id: int, body: str):
        return None

    def get_pr_description(self, full: bool = True, split_changes_walkthrough=False) -> str | tuple:
        from pr_agent.algo.token_budget import clip_tokens
        from pr_agent.config_loader import get_settings
        max_tokens_description = get_settings().get("CONFIG.MAX_DESCRIPTION_TOKENS", None)
        description = self.get_pr_description_full() if full else self.get_user_description()
        if split_changes_walkthrough:
            description, files = process_description(description)
            if max_tokens_description:
                description = clip_tokens(description, max_tokens_description)
            return description, files
        else:
            if max_tokens_description:
                description = clip_tokens(description, max_tokens_description)
            return description

    def get_user_description(self) -> str:
        if hasattr(self, "user_description") and (self.user_description is not None):
            return self.user_description

        description = (self.get_pr_description_full() or "").strip()
        description_lowercase = description.lower()
        get_logger().debug("Existing description", description=description_lowercase)

        # if the existing description wasn't generated by the pr-agent, just return it as-is
        if not self._is_generated_by_pr_agent(description_lowercase):
            get_logger().info("Existing description was not generated by the pr-agent")
            self.user_description = description
            return description

        user_description_header = "### **user description**"
        headers = iter(self._iter_description_headers(description))
        start_position = next((end for header, _, end in headers if header == user_description_header), None)
        if start_position is None:
            leading_text = self._get_text_before_first_header(description)
            if leading_text:
                get_logger().info("Existing description was generated by the pr-agent without a user "
                                  "description header; keeping the text above the first section",
                                  description=leading_text)
                self.user_description = leading_text
                return leading_text
            get_logger().info("Existing description was generated by the pr-agent, "
                              "but it doesn't contain a user description")
            return ""

        # Ignore quoted headers and sections preceding the selected user description.
        next_heading = next((entry for entry in headers if entry[0] != user_description_header), None)
        if next_heading is not None:
            header, end_position, heading_end = next_heading
            if header == _MR_PREAMBLE:
                next_heading = next(headers, None)
                notes_end = next_heading[1] if next_heading else len(description)
                following_notes = description[heading_end:notes_end].strip()
                if next_heading and next_heading[0] == MR_TYPE_HEADING:
                    text, _, last_line = following_notes.rpartition("\n")
                    if self._SEPARATOR_LINE.fullmatch(last_line.strip()):
                        following_notes = text.rstrip()
                notes = [description[start_position:end_position].strip(), following_notes]
                if next_heading and next_heading[0] == user_description_header:
                    author_start = next_heading[2]
                    section = next((entry for entry in headers if entry[0] != user_description_header), None)
                    author_end = section[1] if section else len(description)
                    notes.append(description[author_start:author_end].strip().removesuffix("___").rstrip())
                original_user_description = "\n\n".join(filter(None, notes))
            else:
                original_user_description = description[start_position:end_position].strip()
                original_user_description = original_user_description.removesuffix("___").rstrip()
        else:
            original_user_description = description[start_position:].split("___")[0].strip()

        get_logger().info("Extracted user description from existing description",
                          description=original_user_description)
        self.user_description = original_user_description
        return original_user_description

    def _possible_headers(self):
        return ("### **user description**",
                "### **pr type**",
                "### **pr description**",
                "### **pr labels**",
                "### **type**",
                "### **description**",
                "### **labels**",
                "### 🤖 generated by pr agent",
                f"### 🤖 generated by {get_bot_display_name().lower()}")

    def _iter_description_headers(self, description: str) -> Iterator[tuple[str, int, int]]:
        """Yield structural headers and original offsets outside bounded Markdown fences."""
        fence_char = ""
        fence_length = 0
        offset = 0
        uses_mr = getattr(self, "uses_merge_request_terminology", False) is True
        mr_tokens = set()
        mr_token_prefixes = set()
        mr_heading = None
        mr_declaration_offsets = {}
        matched_mr_preamble = None
        marker_start = 0
        manual_author_heading = None
        mr_preamble = None
        mr_document_end = None
        previous_mr_sections = None
        pending_mr_documents = {}
        seen_description_section = False
        pending_diagram = None
        walkthrough_evidence = {}
        last_line_is_divider = False
        last_nonblank_offset = None
        headers = []
        previous_marker = False
        seen_generated_marker = False
        in_author_notes = False
        lines = description.split("\n")
        for line_index, line in enumerate(lines):
            # Only LF starts a new physical line; preserve CRLF and Unicode offsets.
            delimiter = line.lstrip(" ")
            indent = len(line) - len(delimiter)
            stripped = line.strip()
            indented_code = indent >= 4 or delimiter.startswith("\t")
            previous_line_is_divider = last_line_is_divider
            previous_nonblank_offset = last_nonblank_offset
            if uses_mr and stripped:
                last_nonblank_offset = offset
                last_line_is_divider = (
                    not fence_char and not indented_code and self._SEPARATOR_LINE.fullmatch(stripped) is not None
                    and (not stripped.startswith("-") or line_index == 0 or not lines[line_index - 1].strip())
                )
            if pending_diagram and delimiter.strip():
                opening = re.match(r"`{3,}mermaid(?![A-Za-z0-9_-])", delimiter)
                if indent <= 3 and opening and "`" not in delimiter[opening.end():]:
                    headers.append(pending_diagram)
                    in_author_notes = False
                pending_diagram = None
            if indent <= 3 and delimiter[:1] in ("`", "~"):
                char = delimiter[0]
                length = len(delimiter) - len(delimiter.lstrip(char))
                if fence_char:
                    if char == fence_char and length >= fence_length and not delimiter[length:].strip():
                        fence_char = ""
                elif length >= 3 and (char != "`" or "`" not in delimiter[length:]):
                    fence_char, fence_length = char, length
                previous_marker = False
                offset += len(line) + 1
                continue
            if not fence_char:
                comparison = line.lower()
                end = offset + len(line)
                if indented_code and stripped:
                    previous_marker = False
                if uses_mr and stripped and not in_author_notes and not indented_code:
                    if previous_marker and (marker := _MR_TYPE_DOCUMENT_RE.fullmatch(stripped)):
                        mr_tokens.add(marker[1])
                        mr_token_prefixes.add(marker[1][:8])
                        mr_document_end = end
                        if manual_author_heading is None:
                            declaration = (_MR_PREAMBLE, marker_start, end)
                            mr_declaration_offsets[marker[1]] = declaration
                            mr_declaration_offsets[marker[1][:8]] = declaration
                    previous_marker = bool(self._GENERATED_MARKER_LINE.fullmatch(stripped))
                    if previous_marker:
                        marker_start = offset
                    if previous_marker and manual_author_heading:
                        pending_type = mr_tokens and mr_heading is None and not seen_description_section
                        if pending_type:
                            # An isolated comment cannot replace a pending declaration.
                            following = line_index + 1
                            while following < len(lines) and not lines[following].strip():
                                following += 1
                            previous_marker = (following < len(lines)
                                               and _MR_TYPE_DOCUMENT_RE.fullmatch(lines[following].strip()) is not None)
                        if previous_marker:
                            # An author heading above the preamble may contain pasted sections.
                            if mr_preamble and (mr_heading or len(headers) > 1):
                                previous_mr_sections = (mr_preamble, mr_document_end, mr_heading, headers)
                            if mr_preamble and mr_heading is None:
                                for token in mr_tokens:
                                    document = (mr_preamble, mr_document_end, token, headers)
                                    pending_mr_documents[token] = document
                                    pending_mr_documents[token[:8]] = document
                            mr_preamble = (_MR_PREAMBLE, offset, end)
                            mr_heading = None
                            mr_document_end = None
                            seen_description_section = False
                            mr_tokens.clear()
                            mr_token_prefixes.clear()
                            headers = [manual_author_heading]
                    seen_generated_marker = seen_generated_marker or previous_marker
                candidate = comparison.removesuffix(_DESCRIPTION_TRUNCATED) if end == len(description) else comparison
                if indent <= 3:
                    candidate = candidate[indent:]
                if mr_tokens or pending_mr_documents:
                    type_marker = None
                    if candidate.startswith("### **"):
                        type_marker = _MR_TYPE_HEADING_RE.search(candidate)
                    if type_marker is None and candidate.startswith(("<!--", "### **")):
                        type_marker = _MR_TYPE_COMPACT_RE.search(candidate)
                    if type_marker:
                        token = type_marker[1]
                        if (token not in mr_tokens and token not in mr_token_prefixes
                                and token in pending_mr_documents):
                            mr_preamble, mr_document_end, declared_token, headers = pending_mr_documents[token]
                            mr_tokens = {declared_token}
                            mr_token_prefixes = {declared_token[:8]}
                        if token in mr_tokens or token in mr_token_prefixes:
                            mr_heading = (MR_TYPE_HEADING, offset, end)
                            matched_mr_preamble = mr_declaration_offsets.get(token)
                            if manual_author_heading:
                                in_author_notes = False
                generated_by_comparison = comparison.rstrip()
                if manual_author_heading and mr_preamble:
                    diagram_heading = candidate.rstrip() == _DIAGRAM_WALKTHROUGH_HEADING
                    file_walkthrough = candidate.startswith(_MR_WALKTHROUGH_OPENERS)
                    if diagram_heading:
                        pending_diagram = (_DIAGRAM_WALKTHROUGH_HEADING, offset, end)
                    if file_walkthrough:
                        headers.append((PRDescriptionHeader.FILE_WALKTHROUGH.value, offset, end))
                        in_author_notes = False
                    if diagram_heading or file_walkthrough:
                        # A walkthrough can be the first generated section, before any divider.
                        directly_after_preamble = previous_nonblank_offset == mr_preamble[1]
                        walkthrough_evidence[offset] = 2 if directly_after_preamble else int(previous_line_is_divider)
                for header in self._possible_headers():
                    generated_by_header = header.startswith("### 🤖 generated by ")
                    if generated_by_header:
                        matches = (
                            generated_by_comparison == header
                            or generated_by_comparison.startswith(f"{header} at ")
                        )
                    else:
                        matches = comparison.startswith(header)
                    if matches:
                        match = (header, offset, offset + len(header))
                        if uses_mr:
                            headers.append(match)
                            if header == "### **user description**":
                                if seen_generated_marker:
                                    in_author_notes = True
                                elif manual_author_heading is None:
                                    manual_author_heading = match
                            elif manual_author_heading:
                                seen_description_section = True
                                in_author_notes = False
                        else:
                            yield match
                        break
            offset += len(line) + 1
        if uses_mr:
            if previous_mr_sections and mr_heading is None and len(headers) == 1:
                mr_preamble, mr_document_end, mr_heading, headers = previous_mr_sections
            if mr_heading:
                headers.append(mr_heading)
            if mr_preamble:
                auxiliary_headers = (_DIAGRAM_WALKTHROUGH_HEADING, PRDescriptionHeader.FILE_WALKTHROUGH.value)
                generated_section = mr_heading or next((
                    header for header in headers
                    if header[0].startswith("### **") and header[0] != "### **user description**"
                ), None)
                if generated_section:
                    headers = [header for header in headers if header[0] not in auxiliary_headers
                               or header[1] > generated_section[1]]
                else:
                    walkthroughs = {}
                    for header in headers:
                        if header[0] not in auxiliary_headers:
                            continue
                        previous = walkthroughs.get(header[0])
                        if previous is None or walkthrough_evidence[header[1]] >= walkthrough_evidence[previous[1]]:
                            walkthroughs[header[0]] = header
                    diagram = walkthroughs.get(_DIAGRAM_WALKTHROUGH_HEADING)
                    file_heading = PRDescriptionHeader.FILE_WALKTHROUGH.value
                    files = walkthroughs.get(file_heading)
                    if diagram and files:
                        diagram_rank = walkthrough_evidence[diagram[1]]
                        files_rank = walkthrough_evidence[files[1]]
                        file_after_diagram = any(header[0] == file_heading and header[1] > diagram[1]
                                                 for header in headers)
                        if files_rank > diagram_rank:
                            del walkthroughs[_DIAGRAM_WALKTHROUGH_HEADING]
                        elif files[1] < diagram[1] and (diagram_rank > files_rank or file_after_diagram):
                            del walkthroughs[file_heading]
                    headers = [header for header in headers if header[0] not in auxiliary_headers]
                    headers.extend(walkthroughs.values())
            if mr_preamble and len(headers) > 1:
                if mr_document_end is not None:
                    mr_preamble = (_MR_PREAMBLE, mr_preamble[1], mr_document_end)
                headers.append(mr_preamble)
            elif matched_mr_preamble and manual_author_heading is None:
                headers.append(matched_mr_preamble)
            yield from sorted(headers, key=lambda item: item[1])

    # Unique headers tolerate leading content in old generated descriptions (#2633).
    _UNIQUE_PR_AGENT_HEADERS = frozenset((
        "### **user description**",
        "### **pr type**",
        "### **pr description**",
        "### **pr labels**",
        "### \U0001f916 generated by pr agent",
    ))

    # Rich-text editors rewrite the hidden marker and "___" separators, so match loosely.
    _GENERATED_MARKER_LINE = re.compile(r"<!--\s*pr-agent-generated\s*-->", re.IGNORECASE)
    _SEPARATOR_LINE = re.compile(r"_{3,}|-{3,}|\*{3,}")

    def _get_text_before_first_header(self, description: str) -> str:
        """Return author text left above the first pr-agent section after its header was removed."""
        headers = iter(self._iter_description_headers(description))
        first_header = next(headers, None)
        # Marker mode interleaves "Generated by" sections with the user's template; text above
        # the first one is a template fragment, and republishing it would drop the rest.
        if first_header is None or first_header[0].startswith("### 🤖 generated by "):
            return ""
        if first_header[0] == _MR_PREAMBLE:
            _, preamble_start, preamble_end = first_header
            next_header = next(headers, None)
            notes_end = next_header[1] if next_header else len(description)
            tail = description[preamble_end + 1:notes_end].split("\n")
            while tail and not tail[-1].strip():
                tail.pop()
            if tail and self._SEPARATOR_LINE.fullmatch(tail[-1].strip()):
                tail.pop()
            return (description[:preamble_start] + "\n".join(tail)).strip()
        lines = description[:first_header[1]].split("\n")

        def is_edge(line: str) -> bool:
            stripped = line.strip()
            return (not stripped or bool(self._SEPARATOR_LINE.fullmatch(stripped))
                    or bool(self._GENERATED_MARKER_LINE.fullmatch(stripped))
                    or (getattr(self, "uses_merge_request_terminology", False) is True
                        and bool(_MR_TYPE_DOCUMENT_RE.fullmatch(stripped))))

        start, end = 0, len(lines)
        while start < end and is_edge(lines[start]):
            start += 1
        while end > start and is_edge(lines[end - 1]):
            end -= 1
        return "\n".join(lines[start:end]).strip()

    def _is_generated_by_pr_agent(self, description_lowercase: str) -> bool:
        # Keep the hidden marker as an unconditional anywhere fast path.
        if '<!-- pr-agent-generated -->' in description_lowercase:
            return True
        unique_headers = self._UNIQUE_PR_AGENT_HEADERS | {
            f"### \U0001f916 generated by {get_bot_display_name().lower()}"
        }
        return any(header in unique_headers or header == MR_TYPE_HEADING or start == 0
                   for header, start, _ in self._iter_description_headers(description_lowercase))

    @abstractmethod
    def get_repo_settings(self):
        pass

    def get_repo_settings_tree(self, ref: str = "") -> tuple[list[str], str]:
        """Recursively list every `.pr_agent.toml` path at `ref` ("" = the repository
        default branch) as `(paths, resolved_ref)`. Providers without per-directory
        settings support return `([], "")` so the feature degrades to root-only
        behavior. Implemented by GitHub and GitLab."""
        return [], ""

    def get_repo_settings_contents(self, paths: list[str], ref: str) -> dict[str, bytes]:
        """Fetch the raw content of per-directory repo settings files at `ref`.

        Only the entries whose content was fetched successfully are returned; a
        missing file is skipped with a warning rather than failing the request.
        Defaults to no per-directory support."""
        return {}

    def get_owning_namespace(self) -> str | None:
        """Return the org/group/workspace that owns this repository, or None when
        the provider has no organisation-level home for global settings.

        This is the hook that `_get_global_repo_settings` uses to decide which
        namespace's `config.global_settings_repo` repository to consult.
        Providers that support global settings override this; the default is None,
        which disables global settings for the provider.
        """
        return None

    def _get_global_repo_settings(self):
        """Load the namespace-wide `config.global_settings_repo` .pr_agent.toml, if set.

        This is a concrete template: it gates on `use_global_settings_file`, resolves
        the owning namespace via `get_owning_namespace()`, and delegates the actual
        provider API call (and its 403/404 mapping) to `_fetch_global_repo_settings`,
        all behind the shared TTL cache. Providers build the cache key through
        `_get_global_settings_cache_key` so instance-specific keys (e.g. GitHub
        enterprise hosts) stay distinct.
        """
        if not get_settings().config.use_global_settings_file:
            return ""
        settings_repo = get_settings().config.global_settings_repo
        namespace = self.get_owning_namespace()
        if not settings_repo or not namespace:
            return ""
        return get_cached_global_settings(
            self._get_global_settings_cache_key(namespace),
            lambda: self._fetch_global_repo_settings(namespace, settings_repo))

    def _get_global_settings_cache_key(self, namespace: str) -> str:
        """Cache key for a namespace's global settings.

        Override to scope the key beyond the provider type (e.g. include a
        self-hosted base URL so two instances hosting the same org don't collide).
        """
        return f"{type(self).__name__}:{namespace}"

    def _fetch_global_repo_settings(self, namespace: str, settings_repo: str):
        """Fetch the raw `.pr_agent.toml` from the namespace's `settings_repo`
        repository. Return "" for an expected "not found"/no-access result (so it is
        cached) and let transient/unexpected errors propagate. Overridden per provider."""
        return ""

    def get_repo_file_content(self, file_path: str, from_default_branch: bool = False):
        return ""

    def list_repo_directory(self, dir_path: str, from_default_branch: bool = False) -> list[str] | None:
        """Return the repository-relative paths of files directly inside ``dir_path``.

        Repo context uses this to expand single-directory glob entries such as ``docs/adr/*.md``.
        Returns None when the provider cannot list directories, and an empty list for a missing
        directory. Transient errors propagate so a failed listing is not cached.
        """
        return None

    def get_issue_content(self, repo_obj, issue_number: int):
        """Fetch issue content within this provider's authorized repository boundary."""
        raise NotImplementedError("This provider cannot fetch GitHub issue content")

    def get_sibling_repo(self, repo_id: str):
        """Resolve a host-approved sibling repository the requester may read."""
        return None

    def get_sibling_repo_file_content(self, repo_id: str, file_path: str, from_default_branch: bool = False):
        """Fetch a single file from a sibling repository in the same namespace/owner.

        Used by repo context when a repo_context_files entry is a
        sibling dict ``{"repo_id": ..., "file_path": ...}``. Only providers that can resolve
        the sibling through their own authenticated API (GitHub, GitLab) override this; both
        require host allowlisting, check the resolved owner/group, and read from the
        sibling's default branch. The default returns "" so unsupported providers degrade
        gracefully without reaching an unrelated repository or host.
        """
        return ""

    def is_sibling_repo_allowed(self, repo_id: str, *, case_sensitive: bool = True) -> bool:
        """Require explicit host approval before resolving a sibling repository."""
        allowed = get_settings().config.get("repo_context_sibling_repos", [])
        if not isinstance(allowed, list):
            return False
        normalize = (lambda value: value) if case_sensitive else str.casefold
        return normalize(repo_id) in {
            normalize(value.strip().strip("/")) for value in allowed if isinstance(value, str) and value.strip()
        }

    def is_sibling_namespace_allowed(self, sibling_namespace: str, owning_namespace: str | None,
                                     *, case_sensitive: bool = True) -> bool:
        """Approve the namespace a sibling repository resolved into.

        The reviewed repository's own org/group/workspace is always approved, which is the
        only thing allowed by default: config.repo_context_sibling_namespaces is empty, so
        this keeps the owning-namespace bound exactly as it was. A host that spreads one
        project's dependencies over several groups (a submodule in a shared library group,
        say) names the extra ones there.

        This widens only which namespaces an already-approved repo_context_sibling_repos
        entry may resolve into; it never makes a repository selectable on its own, and the
        requester's read access is still checked separately. Host-only, like the repository
        allowlist it accompanies: repository settings and comment arguments cannot set it.
        """
        if not sibling_namespace:
            return False
        normalize = (lambda value: value) if case_sensitive else str.casefold
        if owning_namespace and normalize(sibling_namespace) == normalize(owning_namespace):
            return True
        allowed = get_settings().config.get("repo_context_sibling_namespaces", [])
        if not isinstance(allowed, list):
            return False
        return normalize(sibling_namespace) in {
            normalize(value.strip().strip("/")) for value in allowed if isinstance(value, str) and value.strip()
        }

    def set_command_actor(self, actor) -> None:
        """Record the authenticated user who triggered the current command.

        Comment commands can pass arbitrary arguments, so sibling-repo context must be
        authorized against the actor who issued the command rather than the PR/MR author:
        a commenter may not have the read access the author has. Providers that resolve
        siblings through their own authenticated API use this identity (when set) instead
        of the PR/MR author. When no trustworthy actor is available the providers fail
        closed for non-public siblings.
        """
        self._command_actor = actor

    def get_repo_context_ref(self, from_default_branch: bool = False) -> str | None:
        """Return the ref (commit SHA or branch name) that repo-context files are read from.

        The repo-context cache key (pr_agent/algo/repo_context.py) includes this ref so a
        rebase or a push to the base branch invalidates cached file content instead of serving
        it from a commit that has since moved. Providers that override get_repo_file_content
        should return the same ref they fetch from; the default None covers providers with no
        repo-context support at all.
        """
        return None

    def get_pr_id(self):
        return ""

    @staticmethod
    def _normalize_line_range(relevant_line_start: int, relevant_line_end: int = None) -> tuple[int, int | None]:
        """Clamp inverted ranges and discard malformed end lines before building an anchor."""
        if relevant_line_end is not None and relevant_line_start is not None:
            try:
                if int(relevant_line_end) < int(relevant_line_start):
                    relevant_line_end = relevant_line_start
            except (TypeError, ValueError):
                relevant_line_end = None
        return relevant_line_start, relevant_line_end

    def get_line_link(self, relevant_file: str, relevant_line_start: int, relevant_line_end: int = None) -> str:
        return ""

    #### comments operations ####
    @abstractmethod
    def publish_comment(self, pr_comment: str, is_temporary: bool = False):
        pass

    def publish_command_failure(self, command: str, message: str):
        """Report that `command` ("describe", "improve") failed. Providers with per-command outputs override this."""
        return self.publish_comment(message)

    def should_publish_review_as_thread(self) -> bool:
        return False

    def supports_html_comment_markers(self) -> bool:
        """Return whether HTML comment identity markers render invisibly."""
        return True

    def should_reply_to_trigger_comment(self) -> bool:
        return False

    def supports_review_comment_identity(self) -> bool:
        return False

    def supports_review_finding_state(self) -> bool:
        """Return whether this provider can verify PR-Agent-authored review comments."""
        return False

    def is_comment_authored_by_pr_agent(self, comment) -> bool:
        """Return whether a provider comment was authored by this PR-Agent identity."""
        return False

    def unresolve_comment_thread(self, comment):  # noqa: B027 - intentional no-op
        pass

    def resolve_comment_thread(self, comment_id) -> bool:  # noqa: B027 - intentional no-op
        return False

    def supports_thread_resolution(self) -> bool:
        """Providers that implement resolve_comment_thread override this."""
        return False

    def resolve_outdated_inline_threads(self):  # noqa: B027 - intentional no-op
        pass

    def supports_comment_editing(self) -> bool:
        """Whether this provider can actually edit an existing comment.

        The base ``edit_comment`` is a no-op that returns ``None``, which
        ``publish_persistent_comment_full`` cannot distinguish from a successful
        edit. A provider that has not implemented it therefore cannot persist,
        and must create a new comment instead of silently discarding the body.
        """
        return type(self).edit_comment is not GitProvider.edit_comment

    def publish_persistent_comment(self, pr_comment: str,
                                   initial_header: str,
                                   update_header: bool = True,
                                   name='review',
                                   final_update_message=True,
                                   as_thread: bool = False,
                                   identity_marker: str | None = None,
                                   legacy_initial_header: str | None = None,
                                   require_agent_authorship: bool = False):
        if not self.supports_comment_editing():
            return self.publish_comment(pr_comment, **({'as_thread': True} if as_thread else {}))
        return self.publish_persistent_comment_full(
            pr_comment,
            initial_header,
            update_header,
            name,
            final_update_message,
            as_thread=as_thread,
            identity_marker=identity_marker,
            legacy_initial_header=legacy_initial_header,
            require_agent_authorship=require_agent_authorship,
        )

    @staticmethod
    def _get_comment_body(comment) -> str:
        """Return a comment body for object- and mapping-shaped provider payloads."""
        if isinstance(comment, dict):
            return comment.get("body", "")
        return getattr(comment, "body", "")

    def get_issue_comments_newest_first(self):
        """Return issue comments newest first; providers override known API ordering."""
        comments = self.get_issue_comments()
        lazy_reversed = getattr(comments, "reversed", None)
        return lazy_reversed if lazy_reversed is not None else list(reversed(list(comments)))

    def _iter_persistent_comments(
        self,
        identifiers,
        *,
        identity_marker: str | None = None,
        require_agent_authorship: bool = False,
    ):
        """Yield matching comments in identity-priority and newest-first order."""
        comments = self.get_issue_comments_newest_first()
        for identifier in identifiers:
            if not identifier:
                continue
            for comment in comments:
                body = GitProvider._get_comment_body(comment)
                if not comment_matches_identity(body, identifier):
                    continue
                if comment_carries_other_identity(body, identity_marker):
                    continue
                if require_agent_authorship and not self.is_comment_authored_by_pr_agent(comment):
                    continue
                yield comment, body

    def publish_persistent_comment_full(self, pr_comment: str,
                                   initial_header: str,
                                   update_header: bool = True,
                                   name='review',
                                   final_update_message=True,
                                   as_thread: bool = False,
                                   identity_marker: str | None = None,
                                   legacy_initial_header: str | None = None,
                                   require_agent_authorship: bool = False,
                                   fallback_on_error: bool = True):
        try:
            pr_comment = add_pr_review_identity(pr_comment, identity_marker, self)
            identifiers = (
                [identity_marker, legacy_initial_header]
                if identity_marker
                else [initial_header, legacy_initial_header]
            )
            comment_to_update = None
            for comment, _body in GitProvider._iter_persistent_comments(
                self,
                identifiers,
                identity_marker=identity_marker,
                require_agent_authorship=require_agent_authorship,
            ):
                comment_to_update = comment
                break
            if comment_to_update is not None:
                comment = comment_to_update
                latest_commit_url = self.get_latest_commit_url()
                comment_url = self.get_comment_url(comment)
                if update_header:
                    update_message = format_persistent_update_header(name, latest_commit_url)
                    update_anchor = render_hidden_marker(identity_marker, self) if identity_marker else initial_header
                    updated_anchor = f"{update_anchor}\n\n{update_message}"
                    pr_comment_updated = pr_comment.replace(update_anchor, updated_anchor, 1)
                else:
                    pr_comment_updated = pr_comment
                get_logger().info(f"Persistent mode - updating comment {comment_url} to latest {name} message")
                if self.edit_comment(comment, pr_comment_updated) is False:
                    raise RuntimeError("Failed to update persistent comment")
                if as_thread:
                    try:
                        self.unresolve_comment_thread(comment)
                    except Exception as e:
                        get_logger().warning(f"Failed to reopen review thread: {e}")
                if final_update_message:
                    try:
                        status_comment = self.publish_comment(
                            format_persistent_update_notice(name, comment_url, latest_commit_url))
                        if status_comment is None or status_comment is False:
                            get_logger().warning(
                                "Persistent review update message was not published; "
                                "review was already updated"
                            )
                            return comment
                        return status_comment
                    except Exception:
                        get_logger().opt(exception=True).warning(
                            "Failed to publish persistent review update message; review was already updated")
                        return comment
                return comment
        except Exception as e:
            get_logger().exception(f"Failed to update persistent review, error: {e}")
            if not fallback_on_error:
                return None
        return self.publish_comment(pr_comment, **({'as_thread': True} if as_thread else {}))

    @abstractmethod
    def publish_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                               original_suggestion=None):
        pass

    def create_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                              absolute_position: int = None):
        raise NotImplementedError("This git provider does not support creating inline comments yet")

    @abstractmethod
    def publish_inline_comments(self, comments: list[dict]):
        pass

    @abstractmethod
    def remove_initial_comment(self):
        pass

    @abstractmethod
    def remove_comment(self, comment):
        pass

    @abstractmethod
    def get_issue_comments(self) -> Iterable:
        """Comments on the PR; every item exposes the comment text as `.body`."""
        pass

    def get_comment_url(self, comment) -> str:
        return ""

    def get_review_thread_comments(self, comment_id: int) -> list[dict]:
        return []

    #### labels operations ####
    @abstractmethod
    def publish_labels(self, labels) -> bool | None:
        """Acknowledge label publication without guaranteeing remote label equality.

        ``labels`` is the complete set the PR should end up with. Labels missing from it
        are removed, so callers include the existing labels they want to keep.

        Return True on normal completion or a provider-specific no-op, and exact False
        for a known normalized failure. Legacy/custom providers may return None;
        callers must check ``result is False`` to detect an acknowledged failure.
        """
        pass

    @abstractmethod
    def get_pr_labels(self, update=False):
        pass

    def add_reaction(self, issue_comment_id: int, reaction: str) -> int | None:
        """Add a named reaction to a comment, returning its id.

        Returns None when the provider has no reaction API, when the name is empty, or when
        the call failed. Providers that support reactions override this; `add_eyes_reaction`
        and `react_to_outcome` are built on top of it.
        """
        return None

    def add_eyes_reaction(self, issue_comment_id: int, disable_eyes: bool = False) -> int | None:
        """Acknowledge a comment command with the configured start reaction."""
        if disable_eyes:
            return None
        reaction = get_reaction_setting("reaction_on_start", DEFAULT_START_REACTION)
        if not reaction:
            return None
        reaction_id = self.add_reaction(issue_comment_id, reaction)
        if reaction_id is not None:
            # Remembered so that `react_to_outcome` can take it down again. Nothing else removes
            # it, so without this the start reaction would sit next to the outcome one forever.
            self._start_reaction = (issue_comment_id, reaction_id)
        return reaction_id

    def react_to_outcome(self, issue_comment_id: int, succeeded: bool) -> int | None:
        """Replace the start reaction with the configured outcome reaction.

        Both outcome reactions are unset by default, so nothing changes unless an operator asks
        for it. When one is configured the start reaction is removed first, so the comment ends
        up carrying the outcome rather than both.
        """
        reaction = get_reaction_setting(
            "reaction_on_success" if succeeded else "reaction_on_failure"
        )
        if not reaction or issue_comment_id is None:
            return None
        self._remove_start_reaction(issue_comment_id)
        return self.add_reaction(issue_comment_id, reaction)

    def _remove_start_reaction(self, issue_comment_id: int) -> None:
        """Take down the start reaction this provider added to `issue_comment_id`, if any."""
        pending = getattr(self, "_start_reaction", None)
        if not pending or pending[0] != issue_comment_id:
            return
        self._start_reaction = None
        try:
            self.remove_reaction(issue_comment_id, pending[1])
        except Exception as e:
            # Losing the start reaction is cosmetic; never let it fail the command that succeeded.
            get_logger().warning("Failed to remove the start reaction", artifact={"error": e})

    @abstractmethod
    def remove_reaction(self, issue_comment_id: int, reaction_id: int) -> bool:
        pass

    #### commits operations ####
    @abstractmethod
    def get_commit_messages(self) -> str:
        return ""

    def get_pr_url(self) -> str:
        if hasattr(self, 'pr_url'):
            return self.pr_url
        return ""

    def get_latest_commit_url(self) -> str:
        return ""

    def get_pr_head_sha(self) -> str:
        """Return the commit SHA the pull request currently points at.

        The reviewer records this in the persistent finding marker so a later run can
        tell whether the head moved. It stays empty when a provider cannot resolve a
        head, which makes the reconciliation guard refuse to resolve findings rather
        than resolve them against the wrong revision.

        Returns:
            str: the head commit SHA, or an empty string when unavailable.
        """
        return ""

    def get_pr_identity(self) -> dict:
        """Return the identity external output sinks attach to a run.

        Providers that can expose a stable repository name and PR number override
        this. Values are always present; an unavailable value is an empty string.
        """
        return {
            "url": self.get_pr_url() or "",
            "provider": "",
            "repo": "",
            "number": "",
            "head_sha": self.get_pr_head_sha() or "",
        }

    def auto_approve(self, body: str = "") -> bool:
        return False

    def revoke_auto_approval(self, reason: str) -> bool:
        return False

    def get_head_ci_status(self, sha: str | None = None) -> str | None:
        """Return the head CI state for `sha` (or the PR head SHA if None).

        Returns 'passed', 'failed', 'pending', 'none', or None if unsupported or on error.
        """
        return None

    def is_head_stale_against_base(self) -> bool | None:
        """Return whether any file in the PR changed on the base branch after the head's last CI run.

        Returns True (stale), False (not stale), or None if unsupported or on error.
        """
        return None

    def are_all_authors_human(self) -> bool | None:
        """Return whether the PR author and every commit author are human (not bot accounts).

        Returns True (all human), False (contains bot account), or None if unsupported or on error.
        """
        return None

    def calc_pr_statistics(self, pull_request_data: dict):
        return {}

    def get_num_of_files(self):
        try:
            return len(self.get_files())
        except Exception:
            return -1

    def limit_output_characters(self, output: str, max_chars: int):
        """Truncate output to max_chars, including the truncation suffix."""
        if len(output) <= max_chars:
            return output
        if max_chars <= 0:
            return ""
        suffix = "..."
        suffix = suffix[:max_chars]
        return output[:max_chars - len(suffix)] + suffix

    def limit_title_characters(self, title: str, max_chars: int) -> str:
        """Fit a /describe title into the platform's title limit of max_chars characters."""
        if len(title) <= max_chars:
            return title
        get_logger().warning(
            f"PR title of {len(title)} characters is over the limit of "
            f"{max_chars}; truncated"
        )
        suffix = "..."
        return title[:max_chars - len(suffix)] + suffix

    def limit_description_characters(self, pr_body: str, max_chars: int) -> str:
        """Fit a /describe body into the platform's description limit of max_chars characters.

        Drop the usage guide first, then the file walkthrough and what follows it, and cut the text
        only when it is still too long.
        """
        if len(pr_body) <= max_chars:
            return pr_body
        full_length = len(pr_body)
        usage_guide_start = pr_body.rfind(_DESCRIBE_USAGE_GUIDE)
        if usage_guide_start != -1:
            pr_body = pr_body[:usage_guide_start]
        if len(pr_body) > max_chars:
            walkthrough_start = max(pr_body.rfind(opener) for opener in _FILE_WALKTHROUGH_OPENERS)
            if walkthrough_start != -1:
                pr_body = pr_body[:walkthrough_start]
        if len(pr_body) > max_chars:
            cutoff = max_chars - len(_DESCRIPTION_TRUNCATED)
            capped = pr_body[:cutoff] + _DESCRIPTION_TRUNCATED
            if cutoff >= 0 and getattr(self, "uses_merge_request_terminology", False) is True:
                capped = self._retain_capped_mr_type(pr_body, max_chars, cutoff) or capped
            pr_body = capped
        get_logger().warning(f"PR description of {full_length} characters is over the limit of {max_chars}; "
                             f"publishing {len(pr_body)}")
        return pr_body

    def _retain_capped_mr_type(self, body: str, max_chars: int, cutoff: int) -> str | None:
        for header, start, end in self._iter_description_headers(body):
            if header != MR_TYPE_HEADING or not start - len("\n\n\n___\n\n") <= cutoff <= end:
                continue
            if end <= max_chars:
                return body[:end]
            line = body[start:end]
            marker = _MR_TYPE_HEADING_RE.search(line) or _MR_TYPE_COMPACT_RE.search(line)
            if marker:
                compact = f"{MR_TYPE_COMPACT_MARKER}{marker[1][:8]} -->"
                visible = line[:marker.start() + 2].rstrip() if line.startswith("### **") else ""
                if visible and start + len(visible) + 1 + len(compact) <= max_chars:
                    return f"{body[:start]}{visible} {compact}"
                return f"{body[:start]}{compact}"
        return None


def get_main_pr_language(languages, files) -> str:
    """
    Get the main language of the commit. Return an empty string if cannot determine.
    """
    main_language_str = ""
    if not languages:
        get_logger().info("No languages detected")
        return main_language_str
    if not files:
        get_logger().info("No files in diff")
        return main_language_str

    try:
        languages = numeric_languages(languages)
        if not languages:
            return main_language_str
        top_language = max(languages, key=languages.get).lower()

        # Validate that the specific commit uses the main language. Resolve every
        # filename through the shared classifier instead of its last suffix: a bare
        # rsplit('.') turned "Config.cmake.in" into ".in", "module.bsl" into ".bsl"
        # (the map stores the wildcard "*.bsl") and "handler.PY" into ".PY", so none of
        # them matched and the function returned an empty language.
        try:
            language_extension_map_org = get_settings().language_extension_map_org
            get_language = build_language_file_matcher(language_extension_map_org)

            language_list = []
            for file in files:
                if not file:
                    continue
                if isinstance(file, str):
                    file = FilePatchInfo(base_file=None, head_file=None, patch=None, filename=file)
                language = get_language(file.filename)
                if language:
                    language_list.append(language.lower())

            if not language_list:
                return main_language_str

            # Count languages rather than suffixes so a stray README does not outvote
            # the code. dict.fromkeys keeps file order, so a tie resolves the same way
            # every run.
            languages_in_diff = dict.fromkeys(language_list)
            most_common_language = max(
                languages_in_diff, key=lambda language: language_list.count(language)
            )

            # Keep the provider's spelling when it agrees with what the diff contains,
            # and otherwise trust the diff.
            if most_common_language == top_language:
                main_language_str = top_language
            else:
                main_language_str = most_common_language
        except Exception as e:
            get_logger().exception(f"Failed to get main language: {e}")

        ## old approach:
        # most_common_extension = max(set(extension_list), key=extension_list.count)
        # if most_common_extension == 'py' and top_language == 'python' or \
        #         most_common_extension == 'js' and top_language == 'javascript' or \
        #         most_common_extension == 'ts' and top_language == 'typescript' or \
        #         most_common_extension == 'tsx' and top_language == 'typescript' or \
        #         most_common_extension == 'go' and top_language == 'go' or \
        #         most_common_extension == 'java' and top_language == 'java' or \
        #         most_common_extension == 'c' and top_language == 'c' or \
        #         most_common_extension == 'cpp' and top_language == 'c++' or \
        #         most_common_extension == 'cs' and top_language == 'c#' or \
        #         most_common_extension == 'swift' and top_language == 'swift' or \
        #         most_common_extension == 'php' and top_language == 'php' or \
        #         most_common_extension == 'rb' and top_language == 'ruby' or \
        #         most_common_extension == 'rs' and top_language == 'rust' or \
        #         most_common_extension == 'scala' and top_language == 'scala' or \
        #         most_common_extension == 'kt' and top_language == 'kotlin' or \
        #         most_common_extension == 'pl' and top_language == 'perl' or \
        #         most_common_extension == top_language:
        #     main_language_str = top_language

    except Exception as e:
        get_logger().exception(e)

    return main_language_str




@dataclass(frozen=True)
class PRCommit:
    sha: str
    message: str
    url: str = ""
    parents: tuple[str, ...] | None = None


_HUNK_LINE_NUMBERS_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", re.MULTILINE)


def commit_patch_fingerprint(files: Iterable[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, patch in sorted((name, _HUNK_LINE_NUMBERS_RE.sub("@@", patch)) for name, patch in files):
        digest.update(f"{name}\0{patch}\0".encode())
    return digest.hexdigest()


class IncrementalPR:
    def __init__(self, is_incremental: bool = False):
        self.is_incremental = is_incremental
        self.commits_range = None
        self.first_new_commit = None
        self.last_seen_commit = None
        self.head_sha = None

    @property
    def first_new_commit_sha(self):
        return None if self.first_new_commit is None else self.first_new_commit.sha

    @property
    def last_seen_commit_sha(self):
        return None if self.last_seen_commit is None else self.last_seen_commit.sha
