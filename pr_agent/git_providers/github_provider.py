import binascii
import copy
import difflib
import hashlib
import json
import os
import random
import re
import time
import traceback
from datetime import UTC, datetime
from itertools import islice
from urllib.parse import quote, urlparse

from github import Auth, Github, GithubException, GithubIntegration, GithubRetry, RateLimitExceededException
from github.Commit import Commit
from github.GithubObject import GithubObject
from github.Issue import Issue
from github.PullRequest import PullRequest
from jwt.exceptions import PyJWTError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import RequestException, Timeout
from starlette_context import context
from starlette_context.errors import ContextDoesNotExistError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, stop_never

from pr_agent.agent.request_policy import policy_metadata, policy_value

from ..algo.comment_identity import (
    PRApprovalIdentity,
    comment_matches_any_identity,
    comment_matches_identity,
    get_pr_review_comment_identifiers,
    render_hidden_marker,
)
from ..algo.file_filter import filter_ignored
from ..algo.git_patch_processing import count_patch_lines, extract_hunk_headers, split_diff_lines
from ..algo.inline_comment_dedup import (
    KEY_ISSUE_LOCATION_MARKER_RE,
    TEXT_FIX_INFO,
    body_fingerprint,
    body_with_carried_markers,
    body_with_markers,
    code_fingerprint,
    get_inline_comment_store,
    strip_markers,
)
from ..algo.language_handler import is_valid_file
from ..algo.mentions import neutralize_github_mentions
from ..algo.review_finding_state import split_review_state_marker
from ..algo.token_budget import clip_tokens
from ..algo.types import EDIT_TYPE
from ..algo.utils import (
    find_line_number_of_relevant_line_in_file,
    get_suggestion_fence,
    load_large_diff,
    replace_suggestion_blocks,
    set_file_languages,
)
from ..config_loader import get_settings
from ..log import get_logger
from ..servers.utils import RateLimitExceeded
from .git_provider import (
    MAX_FILES_ALLOWED_FULL,
    CodeSuggestionThread,
    ConcurrentFileUpdateError,
    FileContentSnapshot,
    FilePatchInfo,
    GitProvider,
    IncompletePullRequestFilesError,
    IncrementalPR,
    PRCommit,
    cache_languages,
    commit_patch_fingerprint,
    get_config_branch,
    redact_credentials,
)

# Blob reads per GraphQL request when `_get_diff_files` warms the revision-content cache.
_GRAPHQL_BLOB_BATCH = 25
# One GraphQL round trip costs about as much as two REST content reads, so smaller sets stay on REST.
_GRAPHQL_MIN_BLOBS = 3
# The tree entry mode of a symlink, whose blob is its link target while the REST content read follows the link.
_SYMLINK_MODE = 0o120000
# GitHub rejects a pull request title longer than this (HTTP 422).
MAX_PR_TITLE_GITHUB_LENGTH = 256
# A webhook handler's first request reads the pull request, and nothing redelivers the event if it fails, so a
# transient 5xx or connection error on that read is retried with this backoff unless `github.api_retries`
# already retries every request.
_PR_LOOKUP_RETRY_DELAYS = (1, 2, 4)
_pr_lookup_sleep = time.sleep


def _graphql_error_types(response) -> list:
    """List the `type` of each error in a decoded GraphQL response; none when it has no `errors` or a null one.

    Any other `errors` value that is not a non-empty list of objects counts as one untyped error.
    """
    errors = response.get("errors") if isinstance(response, dict) else None
    if errors is None:
        return []
    if not isinstance(errors, list) or not errors:
        return [None]
    return [item.get("type") if isinstance(item, dict) else None for item in errors]


def _next_page_url(headers: dict) -> str:
    link = next((value for key, value in headers.items() if key.lower() == "link"), "")
    if not link:
        return ""
    for part in link.split(","):
        match = re.search(r'<([^>]+)>\s*;\s*rel="next"', part.strip())
        if match:
            return match.group(1)
    return ""


def _is_github_rate_limit_error(error: GithubException) -> bool:
    """Recognize rate-limited 403 responses without retrying ordinary permission failures."""
    if isinstance(error, RateLimitExceededException) or error.status == 429:
        return True
    if error.status != 403:
        return False
    message = error.data.get("message", "") if isinstance(error.data, dict) else ""
    headers = error.headers or {}
    remaining = headers.get("X-RateLimit-Remaining", headers.get("x-ratelimit-remaining", ""))
    retry_after = headers.get("Retry-After", headers.get("retry-after"))
    return (
        "rate limit" in str(message).lower()
        or "abuse detection" in str(message).lower()
        or str(remaining) == "0"
        or retry_after not in (None, "")
    )


def _is_permanent_github_error(error: GithubException) -> bool:
    # Keep potentially transient client errors eligible for the existing retry policy.
    return error.status in (400, 401, 403, 404, 410, 422) and not _is_github_rate_limit_error(error)


def _review_comment_root_id(comment) -> int:
    # Read the list response through the base getter: the completable raw_data getter
    # fetches the comment again. Reading in_reply_to_id also fetches root comments,
    # because GitHub omits that field on roots.
    payload = GithubObject.raw_data.fget(comment)
    return payload.get("in_reply_to_id") or comment.id


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class GithubProvider(GitProvider):
    reuse_for_manual_command = True

    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        pr = self.pr
        if pr is None:  # Issue commands have no PR-specific policy fields.
            return policy_metadata(title="", sender="",
                                   repo_full_name=policy_value(self.issue_main, "repository", "full_name"),
                                   source_branch="", target_branch="")
        return policy_metadata(title=pr.title, sender=policy_value(pr, "user", "login"),
                               repo_full_name=self.repo, source_branch=policy_value(pr, "head", "ref"),
                               target_branch=policy_value(pr, "base", "ref"),
                               labels=self.get_pr_labels() if "labels" in required_fields else ())

    def __init__(self, pr_url: str | None = None):
        self.repo_obj = None
        try:
            self.installation_id = context.get("installation_id", None)
        except ContextDoesNotExistError:
            self.installation_id = None
        self.max_comment_chars = 65000
        self.base_url = get_settings().get("GITHUB.BASE_URL", "https://api.github.com").rstrip("/") # "https://api.github.com"
        self.base_url_html = self._html_base_url(self.base_url)
        self.github_client = self._get_github_client()
        self.repo = None
        self.pr_num = None
        self.pr = None
        self.issue_main = None
        self.github_user_id = None
        self.diff_files = None
        self.git_files = None
        self._pr_revision_loaded = None
        self.incremental = IncrementalPR(False)
        self._repo_settings_snapshot: tuple[str, str] | None = None
        self._repo_settings_acquired = False
        self._check_run_ids: dict = {}
        self._check_runs_in_progress: set = set()
        self._check_run_base_summaries: dict = {}
        self._check_runs_progress_blocked: set = set()
        self._published_inline_comment_bodies: list[str] = []
        resource = self._get_url_resource(pr_url) if pr_url else ""
        if resource in ('pull', 'pulls'):
            self.set_pr(pr_url)
            self.pr_commits, self.last_commit_id = self._read_pr_commits(self.pr)
            self._pr_revision_loaded = self._pr_revision(self.pr)
            # pr_url for github actions can be as api.github.com, so we need to get the url from the pr object
            self.pr_url = self.get_pr_url()
        elif resource == 'issues':
            self.issue_main = self._get_issue_handle(pr_url)
        else:
            self.pr_commits = None

    def _get_issue_handle(self, issue_url) -> Issue | None:
        repo_name, issue_number = self._parse_issue_url(issue_url)
        if not repo_name or not issue_number:
            get_logger().error(f"Given url: {issue_url} is not a valid issue.")
            return None
        # else: Check if can get a valid Repo handle:
        try:
            repo_obj = self.github_client.get_repo(repo_name)
            if not repo_obj:
                get_logger().error(f"Given url: {issue_url}, belonging to owner/repo: {repo_name} does "
                                   f"not have a valid repository: {self.get_git_repo_url(issue_url)}")
                return None
            # else: Valid repo handle:
            return repo_obj.get_issue(issue_number)
        except (GithubException, RequestException):
            get_logger().exception(f"Failed to get an issue object for issue: {issue_url}, "
                                   f"belonging to owner/repo: {repo_name}")
            return None

    def get_incremental_commits(self, incremental: IncrementalPR | None = None):
        # Constructed per call: a default in the signature is one object shared by every provider that omits it.
        # Invalidate completed diffs when the file scope is being reconfigured.
        self.diff_files = None
        if context.exists():
            context.pop("diff_files", None)
        self.incremental = incremental if incremental is not None else IncrementalPR(False)
        self.unreviewed_rename_sources = []
        if getattr(self, "_pr_head_commit", None) is not None:
            self.last_commit_id, self._pr_head_commit = self._pr_head_commit, None
        if self.incremental.is_incremental:
            self.unreviewed_files_map = dict()
            self._get_incremental_commits()

    def _read_pr_commits(self, pr):
        """Read the commits of `pr` and the commit its head points to."""
        commits = list(pr.get_commits())
        last_commit = commits[-1] if commits else None
        # GitHub caps the PR commits endpoint at 250 entries, so its tail may not be the head.
        if last_commit is None or last_commit.sha != pr.head.sha:
            last_commit = self._get_repo().get_commit(pr.head.sha)
        return commits, last_commit

    @staticmethod
    def _pr_revision(pr) -> tuple:
        return policy_value(pr, "head", "sha"), policy_value(pr, "base", "sha"), getattr(pr, "changed_files", None)

    def refresh_pr_for_command(self) -> None:
        """Re-read the pull request before the next command of a run that shares this provider.

        A command can change what the next one reads (the labels it published, the title and description, its
        own comments) and so can a push made meanwhile, so the PR is read again and what was derived from the
        earlier read is dropped. The commit and file lists are read again only when the PR moved from the
        revision they were read for, and then the check runs opened on the earlier head are forgotten; file
        contents are keyed by commit and stay cached. A failed read raises before anything is assigned, so no
        command runs on a snapshot whose currency could not be established.
        """
        if self.pr is None:
            return
        pr = self._get_pr()
        revision = self._pr_revision(pr)
        moved = revision != getattr(self, "_pr_revision_loaded", None)
        commits, last_commit = self._read_pr_commits(pr) if moved else (None, None)
        self.pr = pr
        self.comments = None
        self.user_description = None
        if moved:
            self.git_files = None
            if context.exists():
                context.pop("git_files", None)
            self.pr_commits, self.last_commit_id = commits, last_commit
            self._pr_revision_loaded = revision
            self._check_run_ids = {}
            self._check_runs_in_progress = set()
            self._check_run_base_summaries = {}
            self._check_runs_progress_blocked = set()

    def is_supported(self, capability: str) -> bool:
        if capability == "push_code" and get_settings().config.restricted_mode:
            return False
        return True

    def supports_line_question_history(self) -> bool:
        return True

    def supports_checkbox_commands(self) -> bool:
        return True

    def supports_inline_help_footer(self) -> bool:
        return True


    @classmethod
    def supports_issue_indexing(cls) -> bool:
        return True

    def supports_changelog_update_review(self) -> bool:
        return True

    def supports_issue_url_tickets(self) -> bool:
        return True

    @staticmethod
    def _is_ghe_com_api_host(netloc: str) -> bool:
        # GitHub Enterprise Cloud with data residency serves the REST API on api.<subdomain>.ghe.com
        return netloc.startswith("api.") and netloc.endswith(".ghe.com")

    @staticmethod
    def _is_api_url(parsed_url) -> bool:
        netloc = parsed_url.netloc
        return (netloc == "api.github.com" or GithubProvider._is_ghe_com_api_host(netloc)
                or parsed_url.path.startswith("/api/v3/"))

    @staticmethod
    def _html_base_url(base_url: str) -> str:
        if "api/" in base_url:
            return base_url.split("api/")[0].rstrip("/")
        netloc = urlparse(base_url).netloc
        if GithubProvider._is_ghe_com_api_host(netloc):
            return f"https://{netloc[len('api.'):]}"
        return "https://github.com"

    @staticmethod
    def _get_url_resource(url: str) -> str:
        parsed_url = urlparse(url)
        path = parsed_url.path
        is_api_url = GithubProvider._is_api_url(parsed_url)
        if path.startswith("/api/v3/"):
            path = path[len("/api/v3"):]
        path_parts = path.strip('/').split('/')
        resource_index = 3 if is_api_url else 2
        return path_parts[resource_index] if len(path_parts) > resource_index else ""

    def _get_owner_and_repo_path(self, given_url: str) -> str:
        try:
            repo_path = None
            resource = self._get_url_resource(given_url)
            if resource == 'issues':
                repo_path, _ = self._parse_issue_url(given_url)
            elif resource in ('pull', 'pulls'):
                repo_path, _ = self._parse_pr_url(given_url)
            elif given_url.endswith('.git'):
                parsed_url = urlparse(given_url)
                repo_path = parsed_url.path.removesuffix('.git')[1:] # /<owner>/<repo>.git -> <owner>/<repo>
            if not repo_path:
                get_logger().error(f"url is neither an issues url nor a PR url nor a valid git url: "
                                   f"{given_url}. Returning empty result.")
                return ""
            return repo_path
        except ValueError:
            get_logger().exception(f"unable to parse url: {given_url}. Returning empty result.")
            return ""

    def get_git_repo_url(self, issues_or_pr_url: str) -> str:
        repo_path = self._get_owner_and_repo_path(issues_or_pr_url) #Return: <OWNER>/<REPO>
        if not repo_path or repo_path not in issues_or_pr_url:
            get_logger().error(f"Unable to retrieve owner/path from url: {issues_or_pr_url}")
            return ""
        return f"{self.base_url_html}/{repo_path}.git" #https://github.com / <OWNER>/<REPO>.git

    # Given a git repo url, return prefix and suffix of the provider in order to view a
    # given file belonging to that repo.
    # Example: https://github.com/the-pr-agent/pr-agent.git and branch: v0.8 -> prefix:
    # "https://github.com/the-pr-agent/pr-agent/blob/v0.8", suffix: ""
    # In case git url is not provided, provider will use PR context (which includes
    # branch) to determine the prefix and suffix.
    def get_canonical_url_parts(self, repo_git_url:str, desired_branch:str) -> tuple[str, str]:
        owner = None
        repo = None
        scheme_and_netloc = None

        #Either user provided an external git url, which may be different than what this
        # provider was initialized with, or an issue:
        if repo_git_url or self.issue_main:
            desired_branch = desired_branch if repo_git_url else self.issue_main.repository.default_branch
            html_url = repo_git_url or self.issue_main.html_url
            parsed_git_url = urlparse(html_url)
            scheme_and_netloc = parsed_git_url.scheme + "://" + parsed_git_url.netloc
            repo_path = self._get_owner_and_repo_path(html_url)
            if repo_path.count('/') == 1: #Has to have the form <owner>/<repo>
                owner, repo = repo_path.split('/')
            else:
                get_logger().error(f"Invalid repo_path: {repo_path} from url: {html_url}")
                return ("", "")

        #"else" - User did not provide an external git url, or not an issue, use self.repo object
        if (not owner or not repo) and self.repo:
            owner, repo = self.repo.split('/')
            scheme_and_netloc = self.base_url_html
            desired_branch = self.repo_obj.default_branch
        #"else": Not invoked from a PR context,but no provided git url for context
        if not all([scheme_and_netloc, owner, repo]):
            get_logger().error("Unable to get canonical url parts since missing context (PR or explicit git url)")
            return ("", "")

        prefix = f"{scheme_and_netloc}/{owner}/{repo}/blob/{quote(desired_branch)}"
        suffix = ""  # github does not add a suffix
        return (prefix, suffix)

    def get_pr_url(self) -> str:
        return self.pr.html_url

    def set_pr(self, pr_url: str):
        repo, pr_num = self._parse_pr_url(pr_url)
        if (self.repo, self.pr_num) != (repo, pr_num):
            self._published_inline_comment_bodies = []
            self._inline_comment_store = None
            self._languages = None
        self.repo, self.pr_num = repo, pr_num
        self.pr = self._get_pr_retrying_transient_errors()
        # The commits loaded for the previous PR object do not describe this one.
        self.pr_commits = None

    def _get_incremental_commits(self):
        if not self.pr_commits:
            self.pr_commits = list(self.pr.get_commits())

        if (
            not self.pr_commits
            or len(self.pr_commits) != self.pr.commits
            or self.pr_commits[-1].sha != self.pr.head.sha
        ):
            get_logger().info(
                f"PR commit list inconsistent ({len(self.pr_commits)}/{self.pr.commits} commits, "
                f"last={self.pr_commits[-1].sha if self.pr_commits else 'none'}, head={self.pr.head.sha}); "
                "falling back to a full review"
            )
            self.incremental.is_incremental = False
            return

        self.previous_review = self.get_previous_review(full=True, incremental=True)
        if self.previous_review:
            self.incremental.commits_range = self.get_commit_range()
            if self.incremental.commits_range and self.incremental.last_seen_commit is None:
                # Every commit post-dates the review (e.g. the branch was fully rebased), so there
                # is no baseline commit to diff against. Fall back to a full review rather than
                # diffing against a None ref, which silently yields empty original content.
                get_logger().info(
                    "Incremental review cannot anchor a base commit (no commit predates the "
                    "previous review); falling back to a full review"
                )
                self.incremental.is_incremental = False
                return
            # Get all files changed during the commit range

            for commit in self.incremental.commits_range:
                raw_data = getattr(commit, "_rawData", None)
                parents = raw_data.get("parents") if isinstance(raw_data, dict) else None
                if parents is None:
                    parents = getattr(commit, "parents", None)
                is_merge_commit = parents is not None and len(parents) > 1
                if not is_merge_commit:
                    message = getattr(getattr(commit, "commit", None), "message", "")
                    is_merge_commit = message.startswith(f"Merge branch '{self._get_repo().default_branch}'")
                if is_merge_commit:
                    get_logger().info(f"Skipping merge commit {commit.commit.message}")
                    continue
                for file in commit.get_files(commit_files_per_page=300):
                    prev = getattr(file, "previous_filename", None)
                    if prev and prev not in self.unreviewed_rename_sources:
                        self.unreviewed_rename_sources.append(prev)
                    self.unreviewed_files_map[file.filename] = file
        else:
            get_logger().info("No previous review found, will review the entire PR")
            self.incremental.is_incremental = False

    @staticmethod
    def _commit_timeline_date(commit):
        """Prefer the committer date: rebasing rewrites content but preserves the author
        date, so anchoring on it classifies rewritten commits as already-reviewed."""
        committer_date = getattr(getattr(commit.commit, 'committer', None), 'date', None)
        return committer_date or commit.commit.author.date

    def get_commit_range(self):
        last_review_time = self.previous_review.created_at
        first_new_commit_index = None
        for index in range(len(self.pr_commits) - 1, -1, -1):
            if self._commit_timeline_date(self.pr_commits[index]) > last_review_time:
                self.incremental.first_new_commit = self.pr_commits[index]
                first_new_commit_index = index
            else:
                self.incremental.last_seen_commit = self.pr_commits[index]
                break
        return self.pr_commits[first_new_commit_index:] if first_new_commit_index is not None else []

    def get_pr_commits(self) -> list[PRCommit]:
        return [PRCommit(sha=commit.sha, message=commit.commit.message or "", url=commit.html_url or "",
                         parents=tuple(parent.sha for parent in commit.parents))
                for commit in self.pr.get_commits()]

    def is_base_branch_merge(self, sha: str, previous_head: str) -> bool:
        """Whether commit `sha` only merges the base branch into `previous_head`, as "Update branch" does.

        The commit must have exactly two parents: `previous_head` first, so nothing else was committed on top of
        it, then a commit on the base branch. The PR's commits were read with their parents when the PR loaded,
        so one of them costs no request, and neither does a second parent that is the PR's base commit. Any other
        commit is read from the repository, and any other second parent is compared with the base branch.
        """
        loaded = [*(getattr(self, "pr_commits", None) or []), getattr(self, "last_commit_id", None)]
        commit = next((commit for commit in loaded if getattr(commit, "sha", None) == sha), None)
        if commit is None:
            commit = self._get_repo().get_commit(sha)
        parents = [parent.sha for parent in commit.parents]
        if len(parents) != 2 or parents[0] != previous_head:
            return False
        if parents[1] == self.pr.base.sha:
            return True
        # "ahead" or "identical": the second parent is an ancestor of the base branch's head, or that head.
        return self._get_repo().compare(parents[1], self.pr.base.ref).status in ("ahead", "identical")

    def set_commit_review_scope(self, commit: PRCommit, incremental: IncrementalPR) -> str | None:
        self.incremental = incremental
        self.unreviewed_rename_sources = []
        self.diff_files = None
        if context.exists():
            context.pop("diff_files", None)
        self.unreviewed_files_map = {}
        loaded = vars(self).setdefault("_loaded_commits", {})
        if commit.sha not in loaded:
            gh_commit = self._get_repo().get_commit(commit.sha, commit_files_per_page=300)
            loaded[commit.sha] = gh_commit, list(gh_commit.files) if len(gh_commit.parents) == 1 else []
        gh_commit, files = loaded[commit.sha]
        parents = gh_commit.parents
        if len(parents) != 1:
            get_logger().info(f"Skipping commit {commit.sha} with {len(parents)} parents in per commit review")
            return None

        incremental.first_new_commit = gh_commit
        incremental.last_seen_commit = parents[0]
        incremental.head_sha = commit.sha
        self._pr_head_commit = getattr(self, "_pr_head_commit", None) or getattr(self, "last_commit_id", None)
        self.last_commit_id = gh_commit
        self.unreviewed_files_map = {file.filename: file for file in files}
        if not files:
            return None
        return commit_patch_fingerprint(
            (f"{file.previous_filename or ''}\0{file.filename}", file.patch if file.patch is not None else file.sha)
            for file in files)

    def get_previous_review(self, *, full: bool, incremental: bool):
        if not (full or incremental):
            raise ValueError("At least one of full or incremental must be True")
        if not getattr(self, "comments", None):
            self.comments = list(self.pr.get_issue_comments())
        identifiers = get_pr_review_comment_identifiers(full=full, incremental=incremental)
        for index in range(len(self.comments) - 1, -1, -1):
            comment = self.comments[index]
            if not comment_matches_any_identity(comment.body, identifiers):
                continue
            try:
                if self.is_comment_authored_by_pr_agent(comment):
                    return comment
            except RuntimeError:
                get_logger().debug("Could not verify the author of a GitHub review anchor")
        return None

    @staticmethod
    def _file_collection_marker(pr) -> tuple[str, str, str, int]:
        head = getattr(pr, "head", None)
        base = getattr(pr, "base", None)
        revision = (getattr(head, "sha", None), getattr(base, "sha", None), getattr(base, "ref", None))
        count = getattr(pr, "changed_files", None)
        if (not all(isinstance(value, str) and value for value in revision)
                or isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise IncompletePullRequestFilesError("GitHub returned invalid pull-request revision metadata")
        return (*revision, count)

    def _get_complete_files(self):
        if context.exists():
            context_files = context.get("git_files", None)
            if context_files is not None:
                return context_files

        git_files = getattr(self, "git_files", None)
        if git_files is not None:
            return git_files

        original_marker = None
        for attempt in range(2):
            try:
                if original_marker is None:
                    original_marker = self._file_collection_marker(self.pr)
                git_files = list(self.pr.get_files())  # 'list' to handle pagination
                fresh_marker = self._file_collection_marker(self._get_pr())
                if fresh_marker != original_marker:
                    raise IncompletePullRequestFilesError(
                        "GitHub pull-request revision changed while collecting files"
                    )
                changed_files = original_marker[3]
                if len(git_files) != changed_files:
                    raise IncompletePullRequestFilesError(
                        f"GitHub returned {len(git_files)} pull-request files but reported {changed_files}"
                    )
                break
            except IncompletePullRequestFilesError:
                raise
            except RateLimitExceededException:
                raise
            except GithubException as e:
                if (_is_github_rate_limit_error(e) or _is_permanent_github_error(e)
                        or attempt == 1):
                    raise
            except RequestException:
                if attempt == 1:
                    raise

        self.git_files = git_files
        if context.exists():
            context["git_files"] = git_files
        return git_files

    def get_files(self):
        if self.incremental.is_incremental and self.unreviewed_files_map:
            return list(self.unreviewed_files_map.values())
        return self._get_complete_files()

    def get_pr_file_paths(self):
        """Return the complete PR file set regardless of incremental review state.

        get_files() returns only the unreviewed subset once an incremental review
        is active, so per-directory settings would change between commands based on
        which files the review already covered. Discovery instead walks the full PR
        file set, preserving rename metadata (previous_filename so both sides of a
        move apply). Reuses the same context["git_files"] cache as get_files() and
        never falls back to the incremental-aware listing.
        """
        return self._get_complete_files()

    def get_verdict_diff_files(self) -> list:
        return list(self._get_complete_files())

    def get_num_of_files(self):
        if hasattr(self.git_files, "totalCount"):
            return self.git_files.totalCount
        else:
            try:
                return len(self.git_files)
            except TypeError:
                return -1

    def get_diff_files(self) -> list[FilePatchInfo]:
        """
        Retrieves the list of files that have been modified, added, deleted, or renamed in a pull request in GitHub,
        along with their content and patch information.

        Returns:
            diff_files (List[FilePatchInfo]): List of FilePatchInfo objects representing the modified, added, deleted,
            or renamed files in the merge request.
        """
        # the retry settings are read at call time rather than in a decorator, so that importing this module
        # does not require a [github] settings section (issue #2427)
        tries = get_settings().get("GITHUB.RATELIMIT_RETRIES", 5)
        invalid_tries = isinstance(tries, bool) or (isinstance(tries, float) and not tries.is_integer())
        if not invalid_tries and not isinstance(tries, (int, float)):
            try:
                tries = int(tries)
            except (TypeError, ValueError, OverflowError):
                invalid_tries = True
        if invalid_tries:
            get_logger().warning("Invalid GITHUB.RATELIMIT_RETRIES; using default 5 attempts.")
            tries = 5
        if tries == 0:
            return None

        delay = 2

        def log_before_retry(retry_state):
            get_logger().warning(f"{retry_state.outcome.exception()}, retrying in {delay} seconds...")

        def sleep_with_backoff(seconds):
            nonlocal delay
            time.sleep(seconds)
            # Preserve cumulative jitter, drawn after each sleep even if the next attempt succeeds.
            delay = delay * 2 + random.uniform(1, 3)

        for attempt in Retrying(
            retry=retry_if_exception_type(RateLimitExceeded),
            stop=stop_after_attempt(tries) if tries > 0 else stop_never,
            wait=lambda _retry_state: delay,
            before_sleep=log_before_retry,
            sleep=sleep_with_backoff,
            reraise=True,
        ):
            try:
                return self._get_diff_files()
            except RateLimitExceeded:
                # Keep unrelated exceptions (including Tenacity's TryAgain) outside the retry controller.
                with attempt:
                    raise

    def _get_diff_files(self) -> list[FilePatchInfo]:
        try:
            try:
                diff_files = context.get("diff_files", None)
                if diff_files:
                    self.filtered_diff_file_names = context.get("filtered_diff_file_names", [])
                    return diff_files
            except ContextDoesNotExistError:
                # Skip the per-request cache outside a request cycle; fall through and compute the files.
                pass

            if self.diff_files is not None:
                return self.diff_files

            # filter files using [ignore] patterns
            files_original = self.get_files()
            files = filter_ignored(files_original)
            if files_original != files:
                try:
                    names_original = [file.filename for file in files_original]
                    names_new = [file.filename for file in files]
                    get_logger().info("Filtered out [ignore] files for pull request:", extra=
                    {"files": names_original,
                     "filtered_files": names_new})
                except AttributeError:
                    # Keep logging best-effort: a diff entry without a filename must not stop diff collection.
                    pass

            diff_files = []
            invalid_files_names = []
            is_close_to_rate_limit = False

            # Resolve the merge base only when pre-change content is needed.
            merge_base_commit = None
            if not self.incremental.is_incremental:
                # Read the contents below in a few batched requests; this also resolves the merge base they need.
                merge_base_commit = self._prefetch_diff_file_contents(files)

            counter_valid = 0
            for file in files:
                if not is_valid_file(file.filename):
                    invalid_files_names.append(file.filename)
                    continue

                patch = file.patch
                incremental_active = bool(self.incremental.is_incremental and self.unreviewed_files_map)
                reconstruct_patch = incremental_active or not patch
                content_fetch_failed = False
                # Allow files changed since the last review to be absent at that older snapshot.
                read_options = (
                    {"required": True, "missing_is_error": not incremental_active} if reconstruct_patch else {}
                )
                is_renamed = file.status == "renamed" and getattr(file, "previous_filename", None)
                old_filename = file.previous_filename if is_renamed else None
                if is_close_to_rate_limit:
                    new_file_content_str = ""
                    original_file_content_str = ""
                else:
                    # allow only a limited number of files to be fully loaded. We can manage the rest with diffs only
                    counter_valid += 1
                    avoid_load = False
                    if counter_valid >= MAX_FILES_ALLOWED_FULL and patch and not self.incremental.is_incremental:
                        avoid_load = True
                        if counter_valid == MAX_FILES_ALLOWED_FULL:
                            get_logger().info("Too many files in PR, will avoid loading full content for rest of files")

                    pr_level_status = not (self.incremental.is_incremental and self.unreviewed_files_map)
                    if avoid_load or (pr_level_status and file.status == "removed"):
                        new_file_content_str = ""
                    else:
                        # communication with GitHub
                        new_file_content_str = self._get_pr_file_content(
                            file, getattr(self.incremental, "head_sha", None) or self.pr.head.sha, **read_options)

                    if self.incremental.is_incremental and self.unreviewed_files_map:
                        original_file_content_str = self._get_pr_file_content(
                            file, self.incremental.last_seen_commit_sha, path=old_filename, **read_options)
                    elif avoid_load or file.status == "added":
                        original_file_content_str = ""
                    else:
                        if merge_base_commit is None:
                            merge_base_commit = self._get_merge_base_commit()
                        original_file_content_str = self._get_pr_file_content(
                            file, merge_base_commit.sha, path=old_filename, **read_options)

                if reconstruct_patch:
                    if original_file_content_str is None or new_file_content_str is None:
                        original_file_content_str = new_file_content_str = patch = ""
                        content_fetch_failed = True
                        get_logger().warning(
                            f"Cannot reconstruct GitHub patch for {file.filename}: content read failed")
                    else:
                        patch = load_large_diff(file.filename, new_file_content_str, original_file_content_str)

                if file.status == 'added':
                    edit_type = EDIT_TYPE.ADDED
                elif file.status == 'removed':
                    edit_type = EDIT_TYPE.DELETED
                elif file.status == 'renamed':
                    edit_type = EDIT_TYPE.RENAMED
                elif file.status == 'modified':
                    edit_type = EDIT_TYPE.MODIFIED
                else:
                    get_logger().error(f"Unknown edit type: {file.status}")
                    edit_type = EDIT_TYPE.UNKNOWN

                # count number of lines added and removed
                if hasattr(file, 'additions') and hasattr(file, 'deletions'):
                    num_plus_lines = file.additions
                    num_minus_lines = file.deletions
                else:
                    num_plus_lines, num_minus_lines = count_patch_lines(patch)

                file_patch_canonical_structure = FilePatchInfo(original_file_content_str, new_file_content_str, patch,
                                                               file.filename, edit_type=edit_type,
                                                               old_filename=old_filename,
                                                               num_plus_lines=num_plus_lines,
                                                               num_minus_lines=num_minus_lines,
                                                               content_fetch_failed=content_fetch_failed,)
                diff_files.append(file_patch_canonical_structure)
            if invalid_files_names:
                get_logger().info(f"Filtered out files with invalid extensions: {invalid_files_names}")

            self.filtered_diff_file_names = invalid_files_names
            self.diff_files = diff_files
            try:
                context["diff_files"] = diff_files
                context["filtered_diff_file_names"] = invalid_files_names
            except ContextDoesNotExistError:
                # Skip caching outside a request cycle; the value is already on self.
                pass

            return diff_files

        except (IncompletePullRequestFilesError, RateLimitExceeded):
            raise
        except (GithubException, RequestException) as e:
            get_logger().error(f"Failing to get diff files: {e}",
                               artifact={"traceback": traceback.format_exc()})
            if isinstance(e, GithubException) and _is_permanent_github_error(e):
                # Skip outer retries for permanent client errors.
                raise
            raise RateLimitExceeded("Retryable GitHub API failure while collecting diff files.") from e
        except Exception as e:
            # Preserve traceback logging while avoiding retries for programming errors.
            get_logger().error(f"Failing to get diff files: {e}",
                               artifact={"traceback": traceback.format_exc()})
            raise

    def _get_merge_base_commit(self):
        """Resolve the PR's merge base, falling back to its base commit when it cannot be resolved.

        Diffing against the merge base keeps a target branch that advanced after the PR was opened out of the diff.
        """
        try:
            merge_base_commit = self.repo_obj.compare(self.pr.base.sha, self.pr.head.sha).merge_base_commit
        except (GithubException, RequestException) as e:
            get_logger().error(f"Failed to get merge base commit: {e}")
            return self.pr.base
        if merge_base_commit.sha != self.pr.base.sha:
            get_logger().info(f"Using merge base commit {merge_base_commit.sha} instead of base commit ")
        return merge_base_commit

    def _prefetch_diff_file_contents(self, files):
        """Warm the content cache with the reads `_get_diff_files` makes for a full (non-incremental) diff.

        Mirror the loop: read the head content unless the file was removed and the merge-base content (under
        the previous name for a rename) unless it was added, and skip the valid files that carry a patch from
        the MAX_FILES_ALLOWED_FULL-th on. Return the merge base resolved on the way, so the caller resolves it
        only once.
        """
        merge_base_commit = None
        reads = []
        counter_valid = 0
        for file in files:
            if not is_valid_file(file.filename):
                continue
            counter_valid += 1
            if counter_valid >= MAX_FILES_ALLOWED_FULL and file.patch:
                continue
            if file.status != "removed":
                reads.append((self.pr.head.sha, file.filename))
            if file.status != "added":
                if merge_base_commit is None:
                    merge_base_commit = self._get_merge_base_commit()
                old_filename = getattr(file, "previous_filename", None) if file.status == "renamed" else None
                reads.append((merge_base_commit.sha, old_filename or file.filename))
        self._prefetch_revision_contents(reads)
        return merge_base_commit

    def _prefetch_revision_contents(self, reads: list[tuple[str, str]]) -> None:
        """Cache file contents for (sha, path) reads with batched GraphQL requests instead of one REST call each.

        Cache a blob only when it is complete UTF-8 text that the REST read returns unchanged, an empty file
        included. Leave every other blob to the REST read in `_get_pr_file_content`: a missing, binary or
        truncated one, text GitHub re-encoded or altered, and a symlink, which REST follows.
        """
        if len(reads) < _GRAPHQL_MIN_BLOBS:
            return
        cache = getattr(self, "_revision_file_contents", None)
        if cache is None:
            cache = self._revision_file_contents = {}
        wanted = [read for read in dict.fromkeys(reads) if (self.repo, *read) not in cache]
        if len(wanted) < _GRAPHQL_MIN_BLOBS:
            return
        owner, name = self.repo.split("/", 1)
        file_fields = "{ mode object { ... on Blob { oid isBinary isTruncated text } } }"
        for start in range(0, len(wanted), _GRAPHQL_BLOB_BATCH):
            batch = wanted[start:start + _GRAPHQL_BLOB_BATCH]
            variables = {"owner": owner, "name": name}
            for i, (sha, path) in enumerate(batch):
                variables[f"oid{i}"] = sha
                variables[f"path{i}"] = path
            declarations = "".join(f", $oid{i}: GitObjectID!, $path{i}: String!" for i in range(len(batch)))
            entries = " ".join(
                f"entry{i}: object(oid: $oid{i}) {{ ... on Commit {{ file(path: $path{i}) {file_fields} }} }}"
                for i in range(len(batch))
            )
            query = (f"query($owner: String!, $name: String!{declarations}) "
                     f"{{ repository(owner: $owner, name: $name) {{ {entries} }} }}")
            try:
                status, _, body = self._post_graphql(query, variables)
                response = json.loads(body) if status == 200 else None
                del body
            except (GithubException, RequestException, ValueError) as e:
                # Not `{e}`: a GithubException carries the whole response, which can hold blob contents.
                get_logger().info(
                    f"Batched content read failed, reading files one by one: {type(e).__name__}, "
                    f"status={getattr(e, 'status', None)}"
                )
                return
            error_types = _graphql_error_types(response)
            # A path that does not exist at its commit comes back as NOT_FOUND next to the entries that were found.
            if status != 200 or any(error_type != "NOT_FOUND" for error_type in error_types):
                get_logger().info(
                    f"Batched content read failed, reading files one by one: status={status}, "
                    f"errors={sorted({str(error_type) for error_type in error_types})}"
                )
                return
            data = response.get("data") if isinstance(response, dict) else None
            repository = data.get("repository") if isinstance(data, dict) else None
            if not isinstance(repository, dict):
                get_logger().info("Batched content read returned no repository, reading files one by one")
                return
            for i, (sha, path) in enumerate(batch):
                commit = repository.get(f"entry{i}")
                entry = commit.get("file") if isinstance(commit, dict) else None
                if not isinstance(entry, dict):
                    continue
                blob, mode = entry.get("object"), entry.get("mode")
                if not isinstance(blob, dict) or not isinstance(mode, int) or mode == _SYMLINK_MODE:
                    continue  # not a blob, or a symlink, which the REST read follows
                if blob.get("isBinary") or blob.get("isTruncated"):
                    continue
                text = blob.get("text")
                if not isinstance(text, str):
                    continue
                try:
                    data = text.encode("utf-8")
                except UnicodeEncodeError:
                    continue  # a lone surrogate cannot come from a file's bytes
                # The blob id hashes the stored bytes, so text GitHub re-encoded or repaired does not match it.
                if hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest() == blob.get("oid"):
                    cache[(self.repo, sha, path)] = text

    def publish_description(self, pr_title: str, pr_body: str):
        # GitHub refuses a body over 65,536 characters (HTTP 422), the limit its comments have too, and the
        # file walkthrough of a large PR can pass it.
        # It similarly rejects a title over 256 characters. An overlong AI title
        # would fail the whole publish, including a body that already fits.
        pr_body = self.limit_description_characters(neutralize_github_mentions(pr_body), self.max_comment_chars)
        if pr_title is not None:
            pr_title = self.limit_title_characters(neutralize_github_mentions(pr_title), MAX_PR_TITLE_GITHUB_LENGTH)
        if pr_title is None:
            self.pr.edit(body=pr_body)
        else:
            self.pr.edit(title=pr_title, body=pr_body)

    def get_latest_commit_url(self) -> str:
        return self.last_commit_id.html_url

    def get_pr_head_sha(self) -> str:
        head = getattr(self.pr, "head", None)
        head_sha = getattr(head, "sha", None)
        return head_sha if isinstance(head_sha, str) else ""

    def is_pr_head_current(self, head_sha: str) -> bool | None:
        """Re-read the pull request and compare its live head with ``head_sha``.

        Mirrors the check ``auto_approve`` makes before approving: the live PR is
        fetched again, so a push that landed after the review started is detected.
        A retarget also counts as moved, since it changes the reviewed diff without
        moving the head. An unreadable live PR returns None, so the caller keeps
        the current behaviour instead of dropping a review on a transient error.
        """
        if not head_sha:
            return None
        try:
            current_pr = self._get_pr()
        except Exception as e:
            get_logger().warning(f"Cannot verify GitHub PR head before publishing review, error: {e}")
            return None
        current_head_sha = policy_value(current_pr, "head", "sha")
        if not isinstance(current_head_sha, str) or not current_head_sha:
            return None
        if current_head_sha != head_sha:
            return False
        reviewed_head_sha, reviewed_base_sha = (self._pr_revision_loaded or (None, None))[:2]
        if reviewed_base_sha and policy_value(current_pr, "base", "sha") != reviewed_base_sha:
            return False
        return True

    def get_pr_identity(self) -> dict:
        return {
            "url": self.get_pr_url() or "",
            "provider": "github",
            "repo": self.repo or "",
            "number": self.pr_num if self.pr_num is not None else "",
            "head_sha": self.get_pr_head_sha(),
        }

    def get_comment_url(self, comment) -> str:
        return comment.html_url

    def publish_persistent_comment(self, pr_comment: str,
                                   initial_header: str,
                                   update_header: bool = True,
                                   name='review',
                                   final_update_message=True,
                                   as_thread: bool = False,
                                   identity_marker: str | None = None,
                                   legacy_initial_header: str | None = None,
                                   require_agent_authorship: bool = False):
        if get_settings().github.publish_as_check_run:
            if self._publish_check_run(pr_comment, name):
                return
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

    def supports_review_comment_identity(self) -> bool:
        return True

    def supports_review_finding_state(self) -> bool:
        deployment_type = self._deployment_type()
        # User deployments resolve the authenticated account through the API.
        # App deployments resolve their own `<slug>[bot]` login through the app JWT.
        if deployment_type == "user":
            return True
        if deployment_type == "app":
            return bool(self._agent_login())
        return False

    def _deployment_type(self) -> str:
        deployment_type = getattr(self, "deployment_type", None)
        if deployment_type is None:
            deployment_type = get_settings().get("GITHUB.DEPLOYMENT_TYPE", "user")
        return deployment_type

    def _resolve_app_login(self) -> str:
        """Return the app's own `<slug>[bot]` login, or "" when it cannot be resolved.

        An app authenticates the API with an installation token, which cannot call
        `GET /user`. The app's slug comes from the app JWT instead, so the identity does
        not depend on PR-Agent having already commented on the pull request.
        """
        cached = getattr(self, "_app_login", None)
        if isinstance(cached, str) and cached:
            return cached
        try:
            integration = GithubIntegration(
                auth=Auth.AppAuth(
                    app_id=str(get_settings().github.app_id),
                    private_key=get_settings().github.private_key,
                ),
                base_url=self.base_url,
            )
            slug = (getattr(integration.get_app(), "slug", "") or "").strip()
            if slug:
                # Only a success is cached. Caching the failure too would let one timed-out
                # `GET /app` demote every later command in the same request, which is the
                # behaviour this change exists to remove.
                self._app_login = f"{slug}[bot]"
                return self._app_login
        except (GithubException, RequestException, PyJWTError, AssertionError, AttributeError, KeyError) as e:
            # Keep PyJWTError: a malformed configured private key fails while signing the app JWT,
            # not at the API call, and must leave the login unresolved rather than end the run.
            # AssertionError: Auth.AppAuth validates app_id and private_key with bare asserts, so
            # an empty or missing setting fails at construction, before any of the above can apply.
            get_logger().warning(f"Could not resolve the GitHub App login: {e}")
        return ""

    def _resolve_user_login(self) -> str:
        """Return the authenticated login, falling back to the Actions bot identity.

        The workflow token cannot call `GET /user`, but every comment it posts is authored by
        `github-actions[bot]`.

        This fallback is a deliberate widening, and the one place where the identity is assumed
        rather than read: inside a GitHub Actions run the workflow token is the only credential
        PR-Agent has, so a comment marked as PR-Agent's and authored by `github-actions[bot]`
        will be edited. Anything else in the same workflow that posts under the workflow token -
        another action, another step - shares that identity. The exposure is bounded by the
        identity marker (the comment must already carry PR-Agent's own marker) and by the fact
        that GitHub reserves the `[bot]` suffix, so no human account can hold this login. It
        applies only when `GITHUB_ACTIONS=true` and `GET /user` failed; a deployment that can
        resolve its real login never reaches it.

        When `github.agent_login` is set (host-only), it is used instead of that fallback, so a
        workflow that posts with a GitHub App installation token can name the app's
        `<app-slug>[bot]` login.
        """
        try:
            login = "" if getattr(self, "_user_login_denied", False) else self.get_user_id()
        except (GithubException, RequestException) as e:
            get_logger().warning(f"Could not resolve the GitHub user login: {e}")
            login = ""
            # Remember a refused `GET /user` so later checks skip it; retry other failures.
            # PyGithub raises it from the lazy payload read in `get_user_id`.
            if isinstance(e, GithubException) and _is_permanent_github_error(e):
                self._user_login_denied = True
        if isinstance(login, str) and login.strip():
            return login.strip()
        # A GitHub App installation token cannot call `GET /user` either, but it posts as
        # `<app-slug>[bot]`, not `github-actions[bot]`. The operator names that login here;
        # the setting is host-only because it decides which comments PR-Agent may edit.
        configured = get_settings().get("GITHUB.AGENT_LOGIN", "")
        if isinstance(configured, str) and configured.strip():
            return configured.strip()
        if os.getenv("GITHUB_ACTIONS", "").strip().lower() == "true":
            return "github-actions[bot]"
        return ""

    def _agent_login(self) -> str:
        """Login PR-Agent posts as, or "" when this deployment cannot establish one."""
        cached = getattr(self, "github_user_id", None)
        if isinstance(cached, str) and cached.strip():
            return cached.strip()
        if self._deployment_type() == "app":
            return self._resolve_app_login()
        return self._resolve_user_login()

    def is_comment_authored_by_pr_agent(self, comment) -> bool:
        if isinstance(comment, dict):
            author = comment.get("user") or comment.get("author")
        else:
            author = getattr(comment, "user", None) or getattr(comment, "author", None)
        if isinstance(author, dict):
            login = author.get("login")
        else:
            login = getattr(author, "login", None)
        if not isinstance(login, str) or not login.strip():
            raise RuntimeError("GitHub comment author cannot be verified")

        if self._deployment_type() not in {"user", "app"}:
            raise RuntimeError("Unsupported GitHub deployment identity")

        agent_login = self._agent_login()
        if not agent_login:
            raise RuntimeError("GitHub identity cannot be verified")
        return login.casefold() == agent_login.casefold()

    @staticmethod
    def _check_run_name(name: str) -> str:
        return f"PR Agent - {name.capitalize()}"

    def _publish_check_run(self, text: str, name: str) -> bool:
        check_run_name = self._check_run_name(name)
        summary = text.split("\n\n")[0] if "\n\n" in text else text[:200]
        summary = summary.strip(" #")
        # GitHub Checks API limits: text 65535 chars, summary 65535 chars
        max_text = 65535
        if len(text) > max_text:
            text = text[:max_text]
        body = {
            "status": "completed",
            "conclusion": "neutral",
            "output": {
                "title": check_run_name,
                "summary": summary[:300],
                "text": text,
            },
        }
        if self._upsert_check_run(name, body):
            self._check_runs_in_progress.discard(name)
            self._check_run_base_summaries.pop(name, None)
            self._check_runs_progress_blocked.discard(name)
            return True
        return False

    def publish_merge_recommendation_status(self, recommendation: str) -> bool:
        """Publish the computed verdict as the review check's conclusion."""
        conclusions = {
            "no_concerns_found": "success",
            "needs_review": "neutral",
            "changes_required": "failure",
        }
        conclusion = conclusions.get(recommendation)
        if conclusion is None:
            get_logger().warning(f"Cannot publish an unknown merge recommendation: {recommendation!r}")
            return False

        name = "review"
        body = {
            "status": "completed",
            "conclusion": conclusion,
            "output": {
                "title": self._check_run_name(name),
                "summary": f"Computed merge recommendation: {recommendation}",
            },
        }
        if self._upsert_check_run(name, body, update_body={"status": "completed", "conclusion": conclusion}):
            self._check_runs_in_progress.discard(name)
            self._check_run_base_summaries.pop(name, None)
            self._check_runs_progress_blocked.discard(name)
            return True
        return False

    def start_check_run(self, name: str, summary: str) -> bool:
        """Open the command's check run as in_progress before it has any output to publish.

        Automatic commands publish no progress comment, so this is the first sign that the
        pull request was picked up. `_publish_check_run` completes the same run in place.
        """
        body = {
            "status": "in_progress",
            "output": {"title": self._check_run_name(name), "summary": summary[:300]},
        }
        if self._upsert_check_run(name, body):
            self._check_runs_in_progress.add(name)
            self._check_run_base_summaries[name] = summary
            # A reopened run starts fresh: a progress write that failed for the previous
            # run of this name must not block the new one.
            self._check_runs_progress_blocked.discard(name)
            return True
        return False

    def update_check_run_progress(self, line: str) -> bool:
        """Append a progress line to every in-progress check run's output summary.

        The run keeps its ``in_progress`` status; GitHub allows repeated output PATCHes.
        Returns True when at least one run was updated. With no run in progress (manual
        commands, or check runs disabled) this is a no-op returning False.
        """
        updated = False
        for name in list(self._check_runs_in_progress - self._check_runs_progress_blocked):
            base = self._check_run_base_summaries.get(name, "")
            summary = f"{base} {line}".strip() if line else base
            body = {"output": {"title": self._check_run_name(name), "summary": summary[:300]}}
            run_id = self._check_run_ids[name]
            try:
                # PATCH only: the create fallback in _upsert_check_run would open a second run
                # and leave this one in_progress forever.
                self.pr._requester.requestJsonAndCheck(
                    "PATCH", f"{self.base_url}/repos/{self.repo}/check-runs/{run_id}", input=body)
                updated = True
            except (GithubException, RequestException) as e:
                get_logger().warning(f"Failed to update check run {run_id} progress, error: {e}")
                # Stop retrying a run whose progress write keeps failing, but keep it in
                # _check_runs_in_progress: finish_check_run completes runs by that
                # membership, so a failed progress write must not strand the run.
                self._check_runs_progress_blocked.add(name)
        return updated

    def finish_check_run(self, name: str, conclusion: str, summary: str) -> bool:
        """Complete a check run opened by `start_check_run` that no command completed.

        A no-op when the command already published its output to the run, so its conclusion
        and text are kept. Otherwise the run would stay in_progress on the commit forever.
        """
        if name not in self._check_runs_in_progress:
            return False
        body = {
            "status": "completed",
            "conclusion": conclusion,
            "output": {"title": self._check_run_name(name), "summary": summary[:300]},
        }
        if self._upsert_check_run(name, body):
            self._check_runs_in_progress.discard(name)
            self._check_run_base_summaries.pop(name, None)
            self._check_runs_progress_blocked.discard(name)
            return True
        return False

    def _upsert_check_run(self, name: str, body: dict, update_body: dict | None = None) -> bool:
        """Update the `PR Agent - {Name}` check run on the head commit, creating it if absent."""
        if not getattr(self, 'last_commit_id', None):
            get_logger().error("Cannot publish check run without a commit SHA")
            return False
        check_run_name = self._check_run_name(name)
        create_body = {"name": check_run_name, "head_sha": self.last_commit_id.sha, **body}
        run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
        if run_id:
            # Stamp the workflow run id so `_is_current_action_run` recognises
            # this as the running Action's own check run: its app is
            # `github-actions`, shared with every other workflow, so the app
            # alone cannot identify it.
            create_body.setdefault("external_id", run_id)
        update_body = body if update_body is None else update_body
        existing_id = self._check_run_ids.get(name)
        if not existing_id:
            existing_id = self._find_existing_check_run(check_run_name, self.last_commit_id.sha)
        if existing_id:
            try:
                self.pr._requester.requestJsonAndCheck(
                    "PATCH",
                    f"{self.base_url}/repos/{self.repo}/check-runs/{existing_id}",
                    input=update_body,
                )
                self._check_run_ids[name] = existing_id
                return True
            except (GithubException, RequestException) as e:
                get_logger().warning(f"Failed to update check run {existing_id}, creating new one, error: {e}")
        try:
            headers, data = self.pr._requester.requestJsonAndCheck(
                "POST",
                f"{self.base_url}/repos/{self.repo}/check-runs",
                input=create_body,
            )
            self._check_run_ids[name] = data["id"]
            return True
        except (GithubException, RequestException, KeyError, TypeError) as e:
            # TypeError: PyGithub decodes an empty response body to None, so subscripting the
            # created check run is a body problem rather than a failed request.
            get_logger().warning(f"Failed to create check run, error: {e}")
            return False

    def _find_existing_check_run(self, check_run_name: str, head_sha: str) -> int | None:
        pr = getattr(self, 'pr', None)
        if not pr:
            return None
        url = f"{self.base_url}/repos/{self.repo}/commits/{head_sha}/check-runs"
        parameters = {"check_name": check_run_name}
        while url:
            try:
                headers, data = pr._requester.requestJsonAndCheck("GET", url, parameters=parameters)
            except (GithubException, RequestException) as e:
                get_logger().warning(f"Failed to look up existing check runs, error: {e}")
                return None
            try:
                for run in data.get("check_runs", []):
                    if run.get("name") == check_run_name:
                        return run["id"]
            except (KeyError, TypeError, AttributeError) as e:
                get_logger().warning(f"Failed to read the check runs payload, error: {e}")
                return None
            url = _next_page_url(headers)
            parameters = None  # Use the filter embedded in the next-page URL.
        return None

    def publish_comment(self, pr_comment: str, is_temporary: bool = False):
        if not self.pr and not self.issue_main:
            get_logger().error("Cannot publish a comment if missing PR/Issue context")
            return None

        if is_temporary and not get_settings().config.publish_output_progress:
            get_logger().debug(f"Skipping publish_comment for temporary comment: {pr_comment}")
            return None
        pr_comment = self._publishable_comment(pr_comment)

        # In case this is an issue, can publish the comment on the issue.
        if self.issue_main:
            return self.issue_main.create_comment(pr_comment)

        response = self.pr.create_issue_comment(pr_comment)
        if hasattr(response, "user") and hasattr(response.user, "login"):
            self.github_user_id = response.user.login
        response.is_temporary = is_temporary
        if not hasattr(self.pr, 'comments_list'):
            self.pr.comments_list = []
        self.pr.comments_list.append(response)
        return response

    def publish_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                               original_suggestion=None):
        body = self.limit_output_characters(body, self.max_comment_chars)
        comment = self.create_inline_comment(body, relevant_file, relevant_line_in_file)
        if comment.get("subject_type") == "file":
            # File-level comments use the single review-comment endpoint. The
            # create_review endpoint does not accept subject_type in its payload.
            self.pr.create_review_comment(
                self._publishable_inline_body(comment["body"]), self.last_commit_id, comment["path"],
                subject_type="file",
            )
            return
        self.publish_inline_comments([comment])


    def create_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                              absolute_position: int = None):
        body = self.limit_output_characters(body, self.max_comment_chars)
        path = relevant_file.strip().strip('`').strip()
        position, absolute_position = find_line_number_of_relevant_line_in_file(self.diff_files,
                                                                                path,
                                                                                relevant_line_in_file,
                                                                                absolute_position)
        if position == -1:
            get_logger().info(f"Could not find position for {relevant_file} {relevant_line_in_file}")
            # Preserve the finding as a file-level review comment when no line can be anchored.
            return dict(body=body, path=path, subject_type="file")
        return dict(body=body, path=path, position=position)

    def publish_inline_comments(self, comments: list[dict], disable_fallback: bool = False):
        store = None
        pending_fingerprints = []
        fallback_fingerprints = {}
        dedup_body_fp_key = "_dedup_body_fp"
        dedup_code_fp_key = "_dedup_code_fp"
        dedup_marked_key = "_dedup_already_marked"
        dedup_key_issue_key = "_dedup_key_issue"
        internal_dedup_keys = (
            dedup_body_fp_key,
            dedup_code_fp_key,
            dedup_marked_key,
            dedup_key_issue_key,
        )
        if get_settings().get("config.persistent_inline_comments", False):
            store = get_inline_comment_store(self)
            local_seen = set()
            deduped = []
            skipped = 0
            for comment in comments:
                if not comment:
                    deduped.append(comment)
                    continue
                path = comment.get("path", "")
                body = comment.get("body", "")
                is_key_issue = bool(comment.get(dedup_key_issue_key))
                already_marked = bool(comment.get(dedup_marked_key))
                marked = {key: value for key, value in comment.items() if key not in internal_dedup_keys}
                if is_key_issue:
                    deduped.append(marked)
                    fallback_fingerprints[id(marked)] = None
                    continue
                if already_marked:
                    body_fp = comment.get(dedup_body_fp_key)
                    code_fp = comment.get(dedup_code_fp_key)
                else:
                    # GitHub committable comments are anchored by diff position, which
                    # shifts as the PR gains commits; anchor the fingerprint on the file
                    # path and comment content instead so it stays stable across runs.
                    body_fp = comment.get(dedup_body_fp_key) or body_fingerprint(path, None, body)
                    code_fp = comment.get(dedup_code_fp_key) or code_fingerprint(path, None, body)
                recorded_fps = [fp for fp in (body_fp, code_fp) if fp]
                # A fallback re-publish (disable_fallback=True) is for a comment
                # that has not been posted yet, so do not filter it; only the
                # top-level call drops duplicates. The fallback still gets marked
                # and recorded below so it dedups on later runs.
                if not disable_fallback and any(
                    store.seen(fp) or fp in local_seen for fp in recorded_fps
                ):
                    skipped += 1
                    continue
                if not already_marked:
                    marked["body"] = body_with_markers(
                        body, body_fp, code_fp, getattr(self, "max_comment_chars", None)
                    )
                deduped.append(marked)
                fallback_fingerprints[id(marked)] = (body_fp, code_fp)
                local_seen.update(recorded_fps)
                pending_fingerprints.extend(recorded_fps)
            if skipped and not any(deduped):
                get_logger().info(
                    f"Persistent inline comments: all {skipped} suggestion(s) "
                    f"already posted; nothing to publish")
                return True
            comments = deduped
        else:
            comments = [
                {key: value for key, value in comment.items() if key not in internal_dedup_keys}
                if comment else comment
                for comment in comments
            ]
        # in place, fallback_fingerprints is keyed by id() of these dicts
        for comment in comments:
            if comment and "body" in comment:
                comment["body"] = self._publishable_inline_body(comment["body"])
        try:
            # publish all comments in a single message
            self.pr.create_review(commit=self.last_commit_id, event="COMMENT", comments=comments)
            self._remember_published_inline_comment_bodies(comments)
            # The whole batch posted; record its fingerprints so the rest of this
            # run dedups against them. Cross-run dedup relies on the markers in the
            # posted bodies, so comments the fallback below drops stay unrecorded
            # and can be retried on a later run.
            if store is not None:
                for fp in pending_fingerprints:
                    store.add(fp)
            return True
        except (GithubException, RequestException) as e:
            get_logger().info("Initially failed to publish inline comments as committable")

            if (getattr(e, "status", None) == 422 and not disable_fallback):
                pass  # continue to try _publish_inline_comments_fallback_with_verification
            else:
                raise e # will end up with publishing the comments one by one

            self._fallback_fingerprints = fallback_fingerprints if store is not None else None
            try:
                published_count = self._publish_inline_comments_fallback_with_verification(comments)
                return bool(published_count)
            except Exception as e:
                get_logger().error(f"Failed to publish inline code comments fallback, error: {e}")
                raise
            finally:
                self._fallback_fingerprints = None

    def _publishable_comment(self, body: str) -> str:
        text, marker = split_review_state_marker(body)
        text = neutralize_github_mentions(text)
        if not marker:
            return self.limit_output_characters(text, self.max_comment_chars)
        # the state marker is hidden and must stay byte for byte, or the next run sees changed findings
        text = self.limit_output_characters(text, max(self.max_comment_chars - len(marker) - 3, 0))
        return "\n\n".join(part for part in (text, marker) if part) + "\n"

    def _publishable_inline_body(self, body: str) -> str:
        neutral = neutralize_github_mentions(body)
        if len(neutral) <= self.max_comment_chars:
            return neutral
        text = self.limit_output_characters(neutralize_github_mentions(strip_markers(body)), self.max_comment_chars)
        return body_with_carried_markers(text, body, self.max_comment_chars)

    def get_review_thread_comments(self, comment_id: int) -> list[dict]:
        """
        Retrieves all comments in the same thread as the given comment.

        Args:
            comment_id: Review comment ID

        Returns:
            List of comments in the same thread
        """
        try:
            # Fetch the review comments once, including all pages.
            all_comments = list(self.pr.get_comments())

            # Find the target comment by ID
            target_comment = next((c for c in all_comments if c.id == comment_id), None)
            if not target_comment:
                return []

            # Get root comment id
            root_comment_id = _review_comment_root_id(target_comment)
            # Build the thread - include the root comment and all replies to it
            thread_comments = [
                c for c in all_comments if
                _review_comment_root_id(c) == root_comment_id
            ]


            return thread_comments

        except (GithubException, RequestException, AttributeError) as e:
            get_logger().exception("Failed to get review comments for an inline ask command",
                                   artifact={"comment_id": comment_id, "error": e})
            return []

    def supports_thread_resolution(self) -> bool:
        return True

    def _post_graphql(self, query: str, variables: dict | None = None) -> tuple[int, dict, str]:
        """POST a GraphQL document, with its variables if any, and return PyGithub's raw ``(status, headers, body)``.

        PyGithub resolves a relative path under the REST prefix, so "/graphql" becomes "/api/v3/graphql"
        on GitHub Enterprise Server. ``graphql_url`` is the endpoint PyGithub derives from ``base_url``
        instead: "/api/graphql" there and "/graphql" on github.com.
        """
        requester = self.github_client._Github__requester
        payload = {"query": query} if variables is None else {"query": query, "variables": variables}
        return requester.requestJson("POST", requester.graphql_url, input=payload)

    def _review_thread_nodes(self, *, root_only: bool = False):
        """List review threads, optionally fetching only their root comment IDs."""
        owner, repo_name = self.repo.split("/")
        cursor = None
        query = """
        query($owner: String!, $repo: String!, $number: Int!, $cursor: String, $comment_limit: Int!) {
            repository(owner: $owner, name: $repo) {
                pullRequest(number: $number) {
                    reviewThreads(first: 100, after: $cursor) {
                        pageInfo { hasNextPage endCursor }
                        nodes {
                            id
                            isResolved
                            resolvedBy { login }
                            comments(first: $comment_limit) {
                                nodes { id }
                            }
                        }
                    }
                }
            }
        }
        """
        while True:
            _, response = self.github_client._Github__requester.graphql_query(
                query, {
                    "owner": owner, "repo": repo_name, "number": self.pr_num, "cursor": cursor,
                    "comment_limit": 1 if root_only else 100,
                }
            )
            review_threads = (response.get("data", {}).get("repository", {})
                              .get("pullRequest", {}).get("reviewThreads", {}))
            yield from review_threads.get("nodes") or []
            page_info = review_threads.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                break
            cursor = page_info.get("endCursor")
            if not cursor:
                raise RuntimeError("Review thread pagination has no end cursor")

    def _iter_review_threads(self):
        """Yield human-resolved PR-Agent key issues for the previous-findings context."""
        if self._deployment_type() not in {"user", "app"}:
            return
        review_comments = getattr(self.pr, "review_comments", None)
        if type(review_comments) is int and review_comments <= 0:
            return
        agent_login = None
        threads = []
        for thread in self._review_thread_nodes():
            resolved_by = (thread.get("resolvedBy") or {}).get("login")
            if not (thread.get("isResolved") is True and isinstance(resolved_by, str)
                    and resolved_by.strip()):
                continue
            if agent_login is None:
                agent_login = self._agent_login()
                if not agent_login:
                    return
            if resolved_by.casefold() != agent_login.casefold():
                threads.append(thread)
        if not threads:
            return
        comments = list(self.pr.get_comments())
        by_node_id = {getattr(comment, "node_id", None): comment for comment in comments}
        for thread in reversed(threads):
            nodes = (thread.get("comments") or {}).get("nodes") or []
            if not nodes:
                continue
            root = by_node_id.get(nodes[0].get("id"))
            body = getattr(root, "body", None)
            if not isinstance(body, str) or not KEY_ISSUE_LOCATION_MARKER_RE.search(body):
                continue
            try:
                if not self.is_comment_authored_by_pr_agent(root):
                    continue
            except RuntimeError:
                continue
            path = getattr(root, "path", None)
            end_line = getattr(root, "line", None) or getattr(root, "original_line", None)
            start_line = (getattr(root, "start_line", None)
                          or getattr(root, "original_start_line", None) or end_line)
            if not isinstance(path, str) or not path.strip() or not isinstance(start_line, int) \
                    or not isinstance(end_line, int) or start_line < 1 or end_line < start_line:
                continue
            replies = []
            for node in nodes[1:]:
                reply = by_node_id.get(node.get("id"))
                if reply is not None:
                    author = getattr(getattr(reply, "user", None), "login", None)
                    replies.append((author, getattr(reply, "body", None)))
            yield CodeSuggestionThread(
                thread_id=thread.get("id"), status="resolved", file=path,
                start_line=start_line, end_line=end_line, suggestion=body,
                replies=replies, authored_by_agent=True,
            )

    def resolve_comment_thread(self, comment_id: int) -> bool:
        """Resolve the review thread containing the given comment via GitHub GraphQL API."""
        try:
            # Get the comment's node_id via REST
            headers, data = self.pr._requester.requestJsonAndCheck(
                "GET", f"{self.base_url}/repos/{self.repo}/pulls/comments/{comment_id}"
            )
            # Fetch the root to find replies beyond the first comment page.
            root_only = not data.get("in_reply_to_id")
            if not root_only:
                try:
                    headers, data = self.pr._requester.requestJsonAndCheck(
                        "GET", f"{self.base_url}/repos/{self.repo}/pulls/comments/{data['in_reply_to_id']}"
                    )
                    root_only = True
                except (GithubException, RequestException) as e:
                    get_logger().warning(
                        f"Could not fetch root of comment {comment_id}: status {getattr(e, 'status', 'network error')}"
                    )
            comment_node_id = data.get("node_id", "")
            if not comment_node_id:
                get_logger().warning(f"No node_id found for comment {comment_id}")
                return False

            # Find the review thread containing this comment (paginated)
            thread_id = None
            is_already_resolved = False
            for thread in self._review_thread_nodes(root_only=root_only):
                comment_ids = [c["id"] for c in thread.get("comments", {}).get("nodes", [])]
                if comment_node_id in comment_ids:
                    if thread.get("isResolved"):
                        is_already_resolved = True
                    else:
                        thread_id = thread["id"]
                    break

            if is_already_resolved:
                get_logger().info(f"Thread for comment {comment_id} is already resolved")
                return True

            if not thread_id:
                get_logger().warning(f"No thread found for comment {comment_id}")
                return False

            # Resolve the thread
            mutation = f"""
            mutation {{
                resolveReviewThread(input: {{threadId: "{thread_id}"}}) {{
                    thread {{
                        isResolved
                    }}
                }}
            }}
            """
            resolve_tuple = self._post_graphql(mutation)
            if not isinstance(resolve_tuple, tuple) or len(resolve_tuple) != 3:
                get_logger().error(f"Unexpected mutation response format for thread {thread_id}: {type(resolve_tuple)}")
                return False
            resolve_json = json.loads(resolve_tuple[2])
            errors = resolve_json.get("errors")
            if errors:
                get_logger().error(f"GraphQL errors resolving thread {thread_id}: {errors}")
                return False
            is_resolved = (resolve_json.get("data", {}).get("resolveReviewThread", {})
                           .get("thread", {}).get("isResolved", False))
            if not is_resolved:
                get_logger().warning(
                    f"Resolve mutation returned isResolved=false for thread "
                    f"{thread_id} — possible permission issue"
                )
                return False
            get_logger().info(f"Resolved review thread {thread_id}")
            return True
        except (GithubException, RequestException, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as e:
            get_logger().exception(f"Failed to resolve comment thread: {e}")
            return False

    def _publish_inline_comments_fallback_with_verification(self, comments: list[dict]):
        """
        Check each inline comment separately against the GitHub API and discard of invalid comments,
        then publish all the remaining valid comments in a single review.
        For invalid comments, also try removing the suggestion part and posting the comment just on the first line.
        """
        published_count = 0
        fallback_fps = getattr(self, "_fallback_fingerprints", None)
        verified_comments, invalid_comments = self._verify_code_comments(comments)

        # publish as a group the verified comments
        if verified_comments:
            self.pr.create_review(commit=self.last_commit_id, event="COMMENT", comments=verified_comments)
            self._remember_published_inline_comment_bodies(verified_comments)
            if fallback_fps:
                store = get_inline_comment_store(self)
                for comment in verified_comments:
                    for fp in fallback_fps.get(id(comment)) or ():
                        store.add(fp)
            published_count += len(verified_comments)

        # try to publish one by one the invalid comments as a one-line code comment
        if invalid_comments and get_settings().github.try_fix_invalid_inline_comments:
            invalid_comments_list = []
            for comment, _ in invalid_comments:
                if fallback_fps is not None and comment and id(comment) in fallback_fps:
                    fps = fallback_fps[id(comment)]
                    if fps is None:
                        comment = {**comment, "_dedup_key_issue": True}
                    else:
                        comment = {
                            **comment,
                            "_dedup_already_marked": True,
                            "_dedup_body_fp": fps[0],
                            "_dedup_code_fp": fps[1],
                        }
                invalid_comments_list.append(comment)
            fixed_comments_as_one_liner = self._try_fix_invalid_inline_comments(invalid_comments_list)
            for comment in fixed_comments_as_one_liner:
                try:
                    if self.publish_inline_comments([comment], disable_fallback=True):
                        published_count += 1
                        get_logger().info(f"Published invalid comment as a single line comment: {comment}")
                except (GithubException, RequestException) as e:
                    get_logger().error(
                        f"Failed to publish invalid comment as a single line comment: {comment}, error: {e}"
                    )

            dropped_count = len(invalid_comments) - len(fixed_comments_as_one_liner)
            if dropped_count > 0:
                dropped_paths = [c.get("path") for c, _ in invalid_comments]
                for fixed_c in fixed_comments_as_one_liner:
                    fixed_path = fixed_c.get("path")
                    if fixed_path in dropped_paths:
                        dropped_paths.remove(fixed_path)
                get_logger().warning(
                    f"Dropped {dropped_count} invalid comments that could not be fixed. Paths: {dropped_paths}"
                )
        elif invalid_comments:
            dropped_paths = [c.get("path") for c, _ in invalid_comments]
            get_logger().warning(
                f"Dropped {len(invalid_comments)} invalid comments "
                f"(try_fix_invalid_inline_comments is off). Paths: {dropped_paths}"
            )
        return published_count

    def _verify_code_comment(self, comment: dict):
        is_verified = False
        e = None
        try:
            # event ="" # By leaving this blank, you set the review action state to PENDING
            input = dict(commit_id=self.last_commit_id.sha, comments=[comment])
            headers, data = self.pr._requester.requestJsonAndCheck(
                "POST", f"{self.pr.url}/reviews", input=input)
            pending_review_id = data["id"]
            is_verified = True
        except (GithubException, RequestException, KeyError, TypeError) as err:
            # TypeError: an empty review body decodes to None, so the id read fails on the body.
            is_verified = False
            pending_review_id = None
            e = err
        if pending_review_id is not None:
            try:
                self.pr._requester.requestJsonAndCheck("DELETE", f"{self.pr.url}/reviews/{pending_review_id}")
            except (GithubException, RequestException):
                # Attempt best-effort cleanup of the pending review; GitHub drops it on its own if this fails.
                pass
        return is_verified, e

    def _verify_code_comments(self, comments: list[dict]) -> tuple[list[dict], list[tuple[dict, Exception]]]:
        """Very each comment against the GitHub API and return 2 lists: 1 of verified and 1 of invalid comments"""
        verified_comments = []
        invalid_comments = []
        for comment in comments:
            time.sleep(1)  # for avoiding secondary rate limit
            is_verified, e = self._verify_code_comment(comment)
            if is_verified:
                verified_comments.append(comment)
            else:
                invalid_comments.append((comment, e))
        return verified_comments, invalid_comments

    def _try_fix_invalid_inline_comments(self, invalid_comments: list[dict]) -> list[dict]:
        """
        Try fixing invalid comments by removing the suggestion part and setting the comment just on the first line.
        Return only comments that have been modified in some way.
        This is a best-effort attempt to fix invalid comments, and should be verified accordingly.
        """
        import copy
        fixed_comments = []
        for comment in invalid_comments:
            try:
                fixed_comment = copy.deepcopy(comment)  # avoid modifying the original comment dict for later logging
                opener = re.search(r"(?<!`)(`{3,})suggestion", comment["body"])
                if opener:
                    # Keep what follows the block, where the dedup markers live. The
                    # block may be fenced with more than three backticks.
                    fence = opener.group(1)
                    before, rest = comment["body"][:opener.start()], comment["body"][opener.end():]
                    if KEY_ISSUE_LOCATION_MARKER_RE.search(comment["body"]):
                        # A review finding leaves its summary once posted, so its fix stays as plain text.
                        fixed_comment["body"] = f"{before}{fence}{TEXT_FIX_INFO}{rest}"
                    else:
                        fixed_comment["body"] = before + rest.rsplit(fence, 1)[-1]
                if "start_line" in comment:
                    fixed_comment["line"] = comment["start_line"]
                    del fixed_comment["start_line"]
                if "start_side" in comment:
                    fixed_comment["side"] = comment["start_side"]
                    del fixed_comment["start_side"]
                if fixed_comment != comment:
                    fixed_comments.append(fixed_comment)
            except (KeyError, TypeError) as e:
                get_logger().error(f"Failed to fix inline comment, error: {e}")
        return fixed_comments

    _code_suggestion_publish_exceptions = (GithubException, RequestException)

    def _prepare_code_suggestions(self, code_suggestions: list) -> list:
        code_suggestions_with_fingerprints = copy.deepcopy(code_suggestions)
        for suggestion in code_suggestions_with_fingerprints:
            if suggestion.get("_dedup_key_issue"):
                continue
            relevant_file = suggestion.get("relevant_file", "")
            body = suggestion.get("body", "")
            suggestion["_dedup_body_fp"] = body_fingerprint(relevant_file, None, body)
            suggestion["_dedup_code_fp"] = code_fingerprint(relevant_file, None, body)
        if getattr(getattr(self, "incremental", None), "head_sha", None):
            return code_suggestions_with_fingerprints
        return self.validate_comments_inside_hunks(code_suggestions_with_fingerprints)

    def _build_code_suggestion_payload(self, suggestion: dict) -> dict:
        body = suggestion["body"]
        if len(body) > self.max_comment_chars:
            body = self.limit_output_characters(replace_suggestion_blocks(body, ""), self.max_comment_chars)
        relevant_file = suggestion["relevant_file"]
        relevant_lines_start = suggestion["relevant_lines_start"]
        relevant_lines_end = suggestion["relevant_lines_end"]
        if relevant_lines_end > relevant_lines_start:
            payload = {
                "body": body,
                "path": relevant_file,
                "line": relevant_lines_end,
                "start_line": relevant_lines_start,
                "start_side": "RIGHT",
            }
        else:
            payload = {
                "body": body,
                "path": relevant_file,
                "line": relevant_lines_start,
                "side": "RIGHT",
            }
        if suggestion.get("_dedup_key_issue"):
            payload["_dedup_key_issue"] = True
        else:
            payload["_dedup_body_fp"] = suggestion.get("_dedup_body_fp")
            payload["_dedup_code_fp"] = suggestion.get("_dedup_code_fp")
        return payload

    def edit_comment(self, comment, body: str):
        try:
            body = self._publishable_comment(body)
            comment.edit(body=body)
        except GithubException as e:
            if hasattr(e, "status") and e.status == 403:
                # Log as warning for permission-related issues (usually due to polling)
                get_logger().warning(
                    "Failed to edit github comment due to permission restrictions",
                    artifact={"error": e})
            else:
                get_logger().exception("Failed to edit github comment", artifact={"error": e})
            return False
        except RequestException as e:
            get_logger().exception("Failed to edit github comment", artifact={"error": e})
            return False

    def reply_to_comment_from_comment_id(self, comment_id: int, body: str):
        try:
            # self.pr.get_issue_comment(comment_id).edit(body)
            body = self.limit_output_characters(neutralize_github_mentions(body), self.max_comment_chars)
            headers, data_patch = self.pr._requester.requestJsonAndCheck(
                "POST", f"{self.base_url}/repos/{self.repo}/pulls/{self.pr_num}/comments/{comment_id}/replies",
                input={"body": body}
            )
        except (GithubException, RequestException) as e:
            get_logger().exception(f"Failed to reply comment, error: {e}")
            raise

    def remove_initial_comment(self):
        try:
            for comment in getattr(self.pr, 'comments_list', []):
                if comment.is_temporary:
                    self.remove_comment(comment)
        except (AttributeError, TypeError) as e:
            get_logger().exception(f"Failed to remove initial comment, error: {e}")

    def remove_comment(self, comment):
        try:
            comment.delete()
        except (GithubException, RequestException) as e:
            get_logger().exception(f"Failed to remove comment, error: {e}")

    @cache_languages
    def get_languages(self):
        languages = self._get_repo().get_languages()
        return languages

    def get_pr_branch(self):
        return self.pr.head.ref

    def get_owning_namespace(self, *, resolved: bool = False) -> str | None:
        # Be robust to providers built without full __init__ (e.g. __new__ in tests/helpers):
        # without a repo there is no org to resolve, so skip global settings quietly.
        if not getattr(self, "repo", None):
            return None
        repo_path = self.github_client.get_repo(self.repo).full_name if resolved else self.repo
        return repo_path.split("/")[0] if isinstance(repo_path, str) and "/" in repo_path else None

    def get_pr_description_full(self):
        return self.pr.body

    def get_user_id(self):
        if not self.github_user_id:
            self.github_user_id = ""
            try:
                user = self.github_client.get_user()
            except (GithubException, RequestException) as e:
                get_logger().warning(f"Could not resolve the GitHub user id: {e}")
                return self.github_user_id
            try:
                # Read the payload under its own handler: a malformed body is a response-shape
                # problem, and catching it here keeps a programming error in the call above visible.
                self.github_user_id = user.raw_data['login']
            except (KeyError, TypeError, AttributeError) as e:
                get_logger().warning(f"Could not read the login from the user payload: {e}")
        return self.github_user_id

    def get_issue_comments(self):
        return self.pr.get_issue_comments()

    def get_issue_comments_newest_first(self):
        """Avoid PyGithub's duplicate first-page GET for short comment threads."""
        count = getattr(self.pr, "comments", None)
        if type(count) is int and count >= 0:
            page_size = self.github_client.per_page
            if count < page_size:
                # Bound the probe because the count is only a snapshot.
                comments = list(islice(self.get_issue_comments(), page_size))
                if len(comments) < page_size:
                    comments.reverse()
                    return comments
                del comments
        return super().get_issue_comments_newest_first()

    def get_persistent_comment_bodies(self) -> list[str]:
        """Return existing inline review bodies for cross-run deduplication."""
        bodies = self.get_recent_inline_comment_bodies()
        seen = set(bodies)
        if self.pr is None:
            return bodies
        for comment in self.pr.get_comments():
            body = getattr(comment, "body", None)
            if isinstance(body, str) and body and body not in seen:
                bodies.append(body)
                seen.add(body)
        return bodies

    def get_recent_inline_comment_bodies(self) -> list[str]:
        """Return inline review bodies published by this provider run."""
        return list(getattr(self, "_published_inline_comment_bodies", []))

    def _remember_published_inline_comment_bodies(self, comments: list[dict]) -> None:
        """Remember bodies after GitHub accepts an inline review batch."""
        recent = getattr(self, "_published_inline_comment_bodies", None)
        if recent is None:
            recent = []
            self._published_inline_comment_bodies = recent
        for comment in comments:
            body = comment.get("body") if isinstance(comment, dict) else None
            if isinstance(body, str) and body and body not in recent:
                recent.append(body)

    def _resolve_settings_snapshot(self, ref: str) -> tuple[str, str]:
        commit = self.repo_obj.get_commit(ref)
        # PyGithub initially derives sha from the URL, which can still name a branch.
        commit.complete()
        return commit.sha, commit.commit.tree.sha

    def get_repo_settings(self):
        self._repo_settings_snapshot = None
        self._repo_settings_acquired = True
        settings_files = []
        global_settings = self._get_global_repo_settings()
        if global_settings:
            settings_files.append(("global", global_settings))

        config_branch = get_config_branch()
        config_snapshot = None
        default_snapshot = None
        if config_branch:
            # Only treat a missing branch/file (GithubException) as an expected
            # reason to fall back to the default branch. Unexpected errors are
            # left to propagate so they aren't masked by a silent fallback.
            try:
                config_snapshot = self._resolve_settings_snapshot(config_branch)
                contents = self.repo_obj.get_contents(".pr_agent.toml", ref=config_snapshot[0]).decoded_content
                self._repo_settings_snapshot = config_snapshot
                if settings_files:
                    settings_files.append(("local", contents))
                    return settings_files
                return contents
            except GithubException as e:
                # Only a missing branch/file (404) is an expected reason to fall back to the default
                # branch. Other errors (e.g. 403/5xx) are surfaced rather than silently masked by a
                # fallback that could apply unintended settings.
                if e.status != 404:
                    raise
                get_logger().debug(
                    f"No .pr_agent.toml on branch '{config_branch}', falling back to default branch")
        try:
            default_branch = self.repo_obj.default_branch
            if config_branch == default_branch:
                # The same root was already absent at this snapshot; do not resolve it again.
                self._repo_settings_snapshot = config_snapshot
                return settings_files or ""
            default_snapshot = self._resolve_settings_snapshot(default_branch)
            contents = self.repo_obj.get_contents(".pr_agent.toml", ref=default_snapshot[0]).decoded_content
            self._repo_settings_snapshot = default_snapshot
            if config_branch and not settings_files:
                return contents
            settings_files.append(("local", contents))
        except GithubException as e:
            # A missing local .pr_agent.toml (404) is expected for most repos; log it quietly to
            # avoid warning noise, and surface only unexpected errors as warnings.
            if e.status == 404:
                # Preserve configured nested-only preference when neither root exists.
                self._repo_settings_snapshot = config_snapshot or default_snapshot
                get_logger().debug("No local .pr_agent.toml found; using existing settings")
            else:
                get_logger().warning(f"Failed to load .pr_agent.toml file, error: {e}")
        except (RequestException, AttributeError, binascii.Error, AssertionError) as e:
            get_logger().warning(f"Failed to load .pr_agent.toml file, error: {e}")

        return settings_files or ""

    def get_repo_settings_tree(self, ref: str = "") -> tuple[list[str], str]:
        """List settings at the root acquisition's tree, returning its commit for content reads."""
        repo = getattr(self, "repo_obj", None)
        if repo is None:
            return [], ""
        if getattr(self, "_repo_settings_acquired", False):
            snapshot = self._repo_settings_snapshot
            if snapshot is None:
                # Root acquisition failed; a new branch lookup could mix settings.
                return [], ""
            commit_sha, tree_sha = snapshot
            try:
                return self._list_config_tree_paths(repo, tree_sha), commit_sha
            except GithubException as e:
                if e.status != 404:
                    raise
                get_logger().debug("Selected settings tree is unavailable; skipping per-directory settings")
                return [], commit_sha

        # Standalone tree callers have no root payload to preserve.
        selected_ref = ref or repo.default_branch
        try:
            commit_sha, tree_sha = self._resolve_settings_snapshot(selected_ref)
            return self._list_config_tree_paths(repo, tree_sha), commit_sha
        except GithubException as e:
            if e.status != 404 or selected_ref == repo.default_branch:
                raise
            commit_sha, tree_sha = self._resolve_settings_snapshot(repo.default_branch)
            return self._list_config_tree_paths(repo, tree_sha), commit_sha

    def _list_config_tree_paths(self, repo, ref: str) -> list[str]:
        """Reuse the latest immutable tree's `.pr_agent.toml` blob paths within this provider.

        A truncated tree (GitHub caps recursive trees at 100k entries / 7 MB and sets
        ``truncated``) cannot be trusted to name every config, so it degrades to no
        per-directory settings with a warning rather than applying an incomplete, silent
        subset. The root config is unaffected.
        """
        cached = getattr(self, "_repo_settings_tree_cache", None)
        if cached is not None and cached[0] is repo and cached[1] == ref:
            return list(cached[2])
        tree = repo.get_git_tree(ref, recursive=True)
        if getattr(tree, "truncated", False):
            get_logger().warning(
                f"Git tree '{ref}' is truncated by GitHub's recursive-tree "
                "limit; skipping per-directory settings for this repository"
            )
            return []
        paths = self._extract_config_tree_paths(tree)
        # Retain only filtered paths from one tree, not the full API response.
        self._repo_settings_tree_cache = (repo, ref, tuple(paths))
        return paths

    @staticmethod
    def _extract_config_tree_paths(tree) -> list[str]:
        """Return repository-relative paths of every `.pr_agent.toml` blob in a
        PyGithub GitTree object."""
        return [
            item.path
            for item in getattr(tree, "tree", [])
            if getattr(item, "type", None) == "blob"
            and getattr(item, "path", "").endswith(".pr_agent.toml")
        ]

    def get_repo_settings_contents(self, paths: list[str], ref: str) -> dict[str, bytes]:
        """Fetch raw content of per-directory settings files at *ref*."""
        repo = getattr(self, "repo_obj", None)
        if repo is None:
            return {}
        result: dict[str, bytes] = {}
        for path in paths:
            try:
                result[path] = repo.get_contents(path, ref=ref).decoded_content
            except GithubException as e:
                if e.status == 404:
                    get_logger().warning(
                        f"Per-directory settings file '{path}' not found at ref '{ref}'; skipping"
                    )
                else:
                    raise
        return result

    def _get_global_settings_cache_key(self, repo_owner: str) -> str:
        # Cache per org AND host: the same org name on two different hosts (github.com vs a
        # self-hosted GitHub Enterprise instance) must not share a settings entry.
        return f"github:{getattr(self, 'base_url', '')}:{repo_owner}"

    def _fetch_global_repo_settings(self, repo_owner, settings_repo):
        try:
            global_settings_repo = self.github_client.get_repo(f"{repo_owner}/{settings_repo}")
            return global_settings_repo.get_contents(".pr_agent.toml").decoded_content
        except GithubException as e:
            # A missing settings repo/file (404) or lack of access (403) is an expected,
            # stable fallback (skip global settings, continue with local) — return "" so it's cached.
            if e.status in (403, 404):
                get_logger().debug(
                    "No accessible organization global .pr_agent.toml; using local settings only",
                    artifact={"status": e.status})
                return ""
            # Transient/unexpected errors propagate so the caller does not cache the failure.
            raise

    def list_repo_directory(self, dir_path: str, from_default_branch: bool = False) -> list[str] | None:
        try:
            if from_default_branch:
                ref = None
            else:
                base = getattr(getattr(self, "pr", None), "base", None)
                ref = getattr(base, "sha", None) or getattr(base, "ref", None)
            if ref:
                entries = self.repo_obj.get_contents(dir_path, ref=ref)
            else:
                entries = self.repo_obj.get_contents(dir_path)
            if not isinstance(entries, list):
                return []
            return [entry.path for entry in entries if getattr(entry, "type", None) == "file"]
        except GithubException as e:
            if e.status == 404:
                return []
            raise

    def get_repo_file_content(self, file_path: str, from_default_branch: bool = False):
        try:
            # Prefer the PR target (base) ref so repo-context instruction files match the branch
            # the PR is merging into. Fall back to the repo default branch when no PR base is
            # available, or always when from_default_branch is requested.
            if from_default_branch:
                ref = None
            else:
                base = getattr(getattr(self, "pr", None), "base", None)
                ref = getattr(base, "sha", None) or getattr(base, "ref", None)
            if ref:
                contents = self.repo_obj.get_contents(file_path, ref=ref).decoded_content
            else:
                contents = self.repo_obj.get_contents(file_path).decoded_content
            if isinstance(contents, bytes):
                return contents.decode("utf-8", errors="replace")
            return contents
        except GithubException as e:
            # A missing file is an expected "no context" outcome. Let transient/unexpected
            # errors propagate so build_repo_context() treats them as a fetch error and does
            # not cache an empty result until the TTL expires.
            if e.status == 404:
                return ""
            raise

    def get_issue_content(self, repo_obj, issue_number: int):
        """Fetch an authorized issue and reject transferred content before prompt use."""
        issue = repo_obj.get_issue(issue_number)
        # Reject transferred issues after PyGithub follows same-host redirects.
        if str(issue.repository_url).casefold() != str(repo_obj.url).casefold():
            raise ValueError("GitHub ticket response does not match the authorized repository")
        return issue

    def get_sibling_repo(self, repo_id: str):
        repo_id = (repo_id or "").strip().strip("/")
        if not repo_id or not self.is_sibling_repo_allowed(repo_id, case_sensitive=False):
            get_logger().warning(f"Ignoring sibling repo absent from the host allowlist: {repo_id}")
            return None
        sibling_repo = self.github_client.get_repo(repo_id)
        resolved_name = sibling_repo.full_name
        current_owner = self.get_owning_namespace(resolved=True)
        # Reject redirects/transfers unless the canonical same-owner repository was selected.
        if (not isinstance(resolved_name, str) or resolved_name.casefold() != repo_id.casefold()
                or not self.is_sibling_namespace_allowed(resolved_name.split("/")[0], current_owner,
                                                         case_sensitive=False)):
            get_logger().warning(f"Ignoring out-of-owner sibling repo in repo context: {repo_id}")
            return None
        if not self._requester_can_read_sibling_repo(sibling_repo):
            get_logger().warning(f"Ignoring sibling repository the review requester cannot read: {repo_id}")
            return None
        return sibling_repo

    def get_sibling_repo_file_content(self, repo_id: str, file_path: str, from_default_branch: bool = False):
        try:
            repo_id = (repo_id or "").strip().strip("/")
            file_path = (file_path or "").strip().lstrip("/")
            if not repo_id or not file_path:
                return ""
            sibling_repo = self.get_sibling_repo(repo_id)
            if sibling_repo is None:
                return ""
            # The sibling has no PR-target ref in this repo, so its default branch is the only
            # well-defined revision to read the file from.
            contents = sibling_repo.get_contents(file_path).decoded_content
            if isinstance(contents, bytes):
                return contents.decode("utf-8", errors="replace")
            return contents
        except GithubException as e:
            # A missing optional file is an expected "no context" outcome; transient errors
            # propagate so repo context treats them as a fetch error and does not cache empties.
            if e.status == 404:
                return ""
            raise

    def _requester_can_read_sibling_repo(self, sibling_repo) -> bool:
        # Only repositories any review requester can read are granted unconditionally: a repo
        # that reports no visibility and is not flagged private (i.e. public). Internal repos
        # (GitHub Enterprise) are not ``private`` but are restricted to org members (and the
        # outside collaborators they add), so they must be verified instead of treated as public.
        visibility = getattr(sibling_repo, "visibility", None)
        is_private = bool(getattr(sibling_repo, "private", False))
        if visibility == "internal":
            is_private = True
        if not is_private:
            return True
        # Private or internal: the requester must have read access. Prefer the authenticated
        # command actor when one is known; otherwise (CLI runs) fall back to the PR author as
        # the operator proxy, and fail closed when neither is available.
        requester_login = getattr(self, "_command_actor", None)
        if not requester_login:
            pr = getattr(self, "pr", None)
            user = getattr(pr, "user", None) if pr is not None else None
            requester_login = user.get("login") if isinstance(user, dict) else getattr(user, "login", None)
        if not requester_login:
            return False
        if getattr(getattr(sibling_repo, "owner", None), "login", None) == requester_login:
            return True
        if visibility == "internal":
            # Every member of the owning organization can read an internal repository without a
            # per-repo grant. A definitive "not a member" is *not* denial here: outside
            # collaborators can be granted access to internal repositories, so fall through to
            # the collaborator check on a False answer.
            organization = getattr(sibling_repo, "organization", None)
            if organization is not None:
                try:
                    if bool(organization.has_in_members(self.github_client.get_user(requester_login))):
                        return True
                except GithubException as e:
                    # A 404 means the organization itself cannot be resolved, so it is not a
                    # verdict about the requester; keep the fall-through. Auth/platform failures
                    # are not denials either and must surface as a fetch error, not a silent skip.
                    if e.status != 404:
                        raise
        # has_in_collaborators() answers False for a definitive non-collaborator and raises for
        # auth/platform failures; both are authoritative here, so transient errors propagate and
        # repo context records a fetch error instead of silently dropping the sibling file.
        return bool(sibling_repo.has_in_collaborators(requester_login))

    def get_repo_context_ref(self, from_default_branch: bool = False) -> str | None:
        # Match get_repo_file_content: the PR target (base) commit is the cached revision.
        # When the default branch is read (explicitly, or because no PR base exists) resolve
        # its head commit so a push to the default branch invalidates cached content within
        # the TTL instead of serving it from a moved commit.
        if not from_default_branch:
            base = getattr(getattr(self, "pr", None), "base", None)
            ref = getattr(base, "sha", None) or getattr(base, "ref", None)
            if ref:
                return ref
        repo_obj = getattr(self, "repo_obj", None)
        if repo_obj is None:
            return None
        try:
            return repo_obj.get_branch(repo_obj.default_branch).commit.sha
        except (GithubException, RequestException, AttributeError) as e:
            get_logger().debug(f"Could not resolve the default branch revision for repo context: {e}")
            return None

    # The reaction API accepts only this closed set; anything else is rejected with 422.
    SUPPORTED_REACTIONS = ("+1", "-1", "laugh", "confused", "heart", "hooray", "rocket", "eyes")

    def mark_review_comment(self, comment_id: int) -> None:
        """Record that `comment_id` is a review comment, on a diff line or a file, rather than an issue comment.

        Review comments have their own reactions endpoints: the issue comment ones answer 404 for their IDs.
        """
        self._review_comment_ids = getattr(self, "_review_comment_ids", set()) | {comment_id}

    def _comment_reactions_url(self, comment_id: int) -> str:
        comments = "pulls/comments" if comment_id in getattr(self, "_review_comment_ids", ()) else "issues/comments"
        return f"{self.base_url}/repos/{self.repo}/{comments}/{comment_id}/reactions"

    def add_reaction(self, issue_comment_id: int, reaction: str) -> int | None:
        if reaction not in self.SUPPORTED_REACTIONS:
            get_logger().warning(
                f"GitHub does not support the reaction {reaction!r}; "
                f"choose one of {', '.join(self.SUPPORTED_REACTIONS)}")
            return None
        try:
            headers, data_patch = self.pr._requester.requestJsonAndCheck(
                "POST", self._comment_reactions_url(issue_comment_id), input={"content": reaction}
            )
        except (GithubException, RequestException) as e:
            get_logger().warning(f"Failed to add the {reaction} reaction, error: {e}")
            return None
        return data_patch.get("id") if isinstance(data_patch, dict) else None

    def remove_reaction(self, issue_comment_id: int, reaction_id: str) -> bool:
        try:
            # self.pr.get_issue_comment(issue_comment_id).delete_reaction(reaction_id)
            headers, data_patch = self.pr._requester.requestJsonAndCheck(
                "DELETE", f"{self._comment_reactions_url(issue_comment_id)}/{reaction_id}"
            )
            return True
        except (GithubException, RequestException) as e:
            get_logger().exception(f"Failed to remove eyes reaction, error: {e}")
            return False

    def _parse_pr_url(self, pr_url: str) -> tuple[str, int]:
        parsed_url = urlparse(pr_url)

        is_api_url = self._is_api_url(parsed_url)
        if parsed_url.path.startswith("/api/v3/"):
            parsed_url = urlparse(parsed_url.path[len("/api/v3") :])

        path_parts = parsed_url.path.strip('/').split('/')
        if is_api_url:
            if len(path_parts) < 5 or path_parts[3] != 'pulls':
                raise ValueError("The provided URL does not appear to be a GitHub PR URL")
            repo_name = '/'.join(path_parts[1:3])
            try:
                pr_number = int(path_parts[4])
            except ValueError as e:
                raise ValueError("Unable to convert PR number to integer") from e
            return repo_name, pr_number

        if len(path_parts) < 4 or path_parts[2] != 'pull':
            raise ValueError("The provided URL does not appear to be a GitHub PR URL")

        repo_name = '/'.join(path_parts[:2])
        try:
            pr_number = int(path_parts[3])
        except ValueError as e:
            raise ValueError("Unable to convert PR number to integer") from e

        return repo_name, pr_number

    def _parse_issue_url(self, issue_url: str) -> tuple[str, int]:
        parsed_url = urlparse(issue_url)

        is_api_url = self._is_api_url(parsed_url)
        if parsed_url.path.startswith("/api/v3/"):
            parsed_url = urlparse(parsed_url.path[len("/api/v3") :])

        path_parts = parsed_url.path.strip('/').split('/')
        if is_api_url:
            if len(path_parts) < 5 or path_parts[3] != 'issues':
                raise ValueError("The provided URL does not appear to be a GitHub ISSUE URL")
            repo_name = '/'.join(path_parts[1:3])
            try:
                issue_number = int(path_parts[4])
            except ValueError as e:
                raise ValueError("Unable to convert issue number to integer") from e
            return repo_name, issue_number

        if len(path_parts) < 4 or path_parts[2] != 'issues':
            raise ValueError("The provided URL does not appear to be a GitHub PR issue")

        repo_name = '/'.join(path_parts[:2])
        try:
            issue_number = int(path_parts[3])
        except ValueError as e:
            raise ValueError("Unable to convert issue number to integer") from e

        return repo_name, issue_number

    def _get_github_client(self):
        self.deployment_type = get_settings().get("GITHUB.DEPLOYMENT_TYPE", "user")
        self.auth = None
        if self.deployment_type == 'app':
            try:
                private_key = get_settings().github.private_key
                # The app id is an integer in the settings toml. PyJWT >=2.11 requires a
                # string `iss` claim; PyGithub 2.7+ normalizes an int app id to a string
                # upstream (#2955, PyGithub#3272), so the cast is harmless on the 2.10 pin.
                app_id = str(get_settings().github.app_id)
            except AttributeError as e:
                raise ValueError("GitHub app ID and private key are required when using GitHub app deployment") from e
            if not self.installation_id:
                raise ValueError("GitHub app installation ID is required when using GitHub app deployment")
            auth = Auth.AppInstallationAuth(
                Auth.AppAuth(app_id=app_id, private_key=private_key),
                installation_id=self.installation_id,
            )
            self.auth = auth
        elif self.deployment_type == 'user':
            try:
                token = get_settings().github.user_token
            except AttributeError as e:
                raise ValueError(
                    "GitHub token is required when using user deployment. See: "
                    "https://docs.pr-agent.ai/installation/locally/#run-from-source") from e
            self.auth = Auth.Token(token)
        if self.auth:
            github_config = get_settings().github
            # PyGithub 2.x defaults to pacing and retries (0.25s between requests, 1s between
            # writes, 10 retries); these had no equivalent on 1.59. The settings mirror the
            # 1.59 behaviour, so the upgrade stays behaviour-neutral unless an operator opts in.
            seconds_between_requests = github_config.get("seconds_between_requests", 0)
            seconds_between_writes = github_config.get("seconds_between_writes", 0)
            api_retries = github_config.get("api_retries", 0)
            retry = GithubRetry(total=api_retries) if api_retries else None
            return Github(
                auth=self.auth,
                base_url=self.base_url,
                per_page=100,
                seconds_between_requests=seconds_between_requests,
                seconds_between_writes=seconds_between_writes,
                retry=retry,
            )
        else:
            raise ValueError("Could not authenticate to GitHub")

    def _has_current_repo_obj(self) -> bool:
        return hasattr(self, "repo_obj") and \
            hasattr(self.repo_obj, "full_name") and \
            isinstance(self.repo_obj.full_name, str) and \
            isinstance(self.repo, str) and \
            self.repo_obj.full_name.lower() == self.repo.lower()

    def _get_repo(self):
        if self._has_current_repo_obj():
            return self.repo_obj
        else:
            self.repo_obj = self.github_client.get_repo(self.repo)
            return self.repo_obj


    def _get_pr_retrying_transient_errors(self):
        delays = () if get_settings().get("github.api_retries", 0) else _PR_LOOKUP_RETRY_DELAYS
        attempts = len(delays) + 1
        for attempt, delay in enumerate((*delays, None), start=1):
            try:
                return self._get_pr()
            except (GithubException, RequestsConnectionError, Timeout) as e:
                status = getattr(e, "status", None)
                transient = not isinstance(e, GithubException) or (isinstance(status, int) and status >= 500)
                if delay is None or not transient:
                    raise
                reason = f"HTTP {status}" if status is not None else type(e).__name__
                get_logger().warning(
                    f"Reading PR {self.repo}#{self.pr_num} failed with {reason} "
                    f"(attempt {attempt}/{attempts}), retrying in {delay}s"
                )
                _pr_lookup_sleep(delay)

    def _get_pr(self):
        if self._has_current_repo_obj():
            return self.repo_obj.get_pull(self.pr_num)
        # The pull payload embeds its base repository, so skip the separate repository read.
        pr = PullRequest(self.github_client.requester, url=f"/repos/{self.repo}/pulls/{self.pr_num}")
        self.repo_obj = pr.base.repo
        return pr

    def get_pr_file_content(self, file_path: str, branch: str, propagate_errors: bool = False,
                            *, missing_is_error: bool = False) -> str:
        try:
            file_content_str = str(
                self._get_repo()
                .get_contents(file_path, ref=branch)
                .decoded_content.decode()
            )
        except GithubException as e:
            if e.status == 404 and not missing_is_error:
                return ""
            if propagate_errors:
                raise
            file_content_str = ""
        except (RequestException, UnicodeDecodeError, binascii.Error, AssertionError, AttributeError):
            # Decoding corrupt base64 content can raise binascii.Error; submodule entries
            # without file content may raise AssertionError.
            if propagate_errors:
                raise
            file_content_str = ""
        return file_content_str

    def get_pr_file_content_snapshot(self, file_path: str, branch: str) -> FileContentSnapshot:
        try:
            file_obj = self._get_repo().get_contents(file_path, ref=branch)
        except GithubException as e:
            if e.status != 404:
                raise
            return FileContentSnapshot("", False, None)
        contents = file_obj.decoded_content.decode()
        if not isinstance(file_obj.sha, str) or not file_obj.sha:
            raise ValueError("GitHub file snapshot is missing its blob SHA")
        return FileContentSnapshot(contents, True, file_obj.sha)

    def create_or_update_pr_file(
        self, file_path: str, branch: str, contents="", message="", *, expected_snapshot: FileContentSnapshot
    ) -> Commit:
        if not self._pr_head_in_base_repo():
            raise ValueError("Cannot write to a fork pull request")
        repo = self._get_repo()
        if expected_snapshot.exists:
            if not isinstance(expected_snapshot.revision, str) or not expected_snapshot.revision:
                raise ValueError("GitHub file update requires the captured blob SHA")
            response = repo.update_file(
                path=file_path,
                message=message,
                content=contents,
                sha=expected_snapshot.revision,
                branch=branch,
            )
        else:
            try:
                repo.get_contents(file_path, ref=branch)
            except GithubException as e:
                if e.status != 404:
                    raise
                # Do not retry the final creation conflict as an update; GitHub
                # rejects a file created after the preliminary absence check.
                response = repo.create_file(
                    path=file_path, message=message, content=contents, branch=branch
                )
            else:
                raise ConcurrentFileUpdateError("The file appeared after the changelog snapshot")
        return response["commit"]

    def _pr_head_in_base_repo(self) -> bool:
        """True when the pull request head branch lives in the base repository itself.

        A fork pull request carries a bare head ref that the contents API resolves
        against the base repository, so writing to that ref would land on the base
        repository's same-named branch. A deleted head fork (``head.repo`` is null)
        cannot be confirmed as same-repository, so it is treated as a fork.
        """
        pr = getattr(self, "pr", None)
        head_name = getattr(getattr(getattr(pr, "head", None), "repo", None), "full_name", None)
        base_name = getattr(getattr(getattr(pr, "base", None), "repo", None), "full_name", None)
        if not isinstance(head_name, str) or not head_name:
            return False
        if not isinstance(base_name, str) or not base_name:
            return False
        return head_name.casefold() == base_name.casefold()

    def _get_pr_file_content(self, file: FilePatchInfo, sha: str, path: str = None,
                             *, required: bool = False, missing_is_error: bool = False) -> str | None:
        file_path = path or file.filename
        cache = getattr(self, "_revision_file_contents", None)
        if cache is None:
            cache = self._revision_file_contents = {}
        key = (self.repo, sha, file_path)
        if key in cache:
            return cache[key]
        read_options = {"propagate_errors": True, "missing_is_error": missing_is_error} if required else {}
        try:
            content = self.get_pr_file_content(file_path, sha, **read_options)
        except (GithubException, RequestException, UnicodeDecodeError, binascii.Error, AssertionError, AttributeError):
            if required:
                return None
            raise
        if content:
            cache[key] = content
        return content

    def publish_labels(self, pr_types) -> bool:
        try:
            headers, data = self.pr._requester.requestJsonAndCheck(
                "PUT", f"{self.pr.issue_url}/labels", input=pr_types
            )
        except (GithubException, RequestException) as e:
            get_logger().warning(f"Failed to publish labels, error: {e}")
            return False
        return True

    def get_pr_labels(self, update=False):
        # A failed read must never look like "this PR has no labels": publish_labels issues a PUT
        # that replaces the whole set, so an empty result would wipe every label a human added.
        # Report None so callers skip publishing. A previously read set is deliberately not reused
        # here: it can already be out of date, and publishing against it would drop any label
        # added since that read, which is the same data loss this guards against.
        # Fetch and read under separate handlers: the response-shape errors below would otherwise
        # also swallow the same types raised by the fetch, where they mean a programming error.
        if not update:
            try:
                labels = self.pr.labels
            except (GithubException, RequestException) as e:
                get_logger().exception(f"Failed to get labels, error: {e}")
                return None
            try:
                return [label.name for label in labels]
            except (TypeError, AttributeError) as e:
                get_logger().exception(f"Failed to read the labels payload, error: {e}")
                return None

        # Refresh every page without allowing malformed or incomplete pages to replace labels.
        url = f"{self.pr.issue_url}/labels"
        label_names = []
        visited_urls = set()
        while url:
            if url in visited_urls:
                get_logger().warning("Failed to refresh labels: repeated pagination URL")
                return None
            visited_urls.add(url)
            try:
                headers, labels = self.pr._requester.requestJsonAndCheck("GET", url)
            except (GithubException, RequestException) as e:
                get_logger().exception(f"Failed to get labels, error: {e}")
                return None
            try:
                if not isinstance(labels, list):
                    raise TypeError("Expected a list of labels")
                names = [label["name"] for label in labels]
                if not all(isinstance(name, str) for name in names):
                    raise TypeError("Expected string label names")
                label_names.extend(names)
                next_url = _next_page_url(headers)
                if next_url:
                    original = urlparse(f"{self.pr.issue_url}/labels")
                    next_page = urlparse(next_url)
                    if (next_page.scheme, next_page.netloc) != (original.scheme, original.netloc):
                        raise ValueError("Invalid label pagination URL")
                    # Only reuse query parameters; never fetch the link's untrusted path.
                    url = original._replace(query=next_page.query).geturl()
                else:
                    url = ""
            except (KeyError, TypeError, ValueError, AttributeError) as e:
                get_logger().exception(f"Failed to read the labels payload, error: {e}")
                return None
        return label_names

    def _loaded_commits_match_pr(self) -> bool:
        """Whether the commits read with the PR still list its current revision completely."""
        commits = getattr(self, "pr_commits", None)
        if not commits or self._pr_revision(self.pr) != getattr(self, "_pr_revision_loaded", None):
            return False
        reported = getattr(self.pr, "commits", None)
        # GitHub lists at most 250 commits, so the list of a longer PR never matches its count and is read again.
        return isinstance(reported, int) and len(commits) == reported and commits[-1].sha == self.pr.head.sha

    def get_commit_messages(self) -> str:
        """
        Retrieves the commit messages of a pull request.

        Returns:
            str: A string containing the commit messages of the pull request.
        """
        max_tokens = get_settings().get("CONFIG.MAX_COMMITS_TOKENS", None)
        try:
            # Reuse the commits read with the PR (re-read when it moves) instead of listing them again.
            commit_list = self.pr_commits if self._loaded_commits_match_pr() else self.pr.get_commits()
            commit_messages = [commit.commit.message for commit in commit_list]
            commit_messages_str = "\n".join([f"{i + 1}. {message}" for i, message in enumerate(commit_messages)])
        except (GithubException, RequestException, AttributeError) as e:
            get_logger().warning(f"Failed to get commit messages: {e}")
            commit_messages_str = ""
        if max_tokens:
            commit_messages_str = clip_tokens(commit_messages_str, max_tokens)
        return commit_messages_str

    def get_line_link(self, relevant_file: str, relevant_line_start: int, relevant_line_end: int = None) -> str:
        sha_file = hashlib.sha256(relevant_file.encode('utf-8')).hexdigest()
        relevant_line_start, relevant_line_end = self._normalize_line_range(
            relevant_line_start, relevant_line_end
        )
        if relevant_line_start == -1:
            link = f"{self.base_url_html}/{self.repo}/pull/{self.pr_num}/files#diff-{sha_file}"
        elif relevant_line_end:
            link = (f"{self.base_url_html}/{self.repo}/pull/{self.pr_num}/files"
                    f"#diff-{sha_file}R{relevant_line_start}-R{relevant_line_end}")
        else:
            link = f"{self.base_url_html}/{self.repo}/pull/{self.pr_num}/files#diff-{sha_file}R{relevant_line_start}"
        return link

    def get_pr_id(self):
        try:
            pr_id = f"{self.repo}/{self.pr_num}"
            return pr_id
        except AttributeError:
            return ""

    def fetch_sub_issues(self, issue_url):
        """
        Fetch sub-issues linked to the given GitHub issue URL using GraphQL via PyGitHub.
        """
        sub_issues = set()

        # Extract owner, repo, and issue number from URL
        parts = issue_url.rstrip("/").split("/")
        owner, repo, issue_number = parts[-4], parts[-3], parts[-1]

        try:
            # Fetch the issue and its sub-issues in one GraphQL request.
            query = f"""
            query {{
                repository(owner: "{owner}", name: "{repo}") {{
                    issue(number: {issue_number}) {{
                        id
                        subIssues(first: 100) {{
                            nodes {{
                                url
                            }}
                        }}
                    }}
                }}
            }}
            """
            response_tuple = self._post_graphql(query)

            if isinstance(response_tuple, tuple) and len(response_tuple) == 3:
                response_json = json.loads(response_tuple[2])
            else:
                get_logger().error(f"Unexpected response format: {response_tuple}")
                return sub_issues

            issue_data = (((response_json.get("data") or {})
                           .get("repository") or {})
                           .get("issue") or {})
            if not issue_data.get("id"):
                get_logger().warning(f"Issue ID not found for {issue_url}")
                return sub_issues

            sub_issues_data = issue_data.get("subIssues") or {}
            if not sub_issues_data:
                get_logger().error("Invalid sub-issues response structure")
                return sub_issues

            nodes = sub_issues_data.get("nodes") or []
            get_logger().info(f"GitHub Sub-issues fetched: {len(nodes)}", artifact={"nodes": nodes})

            for sub_issue in nodes:
                if not sub_issue:
                    continue
                url = sub_issue.get("url") if isinstance(sub_issue, dict) else None
                if isinstance(url, str) and url.strip():
                    sub_issues.add(url)

        except (GithubException, RequestException, ValueError, AttributeError, KeyError, TypeError) as e:
            # Cover json.JSONDecodeError through ValueError, and a payload that parses but is not a
            # mapping through AttributeError, since the .get() chains above would walk into it.
            get_logger().exception(f"Failed to fetch sub-issues. Error: {e}")

        return sub_issues

    def auto_approve(self, body: str = "") -> bool:
        """Approve the PR head that was reviewed, not whatever head exists now.

        The approval is pinned to the head SHA the provider snapshot was read for
        (``self._pr_revision_loaded``), and skipped when the PR has moved since, so a
        push made between the review and the approval cannot mark unreviewed commits
        as approved. An approval that cannot be attributed to PR-Agent is dismissed
        straight away, since `revoke_auto_approval` would never find it again.
        """
        reviewed_head_sha, reviewed_base_sha = (self._pr_revision_loaded or (None, None))[:2]
        try:
            current_pr = self._get_pr()
            current_head_sha = policy_value(current_pr, "head", "sha")
            if reviewed_head_sha and current_head_sha and current_head_sha != reviewed_head_sha:
                get_logger().info(
                    f"Skipping auto-approve: the PR head moved from {reviewed_head_sha} "
                    f"to {current_head_sha} after it was read"
                )
                return False
            if not reviewed_head_sha:
                return False
            # A retarget changes the reviewed diff without moving the head.
            if not reviewed_base_sha or policy_value(current_pr, "base", "sha") != reviewed_base_sha:
                get_logger().info("Skipping auto-approve: the PR base changed after it was read")
                return False
            marker = render_hidden_marker(PRApprovalIdentity.AUTO.value, self)
            res = self.pr.create_review(
                event="APPROVE",
                commit=self._get_repo().get_commit(reviewed_head_sha),
                body=f"{marker}\n{body}" if body else marker,
            )
            if res.state != "APPROVED":
                return False
            try:
                authored = self.is_comment_authored_by_pr_agent(res)
            except RuntimeError as e:
                get_logger().warning(f"Cannot attribute the approval to PR-Agent: {e}")
                authored = False
            if not authored:
                try:
                    res.dismiss("PR-Agent could not confirm this approval was its own")
                except (GithubException, RequestException) as e:
                    get_logger().error(f"An approval PR-Agent cannot attribute is still in place, error: {e}")
                return False
            # A push between the check above and the approval may have been revoked before this
            # approval existed, so check again and withdraw it if the PR moved.
            try:
                moved_pr = self._get_pr()
                moved = (policy_value(moved_pr, "head", "sha") != reviewed_head_sha
                         or policy_value(moved_pr, "base", "sha") != reviewed_base_sha)
            except (GithubException, RequestException) as e:
                get_logger().warning(f"Cannot confirm the PR did not move during approval: {e}")
                moved = True
            if moved:
                try:
                    res.dismiss("The pull request changed while PR-Agent was approving it")
                except (GithubException, RequestException) as e:
                    get_logger().error(f"An approval of a moved pull request is still in place, error: {e}")
                return False
            return True
        except (GithubException, RequestException, AttributeError) as e:
            get_logger().exception(f"Failed to auto-approve, error: {e}")
            return False

    def revoke_auto_approval(self, reason: str) -> bool:
        """Dismiss the approvals PR-Agent gave automatically; True when none remains.

        Only reviews carrying the auto-approval marker count: with a personal token or the
        shared Actions identity, the same login also holds approvals PR-Agent did not create.
        """
        try:
            reviews = list(self.pr.get_reviews())
        except (GithubException, RequestException, AttributeError) as e:
            get_logger().exception(f"Failed to list reviews to dismiss PR-Agent approvals, error: {e}")
            return False
        all_dismissed = True
        for review in reviews:
            try:
                if (review.state == "APPROVED"
                        and comment_matches_identity(review.body, PRApprovalIdentity.AUTO.value)
                        and self.is_comment_authored_by_pr_agent(review)):
                    review.dismiss(reason)
            except (GithubException, RequestException, AttributeError, RuntimeError) as e:
                get_logger().exception(f"Failed to dismiss a PR-Agent approval, error: {e}")
                all_dismissed = False
        return all_dismissed

    def _is_own_check_run(self, run, own_app_login: str) -> bool:
        """Return whether `run` was published by the running PR-Agent app.

        The check run's app slug is compared against the identity this
        deployment resolves for itself (`_resolve_app_login()`), so a
        self-hosted app under any slug is recognised and a foreign run
        that merely reuses one of PR-Agent's check names is not. When the
        identity cannot be resolved, nothing is skipped: guessing would
        reintroduce the slug matching this replaces. The GitHub Action
        deployment is not covered here — its app is `github-actions`,
        shared with every other workflow, so its own runs are recognised
        by the stamped workflow run id instead (`_is_current_action_run`).
        """
        if not own_app_login:
            return False
        app = getattr(run, "app", None)
        app_slug = (getattr(app, "slug", "") or "").lower() if app else ""
        if not app_slug:
            return False
        return f"{app_slug}[bot]" == own_app_login.lower()

    def _get_head_push_time(self, repo, sha: str) -> datetime | None:
        """Return when `sha` was pushed, from the repo push events.

        The head commit's author/committer dates are set by the PR author,
        so a forward-dated commit must never stand in for the push time.
        Push events carry a server-side timestamp instead. Only the most
        recent 300 events are scanned; None means the push was not found
        and the caller must fail closed.

        For a fork PR the pushes land in the fork's event stream, not the
        base repo's, so the events are read from the head repository when
        it differs from `repo`.
        """
        try:
            head_ref = None
            pr = getattr(self, "pr", None)
            head = getattr(pr, "head", None) if pr else None
            if head is not None:
                head_ref = getattr(head, "ref", None)
            expected_ref = f"refs/heads/{head_ref}" if head_ref else None

            events_repo = repo
            head_repo = getattr(head, "repo", None) if head is not None else None
            if head_repo is not None:
                head_full_name = getattr(head_repo, "full_name", None)
                repo_full_name = getattr(repo, "full_name", None)
                if head_full_name and repo_full_name and head_full_name != repo_full_name:
                    events_repo = head_repo

            events = events_repo.get_events() if hasattr(events_repo, "get_events") else []
            for event in islice(events, 300):
                if getattr(event, "type", "") != "PushEvent":
                    continue
                payload = getattr(event, "payload", None) or {}
                if payload.get("head") != sha:
                    continue
                if expected_ref and payload.get("ref") != expected_ref:
                    continue
                pushed_at = getattr(event, "created_at", None)
                if pushed_at:
                    return _ensure_utc(pushed_at)
            return None
        except Exception as e:
            get_logger().debug(f"Could not determine head push time for {sha}: {e}")
            return None

    @staticmethod
    def _is_current_action_run(run, *, jobs_only: bool = False) -> bool:
        current_run_id = os.environ.get("GITHUB_RUN_ID")
        if not current_run_id:
            return False
        html_url = getattr(run, "html_url", "") or ""
        details_url = getattr(run, "details_url", "") or ""
        pattern = f"/actions/runs/{current_run_id}/"
        if jobs_only:
            pattern += "job/"
        if pattern in html_url or pattern in details_url:
            return True
        if jobs_only:
            return False
        external_id = str(getattr(run, "external_id", "") or "")
        return bool(
            external_id and (external_id == str(current_run_id) or external_id.startswith(f"{current_run_id}_"))
        )

    def get_head_ci_status(self, sha: str | None = None) -> str | None:
        """Return the head CI state for `sha` (or the PR head SHA if None).

        Returns 'passed', 'failed', 'pending', 'none', or None if unsupported or on error.
        """
        try:
            target_sha = sha or self.get_pr_head_sha()
            if not target_sha:
                return None

            repo = getattr(self, "repo_obj", None)
            if repo is None:
                try:
                    repo = self.get_repo()
                except Exception:
                    repo = None
            if repo is None:
                return None

            commit = repo.get_commit(target_sha)
            has_checks = False
            has_failure = False
            has_pending = False

            # 1. Evaluate check runs
            check_runs = None
            if hasattr(commit, "get_check_runs"):
                try:
                    check_runs = commit.get_check_runs()
                except (GithubException, RequestException) as e:
                    get_logger().warning(f"Failed to fetch check runs for {target_sha}: {e}")
                    return None

            if check_runs is not None:
                own_app_login = self._resolve_app_login()
                for run in check_runs:
                    # Ignore PR-Agent's own check runs to avoid self-blocking.
                    # The running app's resolved identity is the authenticator:
                    # any workflow can name a job "PR Agent - Review", so a
                    # name alone must never skip a run, or that job's failure
                    # would never count. A self-hosted app under any slug is
                    # recognised the same way.
                    if self._is_own_check_run(run, own_app_login):
                        continue

                    # Leave out the running GitHub Action job so it doesn't keep CI pending
                    status = (getattr(run, "status", "") or "").lower()
                    if self._is_current_action_run(run) and status != "completed":
                        continue

                    has_checks = True
                    conclusion = getattr(run, "conclusion", None)
                    conclusion = conclusion.lower() if isinstance(conclusion, str) else None

                    if status != "completed" or conclusion is None or status in ("queued", "in_progress"):
                        has_pending = True
                    elif conclusion in ("failure", "timed_out", "cancelled", "action_required", "stale"):
                        has_failure = True
                    elif conclusion in ("success", "neutral", "skipped"):
                        pass
                    else:
                        has_failure = True

            # 2. Evaluate combined status API
            combined_status = None
            if hasattr(commit, "get_combined_status"):
                try:
                    combined_status = commit.get_combined_status()
                except (GithubException, RequestException) as e:
                    get_logger().warning(f"Failed to fetch combined status for {target_sha}: {e}")
                    return None

            if combined_status is not None:
                total_count = getattr(combined_status, "total_count", 0) or 0
                if total_count > 0:
                    has_checks = True
                    state = (getattr(combined_status, "state", "") or "").lower()
                    if state in ("failure", "error"):
                        has_failure = True
                    elif state == "pending":
                        has_pending = True
                    elif state == "success":
                        pass

            if not has_checks:
                return "none"
            if has_failure:
                return "failed"
            if has_pending:
                return "pending"
            return "passed"
        except Exception as e:
            get_logger().warning(f"Failed to get head CI status: {e}")
            return None

    def is_head_stale_against_base(self) -> bool | None:
        """Return whether any file in the PR changed on the base branch after the head's last CI run.

        Returns True (stale), False (not stale), or None if unsupported or on error.
        """
        try:
            pr = getattr(self, "pr", None)
            if not pr:
                return None

            diff_files = self.get_diff_files()
            if diff_files is None:
                return None

            pr_filenames = set(self.get_filtered_diff_file_names())
            for f in diff_files:
                fn = getattr(f, "filename", None)
                if fn:
                    pr_filenames.add(fn)
                old_fn = getattr(f, "old_filename", None) or getattr(f, "previous_filename", None)
                if old_fn:
                    pr_filenames.add(old_fn)
            if not pr_filenames:
                return False

            base = getattr(pr, "base", None)
            base_ref = getattr(base, "ref", None)
            if not base_ref:
                return None

            repo = getattr(self, "repo_obj", None)
            if repo is None:
                try:
                    repo = self.get_repo()
                except Exception:
                    repo = None
            if repo is None:
                return None

            # Determine reference timestamp: latest completed CI check or head push time
            ref_dt = None
            sha = self.get_pr_head_sha()
            if sha:
                try:
                    commit = repo.get_commit(sha)
                    if hasattr(commit, "get_check_runs"):
                        own_app_login = self._resolve_app_login()
                        for run in commit.get_check_runs():
                            # Same rule as the CI-status check above: only the
                            # running app's resolved identity authenticates
                            # PR-Agent's own runs. A foreign run that reuses
                            # one of their names must still set the reference
                            # timestamp.
                            if self._is_own_check_run(run, own_app_login):
                                continue
                            status = (getattr(run, "status", "") or "").lower()
                            # The published PR-Agent check also carries the run ID.
                            # Only a completed Actions job should set this timestamp.
                            if self._is_current_action_run(run) and not (
                                status == "completed" and self._is_current_action_run(run, jobs_only=True)
                            ):
                                continue

                            run_dt = getattr(run, "completed_at", None) or getattr(run, "created_at", None)
                            if run_dt:
                                run_dt = _ensure_utc(run_dt)
                                if ref_dt is None or run_dt > ref_dt:
                                    ref_dt = run_dt
                    if ref_dt is None:
                        # No CI timestamp: fall back to when the head was
                        # pushed, never to the commit dates — the PR author
                        # sets both, so a forward-dated commit would fake
                        # freshness. Unknown push time fails closed below.
                        ref_dt = self._get_head_push_time(repo, sha)
                except Exception as e:
                    get_logger().debug(f"Could not determine head reference timestamp: {e}")

            if ref_dt is None:
                return None

            # Query base branch commits since the reference timestamp
            base_commits = repo.get_commits(sha=base_ref, since=ref_dt)
            stale = False
            count = 0
            truncated = False
            for c in base_commits:
                count += 1
                if count > 50:
                    truncated = True
                    break
                c_git = getattr(c, "commit", None)
                c_committer = getattr(c_git, "committer", None)
                c_author = getattr(c_git, "author", None)
                c_dt = getattr(c_committer, "date", None) or getattr(c_author, "date", None)
                if c_dt:
                    c_dt = _ensure_utc(c_dt)
                    if c_dt <= ref_dt:
                        continue

                c_files = getattr(c, "files", None) or []
                for f in c_files:
                    fn = getattr(f, "filename", None)
                    prev_fn = getattr(f, "previous_filename", None)
                    if (fn and fn in pr_filenames) or (prev_fn and prev_fn in pr_filenames):
                        stale = True
                        break
                if stale:
                    break

            if stale:
                return True
            if truncated:
                get_logger().warning("Base commit history reached pagination limit (50); failing closed as unknown")
                return None
            return False
        except Exception as e:
            get_logger().warning(f"Failed to check head staleness: {e}")
            return None

    def are_all_authors_human(self) -> bool | None:
        """Return whether the PR author and every commit author are human (not bot accounts).

        Returns True (all human), False (contains bot account), or None if unsupported or on error.
        """
        try:
            pr = getattr(self, "pr", None)
            if not pr:
                return None

            # 1. Verify PR author
            pr_user = getattr(pr, "user", None)
            if pr_user is None:
                return False

            user_type = getattr(pr_user, "type", "") or ""
            user_login = getattr(pr_user, "login", "") or ""
            if user_type.lower() != "user" or user_login.lower().endswith("[bot]") or "[bot]" in user_login.lower():
                return False

            # 2. Verify all commit authors
            pr_commits_count = getattr(pr, "commits", None)
            if pr_commits_count is not None and isinstance(pr_commits_count, int) and pr_commits_count > 250:
                get_logger().warning("PR commit count exceeds GitHub limit of 250; failing closed as unknown")
                return None

            commits = pr.get_commits()
            commit_count = 0
            for c in commits:
                commit_count += 1
                if commit_count > 250:
                    get_logger().warning("PR commits exceeded 250 limit; failing closed as unknown")
                    return None

                author = getattr(c, "author", None)
                if author is None:
                    # Unlinked GitHub user or unknown author
                    return False

                author_type = getattr(author, "type", "") or ""
                author_login = getattr(author, "login", "") or ""
                if (
                    author_type.lower() != "user"
                    or author_login.lower().endswith("[bot]")
                    or "[bot]" in author_login.lower()
                ):
                    return False

                git_commit = getattr(c, "commit", None)
                if git_commit:
                    git_author = getattr(git_commit, "author", None)
                    if git_author:
                        email = getattr(git_author, "email", "") or ""
                        name = getattr(git_author, "name", "") or ""
                        if email.lower().endswith("[bot]@users.noreply.github.com") or name.lower().endswith("[bot]"):
                            return False

            return True
        except Exception as e:
            get_logger().warning(f"Failed to check if authors are human: {e}")
            return None

    def calc_pr_statistics(self, pull_request_data: dict):
            return {}

    def validate_comments_inside_hunks(self, code_suggestions):
        """
        validate that all committable comments are inside PR hunks - this is a must for committable comments in GitHub
        """
        code_suggestions_copy = copy.deepcopy(code_suggestions)
        diff_files = self.get_diff_files()
        RE_HUNK_HEADER = re.compile(
            r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[ ]?(.*)")

        diff_files = set_file_languages(diff_files)

        for suggestion in code_suggestions_copy:
            try:
                relevant_file_path = suggestion['relevant_file']
                for file in diff_files:
                    if file.filename == relevant_file_path:

                        # generate on-demand the patches range for the relevant file
                        patch_str = file.patch
                        if not hasattr(file, 'patches_range'):
                            file.patches_range = []
                            patch_lines = patch_str.splitlines()
                            for line in patch_lines:
                                if line.startswith('@@'):
                                    match = RE_HUNK_HEADER.match(line)
                                    # identify hunk header
                                    if match:
                                        section_header, size1, size2, start1, start2 = extract_hunk_headers(match)
                                        file.patches_range.append({'start': start2, 'end': start2 + size2 - 1})

                        patches_range = file.patches_range
                        comment_start_line = suggestion.get('relevant_lines_start', None)
                        comment_end_line = suggestion.get('relevant_lines_end', None)
                        original_suggestion = suggestion.get('original_suggestion', None) # needed for diff code
                        if not comment_start_line or not comment_end_line:
                            continue
                        if (
                            not original_suggestion
                            and replace_suggestion_blocks(suggestion["body"], "") != suggestion["body"]
                        ):
                            # moving a committable block would apply it to another line
                            continue

                        # check if the comment is inside a valid hunk
                        is_valid_hunk = False
                        min_distance = float('inf')
                        patch_range_min = None
                        # find the hunk that contains the comment, or the closest one
                        for patch_range in patches_range:
                            d1 = comment_start_line - patch_range['start']
                            d2 = patch_range['end'] - comment_end_line
                            if d1 >= 0 and d2 >= 0:  # found a valid hunk
                                is_valid_hunk = True
                                min_distance = 0
                                patch_range_min = patch_range
                                break
                            else:  # comment overlaps, encloses or lies near the hunk
                                d1_clip = abs(min(0, d1))
                                d2_clip = abs(min(0, d2))
                                d = max(d1_clip, d2_clip)
                                if d < min_distance:
                                    patch_range_min = patch_range
                                    min_distance = min(min_distance, d)
                        if not is_valid_hunk:
                            # 10 lines - a reasonable distance to consider the comment inside the hunk
                            if min_distance < 10:
                                # clamp both ends into the hunk: a suggestion wholly above or below it
                                # would otherwise get start > end and be dropped by the publisher
                                new_start = min(max(suggestion['relevant_lines_start'], patch_range_min['start']),
                                                patch_range_min['end'])
                                new_end = max(min(suggestion['relevant_lines_end'], patch_range_min['end']), new_start)
                                if original_suggestion:
                                    # make the suggestion non-committable, yet multi line
                                    body = suggestion['body'].strip()

                                    # present new diff code in collapsible
                                    existing_code = original_suggestion['existing_code'].rstrip(" \t\r\n") + "\n"
                                    improved_code = original_suggestion['improved_code'].rstrip(" \t\r\n") + "\n"
                                    diff = difflib.unified_diff(existing_code.split('\n'),
                                                                improved_code.split('\n'), n=999)
                                    patch_orig = "\n".join(diff)
                                    patch = "\n".join(split_diff_lines(patch_orig)[5:]).strip('\n').rstrip(" \t\r\n")
                                    fence = get_suggestion_fence(patch)
                                    diff_code = (
                                        f"\n\n<details><summary>New proposed code:</summary>\n\n"
                                        f"{fence}diff\n{patch}\n{fence}\n\n</details>"
                                    )
                                    # replace ```suggestion ... ``` with diff_code:
                                    body = replace_suggestion_blocks(body, diff_code)
                                    suggestion['body'] = body
                                suggestion['relevant_lines_start'] = new_start
                                suggestion['relevant_lines_end'] = new_end
                                get_logger().info(f"Comment was moved to a valid hunk, "
                                                  f"start_line={new_start}, end_line={new_end}, file={file.filename}")
                            else:
                                get_logger().error(f"Comment is not inside a valid hunk, "
                                                   f"start_line={suggestion['relevant_lines_start']}, "
                                                   f"end_line={suggestion['relevant_lines_end']}, "
                                                   f"file={file.filename}")
            except (KeyError, TypeError, IndexError, AttributeError, re.error) as e:
                # re.error subclasses Exception directly, so none of the types above cover a
                # pattern that fails to compile or substitute.
                get_logger().error(f"Failed to process patch for committable comment, error: {e}")
        return code_suggestions_copy

    #Clone related
    def _prepare_clone_url_with_token(self, repo_url_to_clone: str) -> str | None:
        scheme = "https://"

        #For example, to clone:
        #https://github.com/Codium-ai/pr-agent-pro.git
        #Need to embed inside the github token:
        #https://<token>@github.com/Codium-ai/pr-agent-pro.git

        github_token = self.auth.token
        github_base_url = self.base_url_html
        if not all([github_token, github_base_url]):
            get_logger().error("Either missing auth token or missing base url")
            return None
        if scheme not in github_base_url:
            get_logger().error(f"Base url: {redact_credentials(github_base_url)} is missing prefix: {scheme}")
            return None
        github_com = github_base_url.split(scheme)[1]  # e.g. 'github.com' or github.<org>.com
        if not github_com:
            get_logger().error(f"Base url: {redact_credentials(github_base_url)} has an empty base url")
            return None
        if github_com not in repo_url_to_clone:
            get_logger().error(f"url to clone: {redact_credentials(repo_url_to_clone)} "
                               f"does not contain {redact_credentials(github_base_url)}")
            return None
        repo_full_name = repo_url_to_clone.split(github_com)[-1]
        if not repo_full_name:
            get_logger().error(f"url to clone: {redact_credentials(repo_url_to_clone)} is malformed")
            return None

        clone_url = scheme
        if self.deployment_type == 'app':
            clone_url += "git:"
        clone_url += f"{github_token}@{github_com}{repo_full_name}"
        return clone_url
