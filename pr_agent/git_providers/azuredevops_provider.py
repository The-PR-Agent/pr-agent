from __future__ import annotations

import datetime as _dt
import difflib
import re
from collections.abc import Iterator
from types import SimpleNamespace
from urllib.parse import quote, unquote, urlparse
from uuid import UUID

from requests.exceptions import RequestException

from pr_agent.agent.request_policy import policy_metadata, policy_value
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo

from ..algo.comment_identity import (
    PRCodeSuggestionsIdentity,
    add_comment_identity,
    comment_matches_any_identity,
    comment_matches_identity,
    format_pr_code_suggestions_header,
    get_pr_review_comment_identifiers,
)
from ..algo.file_filter import filter_ignored
from ..algo.git_patch_processing import count_patch_lines, split_diff_lines
from ..algo.inline_comment_dedup import (
    KEY_ISSUE_LOCATION_MARKER_RE,
    body_with_markers,
    code_fingerprint,
    full_body_fingerprint,
    get_inline_comment_store,
    has_marker,
)
from ..algo.language_handler import is_valid_file
from ..algo.suggestion_checks import get_patch_range_lines
from ..algo.utils import (
    find_line_number_of_relevant_line_in_file,
    load_large_diff,
    replace_suggestion_blocks,
)
from ..config_loader import get_settings, get_verbosity_level
from ..log import get_logger
from .git_provider import (
    DISCUSSION_CONTEXT_MAX_MESSAGE_CHARS,
    DISCUSSION_CONTEXT_MAX_REPLIES,
    CodeSuggestionThread,
    GitProvider,
    IncrementalPR,
    cache_languages,
)

AZURE_DEVOPS_AVAILABLE = True
ADO_APP_CLIENT_DEFAULT_ID = "499b84ac-1321-427f-aa17-267ca6975798/.default"
AZURE_AGENT_RESPONSE_MARKER = "<!-- pr-agent-response -->"
AZURE_AGENT_PROGRESS_MARKER = "<!-- pr-agent-progress -->"
MAX_PR_DESCRIPTION_AZURE_LENGTH = 4000-1
_FALLBACK_SUGGESTION_PATH_RE = re.compile(
    r"^`(?P<path>[^`]+)` \(lines (?P<start>\d+)-(?P<end>\d+)\)",
    re.MULTILINE,
)
_SUGGESTIONS_HEADER_PREFIX = "## PR Code Suggestions"
_FALLBACK_SUGGESTIONS_HEADER = "## Unanchored Code Suggestions"

# Merge recommendation checks.
AZURE_BUILD_POLICY_TYPE_ID = "0609b952-1397-4640-95ec-e00a01b2c241"  # Build validation
AZURE_STATUS_POLICY_TYPE_ID = "cbdc66da-9728-4af8-aada-9a5a32e4a226"  # Status check
_AZURE_POLICY_CI_STATES = {
    "approved": "passed",
    "notApplicable": None,
    "queued": "pending",
    "running": "pending",
    "rejected": "failed",
    "broken": "failed",
}
_AZURE_STATUS_CI_STATES = {
    "succeeded": "passed",
    "notApplicable": None,
    "pending": "pending",
    "notSet": "pending",
    "failed": "failed",
    "error": "failed",
}
MAX_AZURE_VERDICT_FILES = 300
MAX_AZURE_PR_COMMITS = 250
AZURE_COMMIT_DIFFS_PAGE = 1000
MAX_AZURE_BASE_CHANGES = 5000


_NOT_FOUND_MESSAGE_RE = re.compile(
    r"(?i)\b(?:http(?:/\d(?:\.\d)?)?\s+404|"
    r"status(?:_?code|\s+code)?(?:\s*[:=]\s*|\s+(?:is\s+)?)404|"
    r"returned\s+(?:a\s+)?404\s+status\s+code|"
    r"404(?:\s*[:)]\s*|\s+)(?:not\s+found|status\s+code))\b"
)


def _is_not_found_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is not None:
        return status_code == 404
    if getattr(error, "type_key", None) == "GitItemNotFoundException":
        return True
    return _NOT_FOUND_MESSAGE_RE.search(str(error)) is not None


def _is_code_suggestion_body(body: str) -> bool:
    return "```suggestion" in body or "```diff" in body


try:
    # noinspection PyUnresolvedReferences
    from azure.devops.connection import Connection

    # noinspection PyUnresolvedReferences
    from azure.devops.released.git import (
        Comment,
        CommentPosition,
        CommentThread,
        CommentThreadContext,
        GitBaseVersionDescriptor,
        GitClient,
        GitPullRequest,
        GitTargetVersionDescriptor,
        GitVersionDescriptor,
    )
    from azure.devops.released.work_item_tracking import WorkItemTrackingClient

    # noinspection PyUnresolvedReferences
    from azure.identity import DefaultAzureCredential
    from msrest.authentication import BasicAuthentication
    from msrest.exceptions import ClientException
except ImportError:
    AZURE_DEVOPS_AVAILABLE = False


def _to_naive_utc(dt):
    if dt is None:
        return None
    if getattr(dt, "tzinfo", None) is not None:
        return dt.astimezone(_dt.UTC).replace(tzinfo=None)
    return dt


class _AzureCommitInner:
    def __init__(self, raw):
        self.message = getattr(raw, "comment", "") or ""
        author = getattr(raw, "author", None)
        author_date = _to_naive_utc(getattr(author, "date", None)) if author else None
        committer = getattr(raw, "committer", None)
        committer_date = _to_naive_utc(getattr(committer, "date", None)) if committer else None
        # PRReviewer compares the last-seen commit's author date with a datetime, so a commit
        # that has only a committer date also gets it as its author date.
        self.author = type("_AzureAuthor", (), {"date": author_date or committer_date})()
        self.committer = type("_AzureCommitter", (), {"date": committer_date})()


class _AzureCommitAdapter:
    """Mimics PyGithub `Commit` shape (.sha, .commit.author.date, .commit.committer.date, .commit.message, .parents)."""

    def __init__(self, raw):
        self.sha = raw.commit_id
        self.commit_id = raw.commit_id
        self.commit = _AzureCommitInner(raw)
        self.parents = list(getattr(raw, "parents", None) or [])


def _get_azure_change_path(change):
    try:
        item = change["item"]
    except (KeyError, TypeError):
        item = getattr(change, "item", None)
        if item is None:
            additional = getattr(change, "additional_properties", None) or {}
            item = additional.get("item") or {}

    if isinstance(item, dict):
        if item.get("gitObjectType", item.get("git_object_type")) == "tree":
            return None
        return item.get("path")

    if getattr(item, "git_object_type", getattr(item, "gitObjectType", None)) == "tree":
        return None
    return getattr(item, "path", None)


def _get_azure_change_old_path(change):
    additional = change if isinstance(change, dict) else getattr(change, "additional_properties", None)
    if not isinstance(additional, dict):
        additional = {}

    for attribute, serialized_attribute in (
        ("original_path", "originalPath"),
        ("source_server_item", "sourceServerItem"),
    ):
        values = (
            getattr(change, attribute, None),
            getattr(change, serialized_attribute, None),
            additional.get(serialized_attribute),
            additional.get(attribute),
        )
        for value in values:
            if isinstance(value, str) and value.strip():
                return value
    return None


def _get_azure_change_type(change):
    additional = change if isinstance(change, dict) else getattr(change, "additional_properties", None)
    if not isinstance(additional, dict):
        additional = {}

    for value in (
        getattr(change, "change_type", None),
        getattr(change, "changeType", None),
        additional.get("changeType"),
        additional.get("change_type"),
    ):
        if isinstance(value, str) and value.strip():
            return value
    return "Unknown"


def _enum_value(value) -> str:
    """An Azure SDK enum as its wire value, from `"approved"` or `"PolicyEvaluationStatus.approved"`."""
    return str(getattr(value, "value", value) or "").split(".")[-1]


def _is_ci_policy(configuration) -> bool:
    """An enabled build validation or status check policy, required or optional."""
    if configuration is None or configuration.is_deleted or configuration.is_enabled is False:
        return False
    type_id = str(getattr(getattr(configuration, "type", None), "id", "") or "").lower()
    return type_id in (AZURE_BUILD_POLICY_TYPE_ID, AZURE_STATUS_POLICY_TYPE_ID)


def _azure_identity_is_human(identity) -> bool | None:
    """True for an Entra or Microsoft account user, False for anything else, None without a descriptor."""
    if identity is None:
        return False
    if getattr(identity, "is_container", False):
        return False
    unique_name = (getattr(identity, "unique_name", "") or "").lower()
    display_name = (getattr(identity, "display_name", "") or "").lower()
    if unique_name.startswith("build\\") or "build service" in display_name or "[bot]" in display_name:
        return False
    descriptor = getattr(identity, "descriptor", None)
    if not isinstance(descriptor, str) or "." not in descriptor:
        return None
    return descriptor.split(".", 1)[0].lower() in ("aad", "msa")


class AzureDevopsProvider(GitProvider):

    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        source = self.pr.source_ref_name
        target = self.pr.target_ref_name
        return policy_metadata(title=self.pr.title, sender=policy_value(self.pr, "created_by", "unique_name"),
                               repo_full_name=f"{self.workspace_slug}/{self.repo_slug}",
                               source_branch=source.removeprefix("refs/heads/") if source else None,
                               target_branch=target.removeprefix("refs/heads/") if target else None,
                               labels=self.get_pr_labels() if "labels" in required_fields else ())

    _INCREMENTAL_ANCHOR_PREFIXES = {
        "review": get_pr_review_comment_identifiers(full=True, incremental=True),
        "suggestions": (
            PRCodeSuggestionsIdentity.SUMMARY.value,
            PRCodeSuggestionsIdentity.NO_SUGGESTIONS.value,
            PRCodeSuggestionsIdentity.UNANCHORED.value,
            _SUGGESTIONS_HEADER_PREFIX,
            _FALLBACK_SUGGESTIONS_HEADER,
            "**Suggestion:**",
        ),
    }
    _AGENT_COMMENT_IDENTIFIERS = get_pr_review_comment_identifiers(full=True, incremental=True) + (
        PRCodeSuggestionsIdentity.SUMMARY.value,
        PRCodeSuggestionsIdentity.NO_SUGGESTIONS.value,
        PRCodeSuggestionsIdentity.UNANCHORED.value,
        _SUGGESTIONS_HEADER_PREFIX,
        _FALLBACK_SUGGESTIONS_HEADER,
    )

    def __init__(
            self, pr_url: str | None = None, incremental: bool | None = False
    ):
        if not AZURE_DEVOPS_AVAILABLE:
            raise ImportError(
                "Azure DevOps provider is not available. Install it with `pip install 'pr-agent[azure]'`."
            )

        self._azure_devops_connection = None
        self._authenticated_agent_id = None
        self.azure_devops_client, self.azure_devops_board_client = self._get_azure_devops_client()
        self.diff_files = None
        self._diff_path_map = None
        self._pr_iteration_changes_cache = None
        self.workspace_slug = None
        self.repo_slug = None
        self.repo = None
        self.pr_num = None
        self.pr = None
        self.temp_comments = []
        self.incremental = incremental
        self.unreviewed_files_map = {}
        self._incremental_unfiltered_files = None
        self.pr_commits = None
        self.previous_review = None
        self._published_inline_comment_bodies = []
        self._inline_comment_store = None
        self._threads_cache = None
        if pr_url:
            self.set_pr(pr_url)

    def _resolve_diff_file_path(self, relevant_file: str) -> str | None:
        if not isinstance(relevant_file, str) or not relevant_file.strip():
            return None
        relevant_file = relevant_file.strip().strip("`").strip()
        if not relevant_file:
            return None
        path_map = getattr(self, "_diff_path_map", None)
        if path_map is None or getattr(self, "diff_files", None) is None:
            diff_paths = [f.filename for f in (self.get_diff_files() or []) if f.filename]
            path_map = {path: path for path in diff_paths}
            for path in diff_paths:
                path_map.setdefault(path.lstrip("/"), path)
            if getattr(self, "diff_files", None) is not None:
                self._diff_path_map = path_map
        return path_map.get(relevant_file) or path_map.get(relevant_file.lstrip("/"))

    def _get_suggestion_end_offset(
        self, relevant_file: str, relevant_lines_end: int, relevant_lines_start: int | None = None
    ) -> int | None:
        start_line = relevant_lines_end if relevant_lines_start is None else relevant_lines_start
        if start_line < 1 or relevant_lines_end < start_line:
            return None
        diff_files = self.diff_files if getattr(self, "diff_files", None) is not None else self.get_diff_files()
        for file in diff_files or []:
            if file.filename != relevant_file:
                continue
            if isinstance(file.head_file, str) and file.head_file and getattr(file, "head_file_is_complete", True):
                lines = split_diff_lines(file.head_file)
                if relevant_lines_end > len(lines):
                    return None
                line = lines[relevant_lines_end - 1]
            else:
                patch_lines = get_patch_range_lines(file.patch, start_line, relevant_lines_end)
                if patch_lines is None:
                    return None
                line = patch_lines[-1]
            return len(line.encode("utf-16-le")) // 2 + 1
        return None

    @staticmethod
    def _render_suggestion_as_diff(body: str, original_suggestion: dict | None) -> str:
        """A PR-level comment has no lines for a ```suggestion fence to replace, so Azure DevOps
        shows the fence as a raw block. Replace it with a diff block, the same way the Bitbucket
        providers do."""
        if not original_suggestion:
            return body
        try:
            existing_code = original_suggestion['existing_code'].rstrip(" \t\r\n") + "\n"
            improved_code = original_suggestion['improved_code'].rstrip(" \t\r\n") + "\n"
            diff = difflib.unified_diff(existing_code.split('\n'),
                                        improved_code.split('\n'), n=999)
            patch_orig = "\n".join(diff)
            patch = "\n".join(split_diff_lines(patch_orig)[5:]).strip('\n').rstrip(" \t\r\n")
            if not patch.strip():
                return body
            diff_code = f"\n\n```diff\n{patch}\n```"
            return replace_suggestion_blocks(body, diff_code)
        except Exception as e:
            get_logger().exception(f"Azure failed to render a code suggestion as a diff, error: {e}")
            return body

    @staticmethod
    def _fallback_suggestion_section(suggestion: dict, reason: str) -> str:
        relevant_file = str(suggestion["relevant_file"]).strip().strip("`").strip().replace("`", "")
        location = (f"`{relevant_file}` "
                    f"(lines {suggestion['relevant_lines_start']}-{suggestion['relevant_lines_end']})")
        return f"{location} - {reason}\n\n{suggestion['body']}"

    @staticmethod
    def _fallback_suggestion_body(section: str, match: re.Match) -> str:
        """Extract the suggestion body from a fallback section."""
        body_start = section.find("\n\n", match.end())
        if body_start == -1:
            return section
        return section[body_start + 2:]

    def _publish_fallback_suggestions(self, suggestions: list[tuple[dict, str]]) -> list[dict]:
        prepared = []
        for suggestion, reason in suggestions:
            try:
                suggestion = {**suggestion, "body": self._render_suggestion_as_diff(
                    suggestion["body"], suggestion.get("original_suggestion"))}
                prepared.append((suggestion, self._fallback_suggestion_section(suggestion, reason)))
            except (KeyError, TypeError) as e:
                get_logger().warning(f"Could not format Azure code suggestion fallback, error: {e}")
        if not prepared:
            return []
        header = add_comment_identity(
            format_pr_code_suggestions_header(),
            PRCodeSuggestionsIdentity.UNANCHORED.value,
        )
        try:
            self.publish_comment(
                f"{header}\n\n" + "\n\n---\n\n".join(
                    section for _, section in prepared
                )
            )
        except Exception as e:
            get_logger().exception(f"Azure failed to publish code suggestion fallback, error: {e}")
            published = []
            for suggestion, section in prepared:
                try:
                    self.publish_comment(f"{header}\n\n{section}")
                except Exception as fallback_error:
                    get_logger().exception(
                        f"Azure failed to publish code suggestion fallback, error: {fallback_error}")
                else:
                    published.append(suggestion)
            return published
        return [suggestion for suggestion, _ in prepared]

    def publish_code_suggestions(self, code_suggestions: list) -> bool:
        """
        Publishes code suggestions as comments on the PR.
        """
        publishable_count = 0
        published_count = 0
        skipped_duplicate_count = 0
        fallback_suggestions = []
        dedup_enabled = get_settings().get("config.persistent_inline_comments", False)
        store = get_inline_comment_store(self) if dedup_enabled else None
        local_fingerprints = set()
        status = get_settings().azure_devops.get("default_comment_status", "closed")
        for suggestion in code_suggestions:
            try:
                body = suggestion["body"]
                relevant_file = suggestion["relevant_file"]
                relevant_lines_start = suggestion["relevant_lines_start"]
                relevant_lines_end = suggestion["relevant_lines_end"]
            except (KeyError, TypeError) as e:
                get_logger().warning(f"Could not parse Azure code suggestion, error: {e}")
                continue

            if (not isinstance(body, str) or not isinstance(relevant_file, str)
                    or not isinstance(relevant_lines_start, int) or isinstance(relevant_lines_start, bool)
                    or not isinstance(relevant_lines_end, int) or isinstance(relevant_lines_end, bool)):
                get_logger().warning("Could not parse Azure code suggestion, invalid value types")
                continue

            if not relevant_file.strip().strip("`").strip():
                get_logger().warning("Could not parse Azure code suggestion, relevant_file is empty")
                continue

            if relevant_lines_start < 1:
                get_logger().warning(
                    f"Failed to publish code suggestion, relevant_lines_start is {relevant_lines_start}")
                continue

            if relevant_lines_end < relevant_lines_start:
                get_logger().warning(f"Failed to publish code suggestion, "
                                       f"relevant_lines_end is {relevant_lines_end} and "
                                       f"relevant_lines_start is {relevant_lines_start}")
                continue

            has_suggestion_fence = "```suggestion" in body

            publishable_count += 1
            fallback_to_pr_comment = suggestion.get("fallback_to_pr_comment", True)
            fingerprint_file = relevant_file.strip().strip("`").strip().lstrip("/")
            fingerprint_anchor = f"{relevant_lines_start}-{relevant_lines_end}"
            body_fp = None
            code_fp = None
            published_body = body
            should_mark = store is not None and not has_marker(body)
            fingerprints = set()
            if should_mark:
                body_fp = full_body_fingerprint(fingerprint_file, fingerprint_anchor, body)
                code_fp = code_fingerprint(fingerprint_file, fingerprint_anchor, body)
                fingerprints.add(body_fp)
                if code_fp is not None:
                    fingerprints.add(code_fp)
                if any(store.seen(fingerprint) or fingerprint in local_fingerprints
                       for fingerprint in fingerprints):
                    skipped_duplicate_count += 1
                    continue

            resolved_file = self._resolve_diff_file_path(relevant_file)
            if not resolved_file:
                if should_mark:
                    published_body = body_with_markers(body, body_fp, code_fp)
                if fallback_to_pr_comment:
                    local_fingerprints.update(fingerprints)
                    get_logger().warning(f"Could not match '{relevant_file}' to a file in the PR diff, "
                                         f"publishing the suggestion as a PR-level comment")
                    fallback_suggestion = dict(suggestion)
                    fallback_suggestion["body"] = published_body
                    fallback_suggestions.append(
                        (fallback_suggestion, "could not be anchored to a file in the PR diff")
                    )
                else:
                    get_logger().warning(f"Could not match '{relevant_file}' to a file in the PR diff")
                continue

            end_offset = 1
            if has_suggestion_fence:
                end_offset = self._get_suggestion_end_offset(
                    resolved_file, relevant_lines_end, relevant_lines_start
                )
                if end_offset is None:
                    if fallback_to_pr_comment:
                        if should_mark:
                            published_body = body_with_markers(body, body_fp, code_fp)
                            local_fingerprints.update(fingerprints)
                        get_logger().warning(
                            f"Could not resolve the full suggestion range in '{resolved_file}', "
                            f"publishing the suggestion as a PR-level comment")
                        fallback_suggestion = dict(suggestion)
                        fallback_suggestion["body"] = published_body
                        fallback_suggestions.append(
                            (fallback_suggestion, "could not resolve the complete line range in the PR diff"))
                    else:
                        get_logger().warning(
                            f"Could not resolve the full suggestion range in '{resolved_file}'")
                    continue

            if should_mark:
                published_body = body_with_markers(body, body_fp, code_fp)
                local_fingerprints.update(fingerprints)

            thread_context = CommentThreadContext(
                file_path=resolved_file,
                right_file_start=CommentPosition(offset=1, line=relevant_lines_start),
                right_file_end=CommentPosition(offset=end_offset, line=relevant_lines_end))
            comment = Comment(content=published_body, comment_type=1)
            thread = CommentThread(comments=[comment], thread_context=thread_context, status=status)
            try:
                self.azure_devops_client.create_thread(
                    comment_thread=thread,
                    project=self.workspace_slug,
                    repository_id=self.repo_slug,
                    pull_request_id=self.pr_num
                )
            except Exception as e:
                get_logger().exception(
                    "Azure failed to publish code suggestion, error: {error}",
                    error=e,
                    suggestion=suggestion,
                )
                if fallback_to_pr_comment:
                    fallback_suggestion = dict(suggestion)
                    fallback_suggestion["body"] = published_body
                    fallback_suggestions.append(
                        (fallback_suggestion, "could not be published as an inline comment")
                    )
            else:
                published_count += 1
                self._threads_cache = None
                if store is not None:
                    store.add(body_fp)
                    store.add(code_fp)
                    store.add_body(published_body)
                recent_bodies = getattr(self, "_published_inline_comment_bodies", None)
                if recent_bodies is None:
                    recent_bodies = []
                    self._published_inline_comment_bodies = recent_bodies
                if published_body not in recent_bodies:
                    recent_bodies.append(published_body)
        if fallback_suggestions:
            published_fallbacks = self._publish_fallback_suggestions(fallback_suggestions)
            published_count += len(published_fallbacks)
            if store is not None:
                for suggestion in published_fallbacks:
                    store.add_body(suggestion["body"])
        return published_count > 0 or publishable_count == skipped_duplicate_count

    def reply_to_comment_from_comment_id(self, thread_id: int, body: str, is_temporary: bool = False) -> Comment:
        return self.reply_to_thread(thread_id, body, is_temporary)

    def get_pr_description_full(self) -> str:
        return self.pr.description

    def edit_comment(self, comment: Comment, body: str):
        try:
            self.azure_devops_client.update_comment(
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                thread_id=comment.thread_id,
                comment_id=comment.id,
                comment=Comment(content=body),
                project=self.workspace_slug,
            )
            self._threads_cache = None
            return True
        except Exception as e:
            get_logger().exception(f"Failed to edit comment, error: {e}")
            return False

    def remove_comment(self, comment: Comment):
        try:
            self.azure_devops_client.delete_comment(
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                thread_id=comment.thread_id,
                comment_id=comment.id,
                project=self.workspace_slug,
            )
            self._threads_cache = None
        except Exception as e:
            get_logger().exception(f"Failed to remove comment, error: {e}")

    def publish_labels(self, pr_types) -> bool:
        # pr_types is the complete label set. Azure DevOps has no call that replaces the set, so
        # remove the current labels that are not in it, then create the ones that are missing.
        try:
            current_labels = self.azure_devops_client.get_pull_request_labels(
                project=self.workspace_slug,
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
            )
            for label in current_labels:
                if label.name not in pr_types:
                    # By id: names such as "Review effort 2/5" contain a slash, and this call puts
                    # its label argument in the URL path.
                    self.azure_devops_client.delete_pull_request_labels(
                        repository_id=self.repo_slug,
                        pull_request_id=self.pr_num,
                        label_id_or_name=label.id,
                        project=self.workspace_slug,
                    )
            current_names = {label.name for label in current_labels}
            for pr_type in pr_types:
                if pr_type in current_names:
                    continue
                self.azure_devops_client.create_pull_request_label(
                    label={"name": pr_type},
                    project=self.workspace_slug,
                    repository_id=self.repo_slug,
                    pull_request_id=self.pr_num,
                )
        except Exception as e:
            get_logger().warning(f"Failed to publish labels, error: {e}")
            return False
        return True

    def get_pr_labels(self, update=False):
        try:
            labels = self.azure_devops_client.get_pull_request_labels(
                project=self.workspace_slug,
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
            )
            return [label.name for label in labels]
        except Exception as e:
            get_logger().exception(f"Failed to get labels, error: {e}")
            return None

    def is_supported(self, capability: str) -> bool:
        if capability in ("head_ci_status", "head_staleness", "author_human_check"):
            return False
        return True


    def supports_threaded_pr_questions(self) -> bool:
        return True

    def supports_line_question_history(self) -> bool:
        return True

    def supports_thread_resolution(self) -> bool:
        return True

    def supports_linked_work_item_tickets(self) -> bool:
        return True

    def set_pr(self, pr_url: str):
        self.diff_files = None
        self._latest_commit_url = None
        self._diff_path_map = None
        self._pr_iteration_changes_cache = None
        self._languages = None
        self.pr_commits = None
        self.previous_review = None
        self.unreviewed_files_map = {}
        self._incremental_unfiltered_files = None
        self.temp_comments = []
        self._published_inline_comment_bodies = []
        self._inline_comment_store = None
        self._threads_cache = None
        self.pr_url = pr_url
        self.workspace_slug, self.repo_slug, self.pr_num = self._parse_pr_url(pr_url)
        self.pr = self._get_pr()

    def get_incremental_commits(self, incremental=None, kind: str = "review"):
        if incremental is None:
            incremental = IncrementalPR(False)
        was_incremental = (
            bool(getattr(getattr(self, "incremental", None), "is_incremental", False))
            or bool(getattr(self, "unreviewed_files_map", None))
            or getattr(self, "_incremental_unfiltered_files", None) is not None
        )
        self.incremental = incremental
        self._incremental_unfiltered_files = None
        if self.incremental.is_incremental or was_incremental:
            # Recompute a diff cached for a different incremental scope.
            self.diff_files = None
            self._diff_path_map = None
            self.unreviewed_files_map = {}
        if self.incremental.is_incremental:
            self._incremental_kind = kind
            self._get_incremental_commits()

    def _get_incremental_commits(self):
        kind = getattr(self, "_incremental_kind", "review")
        prefixes = self._INCREMENTAL_ANCHOR_PREFIXES.get(kind, ())
        self.previous_review = self._find_incremental_anchor(prefixes)
        if not self.previous_review:
            get_logger().info(f"No previous {kind} comment found, will review the entire PR")
            self.incremental.is_incremental = False
            return

        if not self.pr_commits:
            raw = list(self.azure_devops_client.get_pull_request_commits(
                project=self.workspace_slug,
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
            ))
            # Azure returns newest-first; oldest-first matches GitHub iteration order.
            raw.reverse()
            self.pr_commits = [_AzureCommitAdapter(c) for c in raw]

        self.incremental.commits_range = self._get_commit_range()
        if self.incremental.commits_range is None:
            return
        candidate_paths = []
        unfiltered_paths = []
        had_errors = False
        non_merge_seen = False
        for commit in self.incremental.commits_range:
            if len(commit.parents) > 1:
                get_logger().info(f"Skipping merge commit {commit.sha}")
                continue
            non_merge_seen = True
            try:
                changes_obj = self.azure_devops_client.get_changes(
                    project=self.workspace_slug,
                    repository_id=self.repo_slug,
                    commit_id=commit.commit_id,
                )
            except Exception as e:
                had_errors = True
                get_logger().warning(f"Failed to fetch changes for {commit.commit_id}: {e}")
                continue
            for change in (getattr(changes_obj, "changes", None) or []):
                path = _get_azure_change_path(change)
                if path:
                    candidate_paths.append(path)
                    unfiltered_paths.append(path)
                if "rename" in _get_azure_change_type(change).lower():
                    old_path = _get_azure_change_old_path(change)
                    if old_path:
                        unfiltered_paths.append(old_path)

        if had_errors:
            get_logger().warning(
                "Failed to fetch changes for incremental commits; falling back to full review."
            )
            self.incremental.is_incremental = False
            return

        if candidate_paths:
            deduped = list(dict.fromkeys(candidate_paths))
            filtered = filter_ignored(deduped, "azure")
            for path in filtered:
                if is_valid_file(path):
                    self.unreviewed_files_map[path] = path
        elif self.incremental.commits_range and not non_merge_seen:
            get_logger().info(
                "Incremental range only contains merge commits; falling back to full review."
            )
            self.incremental.is_incremental = False
            return

        self._incremental_unfiltered_files = list(dict.fromkeys(unfiltered_paths))

    def _get_commit_range(self):
        last_review_time = _to_naive_utc(getattr(self.previous_review, "created_at", None))
        if last_review_time is None or not self.pr_commits:
            get_logger().info(
                "Cannot compute incremental commit range "
                "(missing previous review timestamp or PR commits); falling back to full review."
            )
            self.incremental.is_incremental = False
            return None
        # Walk newest -> oldest to find the newest commit that predates the previous review
        # (the "last seen" baseline). The new range is then everything positioned after that
        # baseline, sliced by index — not by re-testing each commit's date — so that commits
        # with no date (the adapter allows both dates to be None) are still
        # included rather than silently dropped from the incremental scope.
        last_seen_index = None
        saw_reliable_date = False
        for index in range(len(self.pr_commits) - 1, -1, -1):
            # Prefer the committer date: amend, rebase and cherry-pick keep the author date, so a
            # commit rewritten after the previous review would otherwise count as already seen.
            commit = self.pr_commits[index].commit
            cdate = commit.committer.date or commit.author.date
            if cdate is None:
                continue
            saw_reliable_date = True
            if cdate <= last_review_time:
                last_seen_index = index
                self.incremental.last_seen_commit = self.pr_commits[index]
                break
        if not saw_reliable_date:
            get_logger().info(
                "All PR commit dates are missing; cannot compute incremental range. "
                "Falling back to full review."
            )
            self.incremental.is_incremental = False
            return None
        # No commit predates the previous review, so there is no baseline to diff against.
        # Without it get_diff_files() cannot rebuild the incremental diff and would silently
        # fall back to the full PR diff while still claiming to be incremental — so degrade
        # explicitly to a full review instead.
        if last_seen_index is None:
            get_logger().info(
                "No PR commit predates the previous review (no last-seen baseline commit); "
                "falling back to full review."
            )
            self.incremental.is_incremental = False
            return None
        commits_range = self.pr_commits[last_seen_index + 1:]
        if commits_range:
            self.incremental.first_new_commit = commits_range[0]
        return commits_range

    def get_previous_review(self, *, full: bool, incremental: bool):
        if not (full or incremental):
            raise ValueError("At least one of full or incremental must be True")
        identifiers = get_pr_review_comment_identifiers(full=full, incremental=incremental)
        return self._find_incremental_anchor(identifiers)

    def _find_incremental_anchor(self, identifiers):
        if not identifiers:
            return None
        matches = []
        for comment in self.get_issue_comments():
            body = getattr(comment, "body", None)
            if not body or not comment_matches_any_identity(body, identifiers):
                continue
            try:
                if self.is_comment_authored_by_pr_agent(comment):
                    matches.append(comment)
            except RuntimeError:
                get_logger().debug("Could not verify the author of an Azure DevOps review anchor")
        if not matches:
            return None

        def anchor_time(comment):
            published = _to_naive_utc(getattr(comment, "published_date", None))
            updated = _to_naive_utc(getattr(comment, "last_updated_date", None))
            return max((value for value in (published, updated) if value is not None),
                       default=_dt.datetime.min)

        latest = max(
            matches,
            key=anchor_time,
        )
        latest.html_url = self.get_comment_url(latest)
        latest.created_at = anchor_time(latest)
        return latest

    def get_repo_settings(self):
        settings_files = []
        global_settings = self._get_global_repo_settings()
        if global_settings:
            settings_files.append(("global", global_settings))
        try:
            contents = self.azure_devops_client.get_item_content(
                repository_id=self.repo_slug,
                project=self.workspace_slug,
                download=False,
                include_content_metadata=False,
                include_content=True,
                path=".pr_agent.toml",
            )
            settings_files.append(("local", b"".join(list(contents))))
        except Exception as e:
            # GitItemNotFoundException is the normal case here, a repository with no
            # .pr_agent.toml, so it is not reported as a failure. It is not proof the file
            # is absent though: Azure raises the same exception when the token lacks read
            # permission for the path, which would silently drop the repository settings.
            # The cause cannot be told apart from the exception, so leave a trace at a
            # level that costs nothing per run and surfaces when someone goes looking.
            if _is_not_found_error(e):
                get_logger().debug(
                    f"No repository .pr_agent.toml was read for {self.repo_slug}; it is absent or "
                    f"not readable by this token, error: {e}")
            else:
                get_logger().error(
                    f"Failed to get the repository's .pr_agent.toml; it will not be applied for this "
                    f"run, error: {e}")
        return settings_files or ""

    def get_owning_namespace(self) -> str | None:
        # In Azure DevOps the owning namespace is the organization, not the project
        # (the org contains projects which contain repos). It is configured via
        # azure_devops.org, which may be a bare org name or a full collection URL.
        org = get_settings().azure_devops.get("org", None)
        if not org:
            return None
        parsed = urlparse(org)
        if parsed.scheme and parsed.netloc:
            path_first = parsed.path.strip("/").split("/")[0]
            return path_first or parsed.netloc.split(".")[0]
        return str(org)

    def _get_global_settings_cache_key(self, org: str) -> str:
        return f"azure-devops:{org}:{self.workspace_slug}"

    def _fetch_global_repo_settings(self, org, settings_repo):
        # The org-wide settings repository lives in the same project as the current repository
        # (Azure DevOps orgs contain projects, not repos directly, so there is no repo
        # addressable purely from the org name).
        try:
            contents = self.azure_devops_client.get_item_content(
                repository_id=settings_repo,
                project=self.workspace_slug,
                download=False,
                include_content_metadata=False,
                include_content=True,
                path=".pr_agent.toml",
            )
            return b"".join(list(contents))
        except Exception as e:
            if _is_not_found_error(e):
                return ""
            raise

    def get_repo_file_content(self, file_path: str, from_default_branch: bool = False):
        try:
            # Read from the PR target (base) commit, matching the other providers. When
            # from_default_branch is requested, omit the version so the default branch is used.
            if from_default_branch:
                version = None
            else:
                version = GitVersionDescriptor(
                    version=self.pr.last_merge_target_commit.commit_id, version_type="commit"
                )
            item = self.azure_devops_client.get_item(
                repository_id=self.repo_slug,
                path=file_path,
                project=self.workspace_slug,
                version_descriptor=version,
                download=False,
                include_content=True,
            )
            return item.content or ""
        except Exception as e:
            if get_verbosity_level() >= 2:
                get_logger().warning(f"Failed to load repo file: {file_path}, error: {e}")
            if _is_not_found_error(e):
                return ""
            raise

    def get_repo_context_ref(self, from_default_branch: bool = False) -> str | None:
        # The PR target (base) commit is the cached revision; the default branch is selected by
        # omitting the version, so it carries no explicit ref, mirroring get_repo_file_content.
        if from_default_branch:
            return None
        return self.pr.last_merge_target_commit.commit_id

    def get_files(self):
        if (isinstance(getattr(self, "incremental", None), IncrementalPR)
                and self.incremental.is_incremental
                and self.unreviewed_files_map):
            return list(self.unreviewed_files_map.keys())
        return [
            path
            for change in self._get_pr_iteration_changes()
            if (path := _get_azure_change_path(change))
        ]

    def _get_pr_iteration_changes(self):
        cached_changes = getattr(self, "_pr_iteration_changes_cache", None)
        if cached_changes is not None:
            return cached_changes

        iterations = self.azure_devops_client.get_pull_request_iterations(
            repository_id=self.repo_slug,
            pull_request_id=self.pr_num,
            project=self.workspace_slug,
        )
        if not iterations:
            self._pr_iteration_changes_cache = []
            return self._pr_iteration_changes_cache

        iteration_id = iterations[-1].id
        all_changes = []
        skip = 0
        top = 2000
        seen_continuations = set()
        while True:
            page = self.azure_devops_client.get_pull_request_iteration_changes(
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                iteration_id=iteration_id,
                project=self.workspace_slug,
                top=top,
                skip=skip,
                compare_to=0,
            )
            all_changes.extend(getattr(page, "change_entries", None) or [])

            next_skip = getattr(page, "next_skip", None) or 0
            next_top = getattr(page, "next_top", None) or 0
            if next_skip == 0 and next_top == 0:
                break

            continuation = (next_skip, next_top)
            valid_continuation = (
                all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                    for value in continuation)
                and next_skip > skip
                and continuation not in seen_continuations
            )
            if not valid_continuation:
                raise RuntimeError(
                    f"Invalid Azure iteration changes continuation: skip={next_skip}, top={next_top}"
                )
            seen_continuations.add(continuation)
            skip, top = continuation

        self._pr_iteration_changes_cache = all_changes
        return self._pr_iteration_changes_cache

    def get_diff_files(self) -> list[FilePatchInfo]:
        try:

            if self.diff_files is not None:
                return self.diff_files
            self._diff_path_map = None

            if self.pr.last_merge_commit is None or self.pr.last_merge_target_commit is None:
                get_logger().info(
                    f"PR {self.pr_num} has no last_merge_commit/last_merge_target_commit; "
                    f"cannot compute diff files."
                )
                self.diff_files = []
                return []

            base_sha = self.pr.last_merge_target_commit
            head_sha = self.pr.last_merge_commit

            diff_files = []
            diffs = []
            diff_types = {}
            old_paths = {}
            for change in self._get_pr_iteration_changes():
                path = _get_azure_change_path(change)
                if path:
                    diffs.append(path)
                    change_type = _get_azure_change_type(change)
                    diff_types[path] = change_type
                    if "rename" in change_type:
                        old_paths[path] = _get_azure_change_old_path(change)

            # wrong implementation - gets all the files that were changed in any commit in the PR
            # commits = self.azure_devops_client.get_pull_request_commits(
            #     project=self.workspace_slug,
            #     repository_id=self.repo_slug,
            #     pull_request_id=self.pr_num,
            # )
            #
            # diff_files = []
            # diffs = []
            # diff_types = {}

            # for c in commits:
            #     changes_obj = self.azure_devops_client.get_changes(
            #         project=self.workspace_slug,
            #         repository_id=self.repo_slug,
            #         commit_id=c.commit_id,
            #     )
            #     for i in changes_obj.changes:
            #         if i["item"]["gitObjectType"] == "tree":
            #             continue
            #         diffs.append(i["item"]["path"])
            #         diff_types[i["item"]["path"]] = i["changeType"]
            #
            # diffs = list(set(diffs))

            diffs_original = diffs
            diffs = filter_ignored(diffs_original, "azure")
            if diffs_original != diffs:
                try:
                    get_logger().info("Filtered out [ignore] files for pull request:", extra=
                    {"files": diffs_original,  # diffs is just a list of names
                     "filtered_files": diffs})
                except Exception:
                    pass

            incremental_active = (
                isinstance(getattr(self, "incremental", None), IncrementalPR)
                and self.incremental.is_incremental
                and bool(self.unreviewed_files_map)
                and self.incremental.last_seen_commit_sha
            )
            if incremental_active:
                # Both sides of an incremental diff have to come from the source branch. head_sha
                # is the merge commit, i.e. the source branch already merged with the target, while
                # the old side below is read from the source-side last_seen_commit_sha. Diffing
                # those two mixes histories: any target-branch commit that touched a file the new
                # commits also touch is reported as the PR author's work. github_provider reads the
                # new side from pr.head.sha and gitlab_provider from diff_refs head_sha, so both
                # stay on the source branch here too.
                source_head = getattr(self.pr, "last_merge_source_commit", None)
                if source_head is not None:
                    head_sha = source_head
                else:
                    get_logger().warning(
                        f"PR {self.pr_num} has no last_merge_source_commit; the incremental diff keeps "
                        f"the merge commit and may report target-branch changes as the author's"
                    )
                diffs = [f for f in diffs if f in self.unreviewed_files_map]

            invalid_files_names = []
            for file in diffs:
                if not is_valid_file(file):
                    invalid_files_names.append(file)
                    continue

                version = GitVersionDescriptor(
                    version=head_sha.commit_id, version_type="commit"
                )
                new_fetch_failed = False
                original_fetch_failed = False
                try:
                    new_file_content_str = self.azure_devops_client.get_item(
                        repository_id=self.repo_slug,
                        path=file,
                        project=self.workspace_slug,
                        version_descriptor=version,
                        download=False,
                        include_content=True,
                    )

                    new_file_content_str = new_file_content_str.content
                except Exception as error:
                    get_logger().error(
                        "Failed to retrieve new file content of {file} at version {version}",
                        file=file,
                        version=str(version),
                        error=error,
                    )
                    new_file_content_str = ""
                    new_fetch_failed = True

                edit_type = EDIT_TYPE.MODIFIED
                if diff_types[file] == "add":
                    edit_type = EDIT_TYPE.ADDED
                elif diff_types[file] == "delete":
                    edit_type = EDIT_TYPE.DELETED
                elif "rename" in diff_types[file]: # diff_type can be `rename` | `edit, rename`
                    edit_type = EDIT_TYPE.RENAMED

                old_filename = old_paths.get(file) if edit_type == EDIT_TYPE.RENAMED else None
                if edit_type == EDIT_TYPE.RENAMED and old_filename is None:
                    get_logger().warning(
                        f"Azure rename entry for {file} has no usable old path; using empty base content"
                    )

                if incremental_active and not (edit_type == EDIT_TYPE.RENAMED and old_filename is None):
                    inc_version = GitVersionDescriptor(
                        version=self.incremental.last_seen_commit_sha, version_type="commit"
                    )
                    try:
                        inc_original = self.azure_devops_client.get_item(
                            repository_id=self.repo_slug,
                            path=old_filename or file,
                            project=self.workspace_slug,
                            version_descriptor=inc_version,
                            download=False,
                            include_content=True,
                        )
                        original_file_content_str = inc_original.content or ""
                        if edit_type == EDIT_TYPE.ADDED:
                            # A PR-level added file already present at the incremental baseline was
                            # modified in the new commits, so classify it to match the incremental diff.
                            edit_type = EDIT_TYPE.MODIFIED
                    except Exception as error:
                        if edit_type == EDIT_TYPE.ADDED and _is_not_found_error(error):
                            original_file_content_str = ""
                        elif (
                            edit_type == EDIT_TYPE.RENAMED
                            and old_filename != file
                            and _is_not_found_error(error)
                        ):
                            try:
                                inc_original = self.azure_devops_client.get_item(
                                    repository_id=self.repo_slug,
                                    path=file,
                                    project=self.workspace_slug,
                                    version_descriptor=inc_version,
                                    download=False,
                                    include_content=True,
                                )
                                original_file_content_str = inc_original.content or ""
                            except Exception as retry_error:
                                get_logger().warning(
                                    f"Failed to retrieve original of {old_filename} "
                                    f"at {self.incremental.last_seen_commit_sha}; "
                                    f"retry at {file} also failed: {retry_error}"
                                )
                                original_file_content_str = ""
                                original_fetch_failed = True
                        else:
                            get_logger().warning(
                                f"Failed to retrieve original of {old_filename or file} "
                                f"at {self.incremental.last_seen_commit_sha}: {error}"
                            )
                            original_file_content_str = ""
                            original_fetch_failed = True
                elif edit_type == EDIT_TYPE.ADDED or (edit_type == EDIT_TYPE.RENAMED and old_filename is None):
                    original_file_content_str = ""
                else:
                    base_version = GitVersionDescriptor(
                        version=base_sha.commit_id, version_type="commit"
                    )
                    try:
                        base_original = self.azure_devops_client.get_item(
                            repository_id=self.repo_slug,
                            path=old_filename or file,
                            project=self.workspace_slug,
                            version_descriptor=base_version,
                            download=False,
                            include_content=True,
                        )
                        original_file_content_str = base_original.content
                    except Exception as error:
                        get_logger().error(
                            "Failed to retrieve original file content of {file} at version {version}",
                            file=old_filename or file,
                            version=str(base_version),
                            error=error,
                        )
                        original_file_content_str = ""
                        original_fetch_failed = True

                # An empty side only renders as a whole-file add or delete when the edit type
                # does not already imply it, so a deletion keeps its legitimately empty head
                # side and an addition keeps its legitimately empty base side.
                content_fetch_failed = (
                    (new_fetch_failed and edit_type != EDIT_TYPE.DELETED)
                    or original_fetch_failed
                )
                if content_fetch_failed:
                    # A fetch failure leaves one side empty, and load_large_diff turns an empty
                    # side into a whole-file addition or deletion. Keep the file in the diff (a
                    # missing file is also a blind spot) but publish no patch, so the model is
                    # never handed invented changes.
                    patch = ""
                    get_logger().error(
                        f"Not emitting a patch for {file}: one side of the content could not be "
                        f"read, and the partial read would render as a whole-file change")
                else:
                    patch = load_large_diff(
                        file, new_file_content_str, original_file_content_str, show_warning=False
                    ).rstrip("\r\n")
                if incremental_active:
                    self.unreviewed_files_map[file] = patch

                num_plus_lines, num_minus_lines = count_patch_lines(patch)

                diff_files.append(
                    FilePatchInfo(
                        original_file_content_str,
                        new_file_content_str,
                        patch=patch,
                        filename=file,
                        edit_type=edit_type,
                        old_filename=old_filename,
                        num_plus_lines=num_plus_lines,
                        num_minus_lines=num_minus_lines,
                        content_fetch_failed=content_fetch_failed,
                    )
                )
            get_logger().info(f"Invalid files: {invalid_files_names}")

            self.filtered_diff_file_names = invalid_files_names
            self.diff_files = diff_files
            return diff_files
        except Exception as e:
            get_logger().exception(f"Failed to get diff files, error: {e}")
            raise

    # Merge recommendation checks (pr_agent/algo/merge_verdict.py). A check that Azure DevOps cannot
    # answer returns None, which the verdict counts as failed.

    def get_verdict_diff_files(self) -> list[FilePatchInfo]:
        """The complete PR diff for the merge verdict: every changed file with its line counts.

        get_diff_files leaves out files matched by the ignore rules or the file-type filter, and
        during an incremental review the files already reviewed, so the changed-line cap and the
        sensitive-path check read this instead. Raises when a file cannot be read: a missing
        file would undercount the diff.
        """
        changes = [change for change in self._get_pr_iteration_changes() if _get_azure_change_path(change)]
        if len(changes) > MAX_AZURE_VERDICT_FILES:
            raise ValueError(
                f"PR changes {len(changes)} files; the merge verdict reads at most {MAX_AZURE_VERDICT_FILES}"
            )
        base_sha = getattr(getattr(self.pr, "last_merge_target_commit", None), "commit_id", None)
        head_sha = getattr(getattr(self.pr, "last_merge_commit", None), "commit_id", None)
        if changes and (not base_sha or not head_sha):
            raise ValueError(f"PR {self.pr_num} has no merge commit to diff")

        # get_diff_files' own entries are the same full-PR diff unless it ran incrementally.
        reusable = {}
        incremental = getattr(self, "incremental", None)
        if self.diff_files and not (isinstance(incremental, IncrementalPR) and incremental.is_incremental):
            reusable = {
                file.filename: file for file in self.diff_files
                if not getattr(file, "content_fetch_failed", False)
            }

        verdict_files = []
        for change in changes:
            path = _get_azure_change_path(change)
            change_type = _get_azure_change_type(change)
            if "rename" in change_type and not _get_azure_change_old_path(change):
                # get_diff_files diffs such a file against an empty base, which would drop its
                # deleted lines from the cap and its old path from the sensitive-path check.
                raise ValueError(f"Azure rename entry for {path} has no usable old path")
            if path in reusable:
                verdict_files.append(reusable[path])
                continue
            if change_type == "add":
                edit_type = EDIT_TYPE.ADDED
            elif change_type == "delete":
                edit_type = EDIT_TYPE.DELETED
            elif "rename" in change_type:
                edit_type = EDIT_TYPE.RENAMED
            else:
                edit_type = EDIT_TYPE.MODIFIED
            old_path = _get_azure_change_old_path(change) if edit_type == EDIT_TYPE.RENAMED else None

            new_content = "" if edit_type == EDIT_TYPE.DELETED else self._read_item_content(path, head_sha)
            if edit_type == EDIT_TYPE.ADDED:
                original_content = ""
            else:
                original_content = self._read_item_content(old_path or path, base_sha)

            if "\x00" in new_content or "\x00" in original_content:
                # Binary: no lines to count, as GitHub reports for a binary file.
                patch, num_plus_lines, num_minus_lines = "", 0, 0
            else:
                patch = load_large_diff(path, new_content, original_content, show_warning=False).rstrip("\r\n")
                num_plus_lines, num_minus_lines = count_patch_lines(patch)
            verdict_files.append(FilePatchInfo(
                original_content,
                new_content,
                patch=patch,
                filename=path,
                edit_type=edit_type,
                old_filename=old_path,
                num_plus_lines=num_plus_lines,
                num_minus_lines=num_minus_lines,
            ))
        return verdict_files

    def _read_item_content(self, path: str, commit_id: str) -> str:
        item = self.azure_devops_client.get_item(
            repository_id=self.repo_slug,
            path=path,
            project=self.workspace_slug,
            version_descriptor=GitVersionDescriptor(version=commit_id, version_type="commit"),
            download=False,
            include_content=True,
        )
        return getattr(item, "content", None) or ""

    def get_head_ci_status(self, sha: str | None = None) -> str | None:
        """CI for the PR's current merge commit: 'passed', 'failed', 'pending', 'none', or None if unknown.

        CI on Azure DevOps is the PR's build validation and status check policies, required or
        optional, plus the PR statuses posted for its latest iteration (or for the PR as a whole).
        A build whose result expired after a target branch update is pending, like a queued one.
        """
        try:
            if sha and sha != self.get_pr_head_sha():
                return None
            project_id = getattr(getattr(getattr(self.pr, "repository", None), "project", None), "id", None)
            connection = getattr(self, "_azure_devops_connection", None)
            if not project_id or connection is None:
                return None
            evaluations = connection.clients.get_policy_client().get_policy_evaluations(
                project=self.workspace_slug,
                artifact_id=f"vstfs:///CodeReview/CodeReviewId/{project_id}/{self.pr_num}",
            )
            states = [
                _AZURE_POLICY_CI_STATES.get(_enum_value(evaluation.status), "failed")
                for evaluation in evaluations or []
                if _is_ci_policy(getattr(evaluation, "configuration", None))
            ]
            states.extend(
                _AZURE_STATUS_CI_STATES.get(_enum_value(status.state), "failed")
                for status in self._get_latest_pr_statuses()
            )

            states = [state for state in states if state is not None]
            if not states:
                return "none"
            if "failed" in states:
                return "failed"
            if "pending" in states:
                return "pending"
            return "passed"
        except Exception as e:
            get_logger().warning(f"Failed to get head CI status: {e}")
            return None

    def _get_latest_pr_statuses(self) -> list:
        """The PR's statuses for its latest iteration or the whole PR, latest per context, PR-Agent's own left out."""
        iterations = self.azure_devops_client.get_pull_request_iterations(
            repository_id=self.repo_slug, pull_request_id=self.pr_num, project=self.workspace_slug
        ) or []
        latest_iteration = max((iteration.id for iteration in iterations if iteration.id is not None), default=None)
        statuses = self.azure_devops_client.get_pull_request_statuses(
            repository_id=self.repo_slug, pull_request_id=self.pr_num, project=self.workspace_slug
        ) or []
        own_ids = {identity.lower() for identity in self._agent_identities()}
        latest = {}
        for status in statuses:
            if status.iteration_id is not None and status.iteration_id != latest_iteration:
                continue
            if str(getattr(status.created_by, "id", "") or "").lower() in own_ids:
                continue
            context = getattr(status, "context", None)
            key = (getattr(context, "genre", None), getattr(context, "name", None))
            if key not in latest or (status.id or 0) > (latest[key].id or 0):
                latest[key] = status
        return list(latest.values())

    def is_head_stale_against_base(self) -> bool | None:
        """Whether the target branch changed a file of this PR since the merge commit that was reviewed.

        Azure DevOps diffs the PR as a merge into the target branch at `last_merge_target_commit`.
        Stale means the target branch has moved on from that commit and its new changes touch
        the PR's files, either path of a rename included.
        """
        try:
            reviewed_base = getattr(getattr(self.pr, "last_merge_target_commit", None), "commit_id", None)
            target_ref = getattr(self.pr, "target_ref_name", None)
            if not reviewed_base or not target_ref:
                return None
            branch = self.azure_devops_client.get_branch(
                repository_id=self.repo_slug,
                name=target_ref.removeprefix("refs/heads/"),
                project=self.workspace_slug,
            )
            target_head = getattr(getattr(branch, "commit", None), "commit_id", None)
            if not target_head:
                return None
            if target_head == reviewed_base:
                return False

            pr_paths = set()
            for change in self._get_pr_iteration_changes():
                for path in (_get_azure_change_path(change), _get_azure_change_old_path(change)):
                    if path:
                        pr_paths.add(path)
            if not pr_paths:
                return False

            skip = 0
            while True:
                diffs = self.azure_devops_client.get_commit_diffs(
                    repository_id=self.repo_slug,
                    project=self.workspace_slug,
                    diff_common_commit=True,
                    top=AZURE_COMMIT_DIFFS_PAGE,
                    skip=skip,
                    base_version_descriptor=GitBaseVersionDescriptor(
                        base_version=reviewed_base, base_version_type="commit"
                    ),
                    target_version_descriptor=GitTargetVersionDescriptor(
                        target_version=target_head, target_version_type="commit"
                    ),
                )
                page = list(getattr(diffs, "changes", None) or [])
                for change in page:
                    if (_get_azure_change_path(change) in pr_paths
                            or _get_azure_change_old_path(change) in pr_paths):
                        return True
                if len(page) < AZURE_COMMIT_DIFFS_PAGE:
                    break
                skip += AZURE_COMMIT_DIFFS_PAGE
                if skip >= MAX_AZURE_BASE_CHANGES:
                    get_logger().warning(
                        f"Target branch changed over {MAX_AZURE_BASE_CHANGES} files; failing closed as unknown"
                    )
                    return None
            if getattr(diffs, "all_changes_included", None) is False:
                return None
            return False
        except Exception as e:
            get_logger().warning(f"Failed to check head staleness: {e}")
            return None

    def are_all_authors_human(self) -> bool | None:
        """Whether the PR's creator and every commit author are people, not service accounts or bots.

        The creator is an Azure DevOps identity: people are Entra (`aad.`) or Microsoft account
        (`msa.`) users; service principals, build services and groups are not. Commits carry only
        a git name and email, so those fail on bot markers such as `[bot]` or "Build Service".
        """
        try:
            creator = _azure_identity_is_human(getattr(self.pr, "created_by", None))
            if creator is not True:
                return creator

            commits = list(self.azure_devops_client.get_pull_request_commits(
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                project=self.workspace_slug,
                top=MAX_AZURE_PR_COMMITS + 1,
            ) or [])
            if len(commits) > MAX_AZURE_PR_COMMITS:
                get_logger().warning(f"PR has over {MAX_AZURE_PR_COMMITS} commits; failing closed as unknown")
                return None
            for commit in commits:
                author = getattr(commit, "author", None)
                if author is None:
                    return False
                name = (getattr(author, "name", "") or "").lower()
                email = (getattr(author, "email", "") or "").lower()
                if not name and not email:
                    return False
                if "[bot]" in name or "[bot]" in email or "build service" in name:
                    return False
            return True
        except Exception as e:
            get_logger().warning(f"Failed to check PR authors: {e}")
            return None

    def publish_comment(self, pr_comment: str, is_temporary: bool = False, thread_context=None) -> Comment:
        if is_temporary and not get_settings().config.publish_output_progress:
            get_logger().debug(f"Skipping publish_comment for temporary comment: {pr_comment}")
            return None
        comment = Comment(content=pr_comment)

        status = get_settings().azure_devops.get("default_comment_status", "closed")
        thread = CommentThread(comments=[comment], thread_context=thread_context, status=status)
        thread_response = self.azure_devops_client.create_thread(
            comment_thread=thread,
            project=self.workspace_slug,
            repository_id=self.repo_slug,
            pull_request_id=self.pr_num,
        )
        self._threads_cache = None
        created_comment = thread_response.comments[0]
        created_comment.thread_id = thread_response.id
        if is_temporary:
            self.temp_comments.append(created_comment)
        return created_comment

    def supports_review_comment_identity(self) -> bool:
        return True

    def _configured_agent_identities(self) -> set[str]:
        configured = get_settings().get("azure_devops_server.agent_identity", "")
        if isinstance(configured, str):
            values = (configured,)
        elif isinstance(configured, (list, tuple, set)):
            values = configured
        else:
            values = ()
        return {
            value.strip().casefold()
            for value in values
            if isinstance(value, str) and value.strip()
        }

    @staticmethod
    def _is_stable_agent_identity(identity: str) -> bool:
        return (
            "@" in identity
            or bool(re.fullmatch(
                r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                identity,
                re.IGNORECASE,
            ))
            or identity.startswith(("aad.", "acs.", "app.", "msa.", "svc.", "vss."))
        )

    def _configured_stable_agent_identities(self) -> set[str]:
        return {
            identity
            for identity in self._configured_agent_identities()
            if self._is_stable_agent_identity(identity)
        }

    def _agent_identities(self) -> set[str]:
        if self._configured_agent_identities():
            return self._configured_stable_agent_identities()
        agent_id = self._resolve_authenticated_agent_id()
        return {agent_id} if agent_id else set()

    def _resolve_authenticated_agent_id(self) -> str:
        """Resolve the posting account through the connection used for comment writes."""
        cached = getattr(self, "_authenticated_agent_id", None)
        if cached:
            return cached
        connection = getattr(self, "_azure_devops_connection", None)
        if connection is None:
            return ""
        try:
            data = connection.clients.get_location_client().get_connection_data()
        except (ClientException, RequestException) as error:
            get_logger().warning(
                "Could not resolve Azure DevOps agent identity; configure azure_devops_server.agent_identity "
                f"if identity lookup is unavailable, error: {error}")
            return ""

        # The authorized user is the effective account when the connection impersonates a user.
        # Do not trust both identities if it differs from the authenticated account.
        user = self._value(data, "authorized_user", "authorizedUser")
        if user is None:
            user = self._value(data, "authenticated_user", "authenticatedUser")
        user_id = self._value(user, "id")
        try:
            identity = UUID(user_id.strip()) if isinstance(user_id, str) else None
        except ValueError:
            identity = None
        if identity is None or not identity.int:
            get_logger().warning(
                "Azure DevOps returned no usable agent identity; configure azure_devops_server.agent_identity")
            return ""
        # Cache only success so a transient failure can recover on a later lookup.
        self._authenticated_agent_id = str(identity)
        return self._authenticated_agent_id

    def supports_review_finding_state(self) -> bool:
        return bool(self._agent_identities())

    def is_comment_authored_by_pr_agent(self, comment) -> bool:
        stable_identities = self._agent_identities()
        if not stable_identities:
            if not self._configured_agent_identities():
                raise RuntimeError(
                    "Azure DevOps agent identity cannot be verified; configure azure_devops_server.agent_identity")
            return False
        author = self._value(comment, "author") or self._value(comment, "user")
        if author is None:
            raise RuntimeError("Azure DevOps comment author cannot be verified")
        values = []
        for attribute, serialized_attribute in (
            ("id", None),
            ("unique_name", "uniqueName"),
            ("descriptor", "descriptor"),
        ):
            value = self._value(author, attribute, serialized_attribute)
            if value is not None:
                values.append(str(value).strip().casefold())
        if not values:
            raise RuntimeError("Azure DevOps comment author cannot be verified")
        return any(value in stable_identities for value in values)

    def publish_description(self, pr_title: str, pr_body: str) -> None:
        pr_body = self.limit_description_characters(pr_body, MAX_PR_DESCRIPTION_AZURE_LENGTH)
        try:
            updated_pr = GitPullRequest()
            if pr_title is not None:
                updated_pr.title = pr_title
            updated_pr.description = pr_body
            self.azure_devops_client.update_pull_request(
                project=self.workspace_slug,
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                git_pull_request_to_update=updated_pr,
            )
        except Exception as e:
            get_logger().exception(
                f"Could not update pull request {self.pr_num} description: {e}"
            )
            raise

    def remove_initial_comment(self):
        try:
            for comment in self.temp_comments:
                self.remove_comment(comment)
        except Exception as e:
            get_logger().exception(f"Failed to remove temp comments, error: {e}")

    def publish_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                               original_suggestion=None):
        self.publish_inline_comments([self.create_inline_comment(body, relevant_file, relevant_line_in_file)])

    def create_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                              absolute_position: int = None):
        clean_relevant_file = relevant_file.strip().strip("`").strip() if isinstance(relevant_file, str) else ""
        resolved_file = self._resolve_diff_file_path(clean_relevant_file)
        lookup_file = resolved_file or clean_relevant_file
        position, absolute_position = find_line_number_of_relevant_line_in_file(self.get_diff_files(),
                                                                                lookup_file,
                                                                                relevant_line_in_file,
                                                                                absolute_position)
        if position == -1:
            if get_verbosity_level() >= 2:
                get_logger().info(f"Could not find position for {relevant_file} {relevant_line_in_file}")
            subject_type = "FILE"
        else:
            subject_type = "LINE"
        return dict(
            body=body,
            path=resolved_file,
            relevant_file=clean_relevant_file,
            position=position,
            absolute_position=absolute_position,
            subject_type=subject_type,
        )

    def publish_inline_comments(self, comments: list[dict], disable_fallback: bool = False):
            overall_success = True
            for comment in comments:
                if not comment:
                    continue
                # Reset the name for each comment, including failures during lookup.
                relevant_file = "unknown file"
                try:
                    relevant_file = comment.get("path") or comment.get("relevant_file") or "unknown file"
                    comment_body = comment["body"]
                    thread_context = None
                    if comment.get("path"):
                        thread_context = {"filePath": relevant_file}
                        if comment.get("subject_type", "LINE") == "LINE":
                            thread_context["rightFileStart"] = {
                                "line": comment["absolute_position"],
                                "offset": comment["position"],
                            }
                            thread_context["rightFileEnd"] = {
                                "line": comment["absolute_position"],
                                "offset": comment["position"],
                            }
                        body = comment_body
                    else:
                        relevant_file = relevant_file.replace("`", "")
                        get_logger().warning(f"Could not match '{relevant_file}' to a file in the PR diff, "
                                             f"publishing the comment as a PR-level comment")
                        body = (f"`{relevant_file}` - could not be anchored to a file in the PR diff\n\n"
                                f"{comment_body}")
                    self.publish_comment(body, thread_context=thread_context)
                    if get_verbosity_level() >= 2:
                        get_logger().info(
                            f"Published code suggestion on {self.pr_num} at {relevant_file}"
                        )
                except Exception as e:
                    get_logger().error(
                        f"Azure DevOps failed to publish code suggestion on {self.pr_num} at "
                        f"{relevant_file}, error: {e}")
                    overall_success = False
            return overall_success

    @cache_languages
    def get_languages(self):
        # Percentages are computed over the repository's blob inventory (not the PR
        # change set), so transient files or untouched files in the PR cannot skew
        # the ranking.
        # Azure may omit merge metadata for a PR; without a target commit there is no
        # reliable revision to enumerate, so mirror the empty-map fallback used by the
        # other providers for unrecognized repositories.
        target_commit = getattr(self.pr, "last_merge_target_commit", None)
        if target_commit is None or not getattr(target_commit, "commit_id", None):
            return {}

        files = self.azure_devops_client.get_items(
            project=self.workspace_slug,
            repository_id=self.repo_slug,
            recursion_level="Full",
            include_content_metadata=True,
            include_links=False,
            download=False,
            version_descriptor=GitVersionDescriptor(
                version=target_commit.commit_id, version_type="commit"
            ),
        )

        return self._language_percentages(f.path for f in files if f.git_object_type == "blob")

    def get_pr_branch(self):
        pr_info = self.azure_devops_client.get_pull_request_by_id(
            project=self.workspace_slug, pull_request_id=self.pr_num
        )
        source_branch = pr_info.source_ref_name.removeprefix("refs/heads/")
        return source_branch

    def get_user_id(self):
        return 0

    def get_persistent_comment_bodies(self) -> list[str]:
        bodies = list(getattr(self, "_published_inline_comment_bodies", []))
        for thread in self._get_threads():
            comments = self._value(thread, "comments") or []
            content = self._value(comments[0], "content") if comments else None
            if isinstance(content, str) and content and content not in bodies:
                bodies.append(content)
        return bodies

    def get_agent_mention_aliases(self) -> set[str]:
        aliases = set()
        configured = get_settings().get("azure_devops_server.agent_identity", "")
        if isinstance(configured, str):
            configured = [configured]
        if isinstance(configured, (list, tuple, set)):
            aliases.update(value.strip() for value in configured if isinstance(value, str) and value.strip())
        if aliases:
            return aliases

        for thread in self._get_threads():
            for comment in self._value(thread, "comments") or []:
                content = self._value(comment, "content") or ""
                if not self._is_agent_comment(content):
                    continue
                author = self._value(comment, "author")
                for attribute, serialized_attribute in (
                    ("id", None),
                    ("display_name", "displayName"),
                    ("unique_name", "uniqueName"),
                ):
                    value = self._value(author, attribute, serialized_attribute)
                    if isinstance(value, str) and value.strip():
                        aliases.add(value.strip())
        return aliases

    @classmethod
    def _is_agent_comment(cls, content: str) -> bool:
        if not isinstance(content, str):
            return False
        if AZURE_AGENT_RESPONSE_MARKER in content:
            return True
        return comment_matches_any_identity(content.lstrip(), cls._AGENT_COMMENT_IDENTIFIERS)

    def _iter_code_suggestion_threads(self) -> Iterator[CodeSuggestionThread]:
        verify_author = bool(self._agent_identities())
        for thread in reversed(self._get_threads()):
            comments = self._value(thread, "comments") or []
            if not comments:
                continue
            root_body = self._value(comments[0], "content")
            if not isinstance(root_body, str) or not _is_code_suggestion_body(root_body):
                continue
            yield self._parse_inline_thread(thread, comments, verify_author)

    def _iter_review_threads(self) -> Iterator[CodeSuggestionThread]:
        verify_author = bool(self._agent_identities())
        default_status = get_settings().azure_devops.get("default_comment_status", "closed")
        for thread in reversed(self._get_threads()):
            comments = self._value(thread, "comments") or []
            if not comments:
                continue
            root_body = self._value(comments[0], "content")
            if not isinstance(root_body, str) or not KEY_ISSUE_LOCATION_MARKER_RE.search(root_body):
                continue
            if (self._value(thread, "is_deleted", "isDeleted")
                    or self._value(comments[0], "is_deleted", "isDeleted")
                    or self._value(comments[0], "parent_comment_id", "parentCommentId") not in (None, 0)):
                continue
            # Azure does not identify the status-changing actor. Infer a dismissal only when
            # it differs from the current creation default; historical defaults are unavailable.
            status = self._value(thread, "status")
            if status not in ("wontFix", "byDesign") or status == default_status:
                continue
            review_comments = [comments[0]] + [
                comment for comment in comments[1:]
                if not self._value(comment, "is_deleted", "isDeleted")
                and self._value(comment, "comment_type", "commentType") not in ("system", 3)
            ]
            parsed = self._parse_inline_thread(thread, review_comments, verify_author)
            if (parsed.authored_by_agent is not True
                    or not isinstance(parsed.file, str) or not parsed.file.strip().lstrip("/")
                    or self._suggestion_range_anchor(parsed.start_line, parsed.end_line) is None):
                continue
            parsed.status = "resolved"
            yield parsed

    def _parse_inline_thread(self, thread, comments: list, verify_author: bool) -> CodeSuggestionThread:
        """Extract shared Azure fields from a selected thread and its selected comments."""
        authored_by_agent = None
        if verify_author:
            try:
                authored_by_agent = self.is_comment_authored_by_pr_agent(comments[0])
            except RuntimeError:
                authored_by_agent = None
        replies = []
        for comment in comments[1:]:
            message = self._value(comment, "content")
            if not isinstance(message, str) or AZURE_AGENT_PROGRESS_MARKER in message:
                continue
            author = self._value(comment, "author")
            author_name = (self._value(author, "display_name", "displayName")
                           or self._value(author, "unique_name", "uniqueName"))
            replies.append((author_name, message.replace(AZURE_AGENT_RESPONSE_MARKER, "")))
        context = self._value(thread, "thread_context", "threadContext")
        start_position = self._value(context, "right_file_start", "rightFileStart")
        end_position = self._value(context, "right_file_end", "rightFileEnd") or start_position
        return CodeSuggestionThread(
            thread_id=self._value(thread, "id"),
            status=self._value(thread, "status"),
            file=self._value(context, "file_path", "filePath"),
            start_line=self._value(start_position, "line"),
            end_line=self._value(end_position, "line"),
            suggestion=self._value(comments[0], "content"),
            replies=replies,
            authored_by_agent=authored_by_agent,
        )

    def get_existing_inline_comment_fingerprints(self) -> set[str]:
        fingerprints = set()
        for thread in self._get_threads():
            context = self._value(thread, "thread_context", "threadContext")
            path = self._value(context, "file_path", "filePath")
            start_position = self._value(context, "right_file_start", "rightFileStart")
            end_position = self._value(context, "right_file_end", "rightFileEnd") or start_position
            start_line = self._value(start_position, "line")
            end_line = self._value(end_position, "line")
            anchor = self._suggestion_range_anchor(start_line, end_line)
            comments = self._value(thread, "comments") or []
            content = self._value(comments[0], "content") if comments else None
            if not isinstance(content, str):
                continue
            if isinstance(path, str) and path and anchor:
                if not _is_code_suggestion_body(content):
                    continue
                self._add_suggestion_fingerprints(fingerprints, path, anchor, content)
                continue
            if (not _is_code_suggestion_body(content) and not comment_matches_identity(
                    content, PRCodeSuggestionsIdentity.UNANCHORED.value)):
                continue
            for section in content.split("\n\n---\n\n"):
                match = _FALLBACK_SUGGESTION_PATH_RE.search(section)
                if match:
                    fallback_anchor = self._suggestion_range_anchor(
                        int(match["start"]), int(match["end"])
                    )
                    self._add_suggestion_fingerprints(
                        fingerprints, match["path"], fallback_anchor,
                        self._fallback_suggestion_body(section, match)
                    )
        return fingerprints

    @staticmethod
    def _suggestion_range_anchor(start_line, end_line) -> str | None:
        if (not isinstance(start_line, int) or isinstance(start_line, bool)
                or not isinstance(end_line, int) or isinstance(end_line, bool)
                or start_line < 1 or end_line < start_line):
            return None
        return f"{start_line}-{end_line}"

    @staticmethod
    def _add_suggestion_fingerprints(fingerprints: set[str], path: str, anchor: str, body: str):
        path = path.lstrip("/")
        fingerprints.add(full_body_fingerprint(path, anchor, body))
        code_fp = code_fingerprint(path, anchor, body)
        if code_fp is not None:
            fingerprints.add(code_fp)

    @staticmethod
    def _value(value, attribute: str, serialized_attribute: str | None = None):
        if isinstance(value, dict):
            return value.get(serialized_attribute or attribute)
        return getattr(value, attribute, None)

    @staticmethod
    def _stable_id_sort_key(value):
        if value is None:
            return (0, "")
        text = str(value).strip()
        if not text:
            return (0, "")
        try:
            return (2, int(text))
        except (TypeError, ValueError):
            return (1, text.casefold())

    @classmethod
    def _comment_latest_timestamp(cls, comment):
        timestamps = []
        for attribute, serialized_attribute in (
            ("published_date", "publishedDate"),
            ("last_updated_date", "lastUpdatedDate"),
        ):
            value = cls._value(comment, attribute, serialized_attribute)
            if isinstance(value, str):
                value = value.strip()
                if value.endswith("Z"):
                    value = value[:-1] + "+00:00"
                try:
                    value = _dt.datetime.fromisoformat(value)
                except ValueError:
                    continue
            if isinstance(value, _dt.datetime):
                value = _to_naive_utc(value)
                if value is not None:
                    timestamps.append(value)
        return max(timestamps, default=_dt.datetime.min)


    def _get_threads(self):
        threads = getattr(self, "_threads_cache", None)
        if threads is None:
            threads = list(self.azure_devops_client.get_threads(
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                project=self.workspace_slug,
            ) or [])
            self._threads_cache = threads
        return threads

    def get_recent_inline_comment_bodies(self) -> list[str]:
        return list(getattr(self, "_published_inline_comment_bodies", []))

    def get_review_thread_comments(self, comment_id: int) -> list[dict]:
        try:
            thread = self.azure_devops_client.get_pull_request_thread(
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
                thread_id=comment_id,
                project=self.workspace_slug,
            )
        except Exception as e:
            get_logger().warning(f"Failed to read Azure DevOps thread {comment_id}: {e}")
            return []

        thread_comments = list(self._value(thread, "comments") or [])
        if len(thread_comments) > DISCUSSION_CONTEXT_MAX_REPLIES + 1:
            thread_comments = thread_comments[:1] + thread_comments[-DISCUSSION_CONTEXT_MAX_REPLIES:]

        comments = []
        for comment in thread_comments:
            content = self._value(comment, "content")
            if not isinstance(content, str) or AZURE_AGENT_PROGRESS_MARKER in content:
                continue
            content = content.replace(AZURE_AGENT_RESPONSE_MARKER, "").strip()
            content = content[:DISCUSSION_CONTEXT_MAX_MESSAGE_CHARS]
            author = self._value(comment, "author")
            author_name = (self._value(author, "display_name", "displayName")
                           or self._value(author, "unique_name", "uniqueName")
                           or "Unknown")
            comments.append(SimpleNamespace(
                id=self._value(comment, "id"),
                body=content,
                author=author,
                user=SimpleNamespace(login=author_name),
            ))
        return comments

    def get_issue_comments(self) -> list[Comment]:
        comment_list = []
        for thread in self._get_threads():
            thread_id = self._value(thread, "id")
            for comment in self._value(thread, "comments") or []:
                content = self._value(comment, "content")
                if not content or comment in comment_list:
                    continue
                if isinstance(comment, dict):
                    comment["body"] = content
                    comment["thread_id"] = thread_id
                else:
                    comment.body = content
                    comment.thread_id = thread_id
                comment_list.append(comment)

        comment_list.sort(
            key=lambda comment: (
                self._comment_latest_timestamp(comment),
                self._stable_id_sort_key(self._value(comment, "id")),
                self._stable_id_sort_key(self._value(comment, "thread_id")),
            ),
            reverse=True,
        )
        return comment_list

    def get_issue_comments_newest_first(self):
        return list(self.get_issue_comments())

    def add_eyes_reaction(self, issue_comment_id: int, disable_eyes: bool = False) -> int | None:
        return None

    def remove_reaction(self, issue_comment_id: int, reaction_id: int) -> bool:
        return True

    def set_thread_status(self, thread_id: int, status: str) -> bool:
        try:
            self.azure_devops_client.update_thread(
                CommentThread(status=status), self.repo_slug, self.pr_num, thread_id, self.workspace_slug
            )
            self._threads_cache = None
            return True
        except Exception as e:
            get_logger().exception(f"Failed to set thread status, error: {e}")
            return False

    def resolve_comment_thread(self, comment_id: int) -> bool:
        return self.set_thread_status(comment_id, "closed")

    def reply_to_thread(self, thread_id: int, body: str, is_temporary: bool = False) -> Comment:
        try:
            content = body if AZURE_AGENT_RESPONSE_MARKER in body else f"{body}\n\n{AZURE_AGENT_RESPONSE_MARKER}"
            if is_temporary and AZURE_AGENT_PROGRESS_MARKER not in content:
                content = f"{content}\n{AZURE_AGENT_PROGRESS_MARKER}"
            comment = Comment(content=content)
            response = self.azure_devops_client.create_comment(
                comment, self.repo_slug, self.pr_num, thread_id, self.workspace_slug
            )
            self._threads_cache = None
            response.thread_id = thread_id
            if is_temporary:
                self.temp_comments.append(response)
            return response
        except Exception as e:
            get_logger().exception(f"Failed to reply to thread, error: {e}")
            if not is_temporary:
                raise

    def get_thread_context(self, thread_id: int) -> CommentThreadContext:
        try:
            thread = self.azure_devops_client.get_pull_request_thread(
                self.repo_slug, self.pr_num, thread_id, self.workspace_slug
            )
            return thread.thread_context
        except Exception as e:
            get_logger().exception(f"Failed to set thread status, error: {e}")

    @staticmethod
    def _parse_pr_url(pr_url: str) -> tuple[str, str, int]:
        parsed_url = urlparse(pr_url)
        path_parts = parsed_url.path.strip("/").split("/")
        num_parts = len(path_parts)
        if num_parts < 5:
            raise ValueError("The provided URL has insufficient path components for an Azure DevOps PR URL")

        # Verify that the second-to-last path component is "pullrequest"
        if path_parts[num_parts - 2] != "pullrequest":
            raise ValueError("The provided URL does not follow the expected Azure DevOps PR URL format")

        # Decode percent-encoding (e.g. %20) so project/repo names with spaces
        # match what the Azure DevOps REST client expects (e.g. "Dev Project")
        workspace_slug = unquote(path_parts[num_parts - 5])
        repo_slug = unquote(path_parts[num_parts - 3])
        try:
            pr_number = int(path_parts[num_parts - 1])
        except ValueError as e:
            raise ValueError("Cannot parse PR number in the provided URL") from e

        return workspace_slug, repo_slug, pr_number

    def _get_azure_devops_client(self) -> tuple[GitClient, WorkItemTrackingClient]:
        org = get_settings().azure_devops.get("org", None)
        pat = get_settings().azure_devops.get("pat", None)

        if not org:
            raise ValueError("Azure DevOps organization is required")

        if pat:
            auth_token = pat
        else:
            try:
                # try to use azure default credentials
                # see https://learn.microsoft.com/en-us/python/api/overview/azure/identity-readme?view=azure-python
                # for usage and env var configuration of user-assigned managed identity, local machine auth etc.
                get_logger().info("No PAT found in settings, trying to use Azure Default Credentials.")
                credentials = DefaultAzureCredential()
                accessToken = credentials.get_token(ADO_APP_CLIENT_DEFAULT_ID)
                auth_token = accessToken.token
            except Exception as e:
                get_logger().error(f"No PAT found in settings, and Azure Default Authentication failed, error: {e}")
                raise

        credentials = BasicAuthentication("", auth_token)
        azure_devops_connection = Connection(base_url=org, creds=credentials)
        self._azure_devops_connection = azure_devops_connection
        azure_devops_client = azure_devops_connection.clients.get_git_client()
        azure_devops_board_client = azure_devops_connection.clients.get_work_item_tracking_client()

        return azure_devops_client, azure_devops_board_client

    def _get_repo(self):
        if self.repo is None:
            self.repo = self.azure_devops_client.get_repository(
                project=self.workspace_slug, repository_id=self.repo_slug
            )
        return self.repo

    def _get_pr(self):
        self.pr = self.azure_devops_client.get_pull_request_by_id(
            pull_request_id=self.pr_num, project=self.workspace_slug
        )
        return self.pr

    def get_commit_messages(self) -> str:
        return ""  # not implemented yet

    def get_pr_id(self):
        try:
            pr_id = f"{self.workspace_slug}/{self.repo_slug}/{self.pr_num}"
            return pr_id
        except Exception as e:
            if get_verbosity_level() >= 2:
                get_logger().info(f"Failed to get PR id, error: {e}")
            return ""

    def get_pr_url(self) -> str:
        parsed = urlparse(getattr(self, "pr_url", "") or "")
        # Encode each component once, retaining escaped slashes and literal percent signs in names.
        path = "/".join(quote(unquote(part), safe="") for part in parsed.path.split("/"))
        return parsed._replace(path=path).geturl()

    def get_line_link(self, relevant_file: str, relevant_line_start: int, relevant_line_end: int = None) -> str:
        return f"{self.get_pr_url()}?_a=files&path={quote(relevant_file, safe='')}"

    def get_comment_url(self, comment) -> str:
        return self.get_pr_url() + "?discussionId=" + str(comment.thread_id)

    def get_pr_head_sha(self) -> str:
        # Read the source revision from `last_merge_commit`; `last_commit_id` is not always
        # populated, so without this override the base hook returns "" and an Azure review
        # cannot resolve absent findings after a head change, the defect #3431 was filed about.
        head = getattr(getattr(self.pr, "last_merge_commit", None), "commit_id", None)
        return head if isinstance(head, str) else ""

    def get_pr_identity(self) -> dict:
        repo = "/".join(
            str(part) for part in (self.workspace_slug, self.repo_slug) if part
        )
        return {
            "url": self.get_pr_url() or "",
            "provider": "azure",
            "repo": repo,
            "number": self.pr_num if self.pr_num is not None else "",
            "head_sha": self.get_pr_head_sha(),
        }

    def get_latest_commit_url(self) -> str:
        if (cached_url := getattr(self, "_latest_commit_url", None)) is not None:
            return cached_url
        commits = self.azure_devops_client.get_pull_request_commits(self.repo_slug, self.pr_num, self.workspace_slug)
        if not commits:
            # a PR force-pushed back onto its base has zero commits; fall back to the base-class contract
            return ""
        last = commits[0]
        # workspace/repo slugs are stored decoded (e.g. "Dev Project") for the REST API,
        # so re-encode them when building a web URL to avoid raw spaces in markdown output
        workspace = quote(self.workspace_slug, safe='')
        repo = quote(self.repo_slug, safe='')
        url = self.azure_devops_client.normalized_url + "/" + workspace + "/_git/" + repo + "/commit/" + last.commit_id
        self._latest_commit_url = url
        return url

    def get_linked_work_items(self) -> list:
        """
        Get linked work items from the PR.
        """
        work_item_refs = list(
            self.azure_devops_client.get_pull_request_work_item_refs(
                project=self.workspace_slug,
                repository_id=self.repo_slug,
                pull_request_id=self.pr_num,
            )
        )
        if not work_item_refs:
            return []

        ids = []
        seen_ids = set()
        for work_item_ref in work_item_refs:
            raw_id = work_item_ref.id
            if not isinstance(raw_id, str):
                raise TypeError("Azure linked work item ID must be a string")
            if not raw_id.strip():
                raise ValueError("Azure linked work item ID must not be blank")
            work_item_id = int(raw_id, 10)
            if work_item_id not in seen_ids:
                seen_ids.add(work_item_id)
                ids.append(work_item_id)

        if len(ids) > 200:
            raise ValueError("Azure linked work item acquisition exceeds the 200-ID request limit")
        return self.get_work_items(ids)

    def get_work_items(self, work_item_ids: list) -> list:
        """
        Get work items by their IDs.
        """
        raw_work_items = list(
            self.azure_devops_board_client.get_work_items(
                project=self.workspace_slug,
                ids=work_item_ids,
                error_policy="Fail",
            )
        )
        returned_ids = []
        for item in raw_work_items:
            if type(item.id) is not int:
                raise TypeError("Azure work item response ID must be an integer")
            returned_ids.append(item.id)

        if (
            len(returned_ids) != len(work_item_ids)
            or len(set(returned_ids)) != len(returned_ids)
            or set(returned_ids) != set(work_item_ids)
        ):
            raise ValueError("Azure work item response is incomplete")

        work_items = [
            {
                "id": item.id,
                "title": item.fields.get("System.Title", ""),
                "url": item.url,
                "body": item.fields.get("System.Description", ""),
                "acceptance_criteria": item.fields.get("Microsoft.VSTS.Common.AcceptanceCriteria", ""),
                "tags": item.fields.get("System.Tags", "").split("; ") if item.fields.get("System.Tags") else [],
            }
            for item in raw_work_items
        ]
        return work_items
