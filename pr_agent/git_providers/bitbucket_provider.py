import ast
import difflib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlparse

import requests
from atlassian.bitbucket import Cloud
from filelock import AsyncFileLock
from starlette_context import context

from pr_agent.agent.request_policy import policy_metadata, policy_value

from ..algo.bitbucket_review import digest, eligible_thread, expected_file, resolve_thread, review_threads, revision
from ..algo.file_filter import filter_ignored
from ..algo.git_patch_processing import count_patch_lines, decode_if_bytes, split_diff_lines
from ..algo.inline_comment_dedup import (
    KEY_ISSUE_LOCATION_MARKER_RE,
    get_inline_comment_store,
    key_issue_fingerprint,
    key_issue_location_fingerprint,
    marker_fingerprints,
    strip_markers,
)
from ..algo.language_handler import is_valid_file
from ..algo.review_finding_state import normalize_finding, trim_review_state_link
from ..algo.setting_utils import _as_bool_setting
from ..algo.types import EDIT_TYPE, FilePatchInfo
from ..algo.utils import find_line_number_of_relevant_line_in_file, replace_suggestion_blocks
from ..config_loader import get_settings, get_verbosity_level
from ..log import get_logger
from .diff_parsing import to_hunk_only_patch
from .git_provider import (
    MAX_FILES_ALLOWED_FULL,
    CodeSuggestionThread,
    FileContentSnapshot,
    GitProvider,
    IncompleteBitbucketPullRequestFilesError,
    cache_languages,
    redact_credentials,
)
from .request_timeout import get_http_request_timeout


def _get_identity_request_timeout() -> float:
    timeout = get_settings().get("bitbucket.identity_request_timeout")
    if isinstance(timeout, bool):
        raise ValueError("bitbucket.identity_request_timeout must be a positive finite number")
    try:
        timeout = float(timeout)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("bitbucket.identity_request_timeout must be a positive finite number") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("bitbucket.identity_request_timeout must be a positive finite number")
    return timeout


def _gef_filename(diff):
    if diff.new.path:
        return diff.new.path
    return diff.old.path


def _split_raw_diff(raw_diff: str) -> list[str]:
    return [part for part in re.split(r"(?m)(?=^diff --git )", raw_diff) if part.startswith("diff --git ")]


_DIFF_HEADER_RE = re.compile(r'^diff --git ("(?:\\.|[^"\\])*"|\S+) ("(?:\\.|[^"\\])*"|\S+)$')


def _decode_git_path(token: str) -> str | None:
    """Decode a path taken from a diff header, undoing Git's C-style quoting."""
    try:
        path = ast.literal_eval(token) if token.startswith('"') else token
        if token.startswith('"') and re.search(r"\\[0-7]{3}", token):
            path = path.encode("latin-1").decode("utf-8")
    except (SyntaxError, ValueError, UnicodeError):
        return None
    return path


def _strip_diff_prefix(path: str) -> str:
    """Drop the ``a/`` or ``b/`` prefix Git puts in front of a path in a file header."""
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _paths_from_patch_headers(patch: str) -> tuple[str, str] | None:
    """Read the old and new paths from the rename and file headers of a patch.

    A ``diff --git`` header is ambiguous when a path contains a space, but the
    ``rename from``/``rename to`` and ``---``/``+++`` headers are not. Only the
    lines before the first hunk are inspected, so a removed line that looks like
    a header is not mistaken for one.
    """
    rename_old = rename_new = None
    file_old = file_new = None
    for line in patch.split("\n"):
        line = line.removesuffix("\r")
        if line.startswith("@@"):
            break
        if line.startswith("rename from "):
            rename_old = line[len("rename from "):]
        elif line.startswith("rename to "):
            rename_new = line[len("rename to "):]
        elif line.startswith("--- "):
            file_old = line[len("--- "):].split("\t", 1)[0]
        elif line.startswith("+++ "):
            file_new = line[len("+++ "):].split("\t", 1)[0]

    if rename_old is not None and rename_new is not None:
        old = _decode_git_path(rename_old)
        new = _decode_git_path(rename_new)
        if old is None or new is None:
            return None
        return old, new

    if file_old is None or file_new is None:
        return None
    old = _decode_git_path(file_old)
    new = _decode_git_path(file_new)
    if old is None or new is None:
        return None
    if old == "/dev/null":
        old = new
    elif new == "/dev/null":
        new = old
    return _strip_diff_prefix(old), _strip_diff_prefix(new)


def _diff_header_paths(patch: str) -> tuple[str, str] | None:
    """Read the old and new paths from a Git diff header, including quoted paths."""
    header = patch.split("\n", 1)[0].rstrip("\r")
    match = _DIFF_HEADER_RE.fullmatch(header)
    if not match:
        # Git leaves paths with spaces unquoted, so the header cannot be split reliably.
        # The rename and file headers of the same patch carry the paths unambiguously.
        paths = _paths_from_patch_headers(patch)
        if paths is not None:
            return paths
        # With an unchanged name the header splits at its midpoint.
        rest = header[len("diff --git "):]
        mid = len(rest) // 2
        if rest.startswith("a/") and rest[mid:mid + 3] == " b/" and rest[2:mid] == rest[mid + 3:]:
            return rest[2:mid], rest[mid + 3:]
        return None
    paths = []
    for token in match.groups():
        path = _decode_git_path(token)
        if path is None or not path.startswith(("a/", "b/")):
            return None
        paths.append(path[2:])
    return paths[0], paths[1]


def _diffstat_paths(diff) -> tuple[str, str]:
    old_path = diff.old.path or diff.new.path
    new_path = diff.new.path or diff.old.path
    return old_path, new_path


def _diffstat_line_count(diff, field: str) -> int | None:
    """Return Bitbucket's own count for one diffstat ``field``, or None when it is unusable.

    ``None`` is returned per field rather than per file so the caller can fall back to
    counting the patch for that side alone, instead of reporting an unrelated side as zero.
    """
    data = getattr(diff, "data", None) or {}
    value = data.get(field)
    if value is None:
        return None
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        get_logger().warning(
            f"Bitbucket diffstat reported a non-numeric {field} for file {_gef_filename(diff)}"
        )
        return None
    if count < 0 or isinstance(value, bool) or (not isinstance(value, str) and count != value):
        get_logger().warning(
            f"Bitbucket diffstat reported an invalid {field} for file {_gef_filename(diff)}"
        )
        return None
    return count


class BitbucketProvider(GitProvider):
    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        pr = self.pr.data
        return policy_metadata(title=policy_value(pr, "title"),
                               sender=(policy_value(pr, "author", "nickname")
                                       or policy_value(pr, "author", "display_name")),
                               repo_full_name=policy_value(pr, "destination", "repository", "full_name"),
                               source_branch=policy_value(pr, "source", "branch", "name"),
                               target_branch=policy_value(pr, "destination", "branch", "name"))

    def __init__(
        self, pr_url: str | None = None, incremental: bool | None = False
    ):
        s = requests.Session()
        s.headers["Content-Type"] = "application/json"

        self.auth_type = get_settings().get("BITBUCKET.AUTH_TYPE", "bearer")

        try:
            def get_token(token_name, auth_type_name):
                token = get_settings().get(f"BITBUCKET.{token_name.upper()}", None)
                if not token:
                    raise ValueError(f"{auth_type_name} auth requires a token")
                return token

            if self.auth_type == "basic":
                self.basic_token = get_token("basic_token", "Basic")
                s.headers["Authorization"] = f"Basic {self.basic_token}"
            elif self.auth_type == "bearer":
                try:
                    self.bearer_token = context.get("bitbucket_bearer_token", None)
                except Exception:
                    self.bearer_token = None

                if not self.bearer_token:
                    self.bearer_token = get_token("bearer_token", "Bearer")
                s.headers["Authorization"] = f"Bearer {self.bearer_token}"
            else:
                 raise ValueError(f"Unsupported auth_type: {self.auth_type}")

        except Exception as e:
            get_logger().exception(f"Failed to initialize Bitbucket authentication: {e}")
            raise

        self.headers = s.headers
        self.bitbucket_client = Cloud(session=s)
        self.max_comment_length = 31000
        self.max_comment_chars = self.max_comment_length
        self.workspace_slug = None
        self.repo_slug = None
        self.repo = None
        self.pr_num = None
        self.pr = None
        self.pr_url = pr_url
        self.temp_comments = []
        self._published_inline_comment_bodies = []
        self.incremental = incremental
        self.diff_files = None
        self.git_files = None
        self._pending_diffstat = None
        if pr_url:
            self.set_pr(pr_url)
        self.bitbucket_comment_api_url = self.pr._BitbucketBase__data["links"]["comments"]["href"]
        self.bitbucket_pull_request_api_url = self.pr._BitbucketBase__data["links"]['self']['href']

    def get_repo_settings(self):
        settings_files = []
        global_settings = self._get_global_repo_settings()
        if global_settings:
            settings_files.append(("global", global_settings))
        try:
            destination_commit = self.pr.data["destination"]["commit"]["hash"]
            url = (f"https://api.bitbucket.org/2.0/repositories/{self.workspace_slug}/{self.repo_slug}/src/"
                   f"{destination_commit}/.pr_agent.toml")
            response = requests.request("GET", url, headers=self.headers, timeout=get_http_request_timeout())
            if response.status_code == 200:  # found
                settings_files.append(("local", decode_if_bytes(response.content).encode('utf-8')))
            elif response.status_code != 404:
                # Don't treat error bodies (401/403/500/...) as TOML content.
                get_logger().warning(f"Failed to load local .pr_agent.toml file, status: {response.status_code}")
        except Exception as e:
            get_logger().warning(f"Failed to load local .pr_agent.toml file, error: {e}")
        return settings_files or ""

    def _get_global_settings_cache_key(self, workspace: str) -> str:
        return f"bitbucket:{workspace}"

    def _fetch_global_repo_settings(self, workspace, settings_repo):
        # A missing settings repo/file (404) is an expected fallback -> return "" (cached). Other
        # errors raise (via raise_for_status) so the caller does not cache a transient failure.
        repo_url = f"https://api.bitbucket.org/2.0/repositories/{workspace}/{settings_repo}"
        repo_resp = requests.request("GET", repo_url, headers=self.headers, timeout=get_http_request_timeout())
        if repo_resp.status_code in (403, 404):  # missing repo or no access -> expected, cacheable
            return ""
        repo_resp.raise_for_status()
        main_branch = (repo_resp.json().get('mainbranch') or {}).get('name')
        if not main_branch:
            return ""
        ref_resp = requests.request(
            "GET", f"{repo_url}/refs/branches/{quote(main_branch, safe='')}", headers=self.headers,
            timeout=get_http_request_timeout())
        if ref_resp.status_code in (403, 404):  # missing branch or no access -> expected, cacheable
            return ""
        ref_resp.raise_for_status()
        main_branch_hash = ((ref_resp.json().get('target') or {}).get('hash'))
        if not main_branch_hash:
            raise ValueError("Bitbucket default branch response did not include a target hash")
        file_resp = requests.request(
            "GET", f"{repo_url}/src/{main_branch_hash}/.pr_agent.toml", headers=self.headers,
            timeout=get_http_request_timeout())
        if file_resp.status_code in (403, 404):  # missing file or no access -> expected, cacheable
            return ""
        file_resp.raise_for_status()
        return decode_if_bytes(file_resp.content).encode('utf-8')

    def get_repo_file_content(self, file_path: str, from_default_branch: bool = False):
        # Read from the PR destination (target) branch, matching the other providers,
        # or from the repository default branch when from_default_branch is requested.
        branch = self.get_repo_context_ref(from_default_branch)
        return self.get_pr_file_content(file_path, branch, propagate_errors=True)

    def get_repo_context_ref(self, from_default_branch: bool = False) -> str | None:
        return self.get_repo_default_branch() if from_default_branch else self.pr.destination_branch

    def get_git_repo_url(self, pr_url: str=None) -> str: #bitbucket does not support issue url, so ignore param
        try:
            parsed_url = urlparse(self.pr_url)
            return f"{parsed_url.scheme}://{parsed_url.netloc}/{self.workspace_slug}/{self.repo_slug}.git"
        except Exception:
            get_logger().exception(f"url is not a valid merge requests url: {self.pr_url}")
            return ""

    # Given a git repo url, return prefix and suffix of the provider in order to view a given
    # file belonging to that repo.
    # Example: git clone https://bitbucket.org/pragent/pr-agent.git and branch: main -> prefix:
    # "https://bitbucket.org/pragent/pr-agent/src/main", suffix: ""
    # In case git url is not provided, provider will use PR context (which includes branch) to
    # determine the prefix and suffix.
    def get_canonical_url_parts(self, repo_git_url:str=None, desired_branch:str=None) -> tuple[str, str]:
        scheme_and_netloc = None
        if repo_git_url:
            parsed_git_url = urlparse(repo_git_url)
            scheme_and_netloc = parsed_git_url.scheme + "://" + parsed_git_url.netloc
            #/<workspace>/<repo>.git -> <workspace>/<repo>
            repo_path = parsed_git_url.path.rstrip('/').removesuffix('.git')[1:]
            if repo_path.count('/') != 1:
                get_logger().error(f"repo_git_url is not a valid git repo url: {repo_git_url}")
                return ("", "")
            workspace_name, project_name = repo_path.split('/')
        else:
            desired_branch = self.get_repo_default_branch()
            parsed_pr_url = urlparse(self.pr_url)
            scheme_and_netloc = parsed_pr_url.scheme + "://" + parsed_pr_url.netloc
            workspace_name, project_name = (self.workspace_slug, self.repo_slug)
        prefix = f"{scheme_and_netloc}/{workspace_name}/{project_name}/src/{quote(desired_branch)}"
        suffix = "" #None
        return (prefix, suffix)


    def _prepare_code_suggestion(self, suggestion: dict) -> dict | None:
        body = suggestion["body"]
        original_suggestion = suggestion.get('original_suggestion', None)  # needed for diff code
        if original_suggestion:
            try:
                existing_code = original_suggestion['existing_code'].rstrip(" \t\r\n") + "\n"
                improved_code = original_suggestion['improved_code'].rstrip(" \t\r\n") + "\n"
                diff = difflib.unified_diff(existing_code.split('\n'), improved_code.split('\n'), n=999)
                patch_orig = "\n".join(diff)
                patch = "\n".join(split_diff_lines(patch_orig)[5:]).strip('\n').rstrip(" \t\r\n")
                diff_code = f"\n\n```diff\n{patch}\n```"
                body = replace_suggestion_blocks(body, diff_code)
            except Exception as e:
                get_logger().exception(f"Bitbucket failed to get diff code for publishing, error: {e}")
                return None
            return {**suggestion, "body": body}
        return suggestion

    def _build_code_suggestion_payload(self, suggestion: dict) -> dict:
        body = suggestion["body"]
        relevant_lines_start = suggestion["relevant_lines_start"]
        relevant_lines_end = suggestion["relevant_lines_end"]
        if relevant_lines_end > relevant_lines_start:
            return {
                "body": body,
                "path": suggestion["relevant_file"],
                "line": relevant_lines_end,
                "start_line": relevant_lines_start,
                "start_side": "RIGHT",
            }
        return {
            "body": body,
            "path": suggestion["relevant_file"],
            "line": relevant_lines_start,
            "side": "RIGHT",
        }

    def _log_code_suggestion_publish_error(self, error: Exception) -> None:
        get_logger().error(f"Bitbucket failed to publish code suggestion, error: {error}")

    def is_supported(self, capability: str) -> bool:
        if capability in [
            'get_labels',
            'gfm_markdown',
            'head_ci_status',
            'head_staleness',
            'author_human_check',
        ]:
            return False
        if capability == "push_code":
            return not get_settings().config.restricted_mode and self._pr_head_in_base_repo()
        return True

    def _pr_head_in_base_repo(self) -> bool:
        """Check that the source branch belongs to the repository used by the write API."""
        return self._same_review_repository() is True

    def _same_review_repository(self) -> bool | None:
        """Distinguish a known fork from missing repository identity."""
        data = getattr(self.pr, "data", None)
        if not isinstance(data, dict):
            return None
        source = data.get("source")
        destination = data.get("destination")
        if not isinstance(source, dict) or not isinstance(destination, dict):
            return None
        source_repo = source.get("repository")
        destination_repo = destination.get("repository")
        if not isinstance(source_repo, dict) or not isinstance(destination_repo, dict):
            return None

        source_uuid = source_repo.get("uuid")
        destination_uuid = destination_repo.get("uuid")
        if isinstance(source_uuid, str) and source_uuid and isinstance(destination_uuid, str) and destination_uuid:
            return source_uuid.casefold() == destination_uuid.casefold()
        source_name = source_repo.get("full_name")
        destination_name = destination_repo.get("full_name")
        if isinstance(source_name, str) and source_name and isinstance(destination_name, str) and destination_name:
            return source_name.casefold() == destination_name.casefold()
        return None

    def set_pr(self, pr_url: str):
        self.workspace_slug, self.repo_slug, self.pr_num = self._parse_pr_url(pr_url)
        self.pr = self._get_pr()

    def _collect_diffstat(self):
        diffs = []
        git_files = []
        for diff in self.pr.diffstat():
            diffs.append(diff)
            git_files.append(_gef_filename(diff))
        return diffs, git_files

    def get_files(self):
        try:
            git_files = context.get("git_files", None)
            if git_files:
                return git_files
            diffs, git_files = self._collect_diffstat()
            self.git_files = git_files
            self._pending_diffstat = diffs or None
            context["git_files"] = self.git_files
            return self.git_files
        except Exception:
            if not self.git_files:
                diffs, git_files = self._collect_diffstat()
                self.git_files = git_files
                self._pending_diffstat = diffs or None
            return self.git_files

    def get_diff_files(self) -> list[FilePatchInfo]:
        # `is not None`: an empty diff is a completed result and caches like any other,
        # so repeated calls within a command make one diffstat + diff round trip.
        if self.diff_files is not None:
            self._pending_diffstat = None
            return self.diff_files

        diffs_original = getattr(self, "_pending_diffstat", None)
        self._pending_diffstat = None
        if diffs_original is None:
            diffs_original = list(self.pr.diffstat())
        diffs = filter_ignored(diffs_original, 'bitbucket')
        self._review_files_ignored = diffs != diffs_original
        if self._review_files_ignored:
            try:
                names_original = [d.new.path for d in diffs_original]
                names_kept = [d.new.path for d in diffs]
                names_filtered = list(set(names_original) - set(names_kept))
                get_logger().info("Filtered out [ignore] files for PR", extra={
                    'original_files': names_original,
                    'names_kept': names_kept,
                    'names_filtered': names_filtered

                })
            except Exception:
                pass

        # get the pr patches
        try:
            diff_split = _split_raw_diff(self.pr.diff())
        except Exception as e:
            # A file that is not UTF-8 fails the decode of the whole diff. Read it as ISO-8859-1, which maps every
            # byte to one character, and decode each file on its own, so the other files keep their UTF-8 text.
            get_logger().warning(
                f"Failed to get the PR diff as UTF-8 ({type(e).__name__}: {e}), decoding each file on its own")
            pr_patches = self.pr.diff(encoding='iso-8859-1')
            diff_split = [decode_if_bytes(patch.encode('iso-8859-1')) for patch in _split_raw_diff(pr_patches)]

        patches_by_path = {}
        for patch in diff_split:
            paths = _diff_header_paths(patch)
            if paths is None or paths in patches_by_path:
                raise IncompleteBitbucketPullRequestFilesError(
                    "Bitbucket aggregate diff contains an invalid or duplicate file header"
                )
            patches_by_path[paths] = patch

        original_paths = {_diffstat_paths(diff) for diff in diffs_original}
        kept_paths = [_diffstat_paths(diff) for diff in diffs]
        if (len(original_paths) != len(diffs_original) or len(set(kept_paths)) != len(kept_paths)
                or not patches_by_path.keys() <= original_paths
                or not set(kept_paths) <= patches_by_path.keys()):
            get_logger().error(f"Error - failed to split the diff into {len(diffs)} parts")
            raise IncompleteBitbucketPullRequestFilesError(
                "Bitbucket aggregate diff does not match its changed-file inventory"
            )
        diff_split = [patches_by_path[paths] for paths in kept_paths]
        # Bitbucket headers vary by change type and may include mode or rename
        # metadata. Keep only the unified-diff hunks consumed downstream.
        for i, patch in enumerate(diff_split):
            diff_split[i] = to_hunk_only_patch(patch)
            if diff_split[i]:
                continue

            if diffs[i].data.get('lines_added', 0) == 0 and diffs[i].data.get('lines_removed', 0) == 0:
                continue

            if len(patch.splitlines()) <= 3:
                get_logger().info(f"Disregarding empty diff for file {_gef_filename(diffs[i])}")
            else:
                get_logger().warning(f"Bitbucket failed to get diff for file {_gef_filename(diffs[i])}")

        invalid_files_names = []
        diff_files = []
        counter_valid = 0
        # get full files
        for index, diff in enumerate(diffs):
            file_path = _gef_filename(diff)
            if not is_valid_file(file_path):
                invalid_files_names.append(file_path)
                continue

            content_fetch_failed = False
            try:
                counter_valid += 1
                if get_settings().get("bitbucket_app.avoid_full_files", False):
                    original_file_content_str = ""
                    new_file_content_str = ""
                elif counter_valid < MAX_FILES_ALLOWED_FULL // 2:  # factor 2 because bitbucket has limited API calls
                    if diff.old.get_data("links"):
                        original_file_content_str = self._get_pr_file_content(
                            diff.old.get_data("links")['self']['href'], raise_on_error=True)
                    else:
                        original_file_content_str = ""
                    if diff.new.get_data("links"):
                        new_file_content_str = self._get_pr_file_content(
                            diff.new.get_data("links")['self']['href'], raise_on_error=True)
                    else:
                        new_file_content_str = ""
                else:
                    if counter_valid == MAX_FILES_ALLOWED_FULL // 2:
                        get_logger().info(
                            "Bitbucket too many files in PR, will avoid loading full content for rest of files")
                    original_file_content_str = ""
                    new_file_content_str = ""
            except Exception as e:
                get_logger().exception(f"Error - bitbucket failed to get file content, error: {e}")
                original_file_content_str = ""
                new_file_content_str = ""
                content_fetch_failed = True

            # Bitbucket's diffstat carries the authoritative per-file counts, so prefer it over
            # counting the patch, field by field. The raw diff can carry no textual hunk, or a
            # truncated one, even when the diffstat reports real additions and removals, and a
            # partially populated diffstat still carries the side it does report.
            lines_added = _diffstat_line_count(diff, "lines_added")
            lines_removed = _diffstat_line_count(diff, "lines_removed")
            if lines_added is None or lines_removed is None:
                patch_added, patch_removed = count_patch_lines(diff_split[index])
                if lines_added is None:
                    lines_added = patch_added
                if lines_removed is None:
                    lines_removed = patch_removed

            old_path = diff.old.path
            old_filename = old_path if old_path and old_path != file_path else None
            file_patch_canonic_structure = FilePatchInfo(
                original_file_content_str,
                new_file_content_str,
                "" if content_fetch_failed else diff_split[index],
                file_path,
                old_filename=old_filename,
                num_plus_lines=lines_added,
                num_minus_lines=lines_removed,
                content_fetch_failed=content_fetch_failed,
            )

            if diff.data['status'] == 'added':
                file_patch_canonic_structure.edit_type = EDIT_TYPE.ADDED
            elif diff.data['status'] == 'removed':
                file_patch_canonic_structure.edit_type = EDIT_TYPE.DELETED
            elif diff.data['status'] == 'modified':
                file_patch_canonic_structure.edit_type = EDIT_TYPE.MODIFIED
            elif diff.data['status'] == 'renamed':
                file_patch_canonic_structure.edit_type = EDIT_TYPE.RENAMED
            diff_files.append(file_patch_canonic_structure)

        if invalid_files_names:
            get_logger().info(f"Disregarding files with invalid extensions:\n{invalid_files_names}")

        self.filtered_diff_file_names = invalid_files_names
        self.diff_files = diff_files
        return diff_files

    def get_latest_commit_url(self):
        return self.pr.data['source']['commit']['links']['html']['href']

    def get_pr_head_sha(self) -> str:
        try:
            head_sha = self.pr.data['source']['commit']['hash']
            return head_sha if isinstance(head_sha, str) else ""
        except (KeyError, AttributeError, TypeError) as e:
            get_logger().warning(f"Failed to get head SHA, error: {e}")
            return ""

    def get_pr_identity(self) -> dict:
        repo = "/".join(
            str(part) for part in (self.workspace_slug, self.repo_slug) if part
        )
        return {
            "url": self.get_pr_url() or "",
            "provider": "bitbucket",
            "repo": repo,
            "number": self.pr_num if self.pr_num is not None else "",
            "head_sha": self.get_pr_head_sha(),
        }

    def _get_cloud_comment(self, comment):
        if isinstance(comment, SimpleNamespace):
            return comment._cloud_comment
        return comment

    def get_comment_url(self, comment):
        comment = self._get_cloud_comment(comment)
        return comment.data["links"]["html"]["href"]

    def supports_html_comment_markers(self) -> bool:
        return False

    def supports_review_comment_identity(self) -> bool:
        return True

    def edit_comment(self, comment, body: str):
        try:
            comment = self._get_cloud_comment(comment)
            body = self.limit_output_characters(body, self.max_comment_length)
            if isinstance(comment, dict):
                # publish_comment returns the raw API payload rather than a client object, so
                # dict.update would only rewrite the local copy and never reach Bitbucket.
                self.pr.put(f"comments/{comment['id']}", data={"content": {"raw": body}})
            else:
                comment.update(content={"raw": body})
            return True
        except Exception as e:
            get_logger().exception(f"Failed to update comment, error: {e}")
            return False

    def publish_comment(self, pr_comment: str, is_temporary: bool = False):
        if is_temporary and not get_settings().config.publish_output_progress:
            get_logger().debug(f"Skipping publish_comment for temporary comment: {pr_comment}")
            return None
        pr_comment = self.limit_output_characters(pr_comment, self.max_comment_length)
        comment = self.pr.comment(pr_comment)
        if is_temporary:
            self.temp_comments.append(comment["id"])
        return comment

    def remove_initial_comment(self):
        try:
            for comment in self.temp_comments:
                self.remove_comment(comment)
        except Exception as e:
            get_logger().exception(f"Failed to remove temp comments, error: {e}")

    def remove_comment(self, comment):
        try:
            comment = self._get_cloud_comment(comment)
            if isinstance(comment, dict):
                comment = comment["id"]
            if (isinstance(comment, int) and not isinstance(comment, bool)) or (
                isinstance(comment, str) and comment.strip()
            ):
                self.pr.delete(f"comments/{str(comment).strip()}")
            else:
                # get_issue_comments returns wrapped client objects that delete themselves.
                comment.delete()
        except Exception as e:
            get_logger().exception(f"Failed to remove comment, error: {e}")

    # function to create_inline_comment
    def create_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                              absolute_position: int = None):
        body = self.limit_output_characters(body, self.max_comment_length)
        position, absolute_position = find_line_number_of_relevant_line_in_file(self.get_diff_files(),
                                                                                relevant_file.strip('`'),
                                                                                relevant_line_in_file,
                                                                                absolute_position)
        if position == -1:
            if get_verbosity_level() >= 2:
                get_logger().info(f"Could not find position for {relevant_file} {relevant_line_in_file}")
            subject_type = "FILE"
        else:
            subject_type = "LINE"
        path = relevant_file.strip()
        return dict(body=body, path=path, position=absolute_position) if subject_type == "LINE" else {}

    def publish_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str | int,
                               original_suggestion=None) -> bool:
        # The base contract passes the line's text; publish_inline_comments passes an already resolved line number.
        if not isinstance(relevant_line_in_file, int):
            comment = self.create_inline_comment(body, relevant_file, relevant_line_in_file)
            if not comment:
                get_logger().error(f"Could not find line '{relevant_line_in_file}' in '{relevant_file}' "
                                   "to publish an inline comment")
                return False
            relevant_file, relevant_line_in_file = comment["path"], comment["position"]
        return self._post_inline_comment(body, relevant_file, relevant_line_in_file)

    def _post_inline_comment(self, body: str, relevant_file: str, from_line: int, to_line: int = None) -> bool:
        # Bitbucket Cloud anchors a span with 'start_to' and 'to'. Anything that is not a real
        # span is posted as a single-line comment.
        body = self.limit_output_characters(body, self.max_comment_length)
        if isinstance(to_line, int) and to_line > from_line:
            inline = {"start_to": from_line, "to": to_line, "path": relevant_file}
            location = f"lines {from_line}-{to_line}"
        else:
            inline = {"to": from_line, "path": relevant_file}
            location = f"line {from_line}"
        payload = json.dumps({
            "content": {
                "raw": body,
            },
            "inline": inline,
        })
        try:
            response = requests.request(
                "POST", self.bitbucket_comment_api_url, data=payload, headers=self.headers,
                timeout=get_http_request_timeout()
            )
            response.raise_for_status()
        except Exception as e:
            get_logger().error(
                f"Failed to publish inline comment to '{relevant_file}' at {location}, error: {e}")
            return False
        if self.auto_resolve_review_findings() and KEY_ISSUE_LOCATION_MARKER_RE.search(body):
            try:
                key = response.json()["id"]
                if type(key) is int and key > 0:
                    self.__dict__.setdefault("_published_review_threads", {})[key] = body
            except (TypeError, ValueError, KeyError):
                get_logger().warning("Missing Bitbucket comment ID; leaving this finding untracked for resolution")
        recent_bodies = getattr(self, "_published_inline_comment_bodies", None)
        if recent_bodies is None:
            recent_bodies = []
            self._published_inline_comment_bodies = recent_bodies
        if body not in recent_bodies:
            recent_bodies.append(body)
        return True

    def get_line_link(self, relevant_file: str, relevant_line_start: int, relevant_line_end: int = None) -> str:
        # Build on the canonical PR URL: _parse_pr_url also accepts a trailing slash and text after the PR number.
        parsed_url = urlparse(self.pr_url)
        pr_web_url = (
            f"{parsed_url.scheme}://{parsed_url.netloc}/{self.workspace_slug}/{self.repo_slug}"
            f"/pull-requests/{self.pr_num}"
        )
        relevant_file = quote(relevant_file, safe="/")
        if relevant_line_start == -1:
            link = f"{pr_web_url}/#L{relevant_file}"
        else:
            link = f"{pr_web_url}/#L{relevant_file}T{relevant_line_start}"
        return link

    def publish_inline_comments(self, comments: list[dict]) -> bool:
        publishable_count = 0
        published_count = 0
        for comment in comments:
            to_line = None
            if 'position' in comment:
                from_line = comment['position']
            elif 'start_line' in comment:  # multi-line comment
                from_line = comment['start_line']
                to_line = comment.get('line')
            elif 'line' in comment:  # single-line comment
                from_line = comment['line']
            else:
                get_logger().error(f"Could not publish inline comment {comment}")
                continue

            publishable_count += 1
            if self._post_inline_comment(comment['body'], comment['path'], from_line, to_line):
                published_count += 1

        # A partial failure must not report failure: the caller republishes the whole
        # list, which would post the already-accepted suggestions a second time.
        return published_count > 0 or publishable_count == 0

    @cache_languages
    def get_languages(self):
        language = self._get_repo().get_data("language")
        return {language: 0} if language else {}

    def get_pr_branch(self):
        return self.pr.source_branch

    # This function attempts to get the default branch of the repository. As a fallback, uses the PR destination branch.
    # Note: Must be running from a PR context.
    def get_repo_default_branch(self):
        try:
            url_repo = f"https://api.bitbucket.org/2.0/repositories/{self.workspace_slug}/{self.repo_slug}/"
            response_repo = requests.request(
                "GET", url_repo, headers=self.headers, timeout=get_http_request_timeout())
            response_repo.raise_for_status()
            return response_repo.json()['mainbranch']['name']
        except (requests.RequestException, KeyError, TypeError) as error:
            if isinstance(error, requests.RequestException):
                get_logger().warning(
                    f"Failed to read the default branch of {self.workspace_slug}/{self.repo_slug} "
                    f"({type(error).__name__}); using the pull request's destination branch instead")
            return self.pr.destination_branch

    def get_owning_namespace(self) -> str | None:
        if not getattr(self, "headers", None):
            return None
        return self.workspace_slug

    def get_pr_description_full(self):
        return self.pr.description

    def get_user_id(self):
        return 0

    def _get_authenticated_account_id(self) -> str:
        agent_account_id = getattr(self, "_agent_account_id", None)
        if isinstance(agent_account_id, str) and agent_account_id.strip():
            return agent_account_id

        response = requests.request(
            "GET",
            "https://api.bitbucket.org/2.0/user",
            headers=self.headers,
            timeout=_get_identity_request_timeout(),
        )
        response.raise_for_status()
        account_data = response.json()
        agent_account_id = account_data.get("account_id") if isinstance(account_data, dict) else None
        if not isinstance(agent_account_id, str) or not agent_account_id.strip():
            raise RuntimeError("Bitbucket authenticated account cannot be verified")
        self._agent_account_id = agent_account_id
        return agent_account_id

    def is_comment_authored_by_pr_agent(self, comment) -> bool:
        """Verify a Bitbucket Cloud comment belongs to this authenticated account."""
        cloud_comment = self._get_cloud_comment(comment)
        comment_data = cloud_comment if isinstance(cloud_comment, dict) else getattr(cloud_comment, "data", None)
        if not isinstance(comment_data, dict):
            raise RuntimeError("Bitbucket comment author cannot be verified")
        author = comment_data.get("user") or comment_data.get("author")
        comment_account_id = author.get("account_id") if isinstance(author, dict) else None
        if not isinstance(comment_account_id, str) or not comment_account_id.strip():
            raise RuntimeError("Bitbucket comment author cannot be verified")

        agent_account_id = self._get_authenticated_account_id()
        return comment_account_id.casefold() == agent_account_id.casefold()

    requires_confirmed_review_resolution = True
    review_state_link_marker = True

    @staticmethod
    def _review_flag(key, default=False):
        return _as_bool_setting(get_settings().get(key, default), setting_name=key)

    def supports_review_finding_state(self) -> bool:
        return self._review_flag("bitbucket.enable_review_finding_state")

    def auto_resolve_review_findings(self) -> bool:
        if not self._review_flag("bitbucket.auto_resolve_fixed_inline_threads"):
            return False
        if not self.supports_review_finding_state():
            get_logger().warning("Bitbucket automatic resolution requires enable_review_finding_state")
            return False
        return all(self._review_flag(f"pr_reviewer.{key}", True)
                   for key in ("inline_key_issues", "persistent_comment", "persistent_finding_state"))

    def _review_files(self, *, binding=False):
        files = self.get_diff_files()
        if not binding and (
            getattr(self, "_review_files_ignored", False) or getattr(self, "filtered_diff_file_names", None)
        ):
            return None
        contents = {}
        for file in files:
            if file.content_fetch_failed or not file.head_file_is_complete or not file.patch:
                if binding:
                    continue
                return None
            added, removed = count_patch_lines(file.patch)
            if file.num_plus_lines != added or file.num_minus_lines != removed:
                if binding:
                    continue
                return None
            if file.filename in contents:
                return None
            contents[file.filename] = (file.head_file if file.edit_type in (EDIT_TYPE.MODIFIED, EDIT_TYPE.ADDED)
                                       and not file.old_filename else None)
            if file.old_filename:
                contents[file.old_filename] = None
        return contents

    def _review_content(self, files, path, head):
        if path not in files and self._pr_head_in_base_repo():
            # An exact revert drops the file from a complete diff. Read the pinned revision only.
            snapshot = self.get_pr_file_content_snapshot(path, self.pr.source_branch)
            files[path] = snapshot.contents if snapshot.exists and snapshot.revision == head else None
        return files.get(path)

    def bind_review_fixes(self, state, findings):
        """Only the POST receipt for a newly published finding may establish its native identity."""
        receipts = self.__dict__.pop("_published_review_threads", {})
        records = {item["finding_id"]: item for item in state["findings"]}
        counts = Counter(normalize_finding(f)["finding_id"] for f in findings)
        files = self._review_files(binding=True) or {}
        threads = None
        head, base = revision(self.pr.data)
        for finding in findings:
            key = normalize_finding(finding)["finding_id"]
            record = records.get(key)
            if not record:
                continue
            previous = record.pop("bitbucket_fix", None)
            if counts[key] != 1:
                continue
            start, end = finding.line_start, finding.line_end
            path = record["path"]
            expected = expected_file(files.get(path), start, end, finding.existing_code, finding.improved_code)
            fingerprint = key_issue_fingerprint(path, finding.rendered_body)
            location = key_issue_location_fingerprint(fingerprint, start, end)
            matches = [(key, body) for key, body in receipts.items()
                       if f"[pr-agent-key-issue-location: {location}]" in body]
            if not matches and isinstance(previous, dict) and previous.get("base") == base:
                omitted = not finding.existing_code and not finding.improved_code
                same_fix = expected and previous.get("expected") == expected
                if not same_fix and not (omitted and previous.get("head") == head):
                    continue
                if threads is None:
                    threads = self._cloud_review_threads(detail_ids=set())
                thread = threads.get(previous.get("id"))
                if (thread and thread.status == "open" and not thread.replies
                        and digest(thread.body) == previous.get("body")):
                    record["bitbucket_fix"] = dict(previous, head=head)
            if expected and len(matches) == 1:
                comment_id, body = matches[0]
                record["bitbucket_fix"] = {
                    "id": comment_id, "body": digest(body), "head": head, "base": base, "expected": expected,
                }

    @staticmethod
    def has_review_resolution_candidates(state):
        return any(item.get("bitbucket_fix") and item["state"] == "ACTIVE"
                   for item in (state or {}).get("findings", []))

    def confirmed_review_findings(self, state):
        if not self.has_review_resolution_candidates(state) or not self.auto_resolve_review_findings():
            return set()
        head, base = revision(self.pr.data)
        files = self._review_files()
        if files is None:
            return set()
        candidates = [record for record in state["findings"]
                      if record["state"] == "ACTIVE" and isinstance(record.get("bitbucket_fix"), dict)
                      and type(record["bitbucket_fix"].get("id")) is int]
        threads = self._cloud_review_threads(detail_ids={record["bitbucket_fix"]["id"] for record in candidates})
        confirmed = set()
        for record in candidates:
            thread = threads.get(record["bitbucket_fix"]["id"])
            if not thread or thread.status != "auto_resolved":
                continue
            content = self._review_content(files, record["path"], head)
            if eligible_thread(record, thread, head, base, content, status="auto_resolved"):
                confirmed.add(record["finding_id"])
        if confirmed and self._fresh_review_revision() != (head, base):
            get_logger().warning("Bitbucket pull request changed during resolution confirmation")
            return set()
        return confirmed

    def review_finding_lock(self) -> AsyncFileLock:
        """Coordinate writers for the same canonical PR across workers sharing the temp directory."""
        key = digest(self.bitbucket_pull_request_api_url.rstrip("/").casefold())
        return AsyncFileLock(Path(tempfile.gettempdir()) / f"pr-agent-bitbucket-{key}.lock")

    def verified_empty_review_diff(self) -> bool | None:
        """Distinguish an exact revert from filtered files or incomplete diff metadata."""
        same_repo = self._same_review_repository()
        if same_repo is False:
            # The snapshot API only supports a branch in the destination repository.
            return None
        return (same_repo is True and self.pr.diff() == "" and self._review_files() == {}
                and self._fresh_review_revision() == revision(self.pr.data))

    def prepare_review_resolutions(self, state, *, link_budget: int | None = None) -> dict[int, str]:
        """Reserve one attempt per eligible thread in the state about to be published."""
        plan = {}
        if not self.auto_resolve_review_findings():
            return plan
        head, base = revision(self.pr.data)
        if state["last_run"]["head_sha"] != head or not state["last_run"]["complete"]:
            return plan
        files = self._review_files()
        if files is None:
            return plan
        threads = self._cloud_review_threads(detail_ids=set())
        reserved = {}
        open_bodies = Counter(t.body for t in threads.values() if t.status == "open")
        for record in state["findings"]:
            evidence = record.get("bitbucket_fix")
            if record["state"] != "ACTIVE" or not isinstance(evidence, dict):
                continue
            if evidence.get("attempted"):
                continue
            key = evidence.get("id")
            thread = threads.get(key)
            if not thread or thread.status != "open" or open_bodies[thread.body] != 1:
                continue
            content = self._review_content(files, record["path"], head)
            if not eligible_thread(record, thread, head, base, content):
                continue
            # Write ahead of the POST. A later open thread may have been reopened by a human.
            evidence["attempted"] = True
            reserved[record["finding_id"]] = key
            plan[key] = thread.body
        if plan and link_budget is not None:
            # All active entries are absent on a clean review. Recheck the encoded size
            # after reserving attempts, and never act on an evicted reservation.
            active = [item for item in state["findings"] if item["state"] == "ACTIVE"]
            # Drop unrelated entries first so an older eligible thread can still be closed.
            active.sort(key=lambda item: (item["finding_id"] in reserved, str(item.get("last_seen", ""))))
            trim_review_state_link(state, active, link_budget)
            retained = {reserved.get(item["finding_id"]) for item in state["findings"]}
            plan = {key: body for key, body in plan.items() if key in retained}
        return plan

    def resolve_review_findings(self, plan: dict[int, str]):
        """Execute only this review's reservations after successful summary publication."""
        if not self.auto_resolve_review_findings():
            return
        for key, body in plan.items():
            if not self.resolve_comment_thread(key, expected_body=body):
                get_logger().warning(f"Stopped automatic resolution at Bitbucket comment {key}; verify its status")
                raise RuntimeError("Bitbucket resolution not confirmed")
            get_inline_comment_store(self).release(marker_fingerprints(body))
            get_logger().info(f"Confirmed Bitbucket resolution for comment {key}")

    def _cloud_review_threads(self, *, detail_ids=None):
        # The SDK iterator follows pagination. Never act on a partially consumed result.
        comments = [comment.data for comment in self.pr.comments()]
        return self._review_threads_with_resolvers(comments, detail_ids)

    def _review_threads_with_resolvers(self, comments, detail_ids=None):
        bot = self._get_authenticated_account_id()
        threads = review_threads(comments, bot)
        # The SDK's paginated list can return resolution={} and has no fields
        # parameter. Verify only ambiguous bot threads against the detail endpoint.
        for key, thread in threads.items():
            if thread.status != "unknown":
                continue
            if detail_ids is None:
                if not KEY_ISSUE_LOCATION_MARKER_RE.search(thread.body):
                    continue
            elif key not in detail_ids:
                continue
            response = requests.request("GET", f"{self.bitbucket_comment_api_url}/{key}",
                                        headers=self.headers, timeout=get_http_request_timeout(), allow_redirects=False)
            response.raise_for_status()
            detail = response.json()
            if (response.status_code != 200 or detail.get("id") != key or not detail.get("resolution")
                    or detail.get("content", {}).get("raw") != thread.body):
                raise RuntimeError("Unverified Bitbucket comment detail")
            verified = review_threads([detail, *thread.replies], bot).get(key)
            if not verified or verified.status not in ("auto_resolved", "resolved"):
                raise RuntimeError("Unverified Bitbucket comment resolver")
            threads[key] = verified
        return threads

    def _iter_review_threads(self):
        if not self.supports_review_finding_state():
            return
        for key, thread in reversed(self._cloud_review_threads().items()):
            inline = thread.opener["inline"]
            end = inline.get("to")
            if not inline.get("path") or type(end) is not int or end < 1:
                continue
            replies = [
                ((reply.get("user") or {}).get("display_name", ""), reply["content"]["raw"])
                for reply in thread.replies if not reply.get("deleted") and not reply.get("pending")
            ]
            body = thread.body
            prose = strip_markers(body).strip()
            prefix, separator, _ = prose.rpartition("\n```diff\n")
            # Only strip a generated fix if the original prose matches the stored fingerprint.
            if separator and prose.endswith("\n```") and key_issue_fingerprint(
                    inline["path"], prefix.rstrip()) in marker_fingerprints(body):
                body = body.replace(prose, prefix.rstrip(), 1)
            yield CodeSuggestionThread(
                thread_id=key, status=thread.status, file=inline["path"], start_line=inline.get("start_to") or end,
                end_line=end, suggestion=body, replies=replies, authored_by_agent=True,
            )

    def _fresh_review_revision(self):
        response = requests.request("GET", self.bitbucket_pull_request_api_url, headers=self.headers,
                                    timeout=get_http_request_timeout())
        response.raise_for_status()
        return revision(response.json())

    def resolve_comment_thread(self, comment_id, *, expected_body=None) -> bool:
        # Keep supports_thread_resolution() false: /ask_line is a separate contract.
        if not self.supports_review_finding_state():
            return False

        def read_thread(key):
            thread = self._cloud_review_threads(detail_ids={key}).get(key)
            if thread and expected_body is not None and thread.body != expected_body:
                raise RuntimeError("Review comment changed")
            return thread

        def post(key):
            # The resolve endpoint is bodyless. Do not inherit the JSON content
            # type used to create and edit comments.
            headers = requests.structures.CaseInsensitiveDict(self.headers)
            headers.pop("Content-Type", None)
            headers["Accept"] = "application/json"
            return requests.request("POST", f"{self.bitbucket_comment_api_url}/{key}/resolve",
                                    headers=headers, timeout=get_http_request_timeout(), allow_redirects=False)

        try:
            return resolve_thread(comment_id, revision(self.pr.data), self._fresh_review_revision,
                                  read_thread, post, self._get_authenticated_account_id())
        except Exception as error:
            reason = str(error) if type(error) is RuntimeError else type(error).__name__
            if isinstance(error, requests.HTTPError) and error.response is not None:
                reason = f"HTTP {error.response.status_code}"
            get_logger().warning(f"Bitbucket thread {comment_id} resolution failed: {reason}")
            return False

    def get_issue_comments(self):
        comments = []

        for comment in self.pr.comments():
            raw_body = getattr(comment, "raw", None)
            if not isinstance(raw_body, str):
                continue

            comments.append(
                SimpleNamespace(
                    body=raw_body,
                    _cloud_comment=comment,
                )
            )

        return comments

    def get_persistent_comment_bodies(self) -> list[str]:
        """Return existing Bitbucket Cloud comment bodies for inline deduplication."""
        bodies = list(getattr(self, "_published_inline_comment_bodies", []))
        comments = self.get_issue_comments()
        released = set()
        if self.auto_resolve_review_findings():
            threads = self._review_threads_with_resolvers([c._cloud_comment.data for c in comments])
            released = {key for key, thread in threads.items()
                        if thread.status == "auto_resolved" and KEY_ISSUE_LOCATION_MARKER_RE.search(thread.body)}
        for comment in comments:
            if released and comment._cloud_comment.data.get("id") in released:
                continue
            body = getattr(comment, "body", "")
            if body and body not in bodies:
                bodies.append(body)
        return bodies

    def get_recent_inline_comment_bodies(self) -> list[str]:
        """Return inline comment bodies published during this provider run."""
        return list(getattr(self, "_published_inline_comment_bodies", []))

    def remove_reaction(self, issue_comment_id: int, reaction_id: int) -> bool:
        return True

    @staticmethod
    def _parse_pr_url(pr_url: str) -> tuple[str, int, int]:
        parsed_url = urlparse(pr_url)

        if "bitbucket.org" not in parsed_url.netloc:
            raise ValueError("The provided URL is not a valid Bitbucket URL")

        path_parts = parsed_url.path.strip("/").split("/")

        if len(path_parts) < 4 or path_parts[2] != "pull-requests":
            raise ValueError(
                "The provided URL does not appear to be a Bitbucket PR URL"
            )

        workspace_slug = path_parts[0]
        repo_slug = path_parts[1]
        try:
            pr_number = int(path_parts[3])
        except ValueError as e:
            raise ValueError("Unable to convert PR number to integer") from e

        return workspace_slug, repo_slug, pr_number

    def _get_repo(self):
        if self.repo is None:
            self.repo = self.bitbucket_client.workspaces.get(
                self.workspace_slug
            ).repositories.get(self.repo_slug)
        return self.repo

    def _get_pr(self):
        return self._get_repo().pullrequests.get(self.pr_num)

    def get_pr_file_content(self, file_path: str, branch: str, propagate_errors: bool = True) -> str:
        try:
            if branch == self.pr.source_branch:
                branch = self.pr.data["source"]["commit"]["hash"]
            elif branch == self.pr.destination_branch:
                branch = self.pr.data["destination"]["commit"]["hash"]
            url = (f"https://api.bitbucket.org/2.0/repositories/{self.workspace_slug}/{self.repo_slug}/src/"
                   f"{branch}/{quote(file_path, safe='/')}")
            response = requests.request("GET", url, headers=self.headers, timeout=get_http_request_timeout())
            if response.status_code == 404:  # not found
                return ""
            # Distinguish an unavailable file from a failed request to prevent an error response
            # body from being treated as repository instructions or changelog content.
            response.raise_for_status()
            # Raw files come without a charset, so response.text would decode a text/* file as ISO-8859-1.
            contents = decode_if_bytes(response.content)
            return contents
        except Exception:
            if propagate_errors:
                raise
            return ""

    def get_pr_file_content_snapshot(self, file_path: str, branch: str) -> FileContentSnapshot:
        if not self._pr_head_in_base_repo():
            raise ValueError("Cannot snapshot a fork pull request for writing")
        if branch != self.pr.source_branch:
            raise ValueError("Bitbucket file snapshots require the PR source branch")
        revision = self.pr.data["source"]["commit"]["hash"]
        if not isinstance(revision, str) or not revision:
            raise ValueError("Bitbucket file snapshot is missing its source commit")
        url = (f"https://api.bitbucket.org/2.0/repositories/{self.workspace_slug}/{self.repo_slug}/src/"
               f"{revision}/{quote(file_path, safe='/')}")
        response = requests.request(
            "GET", url, headers=self.headers, timeout=get_http_request_timeout())
        if response.status_code == 404:
            return FileContentSnapshot("", False, revision)
        response.raise_for_status()
        return FileContentSnapshot(decode_if_bytes(response.content), True, revision)

    def create_or_update_pr_file(
        self, file_path: str, branch: str, contents="", message="", *, expected_snapshot: FileContentSnapshot
    ) -> None:
        if not self._pr_head_in_base_repo():
            raise ValueError("Cannot write to a fork pull request")
        if branch != self.pr.source_branch:
            raise ValueError("Bitbucket file writes require the PR source branch")
        if not isinstance(expected_snapshot.revision, str) or not expected_snapshot.revision:
            raise ValueError("Bitbucket file write requires the captured source commit")
        url = (f"https://api.bitbucket.org/2.0/repositories/{self.workspace_slug}/{self.repo_slug}/src/")
        if not message:
            if contents:
                message = f"Update {file_path}"
            else:
                message = f"Create {file_path}"
        files = {file_path: contents}
        data = {
            "message": message,
            "branch": branch,
            # Assert the current HEAD of an existing branch; do not rely on this to
            # guard a deleted branch's lifecycle because this endpoint can recreate it.
            "parents": expected_snapshot.revision,
        }
        headers = {'Authorization': self.headers['Authorization']} if 'Authorization' in self.headers else {}
        response = requests.request(
            "POST", url, headers=headers, data=data, files=files, timeout=get_http_request_timeout())
        response.raise_for_status()

    def _get_pr_file_content(self, remote_link: str, *, raise_on_error: bool = False):
        try:
            response = requests.request("GET", remote_link, headers=self.headers, timeout=get_http_request_timeout())
            if response.status_code == 404:  # not found
                return ""
            response.raise_for_status()
            contents = decode_if_bytes(response.content)
            return contents
        except Exception as error:
            if isinstance(error, requests.RequestException):
                get_logger().warning(
                    f"Failed to read {remote_link!r} ({type(error).__name__}); treating it as an empty file")
            if raise_on_error:
                raise
            return ""

    def get_commit_messages(self) -> str:
        return ""  # not implemented yet

    # bitbucket does not support labels
    def publish_description(self, pr_title: str, description: str) -> None:
        payload_dict = {"description": description}
        if pr_title is not None:
            payload_dict["title"] = pr_title
        payload = json.dumps(payload_dict)

        response = requests.request(
            "PUT", self.bitbucket_pull_request_api_url, headers=self.headers, data=payload,
            timeout=get_http_request_timeout())
        if not 200 <= response.status_code < 300:
            message = f"Failed to update description, error code: {response.status_code}"
            get_logger().error(message)
            raise RuntimeError(message)

    # bitbucket does not support labels
    def publish_labels(self, pr_types: list):
        pass

    # bitbucket does not support labels
    def get_pr_labels(self, update=False):
        pass
    #Clone related
    def _prepare_clone_url_with_token(self, repo_url_to_clone: str) -> str | None:
        if "bitbucket.org" not in repo_url_to_clone:
            get_logger().error("Repo URL is not a valid bitbucket URL.")
            return None

        (scheme, base_url) = repo_url_to_clone.split("bitbucket.org")
        if not all([scheme, base_url]):
            get_logger().error(
                f"repo_url_to_clone: {redact_credentials(repo_url_to_clone)} is not a valid bitbucket URL.")
            return None

        if self.auth_type == "basic":
            # Basic auth with token
            clone_url = f"{scheme}x-token-auth:{self.basic_token}@bitbucket.org{base_url}"
        elif self.auth_type == "bearer":
            # Bearer token
            clone_url = f"{scheme}x-token-auth:{self.bearer_token}@bitbucket.org{base_url}"
        else:
            # This case should ideally not be reached if __init__ validates auth_type
            get_logger().error(
                f"Unsupported or uninitialized auth_type: "
                f"{getattr(self, 'auth_type', 'N/A')}. Returning None"
            )
            return None

        return clone_url
