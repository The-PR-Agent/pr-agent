import difflib
import subprocess
from types import SimpleNamespace
from urllib.parse import quote, quote_plus, urlparse

from atlassian.bitbucket import Bitbucket
from packaging.version import parse as parse_version
from requests.exceptions import HTTPError

from pr_agent.agent.request_policy import policy_metadata, policy_value

from ..algo.file_filter import filter_ignored
from ..algo.git_patch_processing import count_patch_lines, decode_if_bytes, split_diff_lines
from ..algo.language_handler import is_valid_file
from ..algo.types import EDIT_TYPE, FilePatchInfo
from ..algo.utils import find_line_number_of_relevant_line_in_file, load_large_diff, replace_suggestion_blocks
from ..config_loader import get_settings, get_verbosity_level
from ..log import get_logger
from .git_provider import GitProvider, cache_languages, get_git_ssl_env

# Official Bitbucket Server API: Comment.getText() is
# @RequiredString(size=32768) — "the raw text of the comment (limited to 32k)".
# The REST API reports validation failures as HTTP 400, so an overlong review
# would fail the whole publish rather than being truncated server-side.
MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH = 32768

# Official Bitbucket Server API: PullRequest.getDescription() is
# @OptionalString(size=32768) — "limit to 32k". REST validation returns HTTP 400,
# so an overlong /describe body would fail the whole publish.
MAX_PR_DESCRIPTION_BITBUCKET_SERVER_LENGTH = 32768


class BitbucketServerProvider(GitProvider):
    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        return policy_metadata(title=self.pr.title, sender=policy_value(self.pr, "author", "user", "name"),
                               repo_full_name=f"{self.workspace_slug}/{self.repo_slug}",
                               source_branch=policy_value(self.pr, "fromRef", "displayId"),
                               target_branch=policy_value(self.pr, "toRef", "displayId"))

    def __init__(
            self, pr_url: str | None = None, incremental: bool | None = False,
            bitbucket_client: Bitbucket | None = None,
    ):
        self.bitbucket_server_url = None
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
        self._pr_changes = None
        self.bitbucket_pull_request_api_url = pr_url
        # The reviewer reserves the hidden state marker inside max_comment_chars
        # (see PRReviewer._review_comment_max_chars). Without this, a long review
        # is truncated at the tail by publish_comment and the marker is lost.
        self.max_comment_chars = MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH
        self.bearer_token = get_settings().get("BITBUCKET_SERVER.BEARER_TOKEN", None)
        # Get username and password from settings
        username = get_settings().get("BITBUCKET_SERVER.USERNAME", None)
        password = get_settings().get("BITBUCKET_SERVER.PASSWORD", None)
        if bitbucket_client: # if Bitbucket client is provided, use it
            self.bitbucket_client = bitbucket_client
            self.bitbucket_server_url = getattr(bitbucket_client, 'url', None) or self._parse_bitbucket_server(pr_url)
        else:
            self.bitbucket_server_url = self._parse_bitbucket_server(pr_url)
            if not self.bitbucket_server_url:
                raise ValueError("Invalid or missing Bitbucket Server URL parsed from PR URL.")

            if self.bearer_token:  # if bearer token is provided, use it
                self.bitbucket_client = Bitbucket(
                    url=self.bitbucket_server_url,
                    token=self.bearer_token
                )
            else:  # otherwise use username and password
                self.bitbucket_client = Bitbucket(
                    url=self.bitbucket_server_url,
                    username=username,
                    password=password
                )
        try:
            self.bitbucket_api_version = parse_version(
                self.bitbucket_client.get("rest/api/1.0/application-properties").get('version')
            )
        except Exception:
            self.bitbucket_api_version = None

        if pr_url:
            self.set_pr(pr_url)

    def get_git_repo_url(self, pr_url: str=None) -> str: #bitbucket server does not support issue url, so ignore param
        try:
            parsed_url = urlparse(self.pr_url)
            return f"{parsed_url.scheme}://{parsed_url.netloc}/scm/{self.workspace_slug.lower()}/{self.repo_slug.lower()}.git"
        except Exception:
            get_logger().exception(f"url is not a valid merge requests url: {self.pr_url}")
            return ""

    # Given a git repo url, return prefix and suffix of the provider in order to view a given
    # file belonging to that repo.
    # Example: https://bitbucket.dev.my_inc.com/scm/my_work/my_repo.git and branch: my_branch
    # -> prefix: "https://bitbucket.dev.my_inc.com/projects/MY_WORK/repos/my_repo/browse/src",
    # suffix: "?at=refs%2Fheads%2Fmy_branch"
    # In case git url is not provided, provider will use PR context (which includes branch) to
    # determine the prefix and suffix.
    def get_canonical_url_parts(self, repo_git_url:str=None, desired_branch:str=None) -> tuple[str, str]:
        workspace_name = None
        project_name = None
        if not repo_git_url:
            workspace_name = self.workspace_slug
            project_name = self.repo_slug
            default_branch_dict = self.bitbucket_client.get_default_branch(workspace_name, project_name)
            if 'displayId' in default_branch_dict:
                desired_branch = default_branch_dict['displayId']
            else:
                get_logger().error(f"Cannot obtain default branch for workspace_name={workspace_name}, "
                                   f"project_name={project_name}, default_branch_dict={default_branch_dict}")
                return ("", "")
        elif '.git' in repo_git_url and 'scm/' in repo_git_url:
            repo_path = repo_git_url.rstrip('/').removesuffix('.git').split('scm/')[-1]
            if repo_path.count('/') == 1:  # Has to have the form <workspace>/<repo>
                workspace_name, project_name = repo_path.split('/')
        if not workspace_name or not project_name:
            get_logger().error(
                f"workspace_name or project_name not found in context, either git url: "
                f"{repo_git_url} or uninitialized workspace/project."
            )
            return ("", "")
        prefix = f"{self.bitbucket_server_url}/projects/{workspace_name}/repos/{project_name}/browse"
        suffix = f"?at=refs%2Fheads%2F{quote(desired_branch, safe='')}"
        return (prefix, suffix)

    def get_repo_settings(self):
        settings_files = []
        global_settings = self._get_global_repo_settings()
        if global_settings:
            settings_files.append(("global", global_settings))
        try:
            content = self.bitbucket_client.get_content_of_file(self.workspace_slug, self.repo_slug, ".pr_agent.toml")
            settings_files.append(("local", content))
        except HTTPError as e:
            if e.response.status_code == 404:  # not found
                pass
            else:
                # A missing .pr_agent.toml is an expected, optional case (like the other
                # git providers), so don't report it as an error. Log at info level to keep
                # visibility for genuinely unexpected failures without alarming users.
                get_logger().info(f"Failed to load .pr_agent.toml file, error: {e}")
        except Exception as e:
            get_logger().info(f"Failed to load .pr_agent.toml file, error: {e}")
        return settings_files or ""

    def _get_global_settings_cache_key(self, workspace: str) -> str:
        return f"bitbucket-server:{getattr(self, "bitbucket_server_url", "")}:{workspace}"

    def _fetch_global_repo_settings(self, workspace, settings_repo):
        # A missing settings repo/file (404) is an expected fallback -> return "" (cached).
        try:
            return self.bitbucket_client.get_content_of_file(workspace, settings_repo, ".pr_agent.toml")
        except HTTPError as e:
            if e.response.status_code == 404:
                return ""
            raise
        # Transient/unexpected errors propagate so the caller does not cache the failure.

    def get_repo_file_content(self, file_path: str, from_default_branch: bool = False):
        # Read from the PR target ref (the branch being merged into), matching the other providers,
        # or from the repository default branch when from_default_branch is requested.
        ref = self.get_repo_context_ref(from_default_branch)
        return self.get_file(file_path, ref)

    def get_repo_context_ref(self, from_default_branch: bool = False) -> str | None:
        if from_default_branch:
            default_branch_dict = self.bitbucket_client.get_default_branch(self.workspace_slug, self.repo_slug)
            return default_branch_dict.get('displayId') or self.pr.toRef['latestCommit']
        return self.pr.toRef['latestCommit']

    def get_pr_id(self):
        return self.pr_num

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
            # Render multi-line suggestions as a code block because Bitbucket does not support them.
            # See https://jira.atlassian.com/browse/BSERV-4553.
            body = body.replace("```suggestion", "```")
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

    def _log_invalid_code_suggestion(self, message: str) -> None:
        get_logger().warning(message)

    def _log_code_suggestion_publish_error(self, error: Exception) -> None:
        get_logger().error(f"Bitbucket Server failed to publish code suggestion, error: {error}")

    def is_supported(self, capability: str) -> bool:
        if capability in [
            'get_labels',
            'gfm_markdown',
            'head_ci_status',
            'head_staleness',
            'author_human_check',
        ]:
            return False
        return True

    def supports_markdown_tables(self) -> bool:
        # Bitbucket Data Center renders Markdown tables in comments, but not GFM.
        return True

    def set_pr(self, pr_url: str):
        self.workspace_slug, self.repo_slug, self.pr_num = self._parse_pr_url(pr_url)
        self.pr = self._get_pr()

    def get_file(self, path: str, commit_id: str, *, missing_is_error: bool = False):
        file_content = ""
        try:
            # atlassian adds the path to the URL unescaped; quote it so "#", "?" and "%" stay part of the file name.
            file_content = self.bitbucket_client.get_content_of_file(self.workspace_slug,
                                                                     self.repo_slug,
                                                                     quote(path, safe="/"),
                                                                     commit_id)
        except HTTPError as e:
            if getattr(getattr(e, "response", None), "status_code", None) == 404:
                if missing_is_error:
                    raise
                get_logger().debug(f"File {path} not found at commit id: {commit_id}")
                return file_content
            raise
        return file_content

    def _get_pull_request_changes(self):
        """Return the pull request change list, fetching it at most once per provider instance.

        Fetch it once for get_files(), get_languages() and get_diff_files() instead of once
        per caller, or the paginated changes request is re-issued several times per command.
        """
        cached = getattr(self, "_pr_changes", None)
        if cached is None:
            cached = list(
                self.bitbucket_client.get_pull_requests_changes(self.workspace_slug, self.repo_slug, self.pr_num)
            )
            self._pr_changes = cached
        return cached

    def get_files(self):
        return [change["path"]['toString'] for change in self._get_pull_request_changes()]

    #gets the best common ancestor: https://git-scm.com/docs/git-merge-base
    @staticmethod
    def get_best_common_ancestor(source_commits_list, destination_commits_list, guaranteed_common_ancestor) -> str:
        destination_commit_hashes = {commit['id'] for commit in destination_commits_list} | {guaranteed_common_ancestor}

        for commit in source_commits_list:
            for parent_commit in commit['parents']:
                if parent_commit['id'] in destination_commit_hashes:
                    return parent_commit['id']

        return guaranteed_common_ancestor

    def get_diff_files(self) -> list[FilePatchInfo]:
        # `is not None`: an empty diff is a completed result and caches like any other,
        # so repeated calls within a command make one round of API calls (#4860).
        if self.diff_files is not None:
            return self.diff_files

        head_sha = self.pr.fromRef['latestCommit']

        diff_files = []
        invalid_files_names = []
        original_file_content_str = ""
        new_file_content_str = ""

        changes_original = self._get_pull_request_changes()
        changes = filter_ignored(changes_original, 'bitbucket_server')
        retained_changes = []
        for change in changes:
            file_path = change['path']['toString']
            if not is_valid_file(file_path.split("/")[-1]):
                get_logger().info(f"Skipping a non-code file: {file_path}")
                invalid_files_names.append(file_path)
                continue
            retained_changes.append(change)

        if any(change['type'] != 'ADD' for change in retained_changes):
            # if Bitbucket api version is >= 8.16 then use the merge-base api for 2-way diff calculation
            if self.bitbucket_api_version is not None and self.bitbucket_api_version >= parse_version("8.16"):
                try:
                    base_sha = self.bitbucket_client.get(self._get_merge_base())['id']
                except Exception as e:
                    get_logger().error(f"Failed to get the best common ancestor for PR: {self.pr_url}, \nerror: {e}")
                    raise e
            else:
                source_commits_list = list(self.bitbucket_client.get_pull_requests_commits(
                    self.workspace_slug,
                    self.repo_slug,
                    self.pr_num
                ))
                # if Bitbucket api version is None or < 7.0 then do a simple diff with a guaranteed common ancestor
                base_sha = source_commits_list[-1]['parents'][0]['id']
                # if Bitbucket api version is 7.0-8.15 then use 2-way diff functionality for the base_sha
                if self.bitbucket_api_version is not None and self.bitbucket_api_version >= parse_version("7.0"):
                    try:
                        destination_commits = list(
                            self.bitbucket_client.get_commits(self.workspace_slug, self.repo_slug, base_sha,
                                                              self.pr.toRef['latestCommit']))
                        base_sha = self.get_best_common_ancestor(source_commits_list, destination_commits, base_sha)
                    except Exception as e:
                        get_logger().error(
                            f"Failed to get the commit list for calculating best common ancestor "
                            f"for PR: {self.pr_url}, \nerror: {e}"
                        )
                        raise e

        for change in retained_changes:
            file_path = change['path']['toString']
            old_filename = None
            content_fetch_failed = False
            try:
                match change['type']:
                    case 'ADD':
                        edit_type = EDIT_TYPE.ADDED
                        new_file_content_str = self.get_file(file_path, head_sha, missing_is_error=True)
                        new_file_content_str = decode_if_bytes(new_file_content_str)
                        original_file_content_str = ""
                    case 'DELETE':
                        edit_type = EDIT_TYPE.DELETED
                        new_file_content_str = ""
                        original_file_content_str = self.get_file(file_path, base_sha, missing_is_error=True)
                        original_file_content_str = decode_if_bytes(original_file_content_str)
                    case 'MOVE' | 'RENAME':
                        edit_type = EDIT_TYPE.RENAMED
                        source_path = change.get('srcPath') or {}
                        original_file_path = source_path.get('toString', file_path)
                        old_filename = original_file_path if original_file_path != file_path else None
                        original_file_content_str = self.get_file(original_file_path, base_sha, missing_is_error=True)
                        original_file_content_str = decode_if_bytes(original_file_content_str)
                        new_file_content_str = self.get_file(file_path, head_sha, missing_is_error=True)
                        new_file_content_str = decode_if_bytes(new_file_content_str)
                    case _:
                        edit_type = EDIT_TYPE.MODIFIED
                        original_file_content_str = self.get_file(file_path, base_sha, missing_is_error=True)
                        original_file_content_str = decode_if_bytes(original_file_content_str)
                        new_file_content_str = self.get_file(file_path, head_sha, missing_is_error=True)
                        new_file_content_str = decode_if_bytes(new_file_content_str)
            except HTTPError as e:
                if getattr(getattr(e, "response", None), "status_code", None) != 404:
                    raise
                # An unreadable side would render as a whole-file add or delete, so keep the file
                # as an unreadable-file notice instead of inventing changes.
                get_logger().warning(f"Not emitting a patch for {file_path}: its content could not be read ({e})")
                original_file_content_str = new_file_content_str = ""
                content_fetch_failed = True

            patch = "" if content_fetch_failed else load_large_diff(
                file_path, new_file_content_str, original_file_content_str, show_warning=False)

            num_plus_lines, num_minus_lines = count_patch_lines(patch)
            diff_files.append(
                FilePatchInfo(
                    original_file_content_str,
                    new_file_content_str,
                    patch,
                    file_path,
                    edit_type=edit_type,
                    old_filename=old_filename,
                    num_plus_lines=num_plus_lines,
                    num_minus_lines=num_minus_lines,
                    content_fetch_failed=content_fetch_failed,
                )
            )

        self.filtered_diff_file_names = invalid_files_names
        self.diff_files = diff_files
        return diff_files

    def publish_comment(self, pr_comment: str, is_temporary: bool = False, as_thread: bool = False):
        if not is_temporary:
            pr_comment = self.limit_output_characters(pr_comment, MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH)
            return self.bitbucket_client.add_pull_request_comment(
                self.workspace_slug, self.repo_slug, self.pr_num, pr_comment
            )
        return None

    def supports_html_comment_markers(self) -> bool:
        return False

    def supports_review_comment_identity(self) -> bool:
        return True

    def edit_comment(self, comment, body: str) -> bool:
        body = self.limit_output_characters(body, MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH)
        try:
            self.bitbucket_client.update_pull_request_comment(
                self.workspace_slug,
                self.repo_slug,
                self.pr_num,
                comment.id,
                body,
                comment.version,
            )
            return True
        except HTTPError as e:
            if getattr(getattr(e, "response", None), "status_code", None) == 409:
                try:
                    current = self.bitbucket_client.get_pull_request_comment(
                        self.workspace_slug,
                        self.repo_slug,
                        self.pr_num,
                        comment.id,
                    )
                    current_version = current.get("version") if isinstance(current, dict) else None
                    if not isinstance(current_version, int):
                        raise ValueError("Bitbucket returned a comment without a valid version")
                    self.bitbucket_client.update_pull_request_comment(
                        self.workspace_slug,
                        self.repo_slug,
                        self.pr_num,
                        comment.id,
                        body,
                        current_version,
                    )
                    return True
                except Exception as retry_error:
                    get_logger().exception(
                        f"Failed to update comment after refreshing its version, error: {retry_error}"
                    )
                    return False
            get_logger().exception(f"Failed to update comment, error: {e}")
            return False
        except Exception as e:
            get_logger().exception(f"Failed to update comment, error: {e}")
            return False

    def remove_initial_comment(self):
        try:
            for comment in self.temp_comments:
                self.remove_comment(comment)
        except ValueError as e:
            get_logger().exception(f"Failed to remove temp comments, error: {e}")

    def remove_comment(self, comment):
        comment_id = comment.get("id") if isinstance(comment, dict) else getattr(comment, "id", None)
        comment_version = comment.get("version") if isinstance(comment, dict) else getattr(comment, "version", None)
        if not isinstance(comment_id, int) or not isinstance(comment_version, int):
            get_logger().warning(
                f"Failed to remove Bitbucket Server comment: invalid id or version for {comment!r}"
            )
            return False

        try:
            self.bitbucket_client.delete_pull_request_comment(
                self.workspace_slug,
                self.repo_slug,
                self.pr_num,
                comment_id,
                comment_version,
            )
            return True
        except Exception as e:
            get_logger().exception(f"Failed to remove comment, error: {e}")
            return False

    # function to create_inline_comment
    def create_inline_comment(self, body: str, relevant_file: str, relevant_line_in_file: str,
                              absolute_position: int = None):

        position, absolute_position = find_line_number_of_relevant_line_in_file(
            self.get_diff_files(),
            relevant_file.strip('`'),
            relevant_line_in_file,
            absolute_position
        )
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
        body = self.limit_output_characters(body, MAX_PR_COMMENT_BITBUCKET_SERVER_LENGTH)
        payload = {
            "text": body,
            "severity": "NORMAL",
            "anchor": {
                "diffType": "EFFECTIVE",
                "path": relevant_file,
                "lineType": "ADDED",
                "line": relevant_line_in_file,
                "fileType": "TO"
            }
        }

        try:
            self.bitbucket_client.post(self._get_pr_comments_path(), data=payload)
        except Exception as e:
            get_logger().error(
                f"Failed to publish inline comment to '{relevant_file}' at line "
                f"{relevant_line_in_file}, error: {e}"
            )
            return False
        recent_bodies = getattr(self, "_published_inline_comment_bodies", None)
        if recent_bodies is None:
            recent_bodies = []
            self._published_inline_comment_bodies = recent_bodies
        if body not in recent_bodies:
            recent_bodies.append(body)
        return True

    def get_line_link(self, relevant_file: str, relevant_line_start: int, relevant_line_end: int = None) -> str:
        # Build on the canonical PR URL: a pasted browser URL usually ends in /overview.
        pr_web_url = self._get_pr_web_url()
        if relevant_line_start == -1:
            link = f"{pr_web_url}/diff#{quote_plus(relevant_file)}"
        else:
            link = f"{pr_web_url}/diff#{quote_plus(relevant_file)}?t={relevant_line_start}"
        return link

    def publish_inline_comments(self, comments: list[dict]) -> bool:
        publishable_count = 0
        published_count = 0
        for comment in comments:
            if 'position' in comment:
                from_line = comment['position']
            elif 'start_line' in comment: # multi-line comment
                # note that bitbucket does not seem to support range - only a comment on a single line - https://community.developer.atlassian.com/t/api-post-endpoint-for-inline-pull-request-comments/60452
                from_line = comment['start_line']
            elif 'line' in comment: # single-line comment
                from_line = comment['line']
            else:
                get_logger().error(f"Could not publish inline comment: {comment}")
                continue

            publishable_count += 1
            if self.publish_inline_comment(comment['body'], comment['path'], from_line):
                published_count += 1

        # A partial failure must not report failure: the caller republishes the whole
        # list, which would post the already-accepted suggestions a second time.
        return published_count > 0 or publishable_count == 0

    @cache_languages
    def get_languages(self):
        return self._language_percentages(self.get_files())

    def get_pr_branch(self):
        return self.pr.fromRef['displayId']

    def get_owning_namespace(self) -> str | None:
        return self.workspace_slug

    def get_pr_description_full(self):
        if hasattr(self.pr, "description"):
            return self.pr.description
        else:
            return None

    def get_user_id(self):
        return 0

    def get_issue_comments(self):
        comments = []
        activities = self.bitbucket_client.get_pull_requests_activities(
            self.workspace_slug,
            self.repo_slug,
            self.pr_num,
            limit=100,
        )
        for activity in activities:
            if not isinstance(activity, dict) or activity.get("action") != "COMMENTED":
                continue
            comment = activity.get("comment")
            if not isinstance(comment, dict):
                continue
            if comment.get("parent") or comment.get("anchor") or comment.get("state") == "DELETED":
                continue
            body = comment.get("text")
            comment_id = comment.get("id")
            version = comment.get("version")
            if not isinstance(body, str) or not isinstance(comment_id, int) or not isinstance(version, int):
                continue
            author = comment.get("author") if isinstance(comment.get("author"), dict) else {}
            comments.append(SimpleNamespace(
                body=body,
                id=comment_id,
                version=version,
                user=SimpleNamespace(login=author.get("name") or author.get("slug") or ""),
            ))
        return sorted(comments, key=lambda comment: comment.id)

    def get_issue_comments_newest_first(self):
        # The activities feed has no documented ordering, so order by comment id,
        # which Bitbucket Server assigns monotonically.
        return sorted(self.get_issue_comments(), key=lambda comment: comment.id, reverse=True)

    def get_persistent_comment_bodies(self) -> list[str]:
        """Return existing Bitbucket Server comment bodies, inline included, for inline deduplication."""
        bodies = list(getattr(self, "_published_inline_comment_bodies", []))
        activities = self.bitbucket_client.get_pull_requests_activities(
            self.workspace_slug,
            self.repo_slug,
            self.pr_num,
            limit=100,
        )
        for activity in activities:
            if not isinstance(activity, dict) or activity.get("action") != "COMMENTED":
                continue
            comment = activity.get("comment")
            if not isinstance(comment, dict) or comment.get("state") == "DELETED":
                continue
            body = comment.get("text")
            if isinstance(body, str) and body and body not in bodies:
                bodies.append(body)
        return bodies

    def get_recent_inline_comment_bodies(self) -> list[str]:
        """Return inline comment bodies published during this provider run."""
        return list(getattr(self, "_published_inline_comment_bodies", []))

    def get_comment_url(self, comment) -> str:
        return f"{self._get_pr_web_url()}/overview?commentId={comment.id}"

    def get_latest_commit_url(self) -> str:
        try:
            return f"{self._get_repo_web_url()}/commits/{self.pr.fromRef['latestCommit']}"
        except Exception as e:
            get_logger().warning(f"Failed to get latest commit URL, error: {e}")
            return ""

    def get_pr_head_sha(self) -> str:
        try:
            head_sha = self.pr.fromRef['latestCommit']
            return head_sha if isinstance(head_sha, str) else ""
        except (KeyError, TypeError) as e:
            get_logger().warning(f"Failed to get head SHA, error: {e}")
            return ""

    def get_pr_identity(self) -> dict:
        repo = "/".join(
            str(part) for part in (self.workspace_slug, self.repo_slug) if part
        )
        return {
            "url": self.get_pr_url() or "",
            "provider": "bitbucket_server",
            "repo": repo,
            "number": self.pr_num if self.pr_num is not None else "",
            "head_sha": self.get_pr_head_sha(),
        }

    def add_eyes_reaction(self, issue_comment_id: int, disable_eyes: bool = False) -> int | None:
        return None

    def remove_reaction(self, issue_comment_id: int, reaction_id: int) -> bool:
        return True

    @staticmethod
    def _pr_path_index(path_parts: list[str]) -> int | None:
        # Index of the segment that starts {projects|users}/{owner}/repos/{repo}/pull-requests/{id}, so a context
        # path, project, user or repository named "projects" or "users" is not taken for it.
        for index, part in enumerate(path_parts[:-5]):
            if (part in ("projects", "users") and path_parts[index + 2] == "repos"
                    and path_parts[index + 4] == "pull-requests"):
                return index
        return None

    @staticmethod
    def _parse_bitbucket_server(url: str) -> str:
        # PR URLs use either projects/{project} or users/{user} after the Bitbucket Server base URL.
        parsed_url = urlparse(url)
        path_parts = parsed_url.path.split("/")
        pr_path_index = BitbucketServerProvider._pr_path_index(path_parts)
        if pr_path_index is not None:
            server_path = "/".join(path_parts[:pr_path_index]).strip("/")
            return f"{parsed_url.scheme}://{parsed_url.netloc}/{server_path}".strip("/")
        return f"{parsed_url.scheme}://{parsed_url.netloc}"

    @staticmethod
    def _parse_pr_url(pr_url: str) -> tuple[str, str, int]:
        # pr url format: f"{bitbucket_server}/projects/{project_name}/repos/{repository_name}/pull-requests/{pr_id}"
        parsed_url = urlparse(pr_url)

        path_parts = parsed_url.path.strip("/").split("/")
        pr_path_index = BitbucketServerProvider._pr_path_index(path_parts)
        if pr_path_index is None:
            raise ValueError(f"The provided URL '{pr_url}' does not appear to be a Bitbucket PR URL")

        path_parts = path_parts[pr_path_index:]
        workspace_slug = path_parts[1]
        if path_parts[0] == "users":
            workspace_slug = f"~{workspace_slug}"
        repo_slug = path_parts[3]
        try:
            pr_number = int(path_parts[5])
        except ValueError as e:
            raise ValueError(f"Unable to convert PR number '{path_parts[5]}' to integer") from e

        return workspace_slug, repo_slug, pr_number

    def _get_repo(self):
        if self.repo is None:
            self.repo = self.bitbucket_client.get_repo(self.workspace_slug, self.repo_slug)
        return self.repo

    def _get_pr(self):
        try:
            pr = self.bitbucket_client.get_pull_request(self.workspace_slug, self.repo_slug,
                                                        pull_request_id=self.pr_num)
            return type('new_dict', (object,), pr)
        except Exception as e:
            get_logger().error(f"Failed to get pull request, error: {e}")
            raise e

    def _get_pr_file_content(self, remote_link: str):
        return ""

    def get_commit_messages(self) -> str:
        return ""

    # bitbucket does not support labels
    def publish_description(self, pr_title: str, description: str):
        pr = self.pr
        if pr_title is None:
            # Replace-style update: an omitted/stale title would be lost, so
            # re-fetch to preserve a title edited during the describe run.
            pr = self._get_pr()
            self.pr = pr
        description = self.limit_description_characters(
            description, MAX_PR_DESCRIPTION_BITBUCKET_SERVER_LENGTH
        )
        payload = {
            "version": pr.version,
            "description": description,
            "title": pr_title if pr_title is not None else pr.title,
            "reviewers": pr.reviewers  # needs to be sent otherwise gets wiped
        }
        try:
            self.bitbucket_client.update_pull_request(self.workspace_slug, self.repo_slug, str(self.pr_num), payload)
        except Exception as e:
            get_logger().error(f"Failed to update pull request, error: {e}")
            raise e

    # bitbucket does not support labels
    def publish_labels(self, pr_types: list):
        pass

    # bitbucket does not support labels
    def get_pr_labels(self, update=False):
        pass

    def _get_pr_comments_path(self):
        return (
            f"rest/api/latest/projects/{self.workspace_slug}/repos/{self.repo_slug}/"
            f"pull-requests/{self.pr_num}/comments"
        )

    def _get_repo_web_url(self) -> str:
        parsed_url = urlparse(self.pr_url)
        repo_path = parsed_url.path.rsplit("/pull-requests/", 1)[0]
        return f"{parsed_url.scheme}://{parsed_url.netloc}{repo_path}"

    def _get_pr_web_url(self) -> str:
        return f"{self._get_repo_web_url()}/pull-requests/{self.pr_num}"

    def _get_merge_base(self):
        return (
            f"rest/api/latest/projects/{self.workspace_slug}/repos/{self.repo_slug}/"
            f"pull-requests/{self.pr_num}/merge-base"
        )
    # Clone related
    def _prepare_clone_url_with_token(self, repo_url_to_clone: str) -> str | None:
        if 'bitbucket.' not in repo_url_to_clone:
            get_logger().error("Repo URL is not a valid bitbucket URL.")
            return None
        bearer_token = self.bearer_token
        if not bearer_token:
            get_logger().error("No bearer token provided. Returning None")
            return None
        # Return unmodified URL as the token is passed via HTTP headers in _clone_inner, as seen below.
        return repo_url_to_clone

    #Overriding the shell command, since for some reason usage of x-token-auth doesn't work, as mentioned here:
    # https://stackoverflow.com/questions/56760396/cloning-bitbucket-server-repo-with-access-tokens
    def _clone_inner(self, repo_url: str, dest_folder: str, operation_timeout_in_seconds: int=None):
        bearer_token = self.bearer_token
        if not bearer_token:
            #Shouldn't happen since this is checked in _prepare_clone, therefore - throwing an exception.
            raise RuntimeError("Bearer token is required!")

        # Pass the header through the Git process environment (Git >= 2.31), so it never
        # reaches argv or the checkout's .git/config.
        ssl_env = {
            **get_git_ssl_env(),
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.extraHeader",
            "GIT_CONFIG_VALUE_0": f"Authorization: Bearer {bearer_token}",
        }
        cli_args = ["git", "clone", "--filter=blob:none", "--depth", "1", repo_url, dest_folder]
        subprocess.run(cli_args, env=ssl_env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=operation_timeout_in_seconds)
