import os
import stat
from collections import deque
from pathlib import Path

from git import IndexObject, Repo, Submodule

from pr_agent.agent.request_policy import policy_metadata
from pr_agent.algo.comment_identity import format_pr_code_suggestions_header
from pr_agent.algo.file_filter import filter_ignored_with_status
from pr_agent.algo.git_patch_processing import count_patch_lines
from pr_agent.algo.language_handler import partition_files_by_language_filter
from pr_agent.algo.review_json_output import same_output_file
from pr_agent.algo.run_output import append_run_details
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import _find_repository_root, get_settings
from pr_agent.git_providers.git_provider import GitProvider, cache_languages
from pr_agent.log import get_logger


def read_diff_side(blob: IndexObject | None) -> str:
    # A gitlink has no file text in the superproject. Its commit ID is already in the patch.
    if blob is None or blob.mode == Submodule.k_default_mode:
        return ""
    return blob.data_stream.read().decode("utf-8")


class PullRequestMimic:
    """
    This class mimics the PullRequest class from the PyGithub library for the LocalGitProvider.
    """

    def __init__(self, title: str, diff_files: list[FilePatchInfo]):
        self.title = title
        self.diff_files = diff_files


class LocalGitProvider(GitProvider):
    """
    This class implements the GitProvider interface for local git repositories.
    It mimics the PR functionality of the GitProvider interface,
    but does not require a hosted git repository.
    Instead of providing a PR url, the user provides a local branch path to generate a diff-patch.
    It supports /review (which /improve runs) and /describe; each writes its output to a
    file (review.md, description.md) since there is no hosted PR to comment on.
    """

    def get_request_policy_metadata(self, required_fields: set[str]) -> dict:
        # A local comparison has branches, but no hosted PR author or labels.
        return policy_metadata(title=self.pr.title, sender="", repo_full_name="",
                               source_branch=self.head_branch_name, target_branch=self.target_branch_name)

    def __init__(self, target_branch_name, incremental=False):
        self.repo_path = _find_repository_root()
        if self.repo_path is None:
            raise ValueError('Could not find repository root')
        self.repo = Repo(self.repo_path)
        if self.repo.head.is_detached:
            self.head_branch_name = self.repo.head.commit.hexsha[:7]
        else:
            self.head_branch_name = self.repo.head.ref.name
        self.target_branch_name = target_branch_name
        self._prepare_repo()
        self.diff_files = None
        self.pr = PullRequestMimic(self.get_pr_title(), self.get_diff_files())
        self.description_path = get_settings().get('local.description_path') \
            if get_settings().get('local.description_path') is not None else self.repo_path / 'description.md'
        self.review_path = get_settings().get('local.review_path') \
            if get_settings().get('local.review_path') is not None else self.repo_path / 'review.md'
        self.improve_path = get_settings().get('local.improve_path') \
            if get_settings().get('local.improve_path') is not None else self.repo_path / 'improve.md'
        # inline code comments are not supported for local git repositories
        get_settings().pr_reviewer.inline_code_comments = False

    def _prepare_repo(self):
        """
        Prepare the repository for PR-mimic generation.
        """
        get_logger().debug('Preparing repository for PR-mimic generation...')
        if self.repo.is_dirty():
            raise ValueError('The repository is not in a clean state. Please commit or stash pending changes.')
        if self.target_branch_name not in self.repo.heads:
            raise KeyError(f'Branch: {self.target_branch_name} does not exist')

    def is_supported(self, capability: str) -> bool:
        if capability in [
            'get_issue_comments',
            'get_labels',
            'gfm_markdown',
            'head_ci_status',
            'head_staleness',
            'author_human_check',
            'refresh_description_markers',
        ]:
            return False
        return True

    def get_pr_identity(self) -> dict:
        return {
            "url": "",
            "provider": "local",
            "repo": Path(self.repo_path).name if self.repo_path else "",
            "number": "",
            "head_sha": self.repo.head.commit.hexsha if self.repo else "",
        }

    def supports_code_suggestions_artifact(self) -> bool:
        return True

    def get_diff_files(self) -> list[FilePatchInfo]:
        cached_diff_files = getattr(self, "diff_files", None)
        if cached_diff_files is not None:
            return cached_diff_files

        head = self.repo.head.commit
        merge_bases = self.repo.merge_base(head, self.repo.branches[self.target_branch_name])
        if not merge_bases:
            raise ValueError(
                f"No merge base found between HEAD and {self.target_branch_name!r}. "
                "If this is a shallow checkout, fetch more history."
            )
        diffs = head.diff(merge_bases[0], create_patch=True, R=True)
        diff_files = []
        for diff_item in diffs:
            filename = diff_item.b_path or diff_item.a_path
            old_filename = None if diff_item.a_path == diff_item.b_path else diff_item.a_path
            edit_type = EDIT_TYPE.MODIFIED
            if diff_item.new_file:
                edit_type = EDIT_TYPE.ADDED
            elif diff_item.deleted_file:
                edit_type = EDIT_TYPE.DELETED
            elif diff_item.renamed_file:
                edit_type = EDIT_TYPE.RENAMED
            try:
                original_file_content_str = read_diff_side(diff_item.a_blob)
                new_file_content_str = read_diff_side(diff_item.b_blob)
                patch = diff_item.diff.decode("utf-8")
            except UnicodeDecodeError as e:
                # Keep the file in the inventory: the shared diff renderer shows a manual-review
                # notice for it. Dropping it would make the review look complete without it.
                get_logger().warning(f"Could not decode non-UTF-8 file in local diff: {filename!r} ({e})")
                diff_files.append(FilePatchInfo(
                    base_file="",
                    head_file="",
                    patch="",
                    filename=filename,
                    edit_type=edit_type,
                    old_filename=old_filename,
                    content_fetch_failed=True,
                ))
                continue
            num_plus_lines, num_minus_lines = count_patch_lines(patch)
            diff_files.append(
                FilePatchInfo(original_file_content_str,
                              new_file_content_str,
                              patch,
                              filename,
                              num_plus_lines=num_plus_lines,
                              num_minus_lines=num_minus_lines,
                              edit_type=edit_type,
                              old_filename=old_filename
                              )
            )
        self.diff_files, ignore_complete = filter_ignored_with_status(diff_files, platform="local")
        self.filtered_diff_file_names = (
            partition_files_by_language_filter(self.diff_files)[1] if ignore_complete else []
        )
        return self.diff_files

    def get_files(self) -> list[str]:
        """
        Returns a list of files with changes in the diff.
        """
        return [file.filename for file in self.get_diff_files()]

    def publish_description(self, pr_title: str, pr_body: str):
        title = self.get_pr_title() if pr_title is None else pr_title
        self._write_output(self.description_path, f"{title}\n{pr_body}")

    def validate_description_json_path(self, path: str) -> None:
        if same_output_file(self.description_path, path):
            raise ValueError("--json-output and local.description_path must use different files")

    def publish_description_comment(self, body: str, *, persistent: bool) -> None:
        self._write_output(self.description_path, body)

    def _resolve_output_directory(self, directory: Path) -> Path:
        current = Path(directory.anchor)
        parts = deque(directory.parts[1:])
        links_remaining = 40

        while parts:
            part = parts.popleft()
            if part == "..":
                current = current.parent
                continue

            candidate = current / part
            if not (candidate.is_symlink() or candidate.is_junction()):
                if not candidate.is_dir():
                    raise ValueError(f"Local Git output directory does not exist or is not a directory: {candidate}")
                current = candidate
                continue

            inside_checkout = current.is_relative_to(self.repo_path)
            if not inside_checkout:
                inside_checkout = any(folder.samefile(self.repo_path) for folder in (current, *current.parents))
            if inside_checkout:
                raise ValueError(f"Local Git output path must not use a linked directory in the checkout: {candidate}")
            if links_remaining == 0:
                raise ValueError(f"Too many links in Local Git output directory: {directory}")
            links_remaining -= 1
            target = current / candidate.readlink()
            if not target.is_absolute():
                raise ValueError(f"Invalid link target in Local Git output directory: {candidate}")
            current = Path(target.anchor)
            parts.extendleft(reversed(target.parts[1:]))

        return current

    def _write_output(self, path: str | Path, body: str) -> None:
        destination = Path(path).absolute()
        destination = self._resolve_output_directory(destination.parent) / destination.name
        flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            previous = destination.lstat()
        except FileNotFoundError:
            previous = None
            flags |= os.O_CREAT | os.O_EXCL
        if previous is not None and (not stat.S_ISREG(previous.st_mode) or previous.st_nlink > 1):
            raise ValueError(f"Local Git output path must be a regular file with a single link: {path}")

        # Open without truncation. Keep the existing file's access controls and allow mounted output files.
        with os.fdopen(os.open(destination, flags, 0o600), "w", encoding="utf-8") as output:
            opened = os.fstat(output.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                raise ValueError(f"Local Git output path must be a regular file with a single link: {path}")
            if previous is not None and not os.path.samestat(previous, opened):
                raise ValueError(f"Local Git output path changed before it could be opened: {path}")
            output.write(body)
            output.truncate()

    def publish_comment(self, pr_comment: str, is_temporary: bool = False):
        # Temporary comments (e.g. "Preparing suggestions...") have no place to live
        # locally and would otherwise clobber the persisted review.md; skip them.
        if is_temporary:
            return
        self._write_output(self.review_path, pr_comment)

    def publish_command_failure(self, command: str, message: str):
        # Write the failure to the command's own file so it does not clobber review.md.
        path = {
            "describe": self.description_path,
            "improve": self.improve_path,
            "add_docs": self.improve_path,
        }.get(command, self.review_path)
        self._write_output(path, message)

    def supports_comment_publish_confirmation(self) -> bool:
        return False

    def publish_inline_comment(self, body: str, relevant_file: str,
                               relevant_line_in_file: str, original_suggestion=None):
        raise NotImplementedError('Publishing inline comments is not implemented for the local git provider')

    def publish_inline_comments(self, comments: list[dict]):
        raise NotImplementedError('Publishing inline comments is not implemented for the local git provider')

    def publish_code_suggestions(self, code_suggestions: list) -> bool:
        return self.publish_code_suggestions_artifact(code_suggestions)

    def publish_code_suggestions_artifact(
            self, code_suggestions: list, artifact_footer: str = "",
            no_suggestions_message: str = "No code suggestions found for the PR.") -> bool:
        """
        Write /improve output to a file (improve.md by default).

        There is no hosted PR to attach inline suggestions to, so the suggestions the
        command built for inline publishing are rendered as a single markdown document,
        mirroring how /review and /describe persist their output locally. Each entry
        carries a rendered 'body' plus its file and line range; format them into a
        readable section per suggestion. Returns True so the caller does not fall back
        to publishing suggestions one by one.
        """
        sections = []
        for suggestion in code_suggestions:
            relevant_file = suggestion.get('relevant_file', '').strip()
            start = suggestion.get('relevant_lines_start')
            end = suggestion.get('relevant_lines_end')
            location = relevant_file
            if start is not None:
                location += f" [{start}-{end}]" if end is not None and end != start else f" [{start}]"
            header = f"### {location}" if location else "### Suggestion"
            sections.append(f"{header}\n\n{suggestion.get('body', '').strip()}")
        header = format_pr_code_suggestions_header(markdown_level=1)
        pr_body = f"{header}\n\n" + "\n\n".join(sections) if sections \
            else f"{header}\n\n{no_suggestions_message}"
        pr_body += artifact_footer
        if not sections:
            pr_body = append_run_details(pr_body, self)
        self._write_output(self.improve_path, pr_body)
        return True

    def publish_labels(self, labels):
        pass  # Not applicable to the local git provider, but required by the interface

    def remove_initial_comment(self):
        pass  # Not applicable to the local git provider, but required by the interface

    def remove_comment(self, comment):
        pass  # Not applicable to the local git provider, but required by the interface

    def add_eyes_reaction(self, issue_comment_id: int, disable_eyes: bool = False) -> int | None:
        return None  # Not applicable to the local git provider, but required by the interface

    def get_commit_messages(self) -> str:
        return ""  # Not applicable to the local git provider, but required by the interface

    def get_repo_settings(self):
        pass  # Not applicable to the local git provider, but required by the interface

    def remove_reaction(self, issue_comment_id: int, reaction_id: int) -> bool:
        return True  # Not applicable to the local git provider, but required by the interface

    @cache_languages
    def get_languages(self):
        """
        Calculate percentage of languages in repository. Used for hunk prioritisation.
        """
        return self._language_percentages(
            Path(item.path).name for item in self.repo.tree().traverse() if item.type == 'blob'
        )

    def get_pr_branch(self):
        return self.head_branch_name

    def get_repo_file_content(self, file_path: str, from_default_branch: bool = False) -> str:
        """Get content of a file from the target branch.

        Reads the committed target-branch version, never HEAD or the working tree, so the
        reviewed changes cannot supply their own instruction files. A local checkout has no
        separate default branch, so from_default_branch reads the target branch as well.
        """
        try:
            blob = self.repo.commit(self.target_branch_name).tree / file_path
        except KeyError:
            return ""
        if blob.type != "blob":
            return ""
        return blob.data_stream.read().decode("utf-8", errors="replace")

    def get_repo_context_ref(self, from_default_branch: bool = False) -> str | None:
        return self.repo.commit(self.target_branch_name).hexsha

    def get_user_id(self):
        return -1  # Not used anywhere for the local provider, but required by the interface

    def get_pr_description_full(self):
        commits_diff = list(self.repo.iter_commits(self.target_branch_name + '..HEAD'))
        # Get the commit messages and concatenate
        commit_messages = " ".join([commit.message for commit in commits_diff])
        return commit_messages

    def get_pr_title(self):
        """
        Substitutes the branch-name as the PR-mimic title.
        """
        return self.head_branch_name

    def get_issue_comments(self):
        raise NotImplementedError('Getting issue comments is not implemented for the local git provider')

    def get_pr_labels(self, update=False):
        raise NotImplementedError('Getting labels is not implemented for the local git provider')
