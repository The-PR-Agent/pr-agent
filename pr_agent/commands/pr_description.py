import asyncio
import bisect
import copy
import html
import re
import traceback
from collections.abc import Callable
from functools import partial
from graphlib import TopologicalSorter

import yaml
from pydantic import ValidationError

from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.algo.artifacts import get_artifact_context
from pr_agent.algo.chunk_runner import run_chunk_batch
from pr_agent.algo.code_fence import strip_wrapping_code_fence
from pr_agent.algo.comment_identity import PRDescriptionHeader
from pr_agent.algo.language_handler import filter_bad_extensions
from pr_agent.algo.markdown_span import _markdown_code_span
from pr_agent.algo.output_models import PRDescriptionAssembled
from pr_agent.algo.output_sinks import _push_outputs_consumes_payload
from pr_agent.algo.pr_processing import (
    OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD,
    FallbackEligibleError,
    append_filtered_file_names,
    get_pr_diff,
    get_pr_diff_multiple_patchs,
    retry_with_fallback_models,
)
from pr_agent.algo.repo_context import build_repo_context
from pr_agent.algo.review_json_output import review_json_output_path, write_review_json_output
from pr_agent.algo.run_details import command_failed, get_run_details, init_run_details, record_command_failure
from pr_agent.algo.run_output import append_run_details, push_outputs_async, show_relevant_configurations
from pr_agent.algo.setting_utils import _as_bool_setting
from pr_agent.algo.skills_loader import get_skills_context
from pr_agent.algo.token_budget import AttemptTokenBudget, clip_tokens, prepare_model_token_limits
from pr_agent.algo.unchanged_diff import UnchangedDiffGuard, skip_unchanged_diff_configured
from pr_agent.algo.utils import (
    FILE_WALKTHROUGH_ESCAPED_MARKER,
    ModelType,
    filter_generated_labels,
    get_user_labels,
    load_yaml,
    set_custom_labels,
)
from pr_agent.algo.utils import (
    replace_code_tags as escape_and_replace_code_tags,
)
from pr_agent.commands.progress_comment import ChunkProgressReporter
from pr_agent.commands.ticket_pr_compliance_check import (
    extract_and_cache_pr_tickets,
    fit_related_tickets_to_prompt_budget,
)
from pr_agent.config_loader import get_bot_display_name, get_settings
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.git_provider import IncompleteProviderPullRequestFilesError, get_main_pr_language
from pr_agent.log import get_logger
from pr_agent.servers.help import HelpMessage

GENERATED_MARKER = '<!-- pr-agent-generated -->'
MAX_DESCRIPTION_COVERAGE_FILES = 50
DESCRIBE_PROGRESS_COMMENT = "Preparing PR description..."


def _description_filename_key(filename: str) -> str:
    return filename.strip().lower().strip("/")


def _ambiguous_description_filenames(filenames: list[str]) -> set[str]:
    normalized_paths = {}
    for filename in filenames:
        normalized_paths.setdefault(_description_filename_key(filename), set()).add(filename)
    return {normalized for normalized, paths in normalized_paths.items() if len(paths) > 1}


def _resolve_description_filename(
        filename: str, expected_filenames: list[str], known_filenames: set[str],
        ambiguous_filenames: set[str]) -> str | None:
    if filename in expected_filenames:
        return filename
    if filename in known_filenames:
        return None
    if filename.endswith("\r\n"):
        filename_without_newline = filename[:-2]
    elif filename.endswith(("\n", "\r")):
        filename_without_newline = filename[:-1]
    else:
        filename_without_newline = filename
    if filename_without_newline != filename:
        if filename_without_newline in expected_filenames:
            return filename_without_newline
        if filename_without_newline in known_filenames:
            return None
    normalized_filename = _description_filename_key(filename_without_newline)
    if normalized_filename in ambiguous_filenames:
        return None
    matches = {
        expected_filename for expected_filename in expected_filenames
        if _description_filename_key(expected_filename) == normalized_filename
    }
    return matches.pop() if len(matches) == 1 else None


def _build_unprocessed_files_block(file_list: list, label: str, max_files: int = 50) -> str:
    """Render the trailer listing files not covered by the budget: list up to
    ``max_files`` paths, then close with the exact count of the ones omitted."""
    block = f"\n\n{label}"
    for i, file in enumerate(file_list):
        if i >= max_files:
            get_logger().debug(f"Too many files, clipping to {max_files}")
            block += f"\n... and {len(file_list) - i} more"
            break
        block += f"\n- {file}"
    return block


_DELIMITER_RE = re.compile(r"<!--\s*pr_agent:(\w+):(start|end)\s*-->")
_DELIMITER_LIKE_RE = re.compile(r"<!--\s*pr_agent:\w+(?::(?:start|end))?\s*-->")
_CONTENT_MARKER_NAMES = frozenset({"type", "summary", "walkthrough", "diagram"})
_CONTENT_MARKER_RE = re.compile(r"pr_agent:(?:type|summary|walkthrough|diagram)\b")


def _marker_block_spans(text: str, wanted: Callable[[str], bool]) -> list[tuple[int, int]]:
    """Return the sorted, non-overlapping (start, end) offsets of every generated section whose name `wanted`
    accepts: a <!-- pr_agent:<name>:start --> comment up to the first <!-- pr_agent:<name>:end --> after it.

    One pass over the delimiter comments keeps this linear in the text length. A lazy `.*?` between the two
    delimiters rescans to the end of the text for every unterminated opener, which is quadratic on a body full
    of them. An opener without a closer is left alone, so a hand-deleted end comment never swallows the rest of
    the description."""
    open_starts: dict[str, int] = {}
    spans: list[tuple[int, int]] = []
    for match in _DELIMITER_RE.finditer(text):
        name, kind = match.groups()
        if kind == "start":
            if wanted(name):
                open_starts.setdefault(name, match.start())
        elif name in open_starts:
            spans.append((open_starts.pop(name), match.end()))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _replace_spans(text: str, spans: list[tuple[int, int]], replacement: str) -> str:
    """Rebuild `text` with each of the sorted, non-overlapping `spans` replaced by `replacement`."""
    parts = []
    last = 0
    for start, end in spans:
        parts.append(text[last:start])
        parts.append(replacement)
        last = end
    parts.append(text[last:])
    return "".join(parts)


def _inside_any(spans: list[tuple[int, int]], position: int) -> bool:
    """Return whether `position` falls inside one of the sorted, non-overlapping `spans`."""
    index = bisect.bisect_right(spans, (position, float("inf"))) - 1
    return index >= 0 and position < spans[index][1]


def _strip_marker_blocks(text: str, wanted: Callable[[str], bool]) -> str:
    return _replace_spans(text, _marker_block_spans(text, wanted), "")


def _user_owned_text(body: str) -> str:
    """Return the body without the delimited generated sections and the recognition comment."""
    return _strip_marker_blocks(body or "", lambda _name: True).replace(GENERATED_MARKER, "").strip()


def has_content_markers(text: str) -> bool:
    """Return whether `text` still carries a marker for a generated content section, in bare, HTML-comment or
    delimited form. Ignore the footer blocks (help, coverage, ...) that refresh mode adds, so a description whose
    content markers were all removed by hand no longer triggers a model call."""
    footer_only = _strip_marker_blocks(text, lambda name: name not in _CONTENT_MARKER_NAMES)
    return bool(_CONTENT_MARKER_RE.search(footer_only))


def _bare_marker_re(name: str) -> re.Pattern:
    """Match the plain `pr_agent:<name>` token, but not the token inside a start/end delimiter comment."""
    return re.compile(rf"pr_agent:{name}(?![:\w])")


def _wrap_marker_block(name: str, content: str) -> str:
    """Wrap `content` in the start/end delimiter comments.

    Drop any marker comment the content quotes: a delimiter-like one would end the block early on the next
    refresh, and a bare `<!-- pr_agent:<name> -->` would trip the whole-body guards and freeze the section."""
    stripped = _DELIMITER_LIKE_RE.sub("", content)
    while stripped != content:  # removing a quoted comment can join the text around it into another one
        content, stripped = stripped, _DELIMITER_LIKE_RE.sub("", stripped)
    return f"<!-- pr_agent:{name}:start -->\n{content}\n<!-- pr_agent:{name}:end -->"


def refresh_marker_block(body: str, name: str, content: str, append: bool = False, keep_slot: bool = False) -> str:
    """Replace the delimited `name` section of `body` with `content`, keeping the delimiters.

    Without an existing section, an empty `content` leaves `body` untouched and a non-empty one is appended
    when `append` is set. An existing section is removed when `content` is empty, or emptied with `keep_slot`.
    """
    spans = _marker_block_spans(body, lambda block_name: block_name == name)
    if spans:
        return _replace_spans(body, spans, _wrap_marker_block(name, content) if content or keep_slot else "")
    if content and append:
        return f"{body.rstrip()}\n\n{_wrap_marker_block(name, content)}\n"
    return body


def with_generated_marker(body: str) -> str:
    """Prepend the hidden recognition comment unless the body already carries it."""
    if GENERATED_MARKER in body:
        return body
    return f"{GENERATED_MARKER}\n{body}"


class PRDescription:
    COLLAPSIBLE_FILE_LIST_THRESHOLD = 8
    description_failed_chunk_count = 0
    _description_degraded = False
    _description_output_touched = False

    def __init__(self, pr_url: str, args: list = None,
                 ai_handler: partial[BaseAiHandler,] = LiteLLMAIHandler):
        """
        Initialize the PRDescription object with the necessary attributes and objects for generating a PR description
        using an AI model.
        Args:
            pr_url (str): The URL of the pull request.
            args (list, optional): List of arguments passed to the PRDescription class. Defaults to None.
        """
        # Initialize the git provider and main PR language
        self.git_provider = get_git_provider_with_context(pr_url)
        self.main_pr_language = get_main_pr_language(
            self.git_provider.get_languages(), self.git_provider.get_files()
        )
        self.pr_id = self.git_provider.get_pr_id()
        self.keys_fix = ["filename:", "language:", "changes_summary:", "changes_title:", "description:", "title:"]

        if get_settings().pr_description.enable_semantic_files_types and not self.git_provider.is_supported(
                "gfm_markdown"):
            get_logger().debug(f"Disabling semantic files types for {self.pr_id}, gfm_markdown not supported.")
            get_settings().pr_description.enable_semantic_files_types = False

        # Initialize the AI handler
        self.ai_handler = ai_handler()
        self.ai_handler.main_pr_language = self.main_pr_language

        # Initialize the variables dictionary
        self.COLLAPSIBLE_FILE_LIST_THRESHOLD = get_settings().pr_description.get("collapsible_file_list_threshold", 8)
        # github and gitlab support gfm_markdown
        enable_pr_diagram = (
            get_settings().pr_description.get("enable_pr_diagram", False)
            and self.git_provider.is_supported("gfm_markdown")
        )
        self.user_description = self._load_user_description()

        self.vars = {
            "title": self.git_provider.pr.title,
            "branch": self.git_provider.get_pr_branch(),
            "description": self._prompt_description(),
            "language": self.main_pr_language,
            "diff": "",  # empty diff for initial calculation
            "extra_instructions": get_settings().pr_description.extra_instructions,
            "artifact_context": get_artifact_context("pr_description"),
            "skills_context": get_skills_context(),
            "repo_context": build_repo_context(self.git_provider),
            "commit_messages_str": self.git_provider.get_commit_messages(),
            "enable_custom_labels": get_settings().config.enable_custom_labels,
            "custom_labels_class": "",  # will be filled if necessary in 'set_custom_labels' function
            "enable_semantic_files_types": get_settings().pr_description.enable_semantic_files_types,
            "related_tickets": "",
            "related_tickets_omitted": 0,
            "include_file_summary_changes": True,
            "duplicate_prompt_examples": get_settings().config.get("duplicate_prompt_examples", False),
            "enable_pr_diagram": enable_pr_diagram,
            "enable_pr_description": get_settings().pr_description.get("enable_pr_description", True),
        }

        # Initialize patches_diff and prediction attributes
        self.patches_diff = None
        self.prediction = None
        self.file_label_dict = None

    @staticmethod
    def _write_json_output(data: dict) -> None:
        """Write the description and the run's token usage to the CLI's --json-output path, if one was given."""
        if not review_json_output_path.get():
            return
        details = get_run_details()
        usage = {}
        if details is not None and details.has_token_usage:
            usage = {
                "prompt_tokens": details.prompt_tokens,
                "completion_tokens": details.completion_tokens,
                "total_tokens": details.total_tokens,
            }
        write_review_json_output({**data, "usage": usage})

    async def run(self):
        guard = UnchangedDiffGuard("describe", self.git_provider) if skip_unchanged_diff_configured() else None
        if guard is not None and await asyncio.to_thread(guard.should_skip):
            return ""
        run_clean = False
        try:
            result = await self._run_describe()
            # A run that stops early returns None; a failed run also returns "", hence command_failed().
            run_clean = (
                result == ""
                and not command_failed()
                and not self.description_failed_chunk_count
                and not self._description_degraded
            )
            return result
        finally:
            if guard is not None:
                if run_clean:
                    await asyncio.to_thread(
                        guard.record, replaced_output=self._description_output_touched
                    )
                elif self._description_output_touched:
                    await asyncio.to_thread(guard.invalidate)

    async def _run_describe(self):
        init_run_details()
        self.progress_response = None
        self._description_degraded = False
        self._description_output_touched = False
        try:
            get_logger().info(f"Generating a PR description for pr_id: {self.pr_id}")
            json_path = review_json_output_path.get() if get_settings().config.publish_output else None
            if json_path:
                self.git_provider.validate_description_json_path(json_path)
            relevant_configs = {'pr_description': dict(get_settings().pr_description),
                                'config': dict(get_settings().config)}
            get_logger().debug("Relevant configs", artifact=relevant_configs)
            if get_settings().config.publish_output and not get_settings().config.get('is_auto_command', False):
                self.progress_response = self.git_provider.publish_comment(
                    DESCRIBE_PROGRESS_COMMENT, is_temporary=True)

            # PyGithub fetches diff files synchronously; keep large fetches off the webhook event loop.
            diff_files = await asyncio.to_thread(self.git_provider.get_diff_files)
            has_unreadable_files = any(getattr(f, "content_fetch_failed", False) for f in (diff_files or ()))
            self.vars["include_file_summary_changes"] = (
                len(diff_files) <= self.COLLAPSIBLE_FILE_LIST_THRESHOLD
            )

            # ticket extraction if exists
            # Since #4861 every provider caches a completed empty diff, so an unconfirmed
            # one — an empty result whose provider left the cache unset — is only possible
            # for a provider that does not follow the contract yet.
            unconfirmed_empty_diff = not diff_files and getattr(self.git_provider, "diff_files", diff_files) is None
            if unconfirmed_empty_diff or (diff_files and filter_bad_extensions(diff_files)):
                await extract_and_cache_pr_tickets(self.git_provider, self.vars)
            self._raw_prompt_vars = copy.deepcopy(self.vars)

            await retry_with_fallback_models(self._prepare_prediction, ModelType.WEAK)
            if has_unreadable_files:
                self._description_degraded = True

            if self.prediction:
                self._prepare_data()
                try:
                    self._write_json_output(self.data)
                except (OSError, TypeError, ValueError):
                    if not (review_json_output_path.get() and
                            get_settings().config.git_provider == "plain-diff"):
                        raise
                    # Keep Markdown available even when a requested JSON file cannot be written.
                    record_command_failure()
                else:
                    if json_path:
                        # The filesystem may recognize equivalent names only after the JSON file exists.
                        self.git_provider.validate_description_json_path(json_path)
            else:
                get_logger().warning(f"Empty prediction, PR: {self.pr_id}")
                # A skipped Plain Diff description cannot satisfy an explicit
                # JSON artifact request, even though skipping is otherwise valid.
                if review_json_output_path.get() and get_settings().config.git_provider == "plain-diff":
                    record_command_failure()
                return None

            if get_settings().pr_description.enable_semantic_files_types:
                self.file_label_dict = self._prepare_file_labels()

            pr_labels = []
            if get_settings().pr_description.publish_labels:
                pr_labels = self._prepare_labels()
            else:
                get_logger().debug("Publishing labels disabled")

            # Preserve labels before rendering can remove them from model data.
            label_data = {"labels": self.data["labels"]} if "labels" in (self.data or {}) else {}
            if get_settings().pr_description.use_description_markers:
                pr_title, pr_body = self._prepare_pr_answer_with_markers()
            else:
                pr_title, pr_body, changes_walkthrough = self._prepare_pr_answer()
                pr_body += "\n\n" + changes_walkthrough + "___\n\n"
            refresh_markers = self._refresh_markers_enabled()
            if refresh_markers:
                pr_body = refresh_marker_block(pr_body, "coverage", self._get_description_coverage_footer().strip(),
                                               append=True)
            else:
                pr_body += self._get_description_coverage_footer()
            get_logger().debug("PR output", artifact={"title": pr_title, "body": pr_body})

            # Add help text if gfm_markdown is supported
            help_footer = self._help_footer()
            if refresh_markers:
                pr_body = refresh_marker_block(pr_body, "help", help_footer.strip(), append=True)
            else:
                pr_body += help_footer

            pr_body = self._append_run_footers(pr_body, refresh_markers)

            if get_settings().config.publish_output:
                # Emit to the optional external sinks before touching the provider, so a sink
                # still receives the description if publishing it to the PR fails.
                await push_outputs_async(
                    "describe", payload=self._prepare_output_payload(pr_title, label_data),
                    markdown=pr_body, git_provider=self.git_provider,
                )

                # publish labels
                if (
                    get_settings().pr_description.publish_labels
                    and pr_labels
                    and self.git_provider.is_supported("get_labels")
                ):
                    original_labels = self.git_provider.get_pr_labels(update=True)
                    if original_labels is None:
                        # The read failed with no snapshot to fall back on. publish_labels
                        # replaces the whole set, so publishing would delete human labels.
                        self._description_degraded = True
                        get_logger().error(
                            "Skipping label publish: existing labels could not be read, "
                            "and publishing would remove them")
                    else:
                        get_logger().debug("original labels", artifact=original_labels)
                        user_labels = get_user_labels(original_labels)
                        new_labels = pr_labels + user_labels
                        get_logger().debug("published labels", artifact=new_labels)
                        if set(new_labels) != set(original_labels):
                            get_logger().info(f"Setting describe labels:\n{new_labels}")
                            # Multi-call providers (e.g. Azure DevOps) can mutate labels before failing.
                            self._description_output_touched = True
                            if self.git_provider.publish_labels(new_labels) is False:
                                self._description_degraded = True
                        else:
                            get_logger().debug("Labels are the same, not updating")

                # publish description
                if get_settings().pr_description.publish_description_as_comment:
                    full_markdown_description = f"## Title\n\n{pr_title.strip()}\n\n___\n{pr_body}"
                    self._description_output_touched = True
                    self.git_provider.publish_description_comment(
                        full_markdown_description,
                        persistent=get_settings().pr_description.publish_description_as_comment_persistent,
                    )
                else:
                    # Pass None when the title is not AI-generated so the provider
                    # leaves it untouched, avoiding reverting a manual edit (#2474).
                    title_to_publish = pr_title.strip() if get_settings().pr_description.generate_ai_title else None
                    # Prepend a hidden HTML comment so recognition can match it
                    # anywhere in the body without depending on visible section
                    # headers that a human might quote.
                    pr_body = with_generated_marker(pr_body)
                    self._description_output_touched = True
                    try:
                        self.git_provider.publish_description(title_to_publish, pr_body)
                    except Exception:
                        try:
                            self.git_provider.publish_command_failure("describe", "Failed to update PR description")
                        except Exception as publication_error:
                            get_logger().exception(
                                f"Failed to publish PR description failure result, error: {publication_error}"
                            )
                        raise

                    # publish final update message
                    if (
                        get_settings().pr_description.final_update_message
                        and not get_settings().config.get('is_auto_command', False)
                    ):
                        try:
                            latest_commit_url = self.git_provider.get_latest_commit_url()
                            if latest_commit_url:
                                pr_url = self.git_provider.get_pr_url()
                                update_comment = (
                                    f"**[PR Description]({pr_url})** "
                                    f"updated to latest commit ({latest_commit_url})"
                                )
                                self.git_provider.publish_comment(update_comment)
                        except Exception as feedback_error:
                            get_logger().exception(
                                f"PR description updated, but final update message failed: {feedback_error}"
                            )
            else:
                get_logger().info('PR description, but not published since publish_output is False.')
                get_settings().data = {"artifact": pr_body}
                return None
        except Exception as e:
            get_logger().error(f"Error generating PR description {self.pr_id}: {e}",
                               artifact={"traceback": traceback.format_exc()})
            # The status of the whole run must not read as success just because the error stopped here.
            record_command_failure()
            if (
                isinstance(e, IncompleteProviderPullRequestFilesError)
                or get_settings().config.get("propagate_command_errors", False)
            ):
                raise
        finally:
            if self.progress_response is not None:
                try:
                    self.git_provider.edit_comment(
                        self.progress_response, "PR description generation finished.")
                except Exception as e:
                    get_logger().exception(
                        f"Failed to update PR description progress comment, "
                        f"error: {e}")
                try:
                    self.git_provider.remove_comment(self.progress_response)
                except Exception as e:
                    get_logger().exception(
                        f"Failed to remove PR description progress comment, error: {e}")

        return ""

    async def _prepare_prediction(self, model: str) -> None:
        self.description_total_chunk_count = 0
        self.description_failed_chunk_count = 0
        self.description_failed_files = []
        self._description_degraded = False
        previous_progress = getattr(self, "_chunk_progress", None)
        if previous_progress is not None:
            # A fallback-model retry starts over, whatever path it takes next; restore the
            # placeholder so a failing attempt's counts are not shown until new ones exist.
            await previous_progress.reset_to_base()
        self._chunk_progress = None
        if get_settings().pr_description.use_description_markers and not self._template_has_markers():
            if self._refresh_markers_enabled():
                get_logger().info(
                    "Markers were enabled, but the description contains neither pr_agent:* markers nor delimited "
                    "sections; a description filled before refresh_description_markers was enabled keeps its "
                    "content until the markers are re-inserted. Skipping AI prediction"
                )
            else:
                get_logger().info(
                    "Markers were enabled, but user description does not contain "
                    "markers. Skipping AI prediction"
                )
            return None

        raw_prompt_vars = getattr(self, "_raw_prompt_vars", getattr(self, "vars", None))
        ai_handler = getattr(self, "ai_handler", None)
        await prepare_model_token_limits(ai_handler, model)
        output_token_reserve = getattr(
            ai_handler, "get_output_token_reserve", None
        )
        self._description_prompt_handlers = {}
        if raw_prompt_vars is not None:
            attempt_raw_vars = copy.deepcopy(raw_prompt_vars)
            set_custom_labels(attempt_raw_vars, self.git_provider)
            self.vars, self.token_handler = fit_related_tickets_to_prompt_budget(
                self.git_provider.pr,
                attempt_raw_vars,
                get_settings().pr_description_prompt.system,
                get_settings().pr_description_prompt.user,
                model,
                ai_handler=ai_handler,
                output_token_reserve=output_token_reserve,
            )
            self._description_prompt_handlers["pr_description_prompt"] = self.token_handler
        large_pr_handling = (
            get_settings().pr_description.get("enable_large_pr_handling", True)
            and "pr_description_only_files_prompts" in get_settings()
        )
        output_token_reserve_kwargs = (
            {"output_token_reserve": output_token_reserve} if callable(output_token_reserve) else {}
        )
        output = await asyncio.to_thread(
            get_pr_diff,
            self.git_provider,
            self.token_handler,
            model,
            large_pr_handling=large_pr_handling,
            return_remaining_files=True,
            **output_token_reserve_kwargs,
        )
        if isinstance(output, tuple):
            patches_diff, remaining_files_list = output
        else:
            patches_diff = output
            remaining_files_list = []

        if not large_pr_handling or patches_diff:
            self.patches_diff = patches_diff
            if patches_diff:
                # generate the prediction
                get_logger().debug("PR diff", artifact=self.patches_diff)
                self.prediction = await self._get_prediction(
                    model,
                    patches_diff,
                    prompt="pr_description_prompt",
                )
                self._require_usable_prediction(self.prediction)

                # extend the prediction with additional files not shown
                if get_settings().pr_description.enable_semantic_files_types:
                    self.prediction = await self.extend_uncovered_files(self.prediction)
            else:
                if not remaining_files_list:
                    # No diff and nothing left unprocessed: every changed file was filtered out
                    # (lockfile, asset, ignore rule), so skip instead of failing the command.
                    get_logger().info(f"PR has no analyzable files: {self.pr_id}, skipping describe")
                    return None
                get_logger().error(f"Error getting PR diff {self.pr_id}",
                                   artifact={"traceback": traceback.format_exc()})
                raise FallbackEligibleError(
                    f"No PR diff fits the /describe request for {model}"
                )
        else:
            # get the diff in multiple patches, with the token handler only for the files prompt
            get_logger().debug('large_pr_handling for describe')
            self.vars, token_handler_only_files_prompt = fit_related_tickets_to_prompt_budget(
                self.git_provider.pr,
                attempt_raw_vars if raw_prompt_vars is not None else self.vars,
                get_settings().pr_description_only_files_prompts.system,
                get_settings().pr_description_only_files_prompts.user,
                model,
                ai_handler=ai_handler,
                output_token_reserve=output_token_reserve,
            )
            self._description_prompt_handlers["pr_description_only_files_prompts"] = (
                token_handler_only_files_prompt
            )
            (patches_compressed_list, total_tokens_list, deleted_files_list, remaining_files_list, file_dict,
             files_in_patches_list) = await asyncio.to_thread(
                get_pr_diff_multiple_patchs,
                self.git_provider,
                token_handler_only_files_prompt,
                model,
                **output_token_reserve_kwargs,
            )

            if not any(patches_compressed_list) and not remaining_files_list:
                # No chunk holds diff content and nothing was left unprocessed, so there is
                # nothing to describe. Skip the model chain instead of failing the command.
                get_logger().info(f"PR has no analyzable files: {self.pr_id}, skipping describe")
                return None

            # get the files prediction for each patch
            chunk_pairs = list(zip(patches_compressed_list, files_in_patches_list, strict=True))
            chunk_diffs = ["\n".join(patches) for patches, _files_in_patch in chunk_pairs]
            known_filenames = list(dict.fromkeys([
                *file_dict,
                *(filename for _patches, files_in_patch in chunk_pairs for filename in files_in_patch),
                *remaining_files_list,
                *deleted_files_list,
            ]))
            ambiguous_chunk_filenames = _ambiguous_description_filenames(known_filenames)
            known_filename_set = set(known_filenames)
            # Chunks an earlier model attempt described: a fallback re-sends only the others, as /review does.
            described_chunks = getattr(self, "_described_chunks", None)
            if described_chunks is None:
                described_chunks = self._described_chunks = {}
            self.description_total_chunk_count = len(chunk_pairs)
            results = [None] * len(chunk_pairs)
            progress = self._chunk_progress = self._chunk_progress_reporter(total=len(chunk_pairs))
            active_indices = [i for i, (patches, _files_in_patch) in enumerate(chunk_pairs) if patches]

            async def _run_chunk(index: int):
                get_logger().debug(f"PR diff number {index + 1} for describe files")
                patches_diff = chunk_diffs[index]
                described = described_chunks.get(patches_diff)
                if described is not None:
                    return described[0]
                return await self._get_prediction(model, patches_diff, prompt="pr_description_only_files_prompts")

            chunk_results = await run_chunk_batch(
                active_indices,
                _run_chunk,
                parallel=get_settings().pr_description.get("async_ai_calls", True),
                reporter=progress,
            )
            for chunk_index, result in zip(active_indices, chunk_results, strict=True):
                results[chunk_index] = result
            file_description_chunks = []
            chunk_models = []
            chunk_errors = []
            failed_files = []
            incomplete_chunk_count = 0
            for i, (result, (_patches, files_in_patch)) in enumerate(zip(results, chunk_pairs, strict=True)):
                if isinstance(result, Exception):
                    chunk_errors.append(result)
                    failed_files.extend(files_in_patch)
                    get_logger().warning(
                        f"Failed to generate description for chunk {i + 1}; retaining successful chunks",
                        artifact={"error": result, "files": files_in_patch},
                    )
                    continue
                if not isinstance(result, str):
                    chunk_errors.append(FallbackEligibleError(f"Description chunk {i + 1} returned no prediction"))
                    failed_files.extend(files_in_patch)
                    get_logger().warning(
                        f"Description chunk {i + 1} returned no prediction; retaining successful chunks",
                        artifact={"files": files_in_patch},
                    )
                    continue
                prediction_files_data = load_yaml(result.strip(), keys_fix_yaml=self.keys_fix)
                file_descriptions = (prediction_files_data.get('pr_files')
                                     if isinstance(prediction_files_data, dict) else None)
                required_fields = ['filename', 'changes_title', 'label']
                if self.vars.get('include_file_summary_changes', True):
                    required_fields.append('changes_summary')
                valid_file_descriptions = []
                described_files = set()
                for file_description in (file_descriptions if isinstance(file_descriptions, list) else []):
                    if not isinstance(file_description, dict) or not all(
                        isinstance(file_description.get(field), str) and file_description[field].strip()
                        for field in required_fields
                    ):
                        continue
                    matched_filename = _resolve_description_filename(
                        file_description['filename'], files_in_patch, known_filename_set,
                        ambiguous_chunk_filenames,
                    )
                    if matched_filename is None or matched_filename in described_files:
                        continue
                    if matched_filename != file_description['filename']:
                        file_description = {**file_description, 'filename': matched_filename}
                    valid_file_descriptions.append(file_description)
                    described_files.add(matched_filename)
                if valid_file_descriptions:
                    file_description_chunks.append(valid_file_descriptions)
                    missing_files = [filename for filename in files_in_patch if filename not in described_files]
                    if missing_files:
                        incomplete_chunk_count += 1
                        failed_files.extend(missing_files)
                        get_logger().warning(
                            f"Description chunk {i + 1} omitted valid descriptions for some files",
                            artifact={"missing_files": missing_files},
                        )
                    # Reuse only a chunk that described every file in it: a fallback may complete the others.
                    described = described_chunks.get(chunk_diffs[i])
                    if described is None and described_files.issuperset(files_in_patch):
                        described = described_chunks[chunk_diffs[i]] = (result, model)
                    chunk_models.append(described[1] if described else model)
                else:
                    chunk_errors.append(FallbackEligibleError(f"Description chunk {i + 1} returned invalid YAML"))
                    failed_files.extend(files_in_patch)
                    get_logger().warning(
                        f"Failed to parse description chunk {i + 1}; retaining successful chunks",
                        artifact={"files": files_in_patch},
                    )

            self.description_failed_chunk_count = (
                len(chunk_pairs) - len(file_description_chunks) + incomplete_chunk_count
            )
            self.description_failed_files = list(dict.fromkeys(failed_files))
            progress = getattr(self, "_chunk_progress", None)
            if progress is not None and self.description_failed_chunk_count > 0:
                await progress.set_failed(self.description_failed_chunk_count)
            if not file_description_chunks:
                raise chunk_errors[0] if chunk_errors else FallbackEligibleError("No description chunks were generated")

            # generate files_walkthrough string, with proper token handling
            self.vars, token_handler_only_description_prompt = fit_related_tickets_to_prompt_budget(
                self.git_provider.pr,
                attempt_raw_vars if raw_prompt_vars is not None else self.vars,
                get_settings().pr_description_only_description_prompts.system,
                get_settings().pr_description_only_description_prompts.user,
                model,
                ai_handler=ai_handler,
                output_token_reserve=output_token_reserve,
            )
            self._description_prompt_handlers["pr_description_only_description_prompts"] = (
                token_handler_only_description_prompt
            )
            files_walkthrough = yaml.safe_dump(
                [file_description for chunk in file_description_chunks for file_description in chunk],
                sort_keys=False, allow_unicode=True,
            ).strip()
            files_walkthrough_prompt = copy.deepcopy(files_walkthrough)
            MAX_EXTRA_FILES_TO_PROMPT = 50
            if remaining_files_list:
                files_walkthrough_prompt += _build_unprocessed_files_block(
                    remaining_files_list, "No more token budget. Additional unprocessed files:",
                    max_files=MAX_EXTRA_FILES_TO_PROMPT)
            if deleted_files_list:
                files_walkthrough_prompt += _build_unprocessed_files_block(
                    deleted_files_list, "Additional deleted files:",
                    max_files=MAX_EXTRA_FILES_TO_PROMPT)
            filtered_files = getattr(self.git_provider, "get_filtered_diff_file_names", lambda: [])()
            if isinstance(filtered_files, (list, tuple)) and filtered_files:
                header_budget = AttemptTokenBudget.for_attempt(
                    model, token_handler_only_description_prompt,
                    output_token_reserve=output_token_reserve,
                )
                files_walkthrough_prompt = append_filtered_file_names(
                    files_walkthrough_prompt,
                    self.git_provider,
                    header_budget.token_handler,
                    header_budget.token_handler.prompt_tokens + header_budget.available_tokens(
                        OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD, preserve_minimum=True, clamp=False,
                    ),
                )
            # PR header inference
            get_logger().debug("PR diff only description", artifact=files_walkthrough_prompt)
            prediction_headers = await self._get_prediction(model, patches_diff=files_walkthrough_prompt,
                                                            prompt="pr_description_only_description_prompts")
            if isinstance(prediction_headers, str):
                # Fence-aware stripping: `str.strip("`")` removes characters
                # rather than the fence, mangling answers that end in an
                # inline code span.
                prediction_headers = strip_wrapping_code_fence(prediction_headers.strip()).strip()
            self._require_usable_prediction(prediction_headers)
            # Reused chunks come from the model that described them; name every model behind the output like /review.
            models = list(dict.fromkeys([*chunk_models, model]))
            details = get_run_details()
            if details is not None and len(models) > 1:
                details.models_used = models
            if not get_settings().pr_description.enable_semantic_files_types:
                # Without semantic file types no file walkthrough is rendered, so keep only the headers, as the
                # one-call path does: the chunks' file summaries serve only as input to the headers call above.
                self.prediction = prediction_headers
                return

            # extend the tables with the files not shown
            files_walkthrough_extended = await self.extend_uncovered_files(files_walkthrough)

            # final processing
            self.prediction = prediction_headers + "\n" + "pr_files:\n" + files_walkthrough_extended
            if not load_yaml(self.prediction, keys_fix_yaml=self.keys_fix):
                get_logger().error(f"Error getting valid YAML in large PR handling for describe {self.pr_id}")
                if load_yaml(prediction_headers, keys_fix_yaml=self.keys_fix):
                    get_logger().debug(f"Using only headers for describe {self.pr_id}")
                    if self._file_summaries_requested():
                        self._description_degraded = True
                    self.prediction = prediction_headers

    def _has_diff_files(self) -> bool:
        try:
            return bool(self.git_provider.get_diff_files())
        except Exception:
            return True

    def _walkthrough_requested(self) -> bool:
        if not get_settings().pr_description.enable_semantic_files_types:
            return False
        provider = getattr(self, "git_provider", None)
        if callable(getattr(provider, "is_supported", None)) and not provider.is_supported("gfm_markdown"):
            return False
        if not get_settings().pr_description.use_description_markers:
            return True
        user_description = getattr(self, "user_description", "") or ""
        return (
            "pr_agent:walkthrough" in user_description
            and not re.search(r"<!--\s*pr_agent:walkthrough\s*-->", user_description)
        )

    def _file_summaries_requested(self) -> bool:
        if not get_settings().pr_description.enable_semantic_files_types:
            return False
        if review_json_output_path.get() or self._walkthrough_requested():
            return True
        try:
            if not _as_bool_setting(get_settings().config.get("publish_output", False), default=False):
                return False
            return _push_outputs_consumes_payload(get_settings().get("push_outputs", {}) or {}, "describe")
        except Exception:
            return False

    def _get_description_coverage_footer(self) -> str:
        failed_chunk_count = getattr(self, "description_failed_chunk_count", 0)
        if not failed_chunk_count:
            return ""

        total_chunk_count = getattr(self, "description_total_chunk_count", failed_chunk_count)
        footer = (
            f"\n\n⚠️ **Description coverage:** {failed_chunk_count} of {total_chunk_count} "
            "file-description chunks failed or were incomplete; detailed summaries are unavailable for some "
            "changed files."
        )
        failed_files = getattr(self, "description_failed_files", [])
        if failed_files:
            displayed_files = failed_files[:MAX_DESCRIPTION_COVERAGE_FILES]
            footer += "\n\nFiles from failed or incomplete chunks may not be covered:\n" + "\n".join(
                f"- {_markdown_code_span(filename)}" for filename in displayed_files
            )
            remaining_count = len(failed_files) - len(displayed_files)
            if remaining_count:
                footer += f"\n... and {remaining_count} more"
        return footer

    async def extend_uncovered_files(self, original_prediction: str) -> str:
        try:
            prediction = original_prediction

            # get the original prediction filenames
            original_prediction_loaded = load_yaml(original_prediction, keys_fix_yaml=self.keys_fix)
            if isinstance(original_prediction_loaded, list):
                original_prediction_dict = {"pr_files": original_prediction_loaded}
            else:
                original_prediction_dict = original_prediction_loaded
            predicted_filenames_changed = False
            if original_prediction_dict and not isinstance(original_prediction_dict.get("pr_files"), list):
                original_prediction_dict["pr_files"] = []
                predicted_filenames_changed = True

            # extend the prediction with additional files not included in the original prediction
            pr_files = self.git_provider.get_diff_files()
            diff_filenames = [file.filename for file in pr_files]
            known_filename_set = set(diff_filenames)
            ambiguous_diff_filenames = _ambiguous_description_filenames(diff_filenames)
            filenames_predicted = set()
            required_fields = ['filename', 'changes_title', 'label']
            if self.vars.get('include_file_summary_changes', True):
                required_fields.append('changes_summary')
            reconciled_file_records = []
            predicted_records_degraded = False
            for file_record in original_prediction_dict.get("pr_files", []) if original_prediction_dict else []:
                if not isinstance(file_record, dict):
                    predicted_filenames_changed = True
                    predicted_records_degraded = True
                    continue
                if not all(
                    isinstance(file_record.get(field), str) and file_record[field].strip()
                    for field in required_fields
                ):
                    predicted_filenames_changed = True
                    predicted_records_degraded = True
                    continue
                filename = file_record['filename']
                matched_filename = _resolve_description_filename(
                    filename, diff_filenames, known_filename_set, ambiguous_diff_filenames,
                )
                if matched_filename is None:
                    predicted_filenames_changed = True
                    predicted_records_degraded = True
                    continue
                if matched_filename in filenames_predicted:
                    predicted_filenames_changed = True
                    continue
                filenames_predicted.add(matched_filename)
                if matched_filename != filename:
                    file_record = {**file_record, 'filename': matched_filename}
                    predicted_filenames_changed = True
                reconciled_file_records.append(file_record)
            if original_prediction_dict:
                original_prediction_dict["pr_files"] = reconciled_file_records
            if predicted_records_degraded and self._file_summaries_requested():
                self._description_degraded = True
            prediction_extra = "pr_files:"
            overflow_summary = ""
            if self.vars.get("include_file_summary_changes", True):
                overflow_summary = "  changes_summary: |\n    Additional changed files are omitted from this table."
            MAX_EXTRA_FILES_TO_OUTPUT = 100
            counter_extra_files = 0
            for file in pr_files:
                if file.filename in filenames_predicted:
                    continue

                # add up to MAX_EXTRA_FILES_TO_OUTPUT files
                counter_extra_files += 1
                if counter_extra_files > MAX_EXTRA_FILES_TO_OUTPUT:
                    extra_file_yaml = f"""\
- filename: |
    Additional files not shown
  changes_title: |
    ...
  label: |
    additional files
{overflow_summary}
"""
                    prediction_extra = prediction_extra + "\n" + extra_file_yaml.strip()
                    get_logger().debug(f"Too many remaining files, clipping to {MAX_EXTRA_FILES_TO_OUTPUT}")
                    break

                extra_file_yaml = yaml.safe_dump(
                    [{
                        "filename": file.filename,
                        "changes_title": "...",
                        "label": "additional files",
                        **({"changes_summary": "No detailed description available."}
                           if self.vars.get("include_file_summary_changes", True) else {}),
                    }],
                    sort_keys=False,
                    allow_unicode=True,
                ).strip()
                prediction_extra = prediction_extra + "\n" + extra_file_yaml.strip()

            # merge the two dictionaries
            if counter_extra_files > 0:
                get_logger().info(f"Adding {counter_extra_files} unprocessed extra files to table prediction")
                extended = False
                prediction_extra_dict = load_yaml(prediction_extra, keys_fix_yaml=self.keys_fix)
                if original_prediction_dict and isinstance(original_prediction_dict, dict) and \
                        isinstance(prediction_extra_dict, dict) and "pr_files" in prediction_extra_dict:
                    if "pr_files" in original_prediction_dict:
                        original_prediction_dict["pr_files"].extend(prediction_extra_dict["pr_files"])
                    else:
                        original_prediction_dict["pr_files"] = prediction_extra_dict["pr_files"]
                    new_yaml = yaml.dump(original_prediction_dict)
                    if load_yaml(new_yaml, keys_fix_yaml=self.keys_fix):
                        prediction = new_yaml
                        if isinstance(original_prediction_loaded, list):
                            prediction = yaml.dump(original_prediction_dict["pr_files"])
                        extended = True
                if (not extended or not any(filenames_predicted)) and self._file_summaries_requested():
                    self._description_degraded = True
            elif predicted_filenames_changed:
                new_yaml = yaml.dump(original_prediction_dict)
                if load_yaml(new_yaml, keys_fix_yaml=self.keys_fix):
                    prediction = new_yaml
                    if isinstance(original_prediction_loaded, list):
                        prediction = yaml.dump(original_prediction_dict["pr_files"])
                elif self._file_summaries_requested():
                    self._description_degraded = True

            return prediction
        except Exception as e:
            if self._file_summaries_requested():
                self._description_degraded = True
            get_logger().exception(f"Error extending uncovered files {self.pr_id}", artifact={"error": e})
            return original_prediction


    def _describe_progress_body(self, line: str) -> str:
        """Render the temporary description placeholder plus the current chunk progress line."""
        return f"{DESCRIBE_PROGRESS_COMMENT} {line}" if line else DESCRIBE_PROGRESS_COMMENT

    def _chunk_progress_reporter(self, total: int) -> ChunkProgressReporter | None:
        """Report chunk progress by rewriting the temporary description comment in place.

        A large-PR describe run makes one model call per file chunk, which can take
        minutes, so the placeholder is kept current. Returns None when the comment
        cannot be edited back (output-only providers) or when progress reporting is
        turned off, which leaves the run with today's frozen placeholder.
        """
        comment = getattr(self, "progress_response", None)
        settings = get_settings()
        # A single chunk has nothing to report: one "1 of 1" edit is a provider
        # write with no information, so skip the reporter like /improve does.
        # A missing comment falls through: create() then serves the check-run
        # sink alone, which is the only progress channel automatic commands have.
        if total < 2 or not settings.config.get("publish_output_progress", True):
            return None
        return ChunkProgressReporter.create(
            self.git_provider,
            comment,
            DESCRIBE_PROGRESS_COMMENT,
            total=total,
            body_builder=self._describe_progress_body,
            label="description",
        )

    async def _get_prediction(
        self,
        model: str,
        patches_diff: str,
        prompt="pr_description_prompt",
    ) -> str:
        variables = copy.deepcopy(self.vars)
        output_token_reserve = getattr(self.ai_handler, "get_output_token_reserve", None)
        token_handler = getattr(self, "_description_prompt_handlers", {}).get(prompt)
        if token_handler is None:
            variables["diff"] = ""
            budget = AttemptTokenBudget.for_prompt_attempt(
                model,
                getattr(self.git_provider, "pr", None),
                variables,
                get_settings().get(prompt, {}).get("system", ""),
                get_settings().get(prompt, {}).get("user", ""),
                ai_handler=self.ai_handler,
                output_token_reserve=output_token_reserve,
            )
        else:
            budget = AttemptTokenBudget.for_attempt(
                model,
                token_handler,
                output_token_reserve=output_token_reserve,
            )
        fitted = budget.fit_prompt_variable(
            variables,
            "diff",
            patches_diff,
            ai_handler=self.ai_handler,
            default_output_tokens=OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD,
            preserve_minimum=True,
            require_full_text=prompt != "pr_description_only_description_prompts",
        )
        if prompt != "pr_description_only_description_prompts" and fitted.optional_text != patches_diff:
            raise FallbackEligibleError(
                f"The complete packed description diff does not fit the token limit for {model}"
            )
        variables["diff"] = fitted.optional_text
        system_prompt = fitted.system_prompt
        user_prompt = fitted.user_prompt
        self.variables = variables

        response, finish_reason = await self.ai_handler.chat_completion(
            model=model,
            temperature=get_settings().config.temperature,
            system=system_prompt,
            user=user_prompt
        )
        if finish_reason == "length":
            raise FallbackEligibleError(f"PR description response was truncated by {model}")

        return response

    def _require_usable_prediction(self, prediction: str) -> None:
        parsed = load_yaml(prediction.strip(), keys_fix_yaml=self.keys_fix) if isinstance(prediction, str) else None
        if not isinstance(parsed, dict) or not parsed:
            raise FallbackEligibleError("The /describe model returned no usable YAML mapping")

    def _prepare_data(self):
        # Load the AI prediction data into a dictionary
        self.data = load_yaml(self.prediction.strip(), keys_fix_yaml=self.keys_fix)
        self._validate_description_schema(self.data)

        # Preserve wholly unusable lists so they retain their existing handling.
        for field in ("type", "labels"):
            values = self.data.get(field)
            if isinstance(values, list):
                valid_values = [value for value in values if isinstance(value, str)]
                if any(value.strip() for value in valid_values):
                    self.data[field] = valid_values

        # A separate comment leaves the PR body untouched, so repeating the user text would duplicate it.
        user_description = self._user_authored_description()
        if (get_settings().pr_description.add_original_user_description and user_description
                and not get_settings().pr_description.publish_description_as_comment):
            self.data["User Description"] = user_description

        # re-order keys
        if 'User Description' in self.data:
            self.data['User Description'] = self.data.pop('User Description')
        if 'title' in self.data:
            self.data['title'] = self.data.pop('title')
        if 'type' in self.data:
            self.data['type'] = self.data.pop('type')
        if 'labels' in self.data:
            self.data['labels'] = self.data.pop('labels')
        if 'description' in self.data:
            self.data['description'] = self.data.pop('description')
        if 'changes_diagram' in self.data:
            sanitized = sanitize_diagram(self.data.pop('changes_diagram'))
            if sanitized:
                description_settings = get_settings().pr_description
                self.data['changes_diagram'] = apply_diagram_direction(
                    sanitized,
                    description_settings.pr_diagram_direction,
                    description_settings.pr_diagram_direction_threshold,
                )
        if 'pr_files' in self.data:
            self.data['pr_files'] = self.data.pop('pr_files')

    @staticmethod
    def _validate_description_schema(data: object) -> bool:
        try:
            PRDescriptionAssembled.model_validate(data)
        except ValidationError as error:
            first_error = error.errors()[0]
            field_path = ".".join(str(part) for part in first_error.get("loc", ())) or "$"
            value = None if first_error.get("type") == "missing" else first_error.get("input")
            get_logger().warning(
                "Description output failed schema validation",
                artifact={"field": field_path, "value": value},
            )
            return False
        return True

    def _prepare_output_payload(self, title: str, label_data: dict) -> dict:
        """Restore the selected title and labels, keeping rendered field omissions and label filtering."""
        payload = {**(self.data or {}), **label_data, "title": title}
        for field in ("labels", "type"):
            if field not in payload:
                continue
            values = payload[field]
            if isinstance(values, str):
                values = values.split(",")
            payload[field] = filter_generated_labels(values if isinstance(values, list) else [])
        return payload

    def _prepare_labels(self) -> list[str]:
        pr_labels = []

        # If the 'PR Type' key is present in the dictionary, split its value by comma and assign it to 'pr_types'
        if "labels" in self.data and self.data["labels"]:
            if isinstance(self.data["labels"], list):
                pr_labels = self.data["labels"]
            elif isinstance(self.data["labels"], str):
                pr_labels = self.data["labels"].split(",")
        elif "type" in self.data and self.data["type"] and get_settings().pr_description.publish_labels:
            if isinstance(self.data["type"], list):
                pr_labels = self.data["type"]
            elif isinstance(self.data["type"], str):
                pr_labels = self.data["type"].split(",")
        pr_labels = [label.strip() for label in pr_labels]

        # convert lowercase labels to original case
        try:
            if "labels_minimal_to_labels_dict" in self.variables:
                d: dict = self.variables["labels_minimal_to_labels_dict"]
                for i, label_i in enumerate(pr_labels):
                    if label_i in d:
                        pr_labels[i] = d[label_i]
        except Exception as e:
            get_logger().error(f"Error converting labels to original case {self.pr_id}: {e}")
        return filter_generated_labels(pr_labels)

    def _help_footer(self) -> str:
        """Return the describe usage guide or the short help footer, or "" when neither is enabled."""
        if not self.git_provider.is_supported("gfm_markdown"):
            return ""
        if get_settings().pr_description.enable_help_text:
            return (
                "<hr>\n\n<details> <summary><strong>✨ Describe command usage guide:</strong>"
                "</summary><hr> \n\n"
                + HelpMessage.get_describe_usage_guide()
                + "\n</details>\n"
            )
        if get_settings().pr_description.enable_help_comment:
            bot_display_name = get_bot_display_name()
            if self.git_provider.supports_inline_help_footer():
                return (
                    '\n\n___\n\n> <details> <summary>  Need help?</summary>'
                    '<li>Type <code>/help how to ...</code> in the comments thread '
                    f'for any questions about {bot_display_name} usage.</li>'
                    '<li>Check out the '
                    '<a href="https://docs.pr-agent.ai/usage-guide/">documentation</a> '
                    'for more information.</li></details>'
                )
            # bullets separated by <br>, for providers whose footer cannot inline a list
            return (
                "\n\n___\n\n<details><summary>Need help?</summary>"
                "- Type <code>/help how to ...</code> in the comments "
                f"thread for any questions about {bot_display_name} usage.<br>"
                "- Check out the "
                "<a href='https://docs.pr-agent.ai/usage-guide/'>documentation</a> "
                "for more information.</details>"
            )
        return ""

    def _refresh_markers_enabled(self) -> bool:
        """Return whether generated sections are delimited and regenerated in place.

        Off for providers that cannot reload what publish_description() wrote (local and Gerrit publish to a
        file or a comment, and read the commit messages back), since there is no published body to refresh."""
        return bool(get_settings().pr_description.get("use_description_markers", False)
                    and get_settings().pr_description.get("refresh_description_markers", False)
                    and self.git_provider.is_supported("refresh_description_markers"))

    def _append_run_footers(self, pr_body: str, refresh_markers: bool) -> str:
        """Append the optional relevant-configurations section, the fallback-model note and the run details.

        In refresh mode keep the configurations and the run notes in their own delimited blocks so later runs
        replace them, or remove them when the option was switched off."""
        config_section = ""
        if get_settings().get('config', {}).get('output_relevant_configurations', False):
            config_section = show_relevant_configurations(relevant_section='pr_description')
        if not refresh_markers:
            return append_run_details(pr_body + config_section, self.git_provider)
        pr_body = refresh_marker_block(pr_body, "config", config_section.strip(), append=True)
        run_details = append_run_details("", self.git_provider)
        return refresh_marker_block(pr_body, "run_details", run_details.strip(), append=True)

    def _user_authored_description(self) -> str:
        """Return the user-owned part of the template: the loaded description without the generated
        sections and the recognition comment."""
        if not self._refresh_markers_enabled():
            return self.user_description
        return _user_owned_text(self.user_description)

    def _template_has_markers(self) -> bool:
        """Return whether the loaded template still asks for generated content."""
        if self._refresh_markers_enabled():
            return has_content_markers(self.user_description or "")
        return 'pr_agent:' in self.user_description

    def _prompt_description(self) -> str:
        """Return the previous description for the prompt: the user-owned text only.

        With marker refresh the published body carries delimited generated sections, and get_user_description()
        would return "" for it; strip the generated sections and the recognition comment instead."""
        if not self._refresh_markers_enabled():
            return self.git_provider.get_pr_description(full=False)
        description = self._user_authored_description()
        max_tokens_description = get_settings().get("CONFIG.MAX_DESCRIPTION_TOKENS", None)
        if max_tokens_description:
            description = clip_tokens(description, max_tokens_description)
        return description

    def _load_user_description(self) -> str:
        """Load the marker template from the full description when marker refresh is enabled.

        The generated sections are then delimited and replaced in place, so the pr-agent-generated heuristics
        of get_user_description() must not strip the body down to an empty string on the second run. Cache the
        user-owned text on the provider too, because ticket extraction reads get_user_description()."""
        if not self._refresh_markers_enabled():
            return self.git_provider.get_user_description()
        body = (self.git_provider.get_pr_description_full() or "").strip()
        self.git_provider.user_description = _user_owned_text(body)
        return body

    def _replace_marker(self, body: str, name: str, content: str, pattern: re.Pattern | None = None) -> str:
        """Substitute the `pr_agent:<name>` marker (or `pattern`) with `content`.

        With refresh_description_markers the content is wrapped in start/end delimiter comments, and a section
        already delimited from an earlier run is replaced in place instead of looking for the bare marker.
        """
        if not self._refresh_markers_enabled():
            if pattern is not None:
                return pattern.sub(lambda _match: content, body)
            return body.replace(f"pr_agent:{name}", content)
        bare_re = pattern if pattern is not None else _bare_marker_re(name)
        # Locate every existing delimited section and every bare marker outside one in the original body, then
        # replace them in one rebuild. Never rescan inserted content: generated text quoting the marker would
        # nest a block. A marker quoted inside another section (a summary mentioning pr_agent:diagram) is text
        # of that section, not a slot.
        other_blocks = _marker_block_spans(body, lambda block_name: block_name != name)
        spans = _marker_block_spans(body, lambda block_name: block_name == name)
        spans.extend(match.span() for match in bare_re.finditer(body))
        spans.sort()
        outside_blocks: list[tuple[int, int]] = []
        for span in spans:
            if _inside_any(other_blocks, span[0]):
                continue
            if not outside_blocks or span[0] >= outside_blocks[-1][1]:
                outside_blocks.append(span)
        return _replace_spans(body, outside_blocks, _wrap_marker_block(name, content))

    def _prepare_pr_answer_with_markers(self) -> tuple[str, str]:
        get_logger().info(f"Using description marker replacements {self.pr_id}")

        # Remove the 'PR Title' key from the dictionary
        ai_title = self.data.pop('title', self.vars["title"])
        if (not get_settings().pr_description.generate_ai_title):
            # Assign the original PR title to the 'title' variable
            title = self.vars["title"]
        else:
            # Assign the value of the 'PR Title' key to 'title' variable
            title = ai_title

        body = self.user_description
        if get_settings().pr_description.include_generated_by_header:
            head_sha = self.git_provider.get_pr_head_sha()
            commit_suffix = f" at {head_sha}" if head_sha else ""
            bot_display_name = get_bot_display_name(default="PR Agent")
            ai_header = f"### 🤖 Generated by {bot_display_name}{commit_suffix}\n\n"
        else:
            ai_header = ""

        ai_type = self.data.get('type')
        if ai_type and not re.search(r'<!--\s*pr_agent:type\s*-->', body):
            if isinstance(ai_type, list):
                pr_type = ', '.join(str(t) for t in ai_type)
            else:
                pr_type = ai_type
            pr_type = f"{ai_header}{pr_type}"
            body = self._replace_marker(body, 'type', pr_type)

        enable_pr_description = get_settings().pr_description.get("enable_pr_description", True)
        if not enable_pr_description:
            self.data.pop('description', None)

        ai_summary = self.data.get('description')
        if ai_summary and not re.search(r'<!--\s*pr_agent:summary\s*-->', body):
            summary = f"{ai_header}{ai_summary}"
            body = self._replace_marker(body, 'summary', summary)
        elif not enable_pr_description:
            # AI summary disabled by config - remove the marker instead of leaving it unreplaced
            body = refresh_marker_block(body, 'summary', '')
            body = re.sub(r'<!--\s*pr_agent:summary\s*-->|pr_agent:summary', '', body)
        elif not ai_summary:
            # No summary this time: empty a previous refresh's section, keep its slot for the next run
            body = refresh_marker_block(body, 'summary', '', keep_slot=True)

        ai_walkthrough = self.data.get('pr_files')
        walkthrough_gfm = ""
        if ai_walkthrough and not re.search(r'<!--\s*pr_agent:walkthrough\s*-->', body):
            try:
                walkthrough_gfm = self.process_pr_files_prediction(walkthrough_gfm, self.file_label_dict)
                body = self._replace_marker(body, 'walkthrough', walkthrough_gfm)
            except Exception as e:
                get_logger().error(f"Failing to process walkthrough {self.pr_id}: {e}")
                if self._walkthrough_requested():
                    self._description_degraded = True
                body = self._replace_marker(body, 'walkthrough', "")
        elif self._walkthrough_requested() and self._has_diff_files():
            self._description_degraded = True
        elif not ai_walkthrough:
            # No walkthrough this time: empty a previous refresh's section, keep its slot for the next run
            body = refresh_marker_block(body, 'walkthrough', '', keep_slot=True)

        # Add support for pr_agent:diagram marker (plain and HTML comment formats)
        ai_diagram = self.data.get('changes_diagram')
        if ai_diagram:
            body = self._replace_marker(body, 'diagram', ai_diagram,
                                        pattern=re.compile(r'<!--\s*pr_agent:diagram\s*-->|pr_agent:diagram(?![:\w])'))
        else:
            # No diagram this time: empty a previous refresh's section, keep its slot for the next run
            body = refresh_marker_block(body, 'diagram', '', keep_slot=True)

        return title, body

    def _prepare_pr_answer(self) -> tuple[str, str, str]:
        """
        Prepare the PR description based on the AI prediction data.

        Returns:
        - title: a string containing the PR title.
        - pr_body: a string containing the PR description body in a markdown format.
        """

        # Iterate over the dictionary items and append the key and value to 'markdown_text' in a markdown format
        # Don't display 'PR Labels'
        if 'labels' in self.data and self.git_provider.is_supported("get_labels"):
            self.data.pop('labels')
        if not get_settings().pr_description.enable_pr_type:
            self.data.pop('type', None)
        if not get_settings().pr_description.get("enable_pr_description", True):
            self.data.pop('description', None)

        # Remove the 'PR Title' key from the dictionary
        ai_title = self.data.pop('title', self.vars["title"])
        if not get_settings().pr_description.generate_ai_title:
            # Assign the original PR title to the 'title' variable
            title = self.vars["title"]
        else:
            # Assign the value of the 'PR Title' key to 'title' variable
            title = ai_title

        # Iterate over the remaining dictionary items and append the key and value to 'pr_body' in a markdown format,
        # except for the items containing the word 'walkthrough'
        pr_body, changes_walkthrough = "", ""
        for idx, (key, value) in enumerate(self.data.items()):
            if key == 'changes_diagram':
                pr_body += f"### {PRDescriptionHeader.DIAGRAM_WALKTHROUGH.value}\n\n"
                pr_body += f"{value}\n\n"
                continue
            if key == 'pr_files':
                value = self.file_label_dict
            else:
                key_publish = key.rstrip(':').replace("_", " ").capitalize()
                if key_publish == "Type":
                    key_publish = "PR Type"
                # elif key_publish == "Description":
                #     key_publish = "PR Description"
                pr_body += f"### **{key_publish}**\n"
            if 'walkthrough' in key.lower():
                if self.git_provider.is_supported("gfm_markdown"):
                    pr_body += "<details> <summary>files:</summary>\n\n"
                for file in value:
                    filename = file['filename'].replace("'", "`")
                    description = file['changes_in_file']
                    pr_body += f'- `{filename}`: {description}\n'
                if self.git_provider.is_supported("gfm_markdown"):
                    pr_body += "</details>\n"
            elif 'pr_files' in key.lower() and get_settings().pr_description.enable_semantic_files_types:
                # 'File Walkthrough' section
                changes_walkthrough_table = self.process_pr_files_prediction(changes_walkthrough, value)
                if get_settings().pr_description.get('file_table_collapsible_open_by_default', False):
                    initial_status = " open"
                else:
                    initial_status = ""
                changes_walkthrough = (
                    f"<details{initial_status}> <summary><h3> "
                    f"{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n\n"
                )
                changes_walkthrough += f"{changes_walkthrough_table}\n\n"
                changes_walkthrough += "</details>\n\n"
            elif key.lower().strip() == 'description':
                if value is None:
                    value = ''
                if isinstance(value, list):
                    value = ', '.join(v.rstrip() for v in value)
                # Makes the bullet points more readable by adding double space
                value = value.replace('\n-', '\n\n-').strip()
                pr_body += f"{value}\n"
            else:
                # if the value is a list, join its items by comma
                if isinstance(value, list):
                    value = ', '.join(v.rstrip() for v in value)
                pr_body += f"{value}\n"
            if idx < len(self.data) - 1:
                pr_body += "\n\n___\n\n"

        return title, pr_body, changes_walkthrough

    def _prepare_file_labels(self):
        file_label_dict = {}
        if not self.data or not isinstance(self.data, dict):
            if self._file_summaries_requested() and self._has_diff_files():
                self._description_degraded = True
            return file_label_dict
        pr_files = self.data.get('pr_files')
        if not pr_files:
            if self._file_summaries_requested() and self._has_diff_files():
                self._description_degraded = True
            return file_label_dict
        if not isinstance(pr_files, list):
            if self._file_summaries_requested():
                self._description_degraded = True
            return file_label_dict
        for file in pr_files:
            try:
                if not isinstance(file, dict):
                    if self._file_summaries_requested():
                        self._description_degraded = True
                    continue
                required_fields = ['changes_title', 'filename', 'label']
                if self.vars.get('include_file_summary_changes', True):
                    required_fields.append('changes_summary')
                if not all(isinstance(file.get(field), str) and file[field].strip() for field in required_fields):
                    # can happen for example if a YAML generation was interrupted in the middle (no more tokens)
                    get_logger().warning(f"Missing required fields in file label dict {self.pr_id}, skipping file",
                                         artifact={"file": file})
                    if self._file_summaries_requested():
                        self._description_degraded = True
                    continue
                filename = file['filename']
                summary = file.get("changes_summary")
                changes_summary = summary.strip() if isinstance(summary, str) else ""
                changes_title = file['changes_title'].strip()
                label = file['label'].strip().lower()
                if label not in file_label_dict:
                    file_label_dict[label] = []
                file_label_dict[label].append((filename, changes_title, changes_summary))
            except Exception:
                get_logger().exception(f"Error preparing file label dict {self.pr_id}")
                if self._file_summaries_requested():
                    self._description_degraded = True
        return file_label_dict

    def process_pr_files_prediction(self, pr_body, value):
        # logic for using collapsible file list
        use_collapsible_file_list = get_settings().pr_description.collapsible_file_list
        num_files = 0
        if value:
            for semantic_label in value.keys():
                num_files += len(value[semantic_label])
        if use_collapsible_file_list == "adaptive":
            use_collapsible_file_list = num_files > self.COLLAPSIBLE_FILE_LIST_THRESHOLD

        if not self.git_provider.is_supported("gfm_markdown"):
            return pr_body
        try:
            pr_body += "<table>"
            header = "Relevant files"
            delta = 75
            # header += "&nbsp; " * delta
            pr_body += f"""<thead><tr><th></th><th align="left">{header}</th></tr></thead>"""
            pr_body += """<tbody>"""
            diff_files_by_name = None
            diff_filenames = {}
            ambiguous_diff_paths = set()
            for semantic_label in value.keys():
                s_label = semantic_label.strip("'").strip('"')
                pr_body += f"""<tr><td><strong>{html.escape(s_label.capitalize())}</strong></td>"""
                list_tuples = value[semantic_label]

                if use_collapsible_file_list:
                    pr_body += f"""<td><details><summary>{len(list_tuples)} files</summary><table>"""
                else:
                    pr_body += """<td><table>"""
                for filename, file_changes_title, file_change_description in list_tuples:
                    if diff_files_by_name is None:
                        diff_files_by_name = {}
                        for diff_file in self.git_provider.get_diff_files():
                            diff_filenames.setdefault(diff_file.filename, diff_file)
                            normalized_name = diff_file.filename.lower().strip('/')
                            if (normalized_name in diff_files_by_name and
                                    diff_files_by_name[normalized_name].filename != diff_file.filename):
                                ambiguous_diff_paths.add(normalized_name)
                            diff_files_by_name.setdefault(normalized_name, diff_file)
                    # YAML block scalars sometimes add trailing newlines; retain real filenames.
                    if filename.endswith("\n") and filename not in diff_filenames:
                        filename_without_newline = filename.rstrip("\n")
                        if (filename_without_newline in diff_filenames or
                                (filename.lower().strip('/') not in diff_files_by_name
                                 and filename_without_newline.lower().strip('/') in diff_files_by_name)):
                            filename = filename_without_newline
                    normalized_filename = filename.lower().strip('/')
                    f = diff_filenames.get(filename)
                    if f is None and normalized_filename not in ambiguous_diff_paths:
                        f = diff_files_by_name.get(normalized_filename)
                    # A unique diff match is authoritative for both serialized paths and links.
                    if f is not None:
                        filename = f.filename
                    filename_publish = html.escape(filename.split("/")[-1])
                    filename_publish = filename_publish.replace("\r", "&#13;").replace("\n", "&#10;")
                    if file_changes_title and file_changes_title.strip() != "...":
                        file_changes_title_code = f"<code>{html.escape(file_changes_title)}</code>"
                        file_changes_title_code_br = (
                        insert_br_after_x_chars(
                            file_changes_title_code, x=(delta - 5), entity_aware=True
                        ).strip()
                    )
                        title_length = len(html.unescape(file_changes_title_code_br))
                        if title_length < (delta - 5):
                            file_changes_title_code_br += "&nbsp; " * ((delta - 5) - title_length)
                        filename_publish = (
                            f"<strong>{filename_publish}</strong><br><span>{file_changes_title_code_br}</span>"
                        )
                    else:
                        filename_publish = f"<strong>{filename_publish}</strong>"
                    diff_plus_minus = ""
                    delta_nbsp = ""
                    if f is not None:
                        num_plus_lines = f.num_plus_lines
                        num_minus_lines = f.num_minus_lines
                        diff_plus_minus += f"+{num_plus_lines}/-{num_minus_lines}"
                        if len(diff_plus_minus) > 12 or diff_plus_minus == "+0/-0":
                            diff_plus_minus = "[link]"
                        delta_nbsp = "&nbsp; " * max(0, (8 - len(diff_plus_minus)))

                    # try to add line numbers link to code suggestions
                    link = ""
                    if hasattr(self.git_provider, 'get_line_link') and (
                        f is not None or normalized_filename not in ambiguous_diff_paths
                    ):
                        link = self.git_provider.get_line_link(
                            f.filename if f is not None else filename, relevant_line_start=-1
                        )
                    if (not link or not diff_plus_minus) and ('additional files' not in filename.lower()):
                        # get_logger().warning(f"Error getting line link for '{filename}'")
                        link = ""
                        # continue

                    # Add file data to the PR body
                    file_change_description_br = insert_br_after_x_chars(file_change_description, x=(delta - 5))
                    pr_body = self.add_file_data(delta_nbsp, diff_plus_minus, file_change_description_br, filename,
                                                 filename_publish, link, pr_body)

                # Close the collapsible file list
                if use_collapsible_file_list:
                    pr_body += """</table></details></td></tr>"""
                else:
                    pr_body += """</table></td></tr>"""
            pr_body += """</tbody></table>"""

        except Exception as e:
            get_logger().error(f"Error processing pr files to markdown {self.pr_id}: {str(e)}")
            if self._walkthrough_requested():
                self._description_degraded = True
        return pr_body

    def add_file_data(self, delta_nbsp, diff_plus_minus, file_change_description_br, filename, filename_publish, link,
                      pr_body) -> str:

        escaped_link = html.escape(link or "", quote=True)
        escaped_filename = html.escape(filename).replace("•", "&#8226;").replace("\r", "&#13;").replace("\n", "&#10;")
        if not file_change_description_br:
            pr_body += f"""
<tr>
  <td>{filename_publish}</td>
  <td><a href="{escaped_link}">{diff_plus_minus}</a>{delta_nbsp}</td>

</tr>
"""
        else:
            pr_body += f"""
<tr>
  <td>
    <details>
      <summary>{filename_publish}</summary>
<hr>
{FILE_WALKTHROUGH_ESCAPED_MARKER}
{escaped_filename}

{file_change_description_br}


</details>


  </td>
  <td><a href="{escaped_link}">{diff_plus_minus}</a>{delta_nbsp}</td>

</tr>
"""
        return pr_body


DIAGRAM_OPENING_FENCE_PATTERN = re.compile(
    r'^[ \t]*(?P<fence>```mermaid)(?![A-Za-z0-9_-])',
    re.MULTILINE,
)
DIAGRAM_CLOSING_FENCE_PATTERN = re.compile(
    r'^[ \t]*(?P<fence>`{3,})(?=[ \t]*\r?$)',
    re.MULTILINE,
)
DIAGRAM_SQUARE_NODE_PATTERN = re.compile(
    r'(?<![\w-])(?P<node_id>[A-Za-z0-9_][A-Za-z0-9_-]*\s*)'
    r'\[(?![\[(\\/])(?P<label>"(?:\\.|[^"\\])*"|[^\[\]\n]*)\]'
)


def _diagram_label_positions(line: str) -> list[bool]:
    """For each position in the line, whether it sits inside an existing label."""
    square_depth = 0
    in_double_quotes = False
    escaped = False
    inside = [False]
    for char in line:
        if char == '"' and not escaped:
            in_double_quotes = not in_double_quotes
        elif not in_double_quotes:
            if char == '[':
                square_depth += 1
            elif char == ']' and square_depth:
                square_depth -= 1

        if char == '\\':
            escaped = not escaped
        else:
            escaped = False

        inside.append(in_double_quotes or square_depth > 0)
    return inside


def sanitize_diagram(diagram_raw: str) -> str:
    """Extract and sanitize a Mermaid diagram."""
    if not isinstance(diagram_raw, str):
        return ''
    diagram = diagram_raw.strip()
    opening_fence = DIAGRAM_OPENING_FENCE_PATTERN.search(diagram)
    if opening_fence is None:
        return ''
    diagram = diagram[opening_fence.start('fence'):]

    closing_fence = DIAGRAM_CLOSING_FENCE_PATTERN.search(diagram, len('```mermaid'))
    if closing_fence is None:
        diagram += '\n```'
    else:
        diagram = diagram[:closing_fence.end('fence')]

    def quote_node_label(match: re.Match) -> str:
        label = match.group('label').strip()
        if len(label) >= 2 and label.startswith('"') and label.endswith('"'):
            label = label[1:-1]
        label = label.replace('`', '').replace('\\"', '#quot;').replace('"', '#quot;')
        return f'{match.group("node_id")}["{label}"]'

    result = []
    for line in diagram.split('\n'):
        inside_label = _diagram_label_positions(line)
        line = DIAGRAM_SQUARE_NODE_PATTERN.sub(
            lambda match, inside_label=inside_label: (
                match.group(0)
                if inside_label[match.start()]
                else quote_node_label(match)
            ),
            line,
        )
        result.append(line)
    return '\n' + '\n'.join(result)


DIAGRAM_HEADER_PATTERN = re.compile(r'^(\s*(?:flowchart|graph)\s+)(?:TB|TD|BT|RL|LR)\b(.*)$')
DIAGRAM_CONNECTOR_PATTERN = re.compile(r'(<?[-=.~]{2,}[->ox]?)')
# Node ids may contain single inner hyphens (`api-gateway`); connectors are split out before this runs.
DIAGRAM_NODE_ID_PATTERN = re.compile(r'[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*')
DIAGRAM_QUOTED_LABEL_PATTERN = re.compile(r'"[^"]*"')
DIAGRAM_PIPE_LABEL_PATTERN = re.compile(r'\|[^|]*\|')  # pipe-form edge labels: -->|text|
DIAGRAM_SHAPE_PATTERN = re.compile(r'\[[^\[\]]*\]|\([^()]*\)|\{[^{}]*\}')
# A two-character connector opens a middle label (`A -- text --> B`); a longer one is a real link,
# so `A --- B --> C` still reads as a three-node chain.
DIAGRAM_LABEL_OPENERS = ('--', '==', '-.')


def _strip_diagram_labels(line: str) -> str:
    """Remove label text, so that arrows written inside a label are not read as edges."""
    line = DIAGRAM_QUOTED_LABEL_PATTERN.sub('', line)
    line = DIAGRAM_PIPE_LABEL_PATTERN.sub('', line)
    previous = None
    while previous != line:  # nested shapes such as [[...]] need more than one pass
        previous = line
        line = DIAGRAM_SHAPE_PATTERN.sub('', line)
    return line


def _parse_diagram_edges(lines: list[str]) -> list[tuple[str, str]]:
    """Extract the directed edges of a mermaid flowchart body, tolerating its syntax variants."""
    edges = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith('%%'):  # a comment can still hold arrow-looking text
            continue

        cleaned = _strip_diagram_labels(line)
        # No connector left also means no edge, which is how subgraph/style/classDef/direction
        # statements drop out without needing a keyword list to keep in sync with mermaid.
        if not DIAGRAM_CONNECTOR_PATTERN.search(cleaned):
            continue

        # The capturing split yields chunk, connector, chunk, connector, ... Each chunk holds one
        # or more node ids joined by '&', unless the connector before it opened a middle label.
        parts = DIAGRAM_CONNECTOR_PATTERN.split(cleaned)
        node_groups = []
        for index, chunk in enumerate(parts[::2]):
            if index and parts[index * 2 - 1] in DIAGRAM_LABEL_OPENERS:
                continue  # `A -- text --> B`: this chunk is the edge label, not a node
            node_ids = []
            for token in chunk.split('&'):
                match = DIAGRAM_NODE_ID_PATTERN.search(token)
                if match:
                    node_ids.append(match.group(0))
            if node_ids:
                node_groups.append(node_ids)

        for left, right in zip(node_groups, node_groups[1:], strict=False):
            edges.extend((source, target) for source in left for target in right)
    return edges


def _longest_diagram_chain(edges: list[tuple[str, str]]) -> int:
    """Length, in nodes, of the longest path through the graph. Raises ValueError on a cycle."""
    predecessors = {}
    for source, target in edges:
        predecessors.setdefault(source, set())
        predecessors.setdefault(target, set()).add(source)

    longest = {}
    for node in TopologicalSorter(predecessors).static_order():  # CycleError is a ValueError
        longest[node] = 1 + max((longest[p] for p in predecessors[node]), default=0)
    return max(longest.values(), default=0)


def apply_diagram_direction(diagram: str, direction: str, threshold: int) -> str:
    """Set the flowchart direction, adapting it to the shape of the graph unless one is pinned.

    Width in an LR flowchart is set by the longest path rather than by the node count, so the
    longest chain is what decides. 'LR' or 'TD' pins the result; any other value is treated as
    'adaptive'. Anything unexpected - no flowchart header, no edges, a cycle, an unusable
    threshold - returns the diagram untouched.
    """
    try:
        lines = diagram.split('\n')
        header = next(((index, match) for index, line in enumerate(lines)
                       if (match := DIAGRAM_HEADER_PATTERN.match(line))), None)
        if header is None:
            return diagram
        header_index, header_match = header

        requested = str(direction).strip().upper()
        if requested in ('LR', 'TD'):
            chosen = requested
        else:
            if requested != 'ADAPTIVE':
                get_logger().warning(f"Unknown pr_diagram_direction '{direction}', using adaptive")
            edges = _parse_diagram_edges(lines[header_index + 1:])
            if not edges:
                return diagram
            chosen = 'LR' if _longest_diagram_chain(edges) <= int(threshold) else 'TD'

        lines[header_index] = f"{header_match.group(1)}{chosen}{header_match.group(2)}"
        return '\n'.join(lines)
    except Exception as e:
        get_logger().debug(f"Failed to adapt the diagram direction: {e}")
        return diagram


def count_chars_without_html(string):
    if '<' not in string:
        return len(string)
    no_html_string = re.sub('<[^>]+>', '', string)
    return len(no_html_string)


def insert_br_after_x_chars(text: str, x=70, *, entity_aware=False):
    """
    Insert <br> into a string after a word that increases its length above x characters.
    Use proper HTML tags for code and new lines.
    """

    if not text:
        return ""

    def display_length(value: str) -> int:
        if entity_aware:
            return len(html.unescape(re.sub("<[^>]+>", "", value)))
        return count_chars_without_html(value)

    if entity_aware:
        # replace odd instances of ` with <code> and even instances of ` with </code>
        text = replace_code_tags(text)
    else:
        # Plain text: escape it before adding <code> tags, so `List<str>` is not dropped as an unknown HTML tag.
        # This runs before the short-text return, so short descriptions are escaped too.
        text = escape_and_replace_code_tags(text)
        entity_aware = True

    if display_length(text) < x:
        return text

    is_list = text.lstrip().startswith(("- ", "* "))

    # convert list items to <li> only if the text is identified as a list
    if is_list:
        # To handle lists that start with indentation
        leading_whitespace = text[:len(text) - len(text.lstrip())]
        body = text.lstrip()
        body = "<li>" + body[2:]
        text = leading_whitespace + body

        text = text.replace("\n- ", '<br><li> ').replace("\n - ", '<br><li> ')
        text = text.replace("\n* ", '<br><li> ').replace("\n * ", '<br><li> ')

    # convert new lines to <br>
    text = text.replace("\n", '<br>')

    # split text into lines
    lines = text.split('<br>')
    words = []
    for i, line in enumerate(lines):
        words += line.split(' ')
        if i < len(lines) - 1:
            words[-1] += "<br>"

    new_text = []
    is_inside_code = False
    current_length = 0
    for word in words:
        is_saved_word = False
        if word == "<code>" or word == "</code>" or word == "<li>" or word == "<br>":
            is_saved_word = True

        len_word = display_length(word)
        if not is_saved_word and (current_length + len_word > x):
            if is_inside_code:
                new_text.append("</code><br><code>")
            else:
                new_text.append("<br>")
            current_length = 0  # Reset counter
        new_text.append(word + " ")

        if not is_saved_word:
            current_length += len_word + 1  # Add 1 for the space

        if word == "<li>" or word == "<br>":
            current_length = 0

        if "<code>" in word:
            is_inside_code = True
        if "</code>" in word:
            is_inside_code = False

    processed_text = ''.join(new_text).strip()

    if is_list:
        processed_text = f"<ul>{processed_text}</ul>"

    return processed_text


def replace_code_tags(text):
    """
    Replace odd instances of ` with <code> and even instances of ` with </code>
    """
    parts = text.split('`')
    for i in range(1, len(parts), 2):
        parts[i] = '<code>' + parts[i] + '</code>'
    return ''.join(parts)
