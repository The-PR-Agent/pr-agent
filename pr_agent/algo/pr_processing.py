from __future__ import annotations

import asyncio
import re
import traceback
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace

import openai

from pr_agent.algo.file_filter import filter_ignored
from pr_agent.algo.git_patch_processing import (
    decouple_and_convert_to_hunks_with_lines_numbers,
    extend_patch,
    handle_patch_deletions,
    quote_diff_filename,
)
from pr_agent.algo.language_handler import (
    AUTO_GENERATED_FILES_EXACT,
    filter_files_by_extensions,
    sort_files_by_main_languages,
)
from pr_agent.algo.model_routing import route_primary_model
from pr_agent.algo.run_details import record_model_used
from pr_agent.algo.token_budget import AttemptTokenBudget, FallbackEligibleError, clip_tokens
from pr_agent.algo.token_handler import TokenHandler
from pr_agent.algo.types import EDIT_TYPE
from pr_agent.algo.utils import ModelType, get_model
from pr_agent.config_loader import get_settings, get_verbosity_level
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.log import get_logger

DELETED_FILES_ = "Deleted files:\n"

MORE_MODIFIED_FILES_ = "Additional modified files (insufficient token budget to process):\n"

ADDED_FILES_ = "Additional added files (insufficient token budget to process):\n"

FILTERED_FILES_ = "Files changed but omitted from the diff by file-type filtering:\n"
MAX_FILTERED_FILES_TO_PROMPT = 50

OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD = 1500
OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD = 1000
MAX_EXTRA_LINES = 10


_effective_fallback_chain: ContextVar[tuple[tuple[str, str | None], ...] | None] = ContextVar(
    "pr_agent_effective_fallback_chain", default=None
)



def _count_raw_and_stripped_tokens(token_handler: TokenHandler, text: str) -> int:
    """Count both raw and stripped forms because either representation may be rendered."""
    token_count = token_handler.count_tokens(text)
    if text[:1].isspace() or text[-1:].isspace():
        stripped = text.strip()
        if stripped != text:
            token_count = max(token_count, token_handler.count_tokens(stripped))
    return token_count


def _append_metadata_section(
    final_diff: str,
    curr_token: int,
    section: str,
    max_tokens: int,
    token_handler: TokenHandler,
    whole_lines: bool = False,
    fits_request: Callable[[str], bool] | None = None,
    metadata_filenames: list[str] | None = None,
) -> tuple[str, int, str]:
    """Append bounded metadata, retaining whole filename entries when supplied."""
    if not section:
        return final_diff, curr_token, section

    separator = "\n\n"
    available_tokens = max_tokens - curr_token
    separator_tokens = token_handler.count_tokens(separator)
    section_budget = available_tokens - separator_tokens
    if section_budget <= 0:
        return final_diff, curr_token, ""

    if whole_lines:
        # Split only metadata delimiters; other line separators can belong to filenames.
        lines = section.removesuffix("\n").split("\n", 2 if metadata_filenames is not None else -1)
        # Omit headings without filenames.
        if len(lines) > 2:
            heading = lines[:2]
            filenames = lines[2:] if metadata_filenames is None else metadata_filenames
            result = (final_diff, curr_token, "")

            def fits(prefix: list[str]) -> bool:
                nonlocal result
                clipped_section = section if len(prefix) == len(filenames) else "\n".join(heading + prefix)
                candidate = final_diff + separator + clipped_section
                candidate_tokens = token_handler.prompt_tokens + _count_raw_and_stripped_tokens(
                    token_handler, candidate
                )
                if candidate_tokens <= max_tokens and (fits_request is None or fits_request(candidate)):
                    result = (candidate, candidate_tokens, clipped_section)
                    return True
                return False

            # Check the full section first to avoid extra probes in the common case.
            if not fits(filenames):
                # Accept only verified prefixes when token counts are non-monotone.
                _find_verified_fitting_prefix_length(filenames, len(filenames) - 1, fits)
            return result
    else:
        section_tokens = token_handler.count_tokens(section)
        clipped_section = clip_tokens(section, section_budget, num_input_tokens=section_tokens)
        if clipped_section:
            candidate = final_diff + separator + clipped_section
            candidate_tokens = token_handler.prompt_tokens + _count_raw_and_stripped_tokens(token_handler, candidate)
            if candidate_tokens <= max_tokens and (fits_request is None or fits_request(candidate)):
                return candidate, candidate_tokens, clipped_section

    return final_diff, curr_token, ""


def append_filtered_file_names(diff: str, git_provider: GitProvider,
                               token_handler: TokenHandler, max_tokens: int) -> str:
    """Include filtered file names in a prompt without exceeding its input budget."""
    filtered_files = getattr(git_provider, "get_filtered_diff_file_names", lambda: [])()
    if not isinstance(filtered_files, (list, tuple)) or not filtered_files:
        return diff
    section = _filtered_file_section(filtered_files)
    result, _, _ = _append_metadata_section(
        diff, token_handler.prompt_tokens + token_handler.count_tokens(diff),
        section, max_tokens, token_handler, whole_lines=True,
    )
    return result


def _prioritized_filtered_files(filtered_files: list | tuple) -> list[str]:
    return sorted(
        filtered_files,
        key=lambda name: name.replace('\\', '/').rsplit('/', 1)[-1] not in AUTO_GENERATED_FILES_EXACT,
    )


def _filtered_file_entries(filtered_files: list | tuple) -> list[str]:
    entries = _prioritized_filtered_files(filtered_files)[:MAX_FILTERED_FILES_TO_PROMPT]
    if len(filtered_files) > MAX_FILTERED_FILES_TO_PROMPT:
        entries.append(f"... and {len(filtered_files) - MAX_FILTERED_FILES_TO_PROMPT} more")
    return entries


def _filtered_file_section(filtered_files: list | tuple) -> str:
    if not filtered_files:
        return ""
    return FILTERED_FILES_ + "\n" + "\n".join(_filtered_file_entries(filtered_files))


def _find_verified_fitting_prefix_length(items, max_length: int, fits: Callable[[list], bool]) -> int:
    """Find a fitting ordered prefix with logarithmic exact-count probes.

    Token counts are not assumed to be monotone across concatenated strings. The returned prefix
    is always one that ``fits`` verified directly, although a longer fitting prefix may exist.
    """
    low = 0
    high = max_length
    while low < high:
        middle = (low + high + 1) // 2
        if fits(items[:middle]):
            low = middle
        else:
            high = middle - 1

    if low == 0 and max_length > 0 and fits(items[:1]):
        return 1
    return low


@dataclass
class PackedPRDiffs:
    """The emitted multi-diff chunks and their incomplete file coverage."""

    chunks: list[str]
    remaining_files_list: list[str]
    partial_files_list: list[str]


@dataclass
class PreparedPRDiff:
    """The single-call diff and compressed file data prepared for one model attempt.

    The compressed file data is request-scoped. It is only reused by a caller that keeps the
    same source or bound token handler and model. A different model rebuilds its own counts.
    """

    diff: str
    remaining_files_list: list
    file_dict: dict | None = None
    files_by_name: dict | None = None
    model: str | None = None
    add_line_numbers_to_hunks: bool = False
    token_handler: TokenHandler | None = None
    attempt_budget: AttemptTokenBudget | None = None
    # Deletions omitted from this diff, regardless of room for a filename notice.
    deleted_files_list: list[str] | None = None


def cap_and_log_extra_lines(value, direction) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        get_logger().warning(
            f"patch_extra_lines_{direction} is not a number ({value!r}), using 0")
        return 0
    if value < 0:
        get_logger().warning(f"patch_extra_lines_{direction} was {value}, using 0")
        return 0
    if value > MAX_EXTRA_LINES:
        get_logger().warning(f"patch_extra_lines_{direction} was {value}, capping to {MAX_EXTRA_LINES}")
        return MAX_EXTRA_LINES
    return value


def get_pr_diff(git_provider: GitProvider, token_handler: TokenHandler,
                model: str,
                add_line_numbers_to_hunks: bool = False,
                disable_extra_lines: bool = False,
                large_pr_handling=False,
                return_remaining_files=False,
                return_prepared=False,
                output_token_reserve: Callable[[str, int], int] | None = None,
                excluded_extensions: list | None = None,
                *, defer_file_notices: bool = False):
    # The reviewer can attach optional notices after validating the rendered request.
    defer_file_notices = return_prepared and defer_file_notices
    budget = AttemptTokenBudget.for_attempt(
        model, token_handler, output_token_reserve=output_token_reserve
    )
    token_handler = budget.token_handler
    soft_token_budget = budget.available_tokens(
        OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD, preserve_minimum=True, clamp=False
    )
    hard_token_budget = budget.available_tokens(
        OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD, preserve_minimum=True, clamp=False
    )
    if disable_extra_lines:
        PATCH_EXTRA_LINES_BEFORE = 0
        PATCH_EXTRA_LINES_AFTER = 0
    else:
        PATCH_EXTRA_LINES_BEFORE = get_settings().config.patch_extra_lines_before
        PATCH_EXTRA_LINES_AFTER = get_settings().config.patch_extra_lines_after
        PATCH_EXTRA_LINES_BEFORE = cap_and_log_extra_lines(PATCH_EXTRA_LINES_BEFORE, "before")
        PATCH_EXTRA_LINES_AFTER = cap_and_log_extra_lines(PATCH_EXTRA_LINES_AFTER, "after")

    diff_files = git_provider.get_diff_files()
    if excluded_extensions:
        diff_files = filter_files_by_extensions(diff_files, excluded_extensions)
    filtered_files = getattr(git_provider, "get_filtered_diff_file_names", lambda: [])()
    if not isinstance(filtered_files, (list, tuple)):
        filtered_files = []

    # get pr languages
    pr_languages = sort_files_by_main_languages(git_provider.get_languages(), diff_files)
    notice_only_deleted_files = []
    if defer_file_notices:
        # The line-number renderer substitutes a notice for every deleted file,
        # even when the provider has supplied a patch. Keep those out of source packing.
        notice_only = [file for language in pr_languages for file in language["files"]
                       if file.edit_type == EDIT_TYPE.DELETED and (add_line_numbers_to_hunks or not file.patch)]
        if notice_only:
            # Providers may retain patchless deletions even when path rules exclude them.
            notice_only_deleted_files = [file.filename for file in filter_ignored(notice_only, platform="plain_diff")]
            notice_only_ids = {id(file) for file in notice_only}
            pr_languages = [
                {**language, "files": [file for file in language["files"] if id(file) not in notice_only_ids]}
                for language in pr_languages
            ]
    if pr_languages:
        try:
            get_logger().info(f"PR main language: {pr_languages[0]['language']}")
        except Exception:
            pass

    # generate a standard diff string, with patch extension
    patches_extended, total_tokens, patches_extended_tokens = pr_generate_extended_diff(
        pr_languages, token_handler, add_line_numbers_to_hunks,
        patch_extra_lines_before=PATCH_EXTRA_LINES_BEFORE, patch_extra_lines_after=PATCH_EXTRA_LINES_AFTER,
        # Retain per-file counts when filtered-file metadata may force repacking.
        skip_file_tokens_below=None if filtered_files and not defer_file_notices else soft_token_budget,
        overflow_token_budget=soft_token_budget)

    # Return early only when no files produced a patch (as opposed to patches released on overflow).
    if not patches_extended and not patches_extended_tokens:
        if return_prepared:
            return PreparedPRDiff("", [], model=model,
                                  add_line_numbers_to_hunks=add_line_numbers_to_hunks,
                                  token_handler=token_handler, attempt_budget=budget,
                                  deleted_files_list=notice_only_deleted_files)
        return ""

    if total_tokens - token_handler.prompt_tokens < soft_token_budget:
        get_logger().info(f"Tokens: {total_tokens}, total tokens under limit: {budget.context_window}, "
                          f"returning full diff.")
        full_diff = "\n".join(patches_extended)
        full_diff_is_usable = True
        if filtered_files and not defer_file_notices:
            full_diff_with_metadata, _, included_section = _append_metadata_section(
                full_diff,
                token_handler.prompt_tokens + token_handler.count_tokens(full_diff),
                _filtered_file_section(filtered_files),
                token_handler.prompt_tokens + hard_token_budget,
                token_handler,
                whole_lines=True,
            )
            # Repack if joined patch token counts leave no room for the first filename.
            first_name = _prioritized_filtered_files(filtered_files)[0]
            if first_name not in included_section.split("\n"):
                full_diff_is_usable = False
                get_logger().info("Full diff left no room for filtered filenames; repacking")
                del full_diff, full_diff_with_metadata
            else:
                full_diff = full_diff_with_metadata
        if full_diff_is_usable:
            if return_prepared:
                return PreparedPRDiff(full_diff, [], model=model,
                                      add_line_numbers_to_hunks=add_line_numbers_to_hunks,
                                      token_handler=token_handler, attempt_budget=budget,
                                      deleted_files_list=notice_only_deleted_files)
            return full_diff

    # Release the discarded full diff before constructing compressed patches.
    del patches_extended

    # if we are over the limit, start pruning (If we got here, we will not extend the patches with extra lines)
    get_logger().info(f"Tokens: {total_tokens}, total tokens over limit: {budget.context_window}, "
                      f"pruning diff.")
    patches_compressed_list, total_tokens_list, deleted_files_list, remaining_files_list, file_dict, \
        files_in_patches_list = \
        pr_generate_compressed_diff(
            pr_languages,
            token_handler,
            soft_token_budget,
            hard_token_budget,
            add_line_numbers_to_hunks,
            large_pr_handling,
        )

    if large_pr_handling and len(patches_compressed_list) > 1:
        get_logger().info(
            f"Large PR handling mode, and found {len(patches_compressed_list)} patches with original diff."
        )
        return "" # return empty string, as we want to generate multiple patches with a different prompt

    # return the first patch
    patches_compressed = patches_compressed_list[0]
    files_in_patch = files_in_patches_list[0]

    # Insert additional information about added, modified, and deleted files if there is enough space
    max_tokens = token_handler.prompt_tokens + hard_token_budget
    final_diff = "\n".join(patches_compressed)
    curr_token = token_handler.prompt_tokens + token_handler.count_tokens(final_diff)
    delta_tokens = 10
    added_list_str = modified_list_str = deleted_list_str = ""
    deleted_notice_files = list(dict.fromkeys([*deleted_files_list, *notice_only_deleted_files]))
    unprocessed_files = []
    # Record omissions independently of whether their notices can fit.
    has_metadata_room = (max_tokens - curr_token) > delta_tokens
    if has_metadata_room or return_prepared:
        included_files = set(files_in_patch)
        for filename, file_values in file_dict.items():
            if filename in included_files:
                continue
            if file_values['edit_type'] == EDIT_TYPE.DELETED:
                deleted_notice_files.append(filename)
            elif not has_metadata_room:
                continue
            elif file_values['edit_type'] == EDIT_TYPE.ADDED:
                unprocessed_files.append(filename)
                if not added_list_str:
                    added_list_str = ADDED_FILES_ + f"\n{filename}"
                else:
                    added_list_str = added_list_str + f"\n{filename}"
            elif file_values['edit_type'] in [EDIT_TYPE.MODIFIED, EDIT_TYPE.RENAMED]:
                unprocessed_files.append(filename)
                if not modified_list_str:
                    modified_list_str = MORE_MODIFIED_FILES_ + f"\n{filename}"
                else:
                    modified_list_str = modified_list_str + f"\n{filename}"
    deleted_notice_files = list(dict.fromkeys(deleted_notice_files))
    if has_metadata_room and deleted_notice_files and not defer_file_notices:
        deleted_list_str = DELETED_FILES_ + "\n" + "\n".join(deleted_notice_files)

    # prune the added, modified, and deleted files lists, and add them to the final diff
    final_diff, curr_token, added_list_str = _append_metadata_section(
        final_diff, curr_token, added_list_str, max_tokens, token_handler, whole_lines=True
    )
    final_diff, curr_token, modified_list_str = _append_metadata_section(
        final_diff, curr_token, modified_list_str, max_tokens, token_handler, whole_lines=True
    )
    if not defer_file_notices:
        final_diff, curr_token, deleted_list_str = _append_metadata_section(
            final_diff, curr_token, deleted_list_str, max_tokens, token_handler, whole_lines=True
        )
        final_diff, curr_token, _ = _append_metadata_section(
            final_diff, curr_token, _filtered_file_section(filtered_files), max_tokens, token_handler, whole_lines=True
        )

    get_logger().debug(f"After pruning, added_list_str: {added_list_str}, modified_list_str: {modified_list_str}, "
                       f"deleted_list_str: {deleted_list_str}")
    if return_prepared:
        files_by_name = {
            file.filename: file
            for language in pr_languages
            for file in language["files"]
        }
        return PreparedPRDiff(
            final_diff,
            remaining_files_list,
            file_dict,
            files_by_name,
            model=model,
            add_line_numbers_to_hunks=add_line_numbers_to_hunks,
            token_handler=token_handler,
            attempt_budget=budget,
            deleted_files_list=deleted_notice_files,
        )
    if not return_remaining_files:
        return final_diff
    else:
        return final_diff, remaining_files_list


def get_pr_diff_multiple_patchs(git_provider: GitProvider, token_handler: TokenHandler, model: str,
                add_line_numbers_to_hunks: bool = False, disable_extra_lines: bool = False,
                output_token_reserve: Callable[[str, int], int] | None = None):
    budget = AttemptTokenBudget.for_attempt(
        model, token_handler, output_token_reserve=output_token_reserve
    )
    token_handler = budget.token_handler
    diff_files = git_provider.get_diff_files()

    # get pr languages
    pr_languages = sort_files_by_main_languages(git_provider.get_languages(), diff_files)
    if pr_languages:
        try:
            get_logger().info(f"PR main language: {pr_languages[0]['language']}")
        except Exception:
            pass

    soft_token_budget = budget.available_tokens(
        OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD, preserve_minimum=True, clamp=False
    )
    hard_token_budget = budget.available_tokens(
        OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD, preserve_minimum=True, clamp=False
    )
    patches_compressed_list, total_tokens_list, deleted_files_list, remaining_files_list, file_dict, \
        files_in_patches_list = pr_generate_compressed_diff(
            pr_languages,
            token_handler,
            soft_token_budget,
            hard_token_budget,
            add_line_numbers_to_hunks,
            large_pr_handling=True,
        )

    return (
        patches_compressed_list, total_tokens_list, deleted_files_list,
        remaining_files_list, file_dict, files_in_patches_list
    )


def _pack_pr_multi_diffs(file_dict: dict,
                         token_handler: TokenHandler,
                         max_calls: int,
                         return_remaining_files: bool,
                         token_budget: int,
                         *, return_coverage: bool = False):
    """Pack diffs lazily, then verify each rendered group against the input budget."""
    final_diff_list = []
    files_in_patches = set()
    clipped_files = set()

    def count_chunk(candidate_patches):
        rendered = "\n".join(candidate_patches)
        return _count_raw_and_stripped_tokens(token_handler, rendered)

    def clip_single_patch(filename, patch, known_tokens=None):
        if file_dict[filename].get("content_fetch_failed", False):
            get_logger().warning(f"Unreadable-file notice too large, skipping: {filename}")
            return None
        if get_settings().config.get("large_patch_policy", "clip") != "clip":
            get_logger().warning(f"Patch too large, skipping: {filename}")
            return None
        if known_tokens is not None and not (patch[:1].isspace() or patch[-1:].isspace()):
            patch_tokens = known_tokens
        else:
            patch_tokens = count_chunk([patch])
        patch_clipped = clip_tokens(
            patch,
            token_budget,
            delete_last_line=True,
            num_input_tokens=patch_tokens,
        )
        clipped_tokens = count_chunk([patch_clipped]) if patch_clipped else token_budget + 1
        if patch_clipped != patch:
            # Ignore diff-like metadata before the source hunks.
            first_hunk = re.search(r"(?m)^@@ ", patch)
            if first_hunk is not None and clipped_tokens > token_budget:
                # A dense prefix can exceed the character-based estimate. Keep whole lines
                # and count the truncation marker in every candidate.
                lines = patch_clipped.split("\n")
                marker = lines.pop()
                length = _find_verified_fitting_prefix_length(
                    lines, len(lines) - 1, lambda prefix: count_chunk([*prefix, marker]) <= token_budget,
                )
                if length:
                    patch_clipped = "\n".join([*lines[:length], marker])
                    clipped_tokens = count_chunk([patch_clipped])
            if first_hunk is not None and not re.search(
                r"(?m)^(?:[+-]|[0-9]+ \+)", patch_clipped[first_hunk.start():],
            ):
                get_logger().warning(f"Clipped patch has no changed lines, skipping: {filename}")
                return None
        if clipped_tokens > token_budget:
            get_logger().warning(f"Patch too large, skipping: {filename}")
            return None
        if patch_clipped != patch:
            clipped_files.add(filename)
            get_logger().info(f"Clipped large patch for file: {filename}")
        return filename, patch_clipped, clipped_tokens

    packable_count = 0
    source_exhausted = False
    separator_tokens = token_handler.count_tokens("\n")

    def iter_additive_groups():
        nonlocal packable_count, source_exhausted
        current_group = []
        current_tokens = 0
        for filename, data in file_dict.items():
            patch = data["patch"]
            new_patch_tokens = data["tokens"]
            if not patch:
                continue
            if new_patch_tokens > token_budget:
                clipped_item = clip_single_patch(filename, patch, known_tokens=new_patch_tokens)
                if not clipped_item:
                    continue
                filename, patch, new_patch_tokens = clipped_item
            item = (filename, patch, new_patch_tokens)
            packable_count += 1
            item_cost = new_patch_tokens + (separator_tokens if current_group else 0)
            if current_group and current_tokens + item_cost > token_budget:
                # Count the lookahead item so an omitted file keeps the final chunk untrimmed.
                yield current_group
                current_group = []
                current_tokens = 0
                item_cost = new_patch_tokens
            current_group.append(item)
            current_tokens += item_cost
        source_exhausted = True
        if current_group:
            yield current_group

    packed_groups = []

    def append_group(group):
        if not group or len(packed_groups) >= max_calls:
            return False
        packed_groups.append(group)
        files_in_patches.update(filename for filename, _, _ in group)
        return True

    additive_groups = iter_additive_groups()
    while len(packed_groups) < max_calls:
        group = next(additive_groups, None)
        if group is None:
            break

        pending_group = group
        while pending_group and len(packed_groups) < max_calls:
            pending_patches = [patch for _, patch, _ in pending_group]
            if count_chunk(pending_patches) <= token_budget:
                append_group(pending_group)
                break

            prefix_length = _find_verified_fitting_prefix_length(
                pending_group,
                len(pending_group) - 1,
                lambda prefix: count_chunk([patch for _, patch, _ in prefix]) <= token_budget,
            )
            if prefix_length:
                append_group(pending_group[:prefix_length])
                pending_group = pending_group[prefix_length:]
                continue

            item = pending_group[0]
            clipped_item = clip_single_patch(item[0], item[1])
            if clipped_item:
                append_group([clipped_item])
            pending_group = pending_group[1:]

    packed_all = source_exhausted and len(files_in_patches) == packable_count
    for index, group in enumerate(packed_groups):
        rendered_chunk = "\n".join(patch for _, patch, _ in group)
        if packed_all and index == len(packed_groups) - 1:
            rendered_chunk = rendered_chunk.strip("\r\n")
        final_diff_list.append(rendered_chunk)

    if len(files_in_patches) < packable_count and get_verbosity_level() >= 2:
        get_logger().info(f"Reached max calls ({max_calls})")

    if not return_remaining_files and not return_coverage:
        return final_diff_list

    remaining_files_list = [
        filename for filename in file_dict
        if filename not in files_in_patches
    ]
    if return_coverage:
        partial_files_list = [
            filename for filename in file_dict
            if filename in clipped_files and filename in files_in_patches
        ]
        return PackedPRDiffs(final_diff_list, remaining_files_list, partial_files_list)
    return final_diff_list, remaining_files_list


def _get_pr_multi_diffs_from_prepared(prepared_diff: PreparedPRDiff,
                                      token_handler: TokenHandler,
                                      max_calls: int,
                                      return_remaining_files: bool,
                                      token_budget: int,
                                      *, return_coverage: bool = False):
    """Pack already transformed file patches without repeating preparation work.

    ``get_pr_diff`` and the review chunking path use the same model-specific token handler and
    line-number format. Reusing its compressed file dictionary preserves the existing packing
    and large-patch policy while avoiding a second provider fetch, patch conversion, and token
    count for every file.
    """
    if not (prepared_diff.files_by_name and get_settings().get("config.enable_ai_metadata", False)):
        file_dict = prepared_diff.file_dict or {}
    else:
        file_dict = {}
        for filename, data in (prepared_diff.file_dict or {}).items():
            patch = data["patch"]
            tokens = data["tokens"]
            file = (prepared_diff.files_by_name or {}).get(filename)
            if file and file.ai_file_summary:
                patch = add_ai_summary_top_patch(file, patch)
                tokens = token_handler.count_tokens(patch)
            file_dict[filename] = {**data, "patch": patch, "tokens": tokens}

    return _pack_pr_multi_diffs(
        file_dict,
        token_handler,
        max_calls,
        return_remaining_files,
        token_budget,
        return_coverage=return_coverage,
    )


def _unreadable_file_notice(file) -> str:
    """Render the placeholder for a file whose content the provider could not read.

    A fetch failure leaves the file with no trustworthy patch. Omitting it would make the gap
    invisible: the model would report on the pull request while quietly skipping a changed
    file, and the result is indistinguishable from a file that is clean. Telling the model
    explicitly keeps the failure visible so it can flag the file for manual review.
    """
    return (
        f"\n\n## File: {quote_diff_filename(file.filename)}\n\n"
        f"> **This file could not be read.** PR-Agent failed to fetch its contents, so no diff "
        f"is available and nothing in it was reviewed. Do not assume this file is correct, "
        f"unchanged, or free of issues: flag it for manual review.\n"
    )


_EXTENDED_DIFF_MIN_CHECK_CHARS = 262_144
_EXTENDED_DIFF_CHARS_PER_TOKEN = 3
_BPE_BOUNDARY_SLACK_PER_FILE = 4
_BPE_BOUNDARY_SLACK_FLOOR = 64


def pr_generate_extended_diff(pr_languages: list,
                              token_handler: TokenHandler,
                              add_line_numbers_to_hunks: bool,
                              patch_extra_lines_before: int = 0,
                              patch_extra_lines_after: int = 0,
                              deleted_files: list | None = None,
                              *, skip_file_tokens_below: int | None = None,
                              overflow_token_budget: int | None = None) -> tuple[list, int, list]:
    """Render patches; optionally skip per-file counts below a diff-only token threshold.

    Leave file.tokens unchanged and return an empty per-patch count list when skipping.
    When ``overflow_token_budget`` is provided, switch to streaming per-file counting and
    release retained patches once cumulative per-file tokens prove the budget is exceeded.
    """
    prompt_tokens = token_handler.prompt_tokens
    patches_extended = []
    patches_extended_tokens = []
    rendered_files = []
    counted_upto = 0
    running_diff_tokens = 0
    buffered_chars = 0
    overflowed = False
    check_chars = (
        max(overflow_token_budget * _EXTENDED_DIFF_CHARS_PER_TOKEN, _EXTENDED_DIFF_MIN_CHECK_CHARS)
        if overflow_token_budget is not None and overflow_token_budget > 0
        else None
    )

    def _flush_pending_counts() -> None:
        nonlocal counted_upto, running_diff_tokens
        for file, patch in zip(
            rendered_files[counted_upto:], patches_extended[counted_upto:], strict=True
        ):
            file.tokens = token_handler.count_tokens(patch)
            patches_extended_tokens.append(file.tokens)
            running_diff_tokens += file.tokens
        counted_upto = len(rendered_files)

    for lang in pr_languages:
        for file in lang['files']:
            original_file_content_str = file.base_file
            new_file_content_str = file.head_file
            patch = file.patch
            if not patch:
                if not getattr(file, "content_fetch_failed", False):
                    continue
                # See _unreadable_file_notice: the file is kept, but as a notice rather than a
                # fabricated diff, so the model knows this part of the PR was not reviewed.
                full_extended_patch = _unreadable_file_notice(file)
            else:
                if deleted_files is not None:
                    patch = handle_patch_deletions(patch, original_file_content_str, new_file_content_str,
                                                   file.filename, file.edit_type)
                    if patch is None:
                        deleted_files.append(file.filename)
                        continue

                # extend each patch with extra lines of context
                extended_patch = extend_patch(original_file_content_str, patch,
                                              patch_extra_lines_before, patch_extra_lines_after, file.filename,
                                              new_file_str=new_file_content_str)
                if not extended_patch:
                    get_logger().warning(f"Failed to extend patch for file: {file.filename}")
                    continue

                if add_line_numbers_to_hunks:
                    full_extended_patch = decouple_and_convert_to_hunks_with_lines_numbers(extended_patch, file)
                else:
                    extended_patch = extended_patch.replace('\n@@ ', '\n\n@@ ') # add extra line before each hunk
                    file_label = quote_diff_filename(file.filename)
                    full_extended_patch = f"\n\n## File: {file_label}\n\n{extended_patch.strip("\r\n")}\n"

                # add AI-summary metadata to the patch
                if file.ai_file_summary and get_settings().get("config.enable_ai_metadata", False):
                    full_extended_patch = add_ai_summary_top_patch(file, full_extended_patch)

            if overflowed:
                file.tokens = token_handler.count_tokens(full_extended_patch)
                patches_extended_tokens.append(file.tokens)
                running_diff_tokens += file.tokens
                continue

            patches_extended.append(full_extended_patch)
            rendered_files.append(file)
            if check_chars is not None:
                buffered_chars += len(full_extended_patch)
                if buffered_chars >= check_chars:
                    _flush_pending_counts()
                    slack = max(_BPE_BOUNDARY_SLACK_FLOOR, _BPE_BOUNDARY_SLACK_PER_FILE * len(rendered_files))
                    if running_diff_tokens > overflow_token_budget + slack:
                        overflowed = True
                        patches_extended.clear()
                    else:
                        remaining_budget = max(overflow_token_budget - running_diff_tokens, 0)
                        check_chars = buffered_chars + max(
                            remaining_budget * _EXTENDED_DIFF_CHARS_PER_TOKEN,
                            _EXTENDED_DIFF_MIN_CHECK_CHARS,
                        )

    if overflowed:
        return patches_extended, prompt_tokens + running_diff_tokens, patches_extended_tokens

    total_tokens = prompt_tokens
    if patches_extended:
        joined_patches = "\n".join(patches_extended)
        total_tokens += _count_raw_and_stripped_tokens(token_handler, joined_patches)
        del joined_patches
    if skip_file_tokens_below is None or total_tokens - prompt_tokens >= skip_file_tokens_below:
        # Preserve extended-patch ordering whenever the caller needs to compress or split the diff.
        _flush_pending_counts()
    else:
        patches_extended_tokens.clear()
    return patches_extended, total_tokens, patches_extended_tokens


def pr_generate_compressed_diff(top_langs: list, token_handler: TokenHandler,
                                soft_token_budget: int, hard_token_budget: int,
                                convert_hunks_to_line_numbers: bool,
                                large_pr_handling: bool,
                                ) -> tuple[list, list, list, list, dict, list]:
    """Prepare patches using the caller's soft and hard diff-only capacities."""
    deleted_files_list = []

    for lang in top_langs:
        for file in lang["files"]:
            if file.tokens is None or file.tokens < 0:
                file.tokens = token_handler.count_tokens(file.patch) if file.patch else 0

    # sort each one of the languages in top_langs by the number of tokens in the diff
    sorted_files = []
    for lang in top_langs:
        sorted_files.extend(sorted(lang['files'], key=lambda x: x.tokens, reverse=True))

    # generate patches for each file, and count tokens
    file_dict = {}
    for file in sorted_files:
        original_file_content_str = file.base_file
        new_file_content_str = file.head_file
        patch = file.patch
        if not patch:
            if not getattr(file, "content_fetch_failed", False):
                continue
            note = _unreadable_file_notice(file)
            if not convert_hunks_to_line_numbers:
                note = note.split("\n\n", 2)[-1]
            file_dict[file.filename] = {
                'patch': note,
                'tokens': token_handler.count_tokens(note),
                'edit_type': file.edit_type,
                'content_fetch_failed': True,
            }
            continue

        # removing delete-only hunks
        patch = handle_patch_deletions(patch, original_file_content_str,
                                       new_file_content_str, file.filename, file.edit_type)
        if patch is None:
            if file.filename not in deleted_files_list:
                deleted_files_list.append(file.filename)
            continue

        if convert_hunks_to_line_numbers:
            patch = decouple_and_convert_to_hunks_with_lines_numbers(patch, file)

        ## add AI-summary metadata to the patch (disabled, since we are in the compressed diff)
        # if file.ai_file_summary and get_settings().config.get('config.is_auto_command', False):
        #     patch = add_ai_summary_top_patch(file, patch)

        new_patch_tokens = token_handler.count_tokens(patch)
        file_dict[file.filename] = {'patch': patch, 'tokens': new_patch_tokens, 'edit_type': file.edit_type}

    # Keep rendered-patch counts request-scoped while reusing them across packing rounds.
    rendered_patch_token_cache = {}

    # first iteration
    files_in_patches_list = []
    remaining_files_list =  [file.filename for file in sorted_files]
    patches_list =[]
    total_tokens_list = []
    total_tokens, patches, remaining_files_list, files_in_patch_list = generate_full_patch(
        convert_hunks_to_line_numbers, file_dict, soft_token_budget, remaining_files_list, token_handler,
        hard_token_budget=hard_token_budget, rendered_patch_token_cache=rendered_patch_token_cache
    )
    patches_list.append(patches)
    total_tokens_list.append(total_tokens)
    files_in_patches_list.append(files_in_patch_list)

    # additional iterations (if needed)
    if large_pr_handling:
        NUMBER_OF_ALLOWED_ITERATIONS = get_settings().pr_description.get("max_ai_calls", 4) - 1
        # one more call is to summarize
        for _ in range(NUMBER_OF_ALLOWED_ITERATIONS-1):
            if remaining_files_list and patches:
                total_tokens, patches, remaining_files_list, files_in_patch_list = generate_full_patch(
                    convert_hunks_to_line_numbers, file_dict, soft_token_budget, remaining_files_list,
                    token_handler, hard_token_budget=hard_token_budget,
                    rendered_patch_token_cache=rendered_patch_token_cache
                )
                if patches:
                    patches_list.append(patches)
                    total_tokens_list.append(total_tokens)
                    files_in_patches_list.append(files_in_patch_list)
            else:
                break

    return patches_list, total_tokens_list, deleted_files_list, remaining_files_list, file_dict, files_in_patches_list


def generate_full_patch(convert_hunks_to_line_numbers, file_dict, soft_token_budget, remaining_files_list_prev,
                        token_handler, *, hard_token_budget: int,
                        rendered_patch_token_cache: dict[str, int] | None = None):
    """Admit rendered patches using diff-only budgets; return prompt-inclusive totals."""
    total_tokens = token_handler.prompt_tokens # initial tokens
    patches = []
    remaining_files_list_new = []
    files_in_patch_list = []
    separator_tokens = None
    remaining_files = set(remaining_files_list_prev)
    for filename, data in file_dict.items():
        if filename not in remaining_files:
            continue

        patch = data['patch']
        if total_tokens - token_handler.prompt_tokens > hard_token_budget:
            get_logger().warning(f"File was fully skipped, no more tokens: {filename}.")
            remaining_files_list_new.append(filename)
            continue

        if patch:
            if not convert_hunks_to_line_numbers:
                patch_final = f"\n\n## File: {quote_diff_filename(filename)}\n\n{patch.strip("\r\n")}\n"
            else:
                patch_final = "\n\n" + patch.strip("\r\n")
            if rendered_patch_token_cache is not None and filename in rendered_patch_token_cache:
                new_patch_tokens = rendered_patch_token_cache[filename]
            else:
                new_patch_tokens = token_handler.count_tokens(patch_final)
                if rendered_patch_token_cache is not None:
                    rendered_patch_token_cache[filename] = new_patch_tokens
            if patches and separator_tokens is None:
                separator_tokens = token_handler.count_tokens("\n")
            rendered_patch_tokens = new_patch_tokens + (separator_tokens or 0)
            if total_tokens + rendered_patch_tokens > token_handler.prompt_tokens + soft_token_budget:
                if get_verbosity_level() >= 2:
                    get_logger().warning(f"Patch too large, skipping it: '{filename}'")
                remaining_files_list_new.append(filename)
                continue
            patches.append(patch_final)
            files_in_patch_list.append(filename)
            total_tokens += rendered_patch_tokens
            if get_verbosity_level() >= 2:
                get_logger().info(f"Tokens: {total_tokens}, last filename: {filename}")

    def count_patches(candidate_patches):
        return _count_raw_and_stripped_tokens(token_handler, "\n".join(candidate_patches))

    if patches:
        exact_total = token_handler.prompt_tokens + count_patches(patches)
        if exact_total - token_handler.prompt_tokens > soft_token_budget:
            best_count = _find_verified_fitting_prefix_length(
                patches,
                len(patches) - 1,
                lambda prefix: count_patches(prefix) <= soft_token_budget,
            )

            for filename in files_in_patch_list[best_count:]:
                if filename not in remaining_files_list_new:
                    remaining_files_list_new.append(filename)
            patches = patches[:best_count]
            files_in_patch_list = files_in_patch_list[:best_count]
            total_tokens = (
                token_handler.prompt_tokens + count_patches(patches)
                if patches
                else token_handler.prompt_tokens
            )
        else:
            total_tokens = exact_total

    return total_tokens, patches, remaining_files_list_new, files_in_patch_list


async def run_diff_preparation(f: Callable, *args, **kwargs):
    """Offload diff work only when settings are isolated from global state."""
    if get_settings() is get_settings(use_context=False):
        return f(*args, **kwargs)
    return await asyncio.to_thread(f, *args, **kwargs)


async def retry_with_fallback_models(f: Callable, model_type: ModelType = ModelType.REGULAR,
                                     git_provider: GitProvider | None = None):
    all_models = _get_all_models(model_type)
    all_deployments = _get_all_deployments(all_models)
    # Ignore surplus deployment entries when fewer fallback models are configured; this matches
    # the existing retry loop, which stops as soon as the first successful model returns.
    configured_chain = tuple(zip(all_models, all_deployments[:len(all_models)], strict=True))
    effective_chain = configured_chain
    if (model_type == ModelType.REGULAR and git_provider is not None
            and get_settings().get("model_routing.enable", False)):
        # Offload routing because it may fetch the diff before prediction preparation.
        routed = await run_diff_preparation(route_primary_model, model_type, git_provider)
    else:
        routed = route_primary_model(model_type, git_provider)
    if routed:
        effective_chain = (routed, *configured_chain[1:])
        # Routing treats empty deployment IDs as absent; compare equivalent endpoint pairs.
        normalized_chain = tuple((model, deployment or None) for model, deployment in configured_chain)
        if routed in normalized_chain[1:]:
            # Retain the displaced primary, appending it only when it is not already present.
            # Keep other fallbacks in order and distinguish deployments of the same model.
            effective_chain = tuple(dict.fromkeys((routed, *normalized_chain[1:], normalized_chain[0])))
    original_deployment_id = get_settings().get("openai.deployment_id", None)
    context_token = _effective_fallback_chain.set(effective_chain)
    attempt_errors = []
    try:
        # try each (model, deployment_id) pair until one is successful, otherwise raise exception
        for i, (model, deployment_id) in enumerate(effective_chain):
            try:
                get_logger().debug(
                    f"Generating prediction with {model}"
                    f"{(' from deployment ' + deployment_id) if deployment_id else ''}"
                )
                get_settings().set("openai.deployment_id", deployment_id)
                result = await f(model)
            except Exception as e:
                if not isinstance(e, (openai.APIError, asyncio.TimeoutError, FallbackEligibleError)):
                    raise
                attempt_errors.append(f"{model}: {type(e).__name__}: {e}")
                get_logger().warning(
                    f"Failed to generate prediction with {model}",
                    artifact={"error": e},
                )
                if i == len(effective_chain) - 1:  # If it's the last iteration
                    raise Exception(
                        f"Failed to generate prediction with any model of {[model for model, _ in effective_chain]}. "
                        f"Attempts: {'; '.join(attempt_errors)}"
                    ) from e
            else:
                record_model_used(model, is_fallback=i > 0)
                return result
    finally:
        _effective_fallback_chain.reset(context_token)
        get_settings().set("openai.deployment_id", original_deployment_id)


def _get_all_models(model_type: ModelType = ModelType.REGULAR) -> list[str]:
    if model_type == ModelType.WEAK:
        model = get_model('model_weak')
    elif model_type == ModelType.REASONING:
        model = get_model('model_reasoning')
    elif model_type == ModelType.REGULAR:
        model = get_settings().config.model
    else:
        model = get_settings().config.model
    fallback_models = get_settings().config.fallback_models
    if not isinstance(fallback_models, list):
        fallback_models = fallback_models.split(",")
    fallback_models = [m.strip() for m in fallback_models if isinstance(m, str) and m.strip()]
    all_models = [model] + fallback_models
    return all_models


def _get_all_deployments(all_models: list[str]) -> list[str]:
    deployment_id = get_settings().get("openai.deployment_id", None)
    fallback_deployments = get_settings().get("openai.fallback_deployments", [])
    if not isinstance(fallback_deployments, list) and fallback_deployments:
        fallback_deployments = [d.strip() for d in fallback_deployments.split(",")]
    if fallback_deployments:
        all_deployments = [deployment_id] + fallback_deployments
        if len(all_deployments) < len(all_models):
            raise ValueError(f"The number of deployments ({len(all_deployments)}) "
                             f"is less than the number of models ({len(all_models)})")
    else:
        all_deployments = [deployment_id] * len(all_models)
    return all_deployments


def get_pr_multi_diffs(git_provider: GitProvider,
                       token_handler: TokenHandler,
                       model: str,
                       max_calls: int = 5,
                       add_line_numbers: bool = True,
                       return_remaining_files: bool = False,
                       prepared_diff: PreparedPRDiff | None = None,
                       output_token_reserve: Callable[[str, int], int] | None = None,
                       include_filtered_file_names: bool = True,
                       deleted_files: list | None = None,
                       *, return_coverage: bool = False):
    """
    Retrieves the diff files from a Git provider, sorts them by main language, and generates patches for each file.
    The patches are split into multiple groups based on the maximum number of tokens allowed for the given model.

    Args:
        git_provider (GitProvider): An object that provides access to Git provider APIs.
        token_handler (TokenHandler): An object that handles tokens in the context of a pull request.
        model (str): The name of the model.
        max_calls (int, optional): Maximum number of groups for split diffs; the full-diff fast path may still
            return one group. Defaults to 5.
        return_remaining_files (bool, optional): Also return the files the token budget left out, in the
            same shape as `get_pr_diff`. Files without a patch, and delete-only files, are not reported:
            nothing was omitted for them. Defaults to False.
        return_coverage (bool, optional): Return typed chunks, omitted files, and files whose emitted
            patch was clipped. Takes precedence over `return_remaining_files`. Defaults to False.
        prepared_diff (PreparedPRDiff, optional): Reuse compressed file data prepared by a preceding
            `get_pr_diff` call for the same model attempt. Defaults to None.

    Returns:
        List[str]: A list of final diff strings, split into multiple groups based on the maximum number
        of tokens allowed for the given model.
        With `return_remaining_files`, a tuple of that list and the list of omitted file names.
        With `return_coverage`, a `PackedPRDiffs` result including partially included file names.

    """
    can_reuse_prepared = (
        prepared_diff is not None
        and prepared_diff.file_dict is not None
        and prepared_diff.model == model
        and add_line_numbers
        and prepared_diff.add_line_numbers_to_hunks == add_line_numbers
        and (
            prepared_diff.attempt_budget.matches(model, token_handler)
            if prepared_diff.attempt_budget is not None
            else prepared_diff.token_handler is token_handler
        )
    )
    if can_reuse_prepared and prepared_diff.attempt_budget is not None:
        # Reuse the model-bound prompt count while honoring this call's reserve policy.
        budget = replace(prepared_diff.attempt_budget, output_token_reserve=output_token_reserve)
    else:
        budget = AttemptTokenBudget.for_attempt(
            model, token_handler, output_token_reserve=output_token_reserve
        )
    token_handler = budget.token_handler
    soft_token_budget = budget.available_tokens(
        OUTPUT_BUFFER_TOKENS_SOFT_THRESHOLD, preserve_minimum=True, clamp=False
    )

    def include_filtered_files(result):
        if not include_filtered_file_names:
            return result
        filtered_files = getattr(git_provider, "get_filtered_diff_file_names", lambda: [])()
        if not isinstance(filtered_files, (list, tuple)) or not filtered_files:
            return result
        if return_coverage:
            chunks, remaining = result.chunks, result.remaining_files_list
        elif return_remaining_files:
            chunks, remaining = result
        else:
            chunks, remaining = result, None
        hard_token_budget = budget.available_tokens(
            OUTPUT_BUFFER_TOKENS_HARD_THRESHOLD, preserve_minimum=True, clamp=False
        )
        max_tokens = token_handler.prompt_tokens + hard_token_budget
        chunks = [append_filtered_file_names(chunk, git_provider, token_handler, max_tokens)
                  for chunk in chunks]
        if return_coverage:
            return replace(result, chunks=chunks)
        return (chunks, remaining) if return_remaining_files else chunks

    if can_reuse_prepared:
        return include_filtered_files(_get_pr_multi_diffs_from_prepared(
            prepared_diff,
            token_handler,
            max_calls,
            return_remaining_files,
            soft_token_budget,
            return_coverage=return_coverage,
        ))

    diff_files = git_provider.get_diff_files()

    # Sort files by main language
    pr_languages = sort_files_by_main_languages(git_provider.get_languages(), diff_files)

    # Get the maximum number of extra lines before and after the patch
    PATCH_EXTRA_LINES_BEFORE = get_settings().config.patch_extra_lines_before
    PATCH_EXTRA_LINES_AFTER = get_settings().config.patch_extra_lines_after
    PATCH_EXTRA_LINES_BEFORE = cap_and_log_extra_lines(PATCH_EXTRA_LINES_BEFORE, "before")
    PATCH_EXTRA_LINES_AFTER = cap_and_log_extra_lines(PATCH_EXTRA_LINES_AFTER, "after")

    # First try a single run with the full diff and extended patch context.
    patches_extended, total_tokens, patches_extended_tokens = pr_generate_extended_diff(
        pr_languages, token_handler,
        add_line_numbers_to_hunks=add_line_numbers,
        patch_extra_lines_before=PATCH_EXTRA_LINES_BEFORE,
        patch_extra_lines_after=PATCH_EXTRA_LINES_AFTER,
        deleted_files=deleted_files,
        skip_file_tokens_below=soft_token_budget,
        overflow_token_budget=soft_token_budget)

    # if we are under the limit, return the full diff
    if total_tokens - token_handler.prompt_tokens < soft_token_budget:
        full_diff_list = ["\n".join(patches_extended)] if patches_extended else []
        if return_coverage:
            result = PackedPRDiffs(full_diff_list, [], [])
        else:
            result = (full_diff_list, []) if return_remaining_files else full_diff_list
        return include_filtered_files(result)

    # Release the discarded full diff before constructing chunked patches.
    del patches_extended

    # Sort files within each language group by tokens in descending order
    sorted_files = []
    for lang in pr_languages:
        sorted_files.extend(sorted(lang['files'], key=lambda x: x.tokens, reverse=True))

    # Build the same transformed file dictionary used by the prepared path, preserving the
    # descending token order established above. The shared packer then owns chunk boundaries,
    # large-patch policy, and remaining-file tracking for both paths.
    file_dict = {}
    for file in sorted_files:
        original_file_content_str = file.base_file
        new_file_content_str = file.head_file
        patch = file.patch
        if not patch:
            if not getattr(file, "content_fetch_failed", False):
                continue
            notice = _unreadable_file_notice(file)
            file_dict[file.filename] = {
                'patch': notice,
                'tokens': token_handler.count_tokens(notice),
                'edit_type': file.edit_type,
                'content_fetch_failed': True,
            }
            continue

        # Remove delete-only hunks
        patch = handle_patch_deletions(
            patch, original_file_content_str, new_file_content_str, file.filename, file.edit_type
        )
        if patch is None:
            continue

        # Add line numbers and metadata to the patch
        if add_line_numbers:
            patch = decouple_and_convert_to_hunks_with_lines_numbers(patch, file)
        else:
            patch = f"\n\n## File: {quote_diff_filename(file.filename)}\n\n{patch.strip("\r\n")}\n"

        # add AI-summary metadata to the patch
        if file.ai_file_summary and get_settings().get("config.enable_ai_metadata", False):
            patch = add_ai_summary_top_patch(file, patch)
        new_patch_tokens = token_handler.count_tokens(patch)
        file_dict[file.filename] = {
            'patch': patch,
            'tokens': new_patch_tokens,
            'edit_type': file.edit_type,
        }

    return include_filtered_files(_pack_pr_multi_diffs(
        file_dict,
        token_handler,
        max_calls,
        return_remaining_files,
        soft_token_budget,
        return_coverage=return_coverage,
    ))


def _legacy_metadata_pr_paths(git_provider) -> set[str]:
    """Collect paths only from a complete, unfiltered inventory with rename details."""
    try:
        paths = set()
        for entry in git_provider.get_verdict_diff_files() or []:
            if isinstance(entry, dict):
                current, previous = entry.get("new_path"), entry.get("old_path")
                renamed = entry.get("renamed_file", False)
            else:
                current = getattr(entry, "filename", None)
                previous = getattr(entry, "previous_filename", None)
                renamed = getattr(entry, "status", None) == "renamed"
            names = {path for path in (current, previous) if isinstance(path, str) and path and path != "/dev/null"}
            if not names or (renamed and len(names) != 2):
                return set()
            paths.update(names)
        return paths
    except Exception as e:
        get_logger().warning(f"Failed to list full PR paths for legacy AI metadata: {e}")
        return set()


def add_ai_metadata_to_diff_files(git_provider, pr_description_files):
    """
    Adds AI metadata to the diff files based on the PR description files (FilePatchInfo.ai_file_summary).
    """
    try:
        # Diff objects can be cached across reviews; discard any prior summaries.
        diff_files = git_provider.get_diff_files() or []
        for file in diff_files:
            file.ai_file_summary = None
        if not pr_description_files:
            get_logger().warning("PR description files are empty.")
            return
        # Prefer exact current-format rows over lossy legacy rows. Duplicate
        # identities within either format are ambiguous, not last-write-wins.
        current_files, legacy_files = {}, {}
        for metadata in pr_description_files:
            filename = metadata["full_file_name"]
            rows = legacy_files if metadata.get("_legacy_filename") else current_files
            rows[filename] = None if filename in rows else metadata
        available_files = {**legacy_files, **current_files}
        # A scoped or destination-only inventory can hide a legacy collision.
        # Require complete diff details; never fall back to get_pr_file_paths().
        description_counts = Counter(row["full_file_name"].strip() for row in pr_description_files)
        full_paths = _legacy_metadata_pr_paths(git_provider) if legacy_files else set()
        diff_counts = Counter(path.strip() for path in full_paths)
        # Also reject a collision in the scoped diff (e.g. commit-review paths).
        scoped_counts = Counter(file.filename.strip() for file in diff_files)
        found_any_match = False
        for file in diff_files:
            filename = file.filename
            metadata = available_files.get(filename)
            if metadata is None:
                continue
            if metadata.get("_legacy_filename") and (
                filename not in full_paths
                or description_counts[filename.strip()] != 1
                or diff_counts[filename.strip()] != 1
                or scoped_counts[filename.strip()] != 1
            ):
                continue
            file.ai_file_summary = metadata
            found_any_match = True
        if not found_any_match:
            get_logger().info("No unambiguous AI metadata matched the current diff.")
    except Exception as e:
        get_logger().error(f"Failed to add AI metadata to diff files: {e}",
                           artifact={"traceback": traceback.format_exc()})


def add_ai_summary_top_patch(file, full_extended_patch):
    try:
        # below every instance of '## File: ...' in the patch, add the ai-summary metadata
        full_extended_patch_lines = full_extended_patch.split("\n")
        for i, line in enumerate(full_extended_patch_lines):
            if line.startswith(("## File:", "## file:")):
                # Metadata is prose, not an authoritative file or hunk boundary.
                summary = "\n".join(
                    "> " + line if line.startswith(("## File:", "## file:", "@@ ")) else line
                    for line in file.ai_file_summary["long_summary"].split("\n")
                )
                full_extended_patch_lines.insert(i + 1, f"### AI-generated changes summary:\n{summary}")
                full_extended_patch = "\n".join(full_extended_patch_lines)
                return full_extended_patch

        # if no '## File: ...' was found
        return full_extended_patch
    except Exception as e:
        get_logger().error(f"Failed to add AI summary to the top of the patch: {e}",
                           artifact={"traceback": traceback.format_exc()})
        return full_extended_patch
