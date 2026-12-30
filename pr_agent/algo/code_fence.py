"""Helpers for stripping a Markdown code fence that wraps a whole model answer.

Kept in its own module so the commands that need it (the changelog and the
description paths) do not import each other.
"""

import re
from collections.abc import Iterator

# Fence lines: 3+ backticks, optionally indented. Four-backtick fences are
# standard Markdown for embedding ``` inside a block.
_OPEN_FENCE_RE = re.compile(r"^(?P<fence>`{3,}|~{3,})")
_CLOSING_FENCE_RE = re.compile(r"^(?P<fence>`{3,}|~{3,})$")
_LIST_FENCE_RE = re.compile(r"^ {0,3}(?:[-+*]|([0-9]{1,9})([.)])) {1,4}(?=`{3,}|~{3,})")
_LIST_ITEM_RE = re.compile(r"^(?:([-+*])|([0-9]{1,9})([.)]))(?: {1,4}|$)")
_ATX_HEADING_RE = re.compile(r"^(?:> *)*#{1,6}(?:[ \t]|$)")
_BLOCK_DIVIDER_RE = re.compile(r"^(?:(?:\* *){3,}|(?:- *){3,}|(?:_ *){3,})$")
_SETEXT_DIVIDER_RE = re.compile(r"^(?:=+|-+)$")


def strip_wrapping_code_fence(text: str) -> str:
    """Remove a fence that wraps the whole answer, leaving the content untouched.

    `str.strip("`")` would remove characters rather than the fence, so an entry ending in an
    inline code span (`` - Handle `None` in `parse()` ``) loses its closing backtick and the
    corrupted line is committed to CHANGELOG.md.

    The function is idempotent, because the answer is stripped once when the model replies and
    again before the changelog is built. Whether a trailing fence is a wrapper or the closer of a
    code block the entry ends with comes down to whether the rest of the text is balanced: a
    leftover fence either unterminates the block, or leaves a wrapper behind that then swallows
    the rest of CHANGELOG.md when the file is committed.

    Both backtick and tilde fences are supported, and a closing fence must use the opening
    character and be at least as long as it (CommonMark), so a shorter line inside a longer
    wrapper stays content.
    """
    # The closing fence can only be the last line and the opening fence only the first,
    # so the cost is linear in the input size.
    lines = text.split("\n")

    first = lines[0].strip() if lines else ""
    open_match = _OPEN_FENCE_RE.match(first) if first else None
    if open_match and len(lines) >= 2:
        opening_fence = open_match.group("fence")
        body_lines = lines[1:]
        had_open = True
    else:
        opening_fence = ""
        body_lines = lines
        had_open = False

    if not body_lines:
        return text
    last = body_lines[-1]
    # A bare fence only: a trailing line such as "```python" is content, not a
    # wrapper closer, and dropping it would lose the last line of the entry.
    close_match = _CLOSING_FENCE_RE.match(last.strip()) if last.strip() else None
    # No closing fence means no wrapper at all.
    if not close_match:
        return text
    closing_fence = close_match.group("fence")
    if had_open and (closing_fence[0] != opening_fence[0]
                     or len(closing_fence) < len(opening_fence)):
        return text
    fence_char = opening_fence[0] if had_open else closing_fence[0]

    body = "\n".join(body_lines[:-1])
    # With an opening fence consumed, the trailing fence closes the wrapper. Without one it
    # closes it only when the body has no unterminated block of the same character; otherwise
    # it closes that inner block and the whole text is kept verbatim.
    if had_open or not has_unterminated_fence(body, fence_char):
        return body
    return text


def has_unterminated_fence(body: str, fence_char: str | None = None) -> bool:
    return unterminated_fence_start(body, fence_char) is not None


def unterminated_fence_start(body: str, fence_char: str | None = None) -> int | None:
    opening_offset = None
    for _, _, fence_start in _iter_fence_states(body, fence_char):
        opening_offset = fence_start
    return opening_offset


def iter_lines_outside_fences(body: str) -> Iterator[tuple[int, str]]:
    """Yield line offsets and contents for a single pass over visible Markdown."""
    for offset, line, opening_offset in _iter_fence_states(body):
        if opening_offset is None:
            yield offset, line


def _iter_fence_states(body: str, fence_char: str | None = None) -> Iterator[tuple[int, str, int | None]]:
    """Track the opening offset after each line, including list-contained fences."""
    active = ""
    list_indent = 0
    opening_offset = None
    in_paragraph = False
    ordered_delimiter = None
    item_indent = 0
    in_comment = False
    comment_item_indent = 0
    offset = 0
    for line in body.split("\n"):
        line_start = offset
        offset += len(line) + 1
        opening_list_indent = 0
        opening_ordered_delimiter = None
        content = line
        content_indent = 0
        if fence_char is None:
            content = content.expandtabs(4)
            if list_indent and content[:list_indent] != " " * list_indent and content.strip():
                active = ""
                opening_offset = None
                list_indent = 0
            content_indent = len(content) - len(content.lstrip(" "))
            if in_comment:
                if content_indent >= comment_item_indent or not content.strip():
                    in_comment = "-->" not in content
                    continue
                in_comment = False
            if not in_paragraph and content_indent < item_indent and content.strip():
                ordered_delimiter = None
                item_indent = 0
            if not active and (list_marker := _LIST_FENCE_RE.match(content)):
                ordinal = list_marker[1]
                # A numbered list may interrupt a paragraph only when it starts at 1.
                if not in_paragraph or ordinal is None or int(ordinal) == 1 or list_marker[2] == ordered_delimiter:
                    opening_list_indent = list_marker.end()
                    opening_ordered_delimiter = list_marker[2]
            content = content[list_indent or opening_list_indent:]
            stripped = content.lstrip(" ")
            if len(content) - len(stripped) > 3:
                yield line_start, line, opening_offset
                continue
            stripped = stripped.rstrip(" \t\r")
            if not active and stripped.startswith("<!--"):
                in_paragraph = False
                in_comment = "-->" not in stripped[4:]
                comment_item_indent = item_indent if content_indent >= item_indent else 0
                yield line_start, line, opening_offset
                continue
        else:
            stripped = content.strip()
        previous_paragraph = in_paragraph
        in_paragraph = False
        if active:
            if match := _CLOSING_FENCE_RE.match(stripped):
                candidate = match.group("fence")
                if candidate[0] == active[0] and len(candidate) >= len(active):
                    active = ""
                    opening_offset = None
                    list_indent = 0
        elif match := _OPEN_FENCE_RE.match(stripped):
            opening = match.group("fence")
            if (fence_char == opening[0]
                    or (fence_char is None and (opening[0] != "`" or "`" not in stripped[len(opening):]))):
                active = opening
                opening_offset = line_start
                list_indent = opening_list_indent
                ordered_delimiter = opening_ordered_delimiter
                item_indent = opening_list_indent
        elif fence_char is None:
            item = _LIST_ITEM_RE.match(stripped)
            thematic_break = _BLOCK_DIVIDER_RE.fullmatch(stripped)
            if item and not thematic_break and (not previous_paragraph
                         or (item[3] is not None and item[3] == ordered_delimiter)
                         or ((item[1] or int(item[2]) == 1) and stripped[item.end():])):
                ordered_delimiter = item[3]
                item_indent = content_indent + item.end()
                in_paragraph = bool(stripped[item.end():])
            else:
                in_paragraph = bool(stripped) and not (
                    _ATX_HEADING_RE.match(stripped) or thematic_break
                    or (previous_paragraph and _SETEXT_DIVIDER_RE.fullmatch(stripped))
                )
                if stripped and not in_paragraph and content_indent < item_indent:
                    ordered_delimiter = None
                    item_indent = 0
        yield line_start, line, opening_offset
