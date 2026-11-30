"""Remove content that a reader of a pull request cannot see but the model can.

A leaf module on purpose: pure text handling with no PR-Agent imports besides the logger.

``strip_hidden`` is applied to the prompt copy of the title, description and commit messages, never to the
pull request object itself. Three deliberate trade-offs:

- An HTML comment ends at the first ``-->`` and an unclosed one runs to the end of the text. Removing too much
  is safer than leaving a payload that a renderer hides. The same goes for processing instructions, CDATA and
  declarations, which HTML treats as comments.
- A collapsed ``<details>`` block is dropped whole. Only a tag that is exactly ``<details open>`` (or
  ``open=""`` or ``open="open"``) is kept: any other attribute makes the block collapsed, because deciding what
  a renderer does with odd attributes is a parser differential an attacker can exploit.
- A zero-width joiner or variation selector 16 survives only where it joins emoji. Tag characters never do, so
  the England, Scotland and Wales flags degrade to a plain black flag.

Hidden markup is masked with a placeholder character before ``<details>`` tags are read. A renderer drops a
comment before it looks at tags, so a comment that hides a closing tag or splits an ``open`` attribute must not
be able to change what the block pass sees. The placeholder is a code point that does not occur in the text, so
text with nothing hidden always comes back identical.

A ``<details>`` or ``</details>`` inside the quoted attribute of another well-formed tag is text, not a tag. A
malformed tag is not skipped, so renderers that read it differently are a gap this does not close.
"""

from __future__ import annotations

import re
import unicodedata

from pr_agent.log import get_logger

_HIDDEN_MARKUP = re.compile(
    r"<!--.*?(?:-->|\Z)|<\?.*?(?:\?>|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<![A-Za-z].*?(?:>|\Z)",
    re.DOTALL,
)
_DETAILS_TAG = re.compile(r"<(/?)details(?=[\s/>])", re.IGNORECASE)
_TAG_NAME = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9-]*)")
_TAG_ATTRIBUTE = re.compile(r"\s+[A-Za-z_:][A-Za-z0-9_.:-]*")
_TAG_VALUE = re.compile(r"\s*=\s*(?:[^\s\x22\x27=<>`]+|\x27[^\x27]*\x27|\x22[^\x22]*\x22)")
_TAG_END = re.compile(r"\s*/?>")
_OPEN_ONLY = re.compile(r"\s+open(?:\s*=\s*(?:\"\"|''|\"open\"|'open'))?\s*/?", re.IGNORECASE)
_INVISIBLE_RANGES = (
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x0600, 0x0605),
    (0x061C, 0x061C),
    (0x06DD, 0x06DD),
    (0x070F, 0x070F),
    (0x0890, 0x0891),
    (0x08E2, 0x08E2),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200C),
    (0x200E, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0E),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE007F),
    (0xE0100, 0xE01EF),
)
_INVISIBLE = re.compile("[" + "".join(f"{chr(lo)}-{chr(hi)}" for lo, hi in _INVISIBLE_RANGES) + "]")

_ZWJ = "\u200d"
_VS16 = "\ufe0f"
_KEYCAP = "\u20e3"
_KEYCAP_BASE = frozenset("0123456789#*")
_FIRST_PLACEHOLDER = 0xE000


def _is_pictograph(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch) in ("So", "Sk")


def _keeps_joiner(ch: str, prev: str, nxt: str) -> bool:
    if ch == _ZWJ:
        return (_is_pictograph(prev) or prev == _VS16) and _is_pictograph(nxt)
    return _is_pictograph(prev) or (prev in _KEYCAP_BASE and nxt == _KEYCAP)


def _drop_stray_joiners(text: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(text):
        if ch in (_ZWJ, _VS16):
            prev = out[-1] if out else ""
            if not _keeps_joiner(ch, prev, text[i + 1 : i + 2]):
                continue
        out.append(ch)
    return "".join(out)


def _unused_char(text: str) -> str:
    """Return the first private-use code point that does not occur in ``text``."""
    used = set(text)
    code_point = _FIRST_PLACEHOLDER
    while chr(code_point) in used:
        code_point += 1
    return chr(code_point)


def _mask_hidden_markup(text: str) -> tuple[str, int, str]:
    """Replace every comment-like span with one placeholder; return the text, the count and the placeholder."""
    if not _HIDDEN_MARKUP.search(text):
        return text, 0, ""
    placeholder = _unused_char(text)
    masked, count = _HIDDEN_MARKUP.subn(lambda _match: placeholder, text)
    return masked, count, placeholder


def _is_open(attributes: str) -> bool:
    return bool(_OPEN_ONLY.fullmatch(attributes))


def _other_tags(text: str):
    """Yield the span of each well-formed tag that is not a details tag, as CommonMark reads a tag."""
    pos = 0
    while found := _TAG_NAME.search(text, pos):
        end = found.end()
        while attribute := _TAG_ATTRIBUTE.match(text, end):
            end = attribute.end()
            if value := _TAG_VALUE.match(text, end):
                end = value.end()
        close = _TAG_END.match(text, end)
        if close and found.group(2).lower() != "details":
            yield found.start(), close.end()
            pos = close.end()
        else:
            pos = found.start() + 1


def _details_tags(text: str):
    others = _other_tags(text)
    other = next(others, None)
    pos = 0
    while found := _DETAILS_TAG.search(text, pos):
        while other and other[1] <= found.start():
            other = next(others, None)
        if other and other[0] < found.start():
            pos = other[1]
            continue
        end = text.find(">", found.end())
        if end == -1:
            return
        yield found.start(), end + 1, bool(found.group(1)), text[found.end() : end]
        pos = end + 1


def _drop_collapsed_details(text: str) -> tuple[str, int]:
    kept: list[str] = []
    pos = 0
    start = None
    depth = 0
    removed = 0
    for begin, end, closing, attributes in _details_tags(text):
        if start is None:
            if not closing and not _is_open(attributes):
                start, depth = begin, 1
            continue
        depth += -1 if closing else 1
        if depth == 0:
            kept.append(text[pos:start])
            pos = end
            start = None
            removed += 1
    if start is not None:
        kept.append(text[pos:start])
        pos = len(text)
        removed += 1
    kept.append(text[pos:])
    return "".join(kept), removed


def strip_hidden(text):
    """Return ``(clean_text, counts)`` with hidden content removed.

    ``counts`` holds how many invisible characters, hidden HTML markup (``html_comment``) and collapsed
    ``<details>`` blocks were removed, and never their content. Text with nothing hidden comes back identical.
    Anything that is not a string is returned as it is, with empty counts.
    """
    if not isinstance(text, str) or not text:
        return text, {}
    cleaned = _INVISIBLE.sub("", text)
    if _ZWJ in cleaned or _VS16 in cleaned:
        cleaned = _drop_stray_joiners(cleaned)
    invisible = len(text) - len(cleaned)
    cleaned, comments, placeholder = _mask_hidden_markup(cleaned)
    cleaned, details = _drop_collapsed_details(cleaned)
    if placeholder:
        cleaned = cleaned.replace(placeholder, "")
    return cleaned, {"invisible": invisible, "html_comment": comments, "details": details}


def clean_prompt_text(text, field: str):
    """Strip hidden content from a value that is about to be put in a prompt.

    Never raises: if stripping fails the original value is returned, so a failure here cannot stop a run.
    Only counts are logged, never the removed text.
    """
    try:
        cleaned, counts = strip_hidden(text)
    except Exception as e:
        get_logger().warning(
            f"Could not strip hidden content from the PR {field}, using it as it is: {type(e).__name__}"
        )
        return text
    found = ", ".join(f"{name}={count}" for name, count in counts.items() if count)
    if found:
        get_logger().info(f"Stripped hidden content from the PR {field} ({found})")
    return cleaned
