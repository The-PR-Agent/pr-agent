"""A suggestion whose code contains a ``` line is fenced with more backticks.

Every place that later finds that block again -- the diff fallbacks of the
Bitbucket, Bitbucket Server, Azure DevOps and GitHub providers, GitHub's
invalid-comment repair, Gerrit's description/code split, and the inline
comment dedup -- has to read the longer fence as one block too.
"""

import re

import pytest

from pr_agent.algo.inline_comment_dedup import extract_suggestion_code
from pr_agent.algo.utils import (
    get_diff_fence,
    get_suggestion_fence,
    iter_suggestion_blocks,
    replace_suggestion_blocks,
)
from pr_agent.git_providers.azuredevops_provider import AzureDevopsProvider
from pr_agent.git_providers.bitbucket_provider import BitbucketProvider
from pr_agent.git_providers.bitbucket_server_provider import BitbucketServerProvider
from pr_agent.git_providers.gerrit_provider import GerritProvider
from pr_agent.git_providers.github_provider import GithubProvider

EXISTING = "Run it."
IMPROVED = "Run it:\n\n```bash\nmake run\n```"
HEADER = "**Suggestion:** Show the command [enhancement, importance: 7]"
BODY = f"{HEADER}\n````suggestion\n{IMPROVED}\n````"
ORIGINAL = {"existing_code": EXISTING, "improved_code": IMPROVED}


@pytest.mark.parametrize(
    ("code", "fence"),
    [
        ("return new()", "```"),
        ("", "```"),
        ("use `x` here", "```"),
        ("```bash\nmake run\n```", "````"),
        ("````md\n```py\nx\n```\n````", "`````"),
        ("~~~\nx\n~~~", "```"),
    ],
)
def test_suggestion_fence_is_longer_than_any_backtick_run(code, fence):
    assert get_suggestion_fence(code) == fence


@pytest.mark.parametrize(
    ("patch", "fence"),
    [
        ("-old\n+new", "```"),
        ("+" + "`" * 20_000 + "\n-" + "~" * 20_000, "```"),
        (" ```\n+new", "~~~"),
        ("-old\r```\r+new", "~~~"),
        (" ```\n ~~~", "````"),
    ],
)
def test_diff_fence_uses_shortest_safe_delimiter(patch, fence):
    assert get_diff_fence(patch) == fence


@pytest.mark.parametrize(
    ("patch", "fence"),
    [
        ("-old\r```\x02\r+new", "~~~"),
        ("-old\r`\x03``\r+new", "~~~"),
        ("-old\r~~~\x03\r ```", "````"),
    ],
)
def test_diff_fence_accounts_for_python_markdown_control_characters(patch, fence):
    assert get_diff_fence(patch, python_markdown=True) == fence


@pytest.mark.parametrize("control", ["\x02", "\x03"])
def test_diff_fence_preserves_commonmark_short_fence(control):
    patch = " " + "`" * 64 + control + "\n " + "~" * 64 + "\n-old\n+new"
    assert get_diff_fence(patch) == "```"
    assert get_diff_fence(patch, python_markdown=True) == "`" * 65


def _assert_whole_block_replaced_by_diff(body):
    assert "suggestion" not in body
    assert body.startswith(HEADER)
    assert "```diff\n" in body
    assert "+```bash" in body and "+make run" in body
    # Nothing of the replaced block leaks out after the diff.
    assert body.rstrip().endswith("```")
    assert not body.rstrip().endswith("````")


@pytest.mark.parametrize("provider_cls", [BitbucketProvider, BitbucketServerProvider])
def test_bitbucket_diff_fallback_replaces_the_whole_block(provider_cls):
    provider = provider_cls.__new__(provider_cls)
    prepared = provider._prepare_code_suggestion({"body": BODY, "original_suggestion": ORIGINAL})
    _assert_whole_block_replaced_by_diff(prepared["body"])


def test_azure_diff_rendering_replaces_the_whole_block():
    _assert_whole_block_replaced_by_diff(AzureDevopsProvider._render_suggestion_as_diff(BODY, ORIGINAL))


def test_github_invalid_comment_repair_drops_the_whole_block():
    provider = GithubProvider.__new__(GithubProvider)
    comment = {"body": BODY + "\n\n<!-- marker -->", "path": "README.md", "line": 2, "start_line": 1}

    fixed = provider._try_fix_invalid_inline_comments([comment])

    assert fixed[0]["body"] == f"{HEADER}\n\n\n<!-- marker -->"


def test_gerrit_split_keeps_the_nested_fence_in_the_code():
    provider = GerritProvider.__new__(GerritProvider)

    description, code = provider.split_suggestion(BODY)

    assert code == IMPROVED + "\n"
    assert "make run" not in description


def test_dedup_reads_the_whole_suggestion_code():
    assert extract_suggestion_code(BODY) == IMPROVED


def test_three_backtick_blocks_are_read_as_before():
    body = f"{HEADER}\n```suggestion\nreturn new()\n```"
    assert extract_suggestion_code(body) == "return new()"
    description, code = GerritProvider.__new__(GerritProvider).split_suggestion(body)
    assert code == "return new()\n"


def test_gerrit_split_keeps_a_literal_suggestion_example_in_the_code():
    improved = "Example:\n\n```suggestion\nnew()\n```\n\nEnd."
    body = f"{HEADER}\n````suggestion\n{improved}\n````"

    description, code = GerritProvider.__new__(GerritProvider).split_suggestion(body)

    assert code == improved + "\n"


_LAZY_SUGGESTION_RE = re.compile(r"(?<!`)(`{3,})suggestion.*?\1", re.DOTALL)

_BODIES = [
    f"{HEADER}\n```suggestion\nreturn new()\n```",
    f"{HEADER}\n````suggestion\n{IMPROVED}\n````",
    f"{HEADER}\n```suggestion\nfirst\n```\ntext\n```suggestion\nsecond\n```",
    f"{HEADER}\n```suggestion\nunclosed\n",
    f"{HEADER}\n````suggestion\nunclosed four\n```suggestion\nclosed three\n```",
    "```suggestion```",
    "no fence here",
]


@pytest.mark.parametrize("body", _BODIES)
def test_replace_suggestion_blocks_matches_the_lazy_regex(body):
    expected = _LAZY_SUGGESTION_RE.sub(lambda _: "\n\nREPLACED", body)

    assert replace_suggestion_blocks(body, "\n\nREPLACED") == expected


def test_iter_suggestion_blocks_returns_the_code_between_the_fences():
    body = f"{HEADER}\n````suggestion\n{IMPROVED}\n````"
    blocks = list(iter_suggestion_blocks(body))

    assert len(blocks) == 1
    start, end, code = blocks[0]
    assert body[start:end] == f"````suggestion\n{IMPROVED}\n````"
    assert code == IMPROVED + "\n"


def test_iter_suggestion_blocks_yields_no_code_for_a_single_line_block():
    assert list(iter_suggestion_blocks("```suggestion```")) == [(0, 16, None)]


def test_many_unclosed_openers_do_not_rescan_the_body():
    n = 400
    body = "".join("`" * (n - i) + "suggestion\n" for i in range(n - 2))

    assert list(iter_suggestion_blocks(body)) == []
    assert replace_suggestion_blocks(body, "REPLACED") == body
