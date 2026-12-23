"""Inline links must keep their targets without allowing mentions in visible text."""

import pytest

from pr_agent.algo.mentions import neutralize_github_mentions, neutralize_gitlab_mentions

ZWSP = "\u200b"


@pytest.mark.parametrize("neutralize", [neutralize_github_mentions, neutralize_gitlab_mentions])
@pytest.mark.parametrize(
    "destination",
    [
        "./packages/@scope/lib/README.md",
        "../packages/@scope/lib_(v2).md",
        "docs/@team/README.md",
        './docs/@scope/intro.md "Docs"',
        "<./my packages/@scope/lib.md>",
    ],
)
def test_relative_destination_is_not_a_mention(neutralize, destination):
    text = f"See [@author]({destination}) and ask @owner"
    expected = f"See [@{ZWSP}author]({destination}) and ask @{ZWSP}owner"
    assert neutralize(text) == expected
    assert neutralize(expected) == expected


@pytest.mark.parametrize("neutralize", [neutralize_github_mentions, neutralize_gitlab_mentions])
@pytest.mark.parametrize(
    "prefix",
    [
        "[docs](./@user",
        r"\[docs](./@user)",
        "](./@user)",
        "[docs](./@user not a title)",
        "[outer [inner](url)](./@user)",
    ],
)
def test_link_like_prose_still_neutralizes_mentions(neutralize, prefix):
    assert neutralize(prefix) == prefix.replace("@user", f"@{ZWSP}user")
