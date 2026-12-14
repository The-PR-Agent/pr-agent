"""Contract for the request session header retained after the handler migration."""

import re

import pytest

from pr_agent.algo.ai_handlers.request_attribution import (
    PROCESS_SESSION_ID,
    SESSION_HEADER,
    attach_session_header,
    request_session_id,
)
from pr_agent.log import get_logger


@pytest.mark.parametrize(("url", "expected"), (
    ("https://github.com/owner/repo/pull/123", "pr-agent-github-com-owner-repo-pull-123-b065a0b1d1c7b721"),
    ("https://gitlab.example.com/group/project/-/merge_requests/171?foo=bar",
     "pr-agent-gitlab-example-com-group-project-merge_requests-171-4534b7cf8d89d676"),
))
def test_session_id_remains_stable_across_commands(url, expected):
    for command in ("ask", "review"):
        with get_logger().contextualize(command=command, pr_url=url):
            assert request_session_id() == expected


@pytest.mark.parametrize(("left", "right"), (
    ("owner/repo.name", "owner/repo-name"),
    ("owner/" + "a" * 200 + "1", "owner/" + "a" * 200 + "2"),
))
def test_punctuation_and_truncation_do_not_collapse_session_ids(left, right):
    ids = []
    for path in (left, right):
        with get_logger().contextualize(pr_url=f"https://github.com/{path}/pull/1"):
            ids.append(request_session_id())
    assert len(set(ids)) == 2
    assert all(re.fullmatch(r"[a-z0-9_-]{1,128}", session_id) for session_id in ids)


def test_session_header_prefers_explicit_value_and_uses_process_fallback():
    headers = {"X-LiteLLM-Session-ID": "captured", "X-Owned": "fixture"}
    assert attach_session_header(headers) == ("captured", headers)
    assert attach_session_header(None) == (PROCESS_SESSION_ID, {SESSION_HEADER: PROCESS_SESSION_ID})
