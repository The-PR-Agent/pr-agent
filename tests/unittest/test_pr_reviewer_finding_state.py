import inspect
import json
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from giteapy.rest import ApiException
from jinja2 import Environment

from pr_agent.algo.comment_identity import (
    PRReviewHeader,
    PRReviewIdentity,
    add_pr_review_identity,
    comment_matches_identity,
    get_pr_review_comment_identifiers,
)
from pr_agent.algo.review_finding_state import (
    _render_resolved_section,
    normalize_finding,
    parse_review_state,
    reconcile_review_findings,
    render_previous_findings,
    serialize_review_state,
)
from pr_agent.algo.run_details import command_failed
from pr_agent.algo.token_budget import FallbackEligibleError
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.azuredevops_provider import AzureDevopsProvider
from pr_agent.git_providers.bitbucket_provider import BitbucketProvider
from pr_agent.git_providers.bitbucket_server_provider import BitbucketServerProvider
from pr_agent.git_providers.codecommit_provider import CodeCommitProvider
from pr_agent.git_providers.git_provider import GitProvider
from pr_agent.git_providers.gitea_provider import GiteaProvider
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider
from pr_agent.git_providers.local_git_provider import LocalGitProvider


def _reviewer(provider):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example.test/pull/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.prediction = "review: {}"
    reviewer.set_review_labels = MagicMock()
    reviewer._review_state_block_reason = None
    provider.supports_review_finding_state.return_value = True
    provider.is_comment_authored_by_pr_agent.return_value = True
    provider.get_issue_comments_newest_first.side_effect = (
        lambda: list(reversed(provider.get_issue_comments()))
    )
    return reviewer


def _finding(body="The lock is never released."):
    return {"body": body, "path": "app.py", "line_start": 2, "line_end": 2}


def _settings(monkeypatch):
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_finding_state", True)
    monkeypatch.setitem(settings.pr_reviewer, "inline_key_issues", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", False)
    return settings


def test_normalize_finding_preserves_markdown_while_fingerprint_ignores_rewrapping():
    body = "The loop never ends:\n```text\nwhile attempts < 3:\n    attempts += 1\n```"
    rewrapped = "The loop never ends: ```text while attempts < 3: attempts += 1 ```"

    normalized = normalize_finding(_finding(body))
    rewrapped_normalized = normalize_finding(_finding(rewrapped))

    assert normalized["body"] == body
    assert normalized["finding_id"] == rewrapped_normalized["finding_id"]


def test_resolved_section_preserves_finding_markdown_structure():
    issue = {
        "relevant_file": "src/app.py",
        "issue_header": "Possible Bug",
        "issue_content": "The loop never ends:\n```suggestion\nwhile attempts < 3:\n    attempts += 1\n```",
        "start_line": 3,
        "end_line": 4,
    }
    finding = PRReviewer._review_finding_from_issue(issue)
    active = reconcile_review_findings(
        None,
        [finding],
        allow_resolution=False,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    resolved = reconcile_review_findings(
        active,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    ).state

    rendered = _render_resolved_section(resolved)

    assert (
        "### `src/app.py:3-4`\n\n"
        "**Possible Issue**\n\n"
        "The loop never ends:\n"
        "```text\n"
        "while attempts < 3:\n"
        "    attempts += 1\n"
        "```"
    ) in rendered


@pytest.mark.parametrize("end_line", [None, "", " ", "None", 0])
def test_review_finding_keeps_start_line_when_end_line_is_missing(end_line):
    issue = {
        "relevant_file": "src/app.py",
        "issue_header": "Possible Bug",
        "issue_content": "body",
        "start_line": 5,
        "end_line": end_line,
    }
    finding = PRReviewer._review_finding_from_issue(issue)
    assert finding.line_start == 5
    assert finding.line_end == 5


def test_build_key_issue_comment_keeps_start_line_when_end_line_is_null():
    issue = {
        "relevant_file": "src/app.py",
        "issue_header": "Possible Bug",
        "issue_content": "body",
        "start_line": 5,
        "end_line": None,
    }
    diff_files = {"src/app.py": SimpleNamespace(filename="src/app.py", head_file="a\nb\nc\nd\ne\nf\n")}
    reviewer = PRReviewer.__new__(PRReviewer)

    comment = reviewer._build_key_issue_comment(
        PRReviewer._review_finding_from_issue(issue), diff_files
    )

    assert comment is not None
    assert comment["relevant_lines_start"] == 5
    assert comment["relevant_lines_end"] == 5


def test_review_finding_state_is_disabled_without_a_provider(monkeypatch):
    _settings(monkeypatch)
    reviewer = PRReviewer.__new__(PRReviewer)

    assert reviewer._review_finding_state_enabled() is False


def test_prepare_review_reconciles_previous_state_and_renders_resolved_section(monkeypatch):
    settings = _settings(monkeypatch)
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    old_body = (
        f"{PRReviewHeader.REGULAR.value} 🔍\n\nold review\n\n"
        f"{serialize_review_state(previous)}"
    )
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = [SimpleNamespace(body=old_body)]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"key_issues_to_review": []}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="No major issues detected"),
    ):
        review = reviewer._prepare_pr_review()

    assert "<summary>✅ Resolved findings</summary>" in review
    assert "The lock is never released." in review
    assert reviewer._review_state_result.resolved_ids == (previous["findings"][0]["finding_id"],)
    assert reviewer._review_state_result.state["last_run"]["complete"] is True
    assert settings.pr_reviewer.persistent_finding_state is True


def test_prepare_review_same_head_absence_preserves_active_finding(monkeypatch):
    _settings(monkeypatch)
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    old_body = (
        f"{PRReviewHeader.REGULAR.value} 🔍\n\nold review\n\n"
        f"{serialize_review_state(previous)}"
    )
    provider = MagicMock()
    provider.last_commit_id = "head-1"
    provider.get_issue_comments.return_value = [SimpleNamespace(body=old_body)]
    provider.is_supported.side_effect = (
        lambda capability: capability == "get_issue_comments"
    )
    reviewer = _reviewer(provider)

    reviewer._prepare_review_finding_state(
        {"review": {"key_issues_to_review": []}}
    )

    finding = reviewer._review_state_result.state["findings"][0]
    assert finding["state"] == "ACTIVE"
    assert reviewer._review_state_result.resolved_ids == ()
    assert "resolved_at" not in finding
    assert "resolved_head_sha" not in finding


async def test_prepare_review_pushes_final_markdown_with_lifecycle_state(monkeypatch):
    _settings(monkeypatch)
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=f"{header}\n\nold review\n\n{serialize_review_state(previous)}")
    ]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"key_issues_to_review": []}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="No major issues detected"),
        patch("pr_agent.commands.pr_reviewer.push_outputs_async") as push_outputs,
    ):
        review = reviewer._prepare_pr_review()
        await reviewer._deliver_sink_output()

    assert "<summary>✅ Resolved findings</summary>" in review
    push_outputs.assert_called_once()
    assert push_outputs.call_args.kwargs["markdown"] == review
    assert "<summary>✅ Resolved findings</summary>" in push_outputs.call_args.kwargs["markdown"]


def test_load_review_finding_state_uses_latest_matching_comment():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    latest = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        timestamp="2026-01-01T00:01:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    old_body = f"{header}\n\nold review\n\n{serialize_review_state(previous)}"
    new_body = f"{header}\n\nnew review\n\n{serialize_review_state(latest)}"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=old_body),
        SimpleNamespace(body=new_body),
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()
    assert parsed.valid is True
    assert parsed.state == latest


def test_load_review_finding_state_accepts_dict_comment():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        {"body": f"{header}\n\nreview\n\n{serialize_review_state(previous)}"}
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == previous



def _state_body(state, heading, identity=None):
    body = f"{heading}\n\nreview\n\n{serialize_review_state(state)}"
    return add_pr_review_identity(body, identity) if identity else body


def test_load_review_finding_state_accepts_default_heading_with_full_identity():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    heading = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=_state_body(previous, heading, PRReviewIdentity.REGULAR.value))
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == previous


def test_load_review_finding_state_accepts_custom_heading_with_full_identity(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "review_heading", "Team Review")
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=_state_body(
                previous,
                "## Team Review 🔍",
                PRReviewIdentity.REGULAR.value,
            )
        )
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == previous


def test_full_identity_state_beats_legacy_visible_heading():
    old_state = reconcile_review_findings(
        None,
        [_finding("legacy")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    new_state = reconcile_review_findings(
        None,
        [_finding("marked")],
        allow_resolution=True,
        timestamp="2026-01-01T00:01:00Z",
    ).state
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=_state_body(
                old_state,
                f"{PRReviewHeader.REGULAR.value} 🔍",
            )
        ),
        SimpleNamespace(
            body=_state_body(
                new_state,
                "## Team Review 🔍",
                PRReviewIdentity.REGULAR.value,
            )
        ),
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == new_state


def test_load_review_finding_state_does_not_adopt_incremental_identity():
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=_state_body(
                state,
                "## Incremental Team Review 🔍",
                PRReviewIdentity.INCREMENTAL.value,
            )
        )
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.present is False
    assert parsed.state is None


def test_load_review_finding_state_accepts_legacy_default_heading_without_identity():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=_state_body(previous, f"{PRReviewHeader.REGULAR.value} 🔍")
        )
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == previous


def test_load_review_finding_state_falls_back_to_older_valid_marker():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} " + chr(0x1F50D)
    old_body = f"{header}\n\nold review\n\n{serialize_review_state(previous)}"
    malformed_body = (
        f"{header}\n\nlatest review\n\n"
        "<!-- pr-agent-review-state:v1\nnot-json\n-->"
    )
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=old_body),
        SimpleNamespace(body=malformed_body),
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == previous
    assert getattr(reviewer, "_review_state_blocked", False) is False


def test_load_review_finding_state_returns_none_when_all_markers_are_invalid():
    header = f"{PRReviewHeader.REGULAR.value} " + chr(0x1F50D)
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=f"{header}\n\nold\n\n"
            "<!-- pr-agent-review-state:v1\nnot-json\n-->"
        ),
        SimpleNamespace(
            body=f"{header}\n\nlatest\n\n"
            "<!-- pr-agent-review-state:v2\n{}\n-->"
        ),
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed is None
    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "invalid_marker"


def test_load_review_finding_state_skips_newer_comment_without_marker():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} " + chr(0x1F50D)
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=f"{header}\n\nreview\n\n{serialize_review_state(previous)}"
        ),
        SimpleNamespace(body="A regular review comment without state"),
    ]
    reviewer = _reviewer(provider)

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == previous


def test_malformed_marker_self_heals_with_valid_marker(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 3)
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    comment = SimpleNamespace(
        body=f"{header}\n\nold review\n\n<!-- pr-agent-review-state:v1\nbad\n-->"
    )
    provider = MagicMock()
    provider.get_issue_comments.return_value = [comment]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    provider.max_comment_chars = 2000
    provider.get_latest_commit_url.return_value = "commit-url"
    provider.get_comment_url.return_value = "comment-url"

    def edit_comment(comment_obj, body):
        comment_obj.body = body

    provider.edit_comment.side_effect = edit_comment
    reviewer = _reviewer(provider)
    reviewer._review_finding_state_enabled = MagicMock(return_value=True)
    issue = {
        "relevant_file": "app.py",
        "issue_content": "current issue",
        "start_line": 2,
        "end_line": 2,
    }

    with (
        patch(
            "pr_agent.commands.pr_reviewer.load_yaml",
            return_value={"review": {"key_issues_to_review": [issue]}},
        ),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch(
            "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
            return_value=f"{header}\n\nclean review",
        ),
    ):
        review = reviewer._prepare_pr_review()

    result = GitProvider.publish_persistent_comment_full(
        provider,
        review,
        initial_header=header,
        update_header=True,
        final_update_message=False,
        fallback_on_error=False,
    )

    assert result is comment
    assert "clean review" in comment.body
    assert comment.body.count("<!-- pr-agent-review-state:") == 1
    parsed = parse_review_state(comment.body)
    assert parsed.valid is True
    assert parsed.state == reviewer._review_state_result.state
    provider.publish_comment.assert_not_called()


def test_prepare_and_persisted_state_round_trip_preserves_marker_and_history(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 3)
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    previous = reconcile_review_findings(
        None,
        [
            {"body": "a-body", "path": "a.py", "line_start": 2, "line_end": 2},
            {"body": "b-body", "path": "b.py", "line_start": 3, "line_end": 3},
        ],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    comment = SimpleNamespace(
        body=f"{header}\n\nold review\n\n{serialize_review_state(previous)}"
    )
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = [comment]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    provider.max_comment_chars = 1600
    provider.get_latest_commit_url.return_value = "commit-url"
    provider.get_comment_url.return_value = "comment-url"

    def edit_comment(comment_obj, body):
        comment_obj.body = GitProvider.limit_output_characters(
            provider, body, provider.max_comment_chars
        )

    provider.edit_comment.side_effect = edit_comment
    reviewer = _reviewer(provider)
    reviewer._review_finding_state_enabled = MagicMock(return_value=True)
    issue = {
        "relevant_file": "a.py",
        "issue_content": "a-body",
        "start_line": 2,
        "end_line": 2,
    }

    with (
        patch(
            "pr_agent.commands.pr_reviewer.load_yaml",
            return_value={"review": {"key_issues_to_review": [issue]}},
        ),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch(
            "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
            return_value=f"{header}\n\n" + ("long human review " * 1000),
        ),
    ):
        review = reviewer._prepare_pr_review()

    result = GitProvider.publish_persistent_comment_full(
        provider,
        review,
        initial_header=header,
        update_header=True,
        final_update_message=False,
        fallback_on_error=False,
    )

    assert result is comment
    assert len(comment.body) <= provider.max_comment_chars
    assert comment.body.count("<!-- pr-agent-review-state:") == 1
    parsed = parse_review_state(comment.body)
    assert parsed.valid is True
    states = {finding["body"]: finding["state"] for finding in parsed.state["findings"]}
    assert states == {"a-body": "ACTIVE", "b-body": "RESOLVED"}
    assert "long human review" in comment.body
    provider.publish_comment.assert_not_called()


@pytest.mark.parametrize(
    ("incremental", "remaining_files", "prediction"),
    [
        pytest.param(True, [], "prediction", id="incremental"),
        pytest.param(False, ["large.py"], "prediction", id="token-excluded"),
        pytest.param(False, [], "", id="prediction-failed"),
    ],
)
def test_missing_findings_resolve_only_after_complete_successful_review(
    monkeypatch, incremental, remaining_files, prediction
):
    _settings(monkeypatch)
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=f"{header}\n\nold review\n\n{serialize_review_state(previous)}")
    ]
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)
    reviewer.incremental.is_incremental = incremental
    reviewer.remaining_files_list = remaining_files
    reviewer.prediction = prediction
    # Exercise the reconciliation guard directly even though incremental stateful
    # publishing is disabled by the feature gate.
    reviewer._review_finding_state_enabled = MagicMock(return_value=True)

    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})

    assert reviewer._review_state_result is not None
    finding = reviewer._review_state_result.state["findings"][0]
    assert finding["state"] == "ACTIVE"
    assert reviewer._review_state_result.state["last_run"]["complete"] is False


def test_finding_limit_prevents_resolution_of_missing_active_findings(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 3)
    previous_findings = [
        {"body": f"previous {label}", "path": f"{label}.py", "line_start": 2, "line_end": 2}
        for label in ("a", "b", "c")
    ]
    current_findings = [
        {"relevant_file": f"{label}.py", "issue_content": f"current {label}"}
        for label in ("d", "e", "f")
    ]
    previous = reconcile_review_findings(
        None,
        previous_findings,
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=f"{header}\n\nold review\n\n{serialize_review_state(previous)}")
    ]
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)
    reviewer._review_finding_state_enabled = MagicMock(return_value=True)

    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": current_findings}})

    states = {finding["path"]: finding["state"] for finding in reviewer._review_state_result.state["findings"]}
    assert states == {
        "a.py": "ACTIVE",
        "b.py": "ACTIVE",
        "c.py": "ACTIVE",
        "d.py": "ACTIVE",
        "e.py": "ACTIVE",
        "f.py": "ACTIVE",
    }
    assert reviewer._review_state_result.resolved_ids == ()
    assert reviewer._review_state_result.state["last_run"]["complete"] is False


def _chunk_issue(chunk, n):
    return {"relevant_file": f"{chunk}_{n}.py", "issue_header": "bug", "issue_content": f"problem {chunk}_{n}"}


def _chunked_reviewer_with_state(monkeypatch, chunk_sizes, previous=()):
    """A reviewer holding the merged result of chunks that reported `chunk_sizes` findings each.

    `previous` lists `(chunk, n, state)` entries for the findings already in the persisted state;
    `old.py` is always there as an ACTIVE finding that no chunk reports again.
    """
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 3)
    issues = [{"relevant_file": "old.py", "issue_header": "bug", "issue_content": "previous"}]
    issues += [_chunk_issue(chunk, n) for chunk, n, _ in previous]
    state = reconcile_review_findings(
        None,
        [PRReviewer._review_finding_from_issue(issue) for issue in issues],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    by_body = {finding["body"]: finding for finding in state["findings"]}
    for chunk, n, finding_state in previous:
        by_body[f"**bug**\n\nproblem {chunk}_{n}"]["state"] = finding_state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=f"{header}\n\nold review\n\n{serialize_review_state(state)}")
    ]
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)
    reviewer._review_finding_state_enabled = MagicMock(return_value=True)
    reviewer._chunked_results = {
        index: ("raw", {"review": {"key_issues_to_review": [_chunk_issue(index, n) for n in range(size)]}}, "model")
        for index, size in enumerate(chunk_sizes)
    }
    reviewer._chunked_patches_diff_list = list(reviewer._chunked_results)
    reviewer._chunked_remaining_files_list = []
    reviewer._chunked_partial_files_list = []
    reviewer._chunked_primary_model = "model"
    assert reviewer._merge_cached_review_chunks()
    reviewer._prepare_review_finding_state(reviewer.prediction_data)
    return reviewer


def _state_of(reviewer):
    """Map each finding in the new state, by its issue text, to its state."""
    return {finding["body"].rsplit("\n\n", 1)[-1]: finding["state"]
            for finding in reviewer._review_state_result.state["findings"]}


def test_chunked_review_that_reaches_the_limit_without_a_cut_resolves_fixed_findings(monkeypatch):
    reviewer = _chunked_reviewer_with_state(monkeypatch, (2, 1))

    assert len(reviewer.prediction_data["review"]["key_issues_to_review"]) == 3
    assert reviewer._review_state_result.resolved_ids != ()
    assert reviewer._review_state_result.state["last_run"]["complete"] is True


def test_chunked_review_with_a_full_chunk_does_not_resolve(monkeypatch):
    reviewer = _chunked_reviewer_with_state(monkeypatch, (3, 0))

    assert reviewer._review_state_result.resolved_ids == ()
    assert reviewer._review_state_result.state["last_run"]["complete"] is False


def test_findings_cut_by_the_merge_do_not_block_resolution(monkeypatch):
    # chunks of 2 and 2 with a limit of 3: the fourth finding is known, only left out of the output
    reviewer = _chunked_reviewer_with_state(monkeypatch, (2, 2))

    assert len(reviewer.prediction_data["review"]["key_issues_to_review"]) == 3
    assert _state_of(reviewer)["previous"] == "RESOLVED"


def test_active_finding_cut_by_the_merge_stays_active(monkeypatch):
    reviewer = _chunked_reviewer_with_state(monkeypatch, (2, 2), previous=[(1, 1, "ACTIVE")])

    assert _state_of(reviewer)["problem 1_1"] == "ACTIVE"
    assert _state_of(reviewer)["previous"] == "RESOLVED"


@pytest.mark.parametrize("chunk_sizes, cut", [((2, 2), "1_1"), ((3, 1), "1_0")], ids=["merge-cut", "full-chunk"])
def test_resolved_finding_cut_by_the_merge_reopens(monkeypatch, chunk_sizes, cut):
    chunk, n = map(int, cut.split("_"))
    reviewer = _chunked_reviewer_with_state(monkeypatch, chunk_sizes, previous=[(chunk, n, "RESOLVED")])

    assert _state_of(reviewer)[f"problem {cut}"] == "ACTIVE"
    assert len(reviewer._review_state_result.reopened_ids) == 1


@pytest.mark.parametrize("chunk_sizes", [(2, 2), (3, 1)], ids=["merge-cut", "full-chunk"])
def test_new_finding_cut_by_the_merge_stays_out_of_the_state(monkeypatch, chunk_sizes):
    reviewer = _chunked_reviewer_with_state(monkeypatch, chunk_sizes)
    published = {issue["issue_content"] for issue in reviewer.prediction_data["review"]["key_issues_to_review"]}

    assert set(_state_of(reviewer)) - {"previous"} == published


def test_review_comment_budget_reserves_persistent_update_header():
    provider = MagicMock()
    provider.max_comment_chars = 1000
    provider.get_latest_commit_url.return_value = "commit-url"
    reviewer = _reviewer(provider)

    update_suffix = "\n\n#### (Review updated until commit commit-url)\n"

    identity_overhead = len(PRReviewIdentity.REGULAR.value) + 2
    assert reviewer._review_comment_max_chars() == 1000 - len(update_suffix) - identity_overhead


def test_invalid_review_data_blocks_lifecycle_without_using_old_state(monkeypatch):
    _settings(monkeypatch)
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=f"{header}\n\nold review\n\n{serialize_review_state(previous)}")
    ]
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": {"invalid": True}}})

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "review_data"
    assert reviewer._review_state_result is None


def test_provider_read_failure_blocks_lifecycle_without_using_old_state(monkeypatch):
    _settings(monkeypatch)
    provider = MagicMock()
    provider.get_issue_comments.side_effect = RuntimeError("provider read failed")
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "read_error"
    assert reviewer._review_state_result is None


def test_missing_review_data_blocks_lifecycle_without_using_old_state(monkeypatch):
    _settings(monkeypatch)
    provider = MagicMock()
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    reviewer._prepare_review_finding_state({})

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "review_data"
    assert reviewer._review_state_result is None


def test_invalid_marker_does_not_mask_invalid_review_data(monkeypatch):
    _settings(monkeypatch)
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=f"{header}\n\nold review\n\n<!-- pr-agent-review-state:v1\nbad\n-->")
    ]
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": {"invalid": True}}})

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "review_data"
    assert reviewer._review_state_result is None


@pytest.mark.asyncio
async def test_run_publishes_state_transition_even_when_review_has_no_suggestions(monkeypatch):
    settings = _settings(monkeypatch)
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.should_publish_review_as_thread.return_value = False
    reviewer = _reviewer(provider)
    reviewer.vars = {}
    reviewer._prepare_prediction = AsyncMock()
    reviewer._prepare_pr_review = MagicMock(return_value="No major issues detected")
    reviewer._review_state_result = SimpleNamespace(changed=True)
    reviewer._review_state_blocked = False

    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets", fake_extract_tickets)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.retry_with_fallback_models", fake_retry)

    await reviewer.run()

    provider.publish_persistent_comment_full.assert_called_once()
    assert provider.publish_persistent_comment_full.call_args.kwargs["fallback_on_error"] is False
    assert provider.publish_persistent_comment_full.call_args.args[0] == "No major issues detected"
    provider.publish_persistent_comment.assert_not_called()
    assert settings.pr_reviewer.publish_output_no_suggestions is False


@pytest.mark.asyncio
async def test_invalid_history_updates_persistent_comment_without_fallback(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.should_publish_review_as_thread.return_value = False
    reviewer = _reviewer(provider)
    reviewer.vars = {}
    reviewer._prepare_prediction = AsyncMock()
    reviewer._prepare_pr_review = MagicMock(return_value="No major issues detected")
    reviewer._review_state_result = None
    reviewer._review_state_blocked = True
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=f"{PRReviewHeader.REGULAR.value} 🔍\n\nold review\n\n<!-- pr-agent-review-state:v1\nbad\n-->"
        )
    ]
    reviewer._load_review_finding_state()

    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets", fake_extract_tickets)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.retry_with_fallback_models", fake_retry)

    await reviewer.run()

    provider.publish_persistent_comment_full.assert_called_once()
    kwargs = provider.publish_persistent_comment_full.call_args.kwargs
    assert kwargs["fallback_on_error"] is False
    assert kwargs["identity_marker"] == PRReviewIdentity.REGULAR.value
    assert kwargs["legacy_initial_header"] == f"{PRReviewHeader.REGULAR.value} 🔍"
    provider.publish_comment.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("block_reason", ["review_data", "read_error"])
async def test_non_marker_state_block_publishes_without_overwriting_state(monkeypatch, block_reason):
    _settings(monkeypatch)
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.should_publish_review_as_thread.return_value = False
    reviewer = _reviewer(provider)
    reviewer.vars = {}
    reviewer._prepare_prediction = AsyncMock()
    review_body = f"{PRReviewHeader.REGULAR.value} {chr(0x1F50D)}\n\nreview output"
    reviewer._prepare_pr_review = MagicMock(return_value=review_body)
    reviewer._review_state_result = None
    reviewer._review_state_blocked = True
    reviewer._review_state_block_reason = block_reason

    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets", fake_extract_tickets)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.retry_with_fallback_models", fake_retry)

    await reviewer.run()

    final_body = provider.publish_comment.call_args_list[-1].args[0]
    assert final_body.startswith("## Standalone PR Review\n")
    assert review_body in final_body
    assert PRReviewIdentity.REGULAR.value not in final_body
    assert not any(
        comment_matches_identity(final_body, identifier)
        for identifier in get_pr_review_comment_identifiers(full=True, incremental=False)
    )
    provider.publish_persistent_comment_full.assert_not_called()


def test_load_review_finding_state_rejects_spoofed_full_identity():
    previous = reconcile_review_findings(
        None,
        [_finding("spoofed state")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(
            body=_state_body(
                previous,
                PRReviewHeader.REGULAR.value + " " + chr(0x1F50D),
                PRReviewIdentity.REGULAR.value,
            ),
            user=SimpleNamespace(login="human"),
        )
    ]
    reviewer = _reviewer(provider)
    provider.is_comment_authored_by_pr_agent.return_value = False

    parsed = reviewer._load_review_finding_state()

    assert parsed.present is False
    assert parsed.valid is True
    assert parsed.state is None


def test_load_review_finding_state_skips_newer_spoof_and_loads_older_agent_state():
    old_state = reconcile_review_findings(
        None,
        [_finding("old state")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    spoofed_state = reconcile_review_findings(
        None,
        [_finding("spoofed state")],
        allow_resolution=True,
        timestamp="2026-01-01T00:01:00Z",
    ).state
    header = PRReviewHeader.REGULAR.value + " " + chr(0x1F50D)
    old = SimpleNamespace(
        body=_state_body(old_state, header, PRReviewIdentity.REGULAR.value),
        user=SimpleNamespace(login="agent"),
    )
    spoofed = SimpleNamespace(
        body=_state_body(spoofed_state, header, PRReviewIdentity.REGULAR.value),
        user=SimpleNamespace(login="human"),
    )
    provider = MagicMock()
    provider.get_issue_comments.return_value = [old, spoofed]
    reviewer = _reviewer(provider)
    provider.is_comment_authored_by_pr_agent.side_effect = (
        lambda comment: comment.user.login == "agent"
    )

    parsed = reviewer._load_review_finding_state()

    assert parsed.valid is True
    assert parsed.state == old_state


def test_legacy_state_requires_verified_comment_ownership():
    previous = reconcile_review_findings(
        None,
        [_finding("legacy state")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = PRReviewHeader.REGULAR.value + " " + chr(0x1F50D)
    provider = MagicMock()
    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=_state_body(previous, header), user=SimpleNamespace(login="human"))
    ]
    reviewer = _reviewer(provider)
    provider.is_comment_authored_by_pr_agent.return_value = False

    parsed = reviewer._load_review_finding_state()

    assert parsed.present is False
    assert parsed.state is None


def _large_review_issues(count=10):
    return [
        {
            "relevant_file": f"file-{index}.py",
            "issue_content": f"finding {index} " + ("x" * 120),
        }
        for index in range(count)
    ]


async def test_oversized_new_state_keeps_review_publishable_without_marker(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 100)
    provider = MagicMock()
    provider.get_issue_comments.return_value = []
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    provider.max_comment_chars = 500
    reviewer = _reviewer(provider)

    data = {"review": {"key_issues_to_review": _large_review_issues()}}
    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value=data),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch(
            "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
            return_value=PRReviewHeader.REGULAR.value + " " + chr(0x1F50D) + "\n\nhuman review",
        ),
        patch("pr_agent.commands.pr_reviewer.push_outputs_async") as push_outputs,
    ):
        review = reviewer._prepare_pr_review()
        await reviewer._deliver_sink_output()

    assert "human review" in review
    assert parse_review_state(review).present is False
    assert reviewer._review_state_result is None
    assert reviewer._review_state_block_reason == "state_size"
    push_outputs.assert_called_once()
    assert push_outputs.call_args.kwargs["markdown"] == review


def test_oversized_new_state_preserves_previous_valid_marker(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 100)
    previous = reconcile_review_findings(
        None,
        [_finding("previous state")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = PRReviewHeader.REGULAR.value + " " + chr(0x1F50D)
    old = SimpleNamespace(
        body=_state_body(previous, header, PRReviewIdentity.REGULAR.value),
        user=SimpleNamespace(login="agent"),
    )
    provider = MagicMock()
    provider.get_issue_comments.return_value = [old]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    provider.max_comment_chars = 500
    reviewer = _reviewer(provider)

    data = {"review": {"key_issues_to_review": _large_review_issues()}}
    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value=data),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch(
            "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
            return_value=header + "\n\n" + ("human review " * 100),
        ),
        patch("pr_agent.commands.pr_reviewer.push_outputs_async"),
    ):
        review = reviewer._prepare_pr_review()

    parsed = parse_review_state(review)
    assert parsed.valid is True
    assert parsed.state == previous
    assert reviewer._review_state_result is None
    assert reviewer._review_state_preserved is True
    assert reviewer._review_state_block_reason == "state_size"
    assert "human review" in review


@pytest.mark.asyncio
async def test_review_publish_uses_shared_full_signature_for_authorship(monkeypatch):
    _settings(monkeypatch)
    settings = get_settings()
    settings.config.is_auto_command = True
    settings.github.publish_as_check_run = False

    provider = GithubProvider.__new__(GithubProvider)
    provider.deployment_type = "user"
    provider.get_files = lambda: ["app.py"]
    provider.get_diff_files = MagicMock(return_value=[])
    provider.should_publish_review_as_thread = lambda: False
    provider.publish_comment = MagicMock()
    provider.publish_persistent_comment_full = MagicMock(return_value=object())

    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example.test/pull/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._review_state_result = None
    reviewer._review_state_blocked = False
    reviewer._review_state_block_reason = None
    reviewer._review_state_preserved = False
    reviewer._prepare_pr_review = MagicMock(return_value="review output")
    reviewer._should_publish_review_no_suggestions = lambda _review: True

    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets",
        fake_extract_tickets,
    )
    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.retry_with_fallback_models",
        fake_retry,
    )

    await reviewer.run()

    provider.publish_persistent_comment_full.assert_called_once()
    kwargs = provider.publish_persistent_comment_full.call_args.kwargs
    assert kwargs["require_agent_authorship"] is True
    assert kwargs["fallback_on_error"] is False
    provider.publish_comment.assert_not_called()


@pytest.mark.parametrize(
    "provider_class",
    [
        GithubProvider,
        GitLabProvider,
        AzureDevopsProvider,
        GiteaProvider,
        BitbucketProvider,
        BitbucketServerProvider,
        CodeCommitProvider,
    ],
    ids=["github", "gitlab", "azure", "gitea", "bitbucket", "bitbucket-server", "codecommit"],
)
def test_persistent_publish_signatures_accept_shared_arguments(provider_class):
    parameters = inspect.signature(
        provider_class.publish_persistent_comment
    ).parameters

    assert "as_thread" in parameters
    assert "identity_marker" in parameters
    assert "legacy_initial_header" in parameters
    assert "require_agent_authorship" in parameters
    assert "fallback_on_error" not in parameters


def test_providers_without_override_inherit_persistent_comment_implementation():
    assert LocalGitProvider.publish_persistent_comment is GitProvider.publish_persistent_comment


async def test_oversized_state_degradation_is_safe_on_the_next_run(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 100)
    previous = reconcile_review_findings(
        None,
        [_finding("previous state")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    header = PRReviewHeader.REGULAR.value + " " + chr(0x1F50D)
    old = SimpleNamespace(
        body=_state_body(previous, header, PRReviewIdentity.REGULAR.value),
        user=SimpleNamespace(login="agent"),
    )
    provider = MagicMock()
    provider.get_issue_comments.return_value = [old]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    provider.max_comment_chars = 500

    data = {"review": {"key_issues_to_review": _large_review_issues()}}

    async def run_review(reviewer):
        with (
            patch("pr_agent.commands.pr_reviewer.load_yaml", return_value=data),
            patch("pr_agent.commands.pr_reviewer.github_action_output"),
            patch(
                "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
                return_value=header + "\n\n" + ("human review " * 100),
            ),
            patch("pr_agent.commands.pr_reviewer.push_outputs_async") as push_outputs,
        ):
            review = reviewer._prepare_pr_review()
            await reviewer._deliver_sink_output()
        push_outputs.assert_called_once()
        return review

    first_reviewer = _reviewer(provider)
    first_review = await run_review(first_reviewer)
    first_state = parse_review_state(first_review)
    assert first_state.valid is True
    assert first_state.state["findings"][0]["state"] == "ACTIVE"
    assert first_reviewer._review_state_block_reason == "state_size"

    provider.get_issue_comments.return_value = [
        SimpleNamespace(body=first_review, user=SimpleNamespace(login="agent"))
    ]
    second_reviewer = _reviewer(provider)
    second_review = await run_review(second_reviewer)
    second_state = parse_review_state(second_review)

    assert second_state.valid is True
    assert second_state.state["findings"][0]["state"] == "ACTIVE"
    assert second_reviewer._review_state_block_reason == "state_size"


class _ReviewRunProvider:
    def __init__(self, comments=None, supports_state=False, authored=False, fail_persistent=False):
        self.comments = list(comments or [])
        self.supports_state = supports_state
        self.authored = authored
        self.fail_persistent = fail_persistent
        self.published = []
        self.edited = []
        self.removed = []
        self.persistent_calls = []

    def get_files(self):
        return ["app.py"]

    def get_diff_files(self):
        return []

    def should_publish_review_as_thread(self):
        return False

    def supports_review_comment_identity(self):
        return True

    def supports_review_finding_state(self):
        return self.supports_state

    def is_supported(self, capability):
        return capability == "get_issue_comments"

    def is_comment_authored_by_pr_agent(self, comment):
        return self.authored

    def get_issue_comments(self):
        return list(self.comments)

    def get_issue_comments_newest_first(self):
        return list(reversed(self.comments))

    def get_latest_commit_url(self):
        return "https://example.test/commit/1"

    def get_comment_url(self, comment):
        return "https://example.test/comment/1"

    def edit_comment(self, comment, body):
        if self.fail_persistent:
            return False
        comment.body = body
        self.edited.append((comment, body))
        return True

    def remove_comment(self, comment):
        self.removed.append(comment)

    def publish_comment(self, body, is_temporary=False, **kwargs):
        body = str(body)
        if (
            self.fail_persistent
            and not is_temporary
            and PRReviewIdentity.REGULAR.value in body
        ):
            return None
        result = SimpleNamespace(
            id=len(self.published) + 1,
            body=body,
            user=SimpleNamespace(login="agent"),
        )
        self.published.append((body, is_temporary, kwargs))
        return result

    def publish_persistent_comment(self, pr_comment, **kwargs):
        self.persistent_calls.append((pr_comment, kwargs))
        return self.publish_persistent_comment_full(pr_comment, **kwargs)

    def publish_persistent_comment_full(self, pr_comment, **kwargs):
        return GitProvider.publish_persistent_comment_full(self, pr_comment, **kwargs)


class _ReviewRunCheckProvider(_ReviewRunProvider):
    publish_persistent_comment = GithubProvider.publish_persistent_comment

    def __init__(self, check_run_result, comments=None):
        super().__init__(comments=comments, supports_state=False)
        self.check_run_result = check_run_result
        self.check_run_calls = []

    def _publish_check_run(self, body, name):
        self.check_run_calls.append((body, name))
        return self.check_run_result


def _reviewer_for_run(provider):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example.test/pull/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._review_state_result = None
    reviewer._review_state_blocked = False
    reviewer._review_state_block_reason = None
    reviewer._review_state_preserved = False
    reviewer._prepare_prediction = AsyncMock()
    review_body = f"{PRReviewHeader.REGULAR.value} {chr(0x1F50D)}\n\nreview output"
    reviewer._prepare_pr_review = MagicMock(return_value=review_body)
    reviewer._should_publish_review_no_suggestions = lambda _review: True
    return reviewer


def _patch_run_dependencies(monkeypatch, reviewer):
    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets",
        fake_extract_tickets,
    )
    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.retry_with_fallback_models",
        fake_retry,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_class",
    [BitbucketProvider],
    ids=["bitbucket"],
)
async def test_review_without_lifecycle_capability_uses_ordinary_persistent_review(
    monkeypatch, provider_class
):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    provider = _ReviewRunProvider(supports_state=False)
    provider.supports_review_finding_state = (
        provider_class.supports_review_finding_state.__get__(
            provider,
            provider_class,
        )
    )
    provider.publish_persistent_comment = MagicMock(return_value=object())
    provider.publish_persistent_comment_full = MagicMock()
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()
    await reviewer.run()

    assert provider.publish_persistent_comment.call_count == 2
    provider.publish_persistent_comment_full.assert_not_called()
    assert provider.published == []
    for call in provider.publish_persistent_comment.call_args_list:
        review_body = call.args[0]
        assert not review_body.startswith("## Standalone PR Review\n")
        assert "<!-- pr-agent-review-state:" not in review_body
        assert "require_agent_authorship" not in call.kwargs
        assert "fallback_on_error" not in call.kwargs


@pytest.mark.asyncio
async def test_unverifiable_identity_keeps_ordinary_persistent_review_when_provider_does_not_fail_closed(
    monkeypatch,
):
    # Gitea needs the optional read:user scope to learn its own identity. Without it, an existing review is updated
    # the way it was before the provider gained finding state, and the fallback is logged.
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    previous_body = add_pr_review_identity("previous review", PRReviewIdentity.REGULAR.value)
    previous = SimpleNamespace(body=previous_body, user=SimpleNamespace(login="agent"))
    provider = _ReviewRunProvider(comments=[previous], supports_state=False)
    provider.review_finding_state_fails_closed = lambda: False
    logger = MagicMock()
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.get_logger", lambda: logger)
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert len(provider.persistent_calls) == 1
    review_body, kwargs = provider.persistent_calls[0]
    assert "require_agent_authorship" not in kwargs
    assert "<!-- pr-agent-review-state:" not in review_body
    assert len(provider.edited) == 1 and provider.edited[0][0] is previous
    assert not any(
        body.startswith("## Standalone PR Review\n") for body, _is_temporary, _kwargs in provider.published
    )
    assert any(
        "publishing the ordinary persistent review instead" in str(call.args[0])
        for call in logger.warning.call_args_list
    )


@pytest.mark.parametrize(
    ("identity", "in_play", "enabled"),
    [
        ({"id": 7, "login": "pr-agent"}, True, True),
        # A token without read:user keeps the ordinary persistent review, as before Gitea had finding state.
        (ApiException(status=403, reason="Forbidden"), False, False),
        # A transient failure must not rewrite the review without its state marker, so it fails closed.
        (ApiException(status=500, reason="Internal Server Error"), True, False),
    ],
    ids=["identity", "missing-read-user-scope", "server-error"],
)
def test_gitea_finding_state_gate_follows_the_identity_lookup(monkeypatch, identity, in_play, enabled):
    _settings(monkeypatch)
    provider = GiteaProvider.__new__(GiteaProvider)
    provider.logger = MagicMock()
    provider.repo_api = MagicMock()
    if isinstance(identity, Exception):
        provider.repo_api.get_authenticated_user.side_effect = identity
    else:
        provider.repo_api.get_authenticated_user.return_value = identity
    reviewer = _reviewer_for_run(provider)

    assert reviewer._review_finding_state_in_play() is in_play
    assert reviewer._review_finding_state_enabled() is enabled
    assert reviewer._review_comment_authorship_available() is enabled
    provider.repo_api.get_authenticated_user.assert_called_once()


class _GiteaIdentityRunProvider(_ReviewRunProvider):
    """The review-run fake with Gitea's own identity handling, fed by a mocked GET /user."""

    supports_review_finding_state = GiteaProvider.supports_review_finding_state
    review_finding_state_fails_closed = GiteaProvider.review_finding_state_fails_closed
    _get_own_user_id = GiteaProvider._get_own_user_id
    is_comment_authored_by_pr_agent = GiteaProvider.is_comment_authored_by_pr_agent

    def __init__(self, identity, comments):
        super().__init__(comments=comments)
        self.logger = MagicMock()
        self.repo_api = MagicMock()
        if isinstance(identity, Exception):
            self.repo_api.get_authenticated_user.side_effect = identity
        else:
            self.repo_api.get_authenticated_user.return_value = identity


def _gitea_review_with_state():
    state = reconcile_review_findings(
        None, [{"path": "app.py", "body": "The lock is never released.", "line_start": 2, "line_end": 2}],
        allow_resolution=False, head_sha="head-1").state
    body = add_pr_review_identity(
        f"{PRReviewHeader.REGULAR.value} 🔍\n\nold review\n\n{serialize_review_state(state)}",
        PRReviewIdentity.REGULAR.value,
    )
    return SimpleNamespace(body=body, user=SimpleNamespace(id=7, login="pr-agent"))


def _non_temporary(provider):
    return [body for body, is_temporary, _kwargs in provider.published if not is_temporary]


@pytest.mark.asyncio
async def test_gitea_review_run_with_its_identity_updates_its_own_review_with_state(monkeypatch):
    _settings(monkeypatch)
    previous = _gitea_review_with_state()
    provider = _GiteaIdentityRunProvider({"id": 7, "login": "pr-agent"}, [previous])
    provider.publish_persistent_comment_full = MagicMock(wraps=provider.publish_persistent_comment_full)
    reviewer = _reviewer_for_run(provider)
    reviewer._review_state_result = SimpleNamespace(changed=True)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    kwargs = provider.publish_persistent_comment_full.call_args.kwargs
    provider.publish_persistent_comment_full.assert_called_once()
    assert kwargs["require_agent_authorship"] is True
    assert kwargs["fallback_on_error"] is False
    assert [comment for comment, _body in provider.edited] == [previous]
    assert not any(body.startswith("## Standalone PR Review\n") for body in _non_temporary(provider))


@pytest.mark.asyncio
async def test_gitea_review_run_without_read_user_updates_the_review_as_before(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    previous = _gitea_review_with_state()
    provider = _GiteaIdentityRunProvider(ApiException(status=403, reason="Forbidden"), [previous])
    reviewer_logger = MagicMock()
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.get_logger", lambda: reviewer_logger)
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    [(_body, kwargs)] = provider.persistent_calls
    assert "require_agent_authorship" not in kwargs
    assert [comment for comment, _body in provider.edited] == [previous]
    assert not any(body.startswith("## Standalone PR Review\n") for body in _non_temporary(provider))
    assert any("lacks the read:user scope" in str(call.args[0]) for call in provider.logger.warning.call_args_list)
    assert any("publishing the ordinary persistent review instead" in str(call.args[0])
               for call in reviewer_logger.warning.call_args_list)


@pytest.mark.asyncio
async def test_gitea_review_run_with_a_failing_identity_lookup_keeps_the_stored_state(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    previous = _gitea_review_with_state()
    previous_body = previous.body
    provider = _GiteaIdentityRunProvider(ApiException(status=500, reason="Internal Server Error"), [previous])
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert previous.body == previous_body
    assert provider.edited == []
    [standalone] = _non_temporary(provider)
    assert standalone.startswith("## Standalone PR Review\n")


@pytest.mark.asyncio
async def test_disabled_finding_state_uses_ordinary_persistent_review(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_finding_state", False, )
    provider = _ReviewRunProvider(supports_state=True, authored=True)
    provider.publish_persistent_comment = MagicMock(return_value=object())
    provider.publish_persistent_comment_full = MagicMock()
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    provider.publish_persistent_comment.assert_called_once()
    provider.publish_persistent_comment_full.assert_not_called()
    assert provider.published == []
    review_body = provider.publish_persistent_comment.call_args.args[0]
    assert not review_body.startswith("## Standalone PR Review\n")
    assert "<!-- pr-agent-review-state:" not in review_body

def test_github_check_setting_does_not_disable_non_check_provider_lifecycle(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.github, "publish_as_check_run", True)
    monkeypatch.setitem(settings.azure_devops_server, "agent_identity", "11111111-1111-1111-1111-111111111111", )
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    reviewer = _reviewer_for_run(provider)

    assert reviewer._review_finding_state_enabled() is True


@pytest.mark.asyncio
@pytest.mark.parametrize("check_run_result", [True, False])
async def test_review_check_run_fallback_preserves_authorship_contract(
    monkeypatch, check_run_result
):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.github, "publish_as_check_run", True)
    forged_body = add_pr_review_identity("forged review", PRReviewIdentity.REGULAR.value)
    forged = SimpleNamespace(body=forged_body, user=SimpleNamespace(login="human"))
    provider = _ReviewRunCheckProvider(check_run_result, comments=[forged])
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    review_body = reviewer._prepare_pr_review.return_value
    assert provider.check_run_calls == [(review_body, "review")]
    assert forged.body == forged_body
    assert provider.edited == []
    non_temporary = [
        body for body, is_temporary, _kwargs in provider.published if not is_temporary
    ]
    if check_run_result:
        assert non_temporary == []
    else:
        assert len(non_temporary) == 1
        standalone_review = non_temporary[0]
        assert standalone_review.startswith("## Standalone PR Review\n")
        assert review_body in standalone_review
        assert not any(
            comment_matches_identity(standalone_review, identifier)
            for identifier in get_pr_review_comment_identifiers(full=True, incremental=False)
        )


@pytest.mark.asyncio
async def test_review_run_does_not_edit_forged_persistent_comment_without_authorship(monkeypatch):
    _settings(monkeypatch)
    forged_body = add_pr_review_identity(
        "forged review", PRReviewIdentity.REGULAR.value
    )
    forged = SimpleNamespace(
        body=forged_body,
        user=SimpleNamespace(login="human"),
    )
    provider = _ReviewRunProvider(
        comments=[forged],
        supports_state=False,
        authored=False,
    )
    reviewer = _reviewer_for_run(provider)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert forged.body == forged_body
    assert provider.edited == []
    assert provider.persistent_calls == []
    non_temporary = [
        body for body, is_temporary, _kwargs in provider.published if not is_temporary
    ]
    assert len(non_temporary) == 1
    standalone_review = non_temporary[0]
    assert standalone_review.startswith("## Standalone PR Review\n")
    assert reviewer._prepare_pr_review.return_value in standalone_review
    assert PRReviewIdentity.REGULAR.value not in standalone_review
    assert not any(
        comment_matches_identity(standalone_review, identifier)
        for identifier in get_pr_review_comment_identifiers(full=True, incremental=False)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_auto_command", [False, True])
@pytest.mark.parametrize("publish_review_failure_comment", [True, False])
async def test_review_run_surfaces_failed_persistent_write(
        monkeypatch, is_auto_command, publish_review_failure_comment):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", is_auto_command)
    monkeypatch.setitem(settings.pr_reviewer, "publish_review_failure_comment", publish_review_failure_comment)
    old_body = add_pr_review_identity(
        "previous review", PRReviewIdentity.REGULAR.value
    )
    old_comment = SimpleNamespace(
        body=old_body,
        user=SimpleNamespace(login="agent"),
    )
    provider = _ReviewRunProvider(
        comments=[old_comment],
        supports_state=True,
        authored=True,
        fail_persistent=True,
    )
    reviewer = _reviewer_for_run(provider)
    reviewer._review_state_result = SimpleNamespace(changed=True)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert old_comment.body == old_body
    non_temporary = [
        body for body, is_temporary, _kwargs in provider.published if not is_temporary
    ]
    assert non_temporary == (["Failed to review PR"] if publish_review_failure_comment else [])
    assert not any(
        comment_matches_identity(body, identifier)
        for body in non_temporary
        for identifier in get_pr_review_comment_identifiers(full=True, incremental=False)
    )
    # The error was swallowed to publish that comment instead, so the run still has to say it
    # failed: `command_failed()` is what the GitHub Action runner and the outcome reactions read,
    # and without this a review that never reached the pull request reported success.
    assert command_failed() is True


@pytest.mark.asyncio
@pytest.mark.parametrize("is_auto_command", [True, False])
async def test_a_successful_run_is_not_recorded_as_failed(monkeypatch, is_auto_command):
    """The control: recording on failure must not turn every run into a failure."""
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", is_auto_command)
    monkeypatch.setitem(settings.pr_reviewer, "publish_review_failure_comment", False)
    provider = _ReviewRunProvider(comments=[], supports_state=True, authored=True)
    reviewer = _reviewer_for_run(provider)
    reviewer._review_state_result = SimpleNamespace(changed=True)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert command_failed() is False
    assert any(
        "review output" in body
        for body, is_temporary, _kwargs in provider.published if not is_temporary
    )


def test_persistent_publish_success_rejects_none_and_false():
    assert PRReviewer._persistent_publish_succeeded(None) is False
    assert PRReviewer._persistent_publish_succeeded(False) is False
    assert PRReviewer._persistent_publish_succeeded(object()) is True



@pytest.mark.asyncio
@pytest.mark.parametrize("status_result", [None, False])
async def test_successful_persistence_is_not_failed_by_optional_status_result(
    monkeypatch, status_result
):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "final_update_message", True)
    old_body = add_pr_review_identity("old review", PRReviewIdentity.REGULAR.value)
    old_comment = SimpleNamespace(body=old_body)

    class StatusNoticeProvider(_ReviewRunProvider):
        def publish_comment(self, body, is_temporary=False, **kwargs):
            if body.startswith("**[Persistent review]"):
                self.status_attempts += 1
                return status_result
            return super().publish_comment(body, is_temporary=is_temporary, **kwargs)

    provider = StatusNoticeProvider(
        comments=[old_comment], supports_state=True, authored=True,
    )
    provider.status_attempts = 0
    reviewer = _reviewer_for_run(provider)
    reviewer._review_state_result = SimpleNamespace(changed=True)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert len(provider.edited) == 1
    assert old_comment.body != old_body
    assert provider.status_attempts == 1
    assert provider.published == []


@pytest.mark.asyncio
async def test_persistent_publish_exception_is_visible_for_auto_review(monkeypatch):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.config, "propagate_command_errors", False)
    old_body = add_pr_review_identity("old review", PRReviewIdentity.REGULAR.value)
    old_comment = SimpleNamespace(body=old_body)

    class RaisingPersistentProvider(_ReviewRunProvider):
        def publish_persistent_comment_full(self, pr_comment, **kwargs):
            raise RuntimeError("persistent publication failed")

    provider = RaisingPersistentProvider(
        comments=[old_comment], supports_state=True, authored=True,
    )
    reviewer = _reviewer_for_run(provider)
    reviewer._review_state_result = SimpleNamespace(changed=True)
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert old_comment.body == old_body
    assert provider.edited == []
    assert [body for body, temporary, _ in provider.published if not temporary] == [
        "Failed to review PR",
    ]


def test_previous_findings_context_gives_the_model_its_earlier_wording(monkeypatch):
    settings = _settings(monkeypatch)
    issue = {"relevant_file": "app.py", "issue_header": "Possible Bug",
             "issue_content": "The lock is never released.", "start_line": 2, "end_line": 3}
    fixed = {"relevant_file": "db.py", "issue_header": "Performance",
             "issue_content": "The query runs once per row.", "start_line": 7, "end_line": 7}
    first = reconcile_review_findings(
        None,
        [PRReviewer._review_finding_from_issue(issue), PRReviewer._review_finding_from_issue(fixed)],
        allow_resolution=False,
        head_sha="head-1",
    ).state
    state = reconcile_review_findings(
        first, [PRReviewer._review_finding_from_issue(issue)], allow_resolution=True, head_sha="head-2",
    ).state
    body = f"{PRReviewHeader.REGULAR.value} 🔍\n\nold review\n\n{serialize_review_state(state)}"
    provider = MagicMock()
    provider.get_issue_comments.return_value = [SimpleNamespace(body=body)]
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)

    context = json.loads(reviewer._load_previous_findings_context())

    assert context == [
        {"state": "active", "relevant_file": "app.py", "start_line": 2, "end_line": 3,
         "issue_header": "Possible Issue", "issue_content": "The lock is never released."},
        {"state": "resolved", "relevant_file": "db.py", "start_line": 7, "end_line": 7,
         "issue_header": "Performance", "issue_content": "The query runs once per row."},
    ]
    repeated = dict(issue, issue_header=context[0]["issue_header"], start_line=20, end_line=21)
    assert (normalize_finding(PRReviewer._review_finding_from_issue(repeated))["finding_id"]
            == normalize_finding(PRReviewer._review_finding_from_issue(issue))["finding_id"])

    monkeypatch.setitem(settings.pr_reviewer, "max_previous_findings_chars", 0)
    assert reviewer._load_previous_findings_context() == ""


def test_render_previous_findings_skips_an_entry_larger_than_the_budget():
    state = {"findings": [
        {"state": "ACTIVE", "path": "big.py", "body": "x" * 500},
        {"state": "ACTIVE", "path": "small.py", "body": "**Possible Issue**\n\nThe lock is never released."},
    ]}

    context = json.loads(render_previous_findings(state, 300))

    assert [entry["relevant_file"] for entry in context] == ["small.py"]


@pytest.mark.asyncio
async def test_incremental_fallback_to_full_review_loads_previous_findings(monkeypatch):
    _settings(monkeypatch)
    provider = MagicMock()
    reviewer = _reviewer_for_run(provider)
    reviewer.incremental = SimpleNamespace(is_incremental=True, commits_range=None)
    reviewer._load_previous_findings_context = MagicMock(return_value="[stored findings]")
    _patch_run_dependencies(monkeypatch, reviewer)

    await reviewer.run()

    assert reviewer.incremental.is_incremental is False
    assert reviewer._raw_prompt_vars["previous_findings"] == "[stored findings]"


@pytest.mark.asyncio
async def test_previous_findings_are_dropped_when_they_do_not_fit_the_model(monkeypatch):
    reviewer = _reviewer_for_run(MagicMock())
    reviewer._raw_prompt_vars = {"previous_findings": "[stored findings]", "related_tickets": []}
    fitted_findings = []

    def fit(_pr, raw_vars, _system, _user, _model, **_kwargs):
        fitted_findings.append(raw_vars["previous_findings"])
        if raw_vars["previous_findings"]:
            raise FallbackEligibleError("no room")
        return raw_vars, MagicMock()

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.fit_related_tickets_to_prompt_budget", fit)
    # Unprocessed files keep an empty diff a fallback case; a fully filtered PR skips instead.
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.get_pr_diff", lambda *_args, **_kwargs: ("", ["app.py"]))

    with pytest.raises(FallbackEligibleError, match="No PR diff"):
        await PRReviewer._prepare_prediction(reviewer, "small-model")

    assert fitted_findings == ["[stored findings]", ""]
    assert reviewer.vars["previous_findings"] == ""
    assert reviewer._raw_prompt_vars["previous_findings"] == "[stored findings]"


def test_render_previous_findings_keeps_the_most_recent_active_finding_within_the_budget():
    state = {"findings": [
        {"state": "ACTIVE", "path": "old.py", "body": "Stale finding.", "last_seen": "2026-01-01T00:00:00Z"},
        {"state": "ACTIVE", "path": "new.py", "body": "Fresh finding.", "last_seen": "2026-02-01T00:00:00Z"},
    ]}
    one_entry = len(render_previous_findings({"findings": state["findings"][1:]}, 10_000))

    context = json.loads(render_previous_findings(state, one_entry))

    assert [entry["relevant_file"] for entry in context] == ["new.py"]


def test_previous_findings_render_in_the_user_prompt_only():
    prompts = get_settings().pr_review_prompt
    variables = defaultdict(str, previous_findings='[{"issue_content": "stored finding"}]', num_max_findings=3)

    assert "stored finding" not in Environment(autoescape=True).from_string(prompts.system).render(variables)
    assert "stored finding" in Environment(autoescape=True).from_string(prompts.user).render(variables)


def test_render_previous_findings_uses_exact_json_length_for_unicode_and_escapes():
    state = {"findings": [
        {"state": "ACTIVE", "path": "src/中文.py", "body": 'A "quoted" line\nEmoji 🙂',
         "last_seen": "2026-02-01T00:00:00Z"},
        {"state": "ACTIVE", "path": "older.py", "body": "Another finding",
         "last_seen": "2026-01-01T00:00:00Z"},
    ]}
    full = render_previous_findings(state, 10_000)

    assert render_previous_findings(state, len(full)) == full
    shorter = json.loads(render_previous_findings(state, len(full) - 1))
    assert [entry["relevant_file"] for entry in shorter] == ["src/中文.py"]
    assert shorter[0]["issue_content"] == 'A "quoted" line\nEmoji 🙂'


@pytest.mark.parametrize("threshold,expect_resolution", [(0, True), (5, False)])
def test_low_confidence_filtering_prevents_resolution(monkeypatch, threshold, expect_resolution):
    settings = _settings(monkeypatch)
    monkeypatch.setitem(settings.pr_reviewer, "min_finding_confidence", threshold)
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    old_body = f"{PRReviewHeader.REGULAR.value} 🔍\n\nold review\n\n{serialize_review_state(previous)}"
    provider = MagicMock()
    provider.last_commit_id = "head-2"
    provider.get_issue_comments.return_value = [SimpleNamespace(body=old_body)]
    provider.get_diff_files.return_value = []
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    reviewer = _reviewer(provider)
    low_confidence = {"relevant_file": "other.py", "issue_content": "maybe a problem", "confidence": 1}

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml",
              return_value={"review": {"key_issues_to_review": [low_confidence]}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="review"),
    ):
        reviewer._prepare_pr_review()

    assert reviewer.low_confidence_filtered_count == (0 if expect_resolution else 1)
    assert bool(reviewer._review_state_result.resolved_ids) is expect_resolution
