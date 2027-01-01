import json

import pytest

from pr_agent.algo import review_finding_state as state_module
from pr_agent.algo.comment_identity import PRReviewIdentity, add_pr_review_identity
from pr_agent.algo.findings import Finding
from pr_agent.algo.review_finding_state import (
    append_review_state,
    normalize_finding,
    parse_review_state,
    reconcile_review_findings,
    serialize_review_state,
)


def _finding(body="The lock is never released.", path="app.py", start=10, end=10):
    return {
        "body": body,
        "path": path,
        "line_start": start,
        "line_end": end,
    }


def test_finding_identity_ignores_small_text_normalization_changes():
    first = reconcile_review_findings(
        None,
        [_finding("The   lock is never released.")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    )
    second = reconcile_review_findings(
        first.state,
        [_finding("the lock is never released.")],
        allow_resolution=True,
        timestamp="2026-01-01T00:01:00Z",
    )

    assert second.state["findings"][0]["finding_id"] == first.state["findings"][0]["finding_id"]
    assert second.state["findings"][0]["state"] == "ACTIVE"


def test_first_run_marks_current_findings_active_without_resolving_anything():
    result = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    )

    assert result.changed is True
    assert result.resolved_ids == ()
    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.state["findings"][0]["first_seen"] == "2026-01-01T00:00:00Z"


def test_complete_full_review_marks_absent_active_finding_resolved():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        run_id="run-2",
        timestamp="2026-01-01T00:01:00Z",
    )

    finding = result.state["findings"][0]
    assert finding["state"] == "RESOLVED"
    assert finding["resolved_head_sha"] == "head-2"
    assert finding["resolution_run_id"] == "run-2"
    assert result.resolved_ids == (finding["finding_id"],)


def test_same_head_absence_does_not_resolve_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:01:00Z",
    )

    finding = result.state["findings"][0]
    assert finding["state"] == "ACTIVE"
    assert result.resolved_ids == ()
    assert "resolved_at" not in finding
    assert "resolved_head_sha" not in finding
    assert result.state["last_run"] == {
        "complete": True,
        "excluded_files": [],
        "head_sha": "head-1",
        "kind": "full",
        "run_id": "",
    }


def test_different_head_with_resolution_disabled_preserves_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=False,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_missing_previous_head_sha_preserves_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_missing_current_head_sha_preserves_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="",
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_same_head_then_changed_head_resolves_only_after_code_changes():
    first = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    )
    same_head = reconcile_review_findings(
        first.state,
        [],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:01:00Z",
    )
    changed_head = reconcile_review_findings(
        same_head.state,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:02:00Z",
    )

    assert first.state["findings"][0]["state"] == "ACTIVE"
    assert same_head.state["findings"][0]["state"] == "ACTIVE"
    assert same_head.resolved_ids == ()
    assert changed_head.state["findings"][0]["state"] == "RESOLVED"
    assert changed_head.resolved_ids == (
        changed_head.state["findings"][0]["finding_id"],
    )


def test_incremental_absence_is_not_negative_evidence():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=False,
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_token_budget_exclusion_is_not_negative_evidence():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=False,
        excluded_files=["app.py"],
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.state["last_run"]["excluded_files"] == ["app.py"]


def test_resolved_finding_reappearing_becomes_active_with_reopen_metadata():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    previous = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [_finding()],
        allow_resolution=True,
        head_sha="head-3",
        timestamp="2026-01-01T00:02:00Z",
    )

    finding = result.state["findings"][0]
    assert finding["state"] == "ACTIVE"
    assert finding["reopened_count"] == 1
    assert "reopened_at" in finding
    assert result.reopened_ids == (finding["finding_id"],)


def test_multiple_findings_reconcile_independently():
    finding_a = _finding("A", "a.py")
    finding_b = _finding("B", "b.py")
    previous = reconcile_review_findings(
        None,
        [finding_a, finding_b],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [finding_a, _finding("C", "c.py")],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    )
    states = {item["path"]: item["state"] for item in result.state["findings"]}

    assert states == {"a.py": "ACTIVE", "b.py": "RESOLVED", "c.py": "ACTIVE"}


def test_state_marker_round_trips_deterministically():
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    body = serialize_review_state(state)
    parsed = parse_review_state(f"review\n{body}")

    assert parsed.present is True
    assert parsed.valid is True
    assert parsed.state == state
    assert serialize_review_state(parsed.state) == body


def test_missing_state_marker_is_a_valid_cold_start():
    parsed = parse_review_state("## PR Reviewer Guide\n\nCurrent review")

    assert parsed.present is False
    assert parsed.valid is True
    assert parsed.state is None


@pytest.mark.parametrize(
    "body",
    [
        "review\n<!-- pr-agent-review-state:v1\nnot-json\n-->",
        "review\n<!-- pr-agent-review-state:v1\n{\"schema_version\":1",
        "review\n<!-- pr-agent-review-state:v2\n{}\n-->",
        "review\n<!-- pr-agent-review-state:v1\n{}\n-->\n<!-- pr-agent-review-state:v1\n{}\n-->",
    ],
)
def test_invalid_state_marker_fails_closed(body):
    parsed = parse_review_state(body)

    assert parsed.present is True
    assert parsed.valid is False
    assert parsed.state is None


@pytest.mark.parametrize("field", ["path", "body"])
def test_non_string_finding_field_fails_closed(field):
    finding = {"finding_id": "abc", "state": "ACTIVE", "body": "body", "path": "app.py", field: ["not", "text"]}
    payload = {"schema_version": 1, "findings": [finding], "last_run": {}}

    parsed = parse_review_state(f"<!-- pr-agent-review-state:v1\n{json.dumps(payload)}\n-->")

    assert parsed.valid is False


def test_unknown_finding_state_fails_closed():
    payload = {
        "schema_version": 1,
        "findings": [{
            "finding_id": "abc",
            "state": "UNKNOWN",
            "body": "body",
            "path": "app.py",
        }],
        "last_run": {},
    }
    parsed = parse_review_state(
        f"<!-- pr-agent-review-state:v1\n{json.dumps(payload)}\n-->"
    )

    assert parsed.present is True
    assert parsed.valid is False
    assert parsed.state is None


@pytest.mark.parametrize("gfm_markdown", [True, False])
def test_resolved_render_matches_provider_markdown_and_preserves_state(gfm_markdown):
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    resolved = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    ).state

    body = append_review_state("## PR Reviewer Guide\n\nCurrent review", resolved, gfm_markdown=gfm_markdown)

    if gfm_markdown:
        assert "<details>\n<summary>✅ Resolved findings</summary>" in body
        assert "</details>" in body
    else:
        assert "## ✅ Resolved findings\n\n### `app.py:10`" in body
        assert "<details" not in body and "<summary" not in body and "</details>" not in body
    assert parse_review_state(body).state == resolved
    assert "Resolved findings" in body
    assert "The lock is never released." in body
    assert "<!-- pr-agent-review-state:v1" in body


def test_append_review_state_reserves_space_for_complete_marker():
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    marker = serialize_review_state(state)

    body = append_review_state(
        "human-readable review " + "x" * 500,
        state,
        max_chars=len(marker) + 32,
    )

    parsed = parse_review_state(body)
    assert len(body) <= len(marker) + 32
    assert parsed.valid is True
    assert parsed.state == state


def test_resolved_retention_never_drops_active_findings():
    active = _finding("active", "active.py")
    old = [
        _finding(f"resolved-{index}", f"resolved-{index}.py")
        for index in range(25)
    ]
    previous = reconcile_review_findings(
        None,
        [active, *old],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    previous = reconcile_review_findings(
        previous,
        [active],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
        max_resolved_findings=20,
    ).state

    paths = {item["path"] for item in previous["findings"]}
    resolved = [item for item in previous["findings"] if item["state"] == "RESOLVED"]

    assert "active.py" in paths
    assert len(resolved) == 20


def test_invalid_reopen_metadata_fails_closed():
    payload = {
        "schema_version": 1,
        "findings": [{
            "finding_id": "abc",
            "state": "RESOLVED",
            "body": "body",
            "path": "app.py",
            "reopened_count": "not-an-int",
        }],
        "last_run": {},
    }
    parsed = parse_review_state(f"<!-- pr-agent-review-state:v1\n{json.dumps(payload)}\n-->")
    assert parsed.present is True
    assert parsed.valid is False
    assert parsed.state is None


def test_parse_duplicate_marker_uses_namespace_guard_before_regex(monkeypatch):
    class RejectingPattern:
        def finditer(self, *_args, **_kwargs):
            raise AssertionError("regex scan should not run for duplicate markers")

    monkeypatch.setattr(state_module, "_STATE_MARKER_RE", RejectingPattern())
    body = (
        f"{state_module._STATE_MARKER_NAMESPACE} first\n"
        f"{state_module._STATE_MARKER_NAMESPACE} second"
    )

    parsed = state_module.parse_review_state(body)

    assert parsed.present is True
    assert parsed.valid is False


def test_append_duplicate_marker_uses_namespace_guard_before_substitution(monkeypatch):
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    class RejectingPattern:
        def sub(self, *_args, **_kwargs):
            raise AssertionError("regex substitution should not run for duplicate markers")

    monkeypatch.setattr(state_module, "_STATE_MARKER_RE", RejectingPattern())
    body = (
        f"human review\n{state_module._STATE_MARKER_NAMESPACE} first\n"
        f"{state_module._STATE_MARKER_NAMESPACE} second"
    )

    result = append_review_state(body, state)

    assert result.count(state_module._STATE_MARKER_NAMESPACE) == 1


def test_finding_id_unchanged_by_fix():
    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Bug",
        "issue_content": "The lock is never released.",
        "start_line": 10,
        "end_line": 10,
    }
    plain = normalize_finding(Finding.from_review_issue(issue))
    with_fix = normalize_finding(
        Finding.from_review_issue({**issue, "existing_code": "lock.acquire()", "improved_code": "with lock: ..."})
    )

    assert with_fix == plain


@pytest.mark.parametrize("field", ["body", "path", "excluded_files"])
def test_state_marker_round_trips_comment_delimiters(field):
    marker_text = "<!-- pr-agent-review-state --> --!>"
    finding = _finding()
    kwargs = {}
    if field == "excluded_files":
        kwargs["excluded_files"] = [f"src/{marker_text}.py"]
    else:
        finding[field] = marker_text
    state = reconcile_review_findings(None, [finding], allow_resolution=True, **kwargs).state

    marker = serialize_review_state(state)
    parsed = parse_review_state(marker)

    assert marker.count(state_module._STATE_MARKER_NAMESPACE) == 1
    assert parsed.present and parsed.valid
    assert parsed.state == state
    assert state_module.split_review_state_marker(f"review\n{marker}") == ("review", marker)
    assert not parse_review_state(f"{marker}\n{marker}").valid


@pytest.mark.parametrize(
    ("path", "heading"),
    [
        ("src/app.py", "### `src/app.py:10-12`"),
        ("src/[name]*.py", "### `src/[name]*.py:10-12`"),
        ("src/name\n### extra.py", "### `src/name\\n### extra.py:10-12`"),
        ("src/`name`.py", "### ``src/`name`.py:10-12``"),
        ("src/<!-- pr-agent-review-state.py", r"### `src/<\! pr-agent-review-state.py:10-12`"),
    ],
)
def test_resolved_finding_location_keeps_state_and_markdown_intact(path, heading):
    active = reconcile_review_findings(
        None, [_finding(path=path, start=10, end=12)], allow_resolution=True, head_sha="head-1",
    ).state
    resolved = reconcile_review_findings(active, [], allow_resolution=True, head_sha="head-2").state

    body = append_review_state("Current review", resolved)
    parsed = parse_review_state(body)

    assert heading in body.splitlines()
    assert body.count(state_module._STATE_MARKER_NAMESPACE) == 1
    assert parsed.valid and parsed.state == resolved
    assert parsed.state["findings"][0]["path"] == path


def test_resolved_finding_body_preserves_state_marker_integrity():
    prose = (
        "The parser mishandles this marker:\n"
        "```html\n<!-- pr-agent-review-state -->\n```\n"
        "Preserve this explanation."
    )
    active = reconcile_review_findings(
        None, [_finding(prose)], allow_resolution=True, head_sha="head-1",
    ).state
    loaded = parse_review_state(append_review_state("Current review", active))
    assert loaded.valid and loaded.state == active
    resolved = reconcile_review_findings(
        loaded.state, [], allow_resolution=True, head_sha="head-2",
    ).state

    comment = append_review_state("Current review", resolved)
    parsed = parse_review_state(comment)
    visible, marker = state_module.split_review_state_marker(comment)

    assert comment.count(state_module._STATE_MARKER_NAMESPACE) == 1
    assert parsed.valid and parsed.state == resolved
    assert marker
    assert r"<\!-- pr-agent-review-state -->" in visible
    assert "Preserve this explanation." in visible
    assert parsed.state["findings"][0]["body"] == prose
    assert parsed.state["findings"][0]["finding_id"] == active["findings"][0]["finding_id"]


def test_link_marker_roundtrip_and_confirmed_resolution_only():

    previous = reconcile_review_findings(None, [{"path": "a.py", "body": "issue"}],
                                         allow_resolution=True, head_sha="a").state
    body = append_review_state("review", previous, link_marker=True)
    assert "<!--" not in body
    assert parse_review_state(body, link_marker=True).state == previous
    assert not parse_review_state(body + body, link_marker=True).valid
    assert not parse_review_state(body.rstrip() + "!", link_marker=True).valid
    result = reconcile_review_findings(previous, [], allow_resolution=True, head_sha="b", confirmed_ids=set())
    assert result.state["findings"][0]["state"] == "ACTIVE"
    key = previous["findings"][0]["finding_id"]
    result = reconcile_review_findings(previous, [], allow_resolution=True, head_sha="b", confirmed_ids={key})
    assert result.resolved_ids == (key,)


def test_state_only_link_with_appended_review_identity():
    from types import SimpleNamespace

    state = reconcile_review_findings(None, [_finding()], allow_resolution=True, head_sha="a").state
    body = append_review_state("", state, link_marker=True)
    provider = SimpleNamespace(supports_html_comment_markers=lambda: False)
    published = add_pr_review_identity(body, PRReviewIdentity.REGULAR.value, provider)
    assert parse_review_state(published, link_marker=True).state == state
    assert not parse_review_state(published + "\nUnexpected prose", link_marker=True).valid
    assert not parse_review_state(body + "\nArbitrary suffix", link_marker=True).valid
    assert not parse_review_state(published + "\n" + published, link_marker=True).valid


def test_link_state_rejects_budget_that_removes_entire_review_body():
    state = reconcile_review_findings(None, [_finding()], allow_resolution=True, head_sha="a").state
    marker_only = append_review_state("", state, link_marker=True)
    with pytest.raises(ValueError, match="review heading and state link"):
        append_review_state("## Review", state, len(marker_only), link_marker=True)


def test_confirmed_resolution_after_summary_already_advanced():
    initial = reconcile_review_findings(None, [_finding()], allow_resolution=True, head_sha="old").state
    key = initial["findings"][0]["finding_id"]
    pending = reconcile_review_findings(initial, [], allow_resolution=True, head_sha="new", confirmed_ids=set()).state
    for ids, complete in ((None, True), (set(), True), ({key}, False)):
        result = reconcile_review_findings(pending, [], allow_resolution=complete, head_sha="new", confirmed_ids=ids)
        assert result.resolved_ids == ()
    result = reconcile_review_findings(pending, [], allow_resolution=True, head_sha="new", confirmed_ids={key})
    assert result.resolved_ids == (key,)
    assert result.state["findings"][0]["resolved_head_sha"] == "new"
    for baseline in ("new", "", None):
        pending["findings"][0]["last_seen_head_sha"] = baseline
        result = reconcile_review_findings(pending, [], allow_resolution=True, head_sha="new", confirmed_ids={key})
        assert result.resolved_ids == ()


@pytest.mark.parametrize("version", ["#v2-", "#vx-", "", "#v1-!"])
def test_unknown_bitbucket_link_is_not_a_cold_start(version):
    parsed = parse_review_state(f"[pr-agent-review-state]: {version}", link_marker=True)
    assert parsed.present and not parsed.valid


def test_bitbucket_quoted_links_remain_prose():
    quote = "Example: [pr-agent-review-state]: #v1-quoted"
    active = reconcile_review_findings(None, [_finding(quote)], allow_resolution=True, head_sha="a").state
    resolved = reconcile_review_findings(active, [], allow_resolution=True, head_sha="b").state
    body = append_review_state(quote, resolved, link_marker=True, gfm_markdown=False)
    assert body.count("[pr-agent-review-state]:") == 1
    assert body.count("#v1-quoted") == 2
    assert parse_review_state(body, link_marker=True).state == resolved


def test_only_complete_confirmed_mode_reviews_retire_stale_findings():
    issues = [_finding(str(i)) for i in range(25)]
    state = reconcile_review_findings(None, issues, allow_resolution=True, head_sha="a").state
    for i, record in enumerate(state["findings"]):
        record["last_seen"] = f"2026-01-{i + 1:02d}"
    current = [state["findings"][0]]
    partial = reconcile_review_findings(state, current, allow_resolution=False, head_sha="b", confirmed_ids=set())
    assert len(partial.state["findings"]) == 25
    result = reconcile_review_findings(state, current, allow_resolution=True, head_sha="b", confirmed_ids=set())
    assert not result.resolved_ids
    assert {f["finding_id"] for f in result.state["findings"]} == {
        f["finding_id"] for f in current + state["findings"][-20:]
    }
    assert all(f["state"] == "ACTIVE" for f in result.state["findings"])


def test_link_budget_retires_large_absent_findings_before_current_ones():
    previous = reconcile_review_findings(None, [_finding("x" * 5000)], allow_resolution=True, head_sha="a").state
    result = reconcile_review_findings(previous, [_finding()], allow_resolution=True, head_sha="b",
                                       confirmed_ids=set(), link_budget=1200)
    assert [item["body"] for item in result.state["findings"]] == [_finding()["body"]]
    assert not result.resolved_ids
    body = append_review_state("## Review", result.state, max_chars=1250, link_marker=True)
    assert parse_review_state(body, link_marker=True).state == result.state
