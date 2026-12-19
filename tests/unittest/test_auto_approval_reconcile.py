"""PRReviewer reconciles the auto-approval once per /review run (issue #4698)."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.commands import pr_reviewer as pr_reviewer_module
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings


def _reviewer(verdict="no_concerns_found", model_fields=("no_concerns_found", "low"), provider=None):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider or MagicMock()
    reviewer.pr_url = "https://example/pr/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer._merge_recommendation_status = verdict
    reviewer._approval_model_fields = model_fields
    return reviewer


@pytest.fixture
def approval_on(monkeypatch):
    monkeypatch.setitem(get_settings().config, "enable_auto_approval", True)
    monkeypatch.setitem(get_settings().config, "publish_output", True)


def test_flag_off_touches_nothing(monkeypatch):
    monkeypatch.setitem(get_settings().config, "enable_auto_approval", False)
    reviewer = _reviewer()

    reviewer.auto_approve_logic()

    reviewer.git_provider.auto_approve.assert_not_called()
    reviewer.git_provider.revoke_auto_approval.assert_not_called()
    reviewer.git_provider.publish_comment.assert_not_called()


def test_clean_run_approves_with_the_verdict_in_the_body(approval_on):
    reviewer = _reviewer()
    reviewer.git_provider.auto_approve.return_value = True

    reviewer.auto_approve_logic(review_completed=True)

    reviewer.git_provider.auto_approve.assert_called_once()
    assert "no_concerns_found" in reviewer.git_provider.auto_approve.call_args.kwargs["body"]
    reviewer.git_provider.revoke_auto_approval.assert_not_called()


@pytest.mark.parametrize(
    ("verdict", "model_fields", "partial_error"),
    [
        ("needs_review", ("no_concerns_found", "low"), None),
        (None, ("no_concerns_found", "low"), None),
        ("no_concerns_found", (None, "low"), None),
        ("no_concerns_found", ("no_concerns_found", "low"), RuntimeError("fallbacks exhausted")),
    ],
)
def test_non_clean_run_dismisses_an_earlier_approval(approval_on, verdict, model_fields, partial_error):
    reviewer = _reviewer(verdict=verdict, model_fields=model_fields)

    reviewer.auto_approve_logic(partial_error, review_completed=True)

    reviewer.git_provider.auto_approve.assert_not_called()
    reviewer.git_provider.revoke_auto_approval.assert_called_once()


@pytest.mark.parametrize(("start", "end", "confidence", "valid"), [
    (1, 2, 7.5, True), (1, 2, 11, True), (0, 1, 8, False), (2, 1, 8, False),
    ("1", "2", 8, True), (True, 2, 8, False), (1, 2.0, 8, False),
])
def test_chunk_findings_check_line_ranges_but_leave_confidence_to_the_filter(start, end, confidence, valid):
    reviewer = _reviewer()
    issue = {"relevant_file": "app.py", "issue_header": "Bug", "issue_content": "Missing check",
             "start_line": start, "end_line": end, "confidence": confidence}
    reviewer._chunked_results = {0: ("raw", {"review": {"key_issues_to_review": [issue]}}, "model")}

    assert reviewer._chunks_have_valid_findings() is valid
    assert issue["confidence"] == confidence


@pytest.mark.parametrize("gap", ["merge_recommendation", "risk_level", "key_issues_to_review", "invalid",
                                 "malformed", "unreadable", None])
def test_auto_approval_needs_a_valid_verdict_from_each_chunk(approval_on, gap):
    reviewer = _reviewer()
    reviewer.git_provider.auto_approve.return_value = True
    clean = {"merge_recommendation": "no_concerns_found", "risk_level": "low", "key_issues_to_review": []}
    second = dict(clean)
    if gap == "unreadable":
        reviewer._review_has_unreadable_files = True
    elif gap == "malformed":
        second["key_issues_to_review"] = ["SQL injection"]
    elif gap == "invalid":
        second["risk_level"] = "unknown"
    elif gap:
        del second[gap]
    reviewer._chunked_results = {0: ("a", {"review": clean}, "model"), 1: ("b", {"review": second}, "model")}

    reviewer.auto_approve_logic(review_completed=True)

    assert reviewer.git_provider.auto_approve.called is (gap is None)
    assert reviewer.git_provider.revoke_auto_approval.called is (gap is not None)


def test_refused_approval_dismisses(approval_on):
    reviewer = _reviewer()
    reviewer.git_provider.auto_approve.return_value = False

    reviewer.auto_approve_logic(review_completed=True)

    reviewer.git_provider.revoke_auto_approval.assert_called_once()


def test_approval_error_still_dismisses(approval_on):
    reviewer = _reviewer()
    reviewer.git_provider.auto_approve.side_effect = RuntimeError("unexpected")

    reviewer.auto_approve_logic(review_completed=True)

    reviewer.git_provider.revoke_auto_approval.assert_called_once()


def test_provider_error_is_logged_not_raised(approval_on):
    reviewer = _reviewer(verdict="needs_review")
    reviewer.git_provider.revoke_auto_approval.side_effect = RuntimeError("boom")

    reviewer.auto_approve_logic()


@pytest.mark.parametrize(
    ("overrides", "expected_verdict"),
    [
        pytest.param({}, "no_concerns_found", id="clean"),
        pytest.param({"chunk": None}, "needs_review", id="failed-chunk"),
        pytest.param({"chunk": None, "risk": "high"}, "changes_required", id="failed-chunk-with-veto"),
        pytest.param({"chunk": {"risk_level": None}}, "needs_review", id="missing-chunk-risk"),
        pytest.param({"chunk": {"merge_recommendation": None}}, "needs_review", id="missing-chunk-verdict"),
        pytest.param({"chunk": {"key_issues_to_review": ["bug"]}}, "needs_review", id="invalid-chunk-finding"),
        pytest.param({"chunk": {"risk_level": None}, "require_risk": False, "enable_approval": False},
                     "no_concerns_found", id="optional-chunk-risk"),
        pytest.param({"clipped": ["a.py"]}, "needs_review", id="clipped-single-call"),
        pytest.param({"omitted": ["a.py"]}, "needs_review", id="omitted-single-call"),
        pytest.param({"unreadable": True}, "needs_review", id="unreadable-single-call"),
        pytest.param({"chunk": {}, "omitted": ["a.py"]}, "needs_review", id="omitted-file"),
        pytest.param({"chunk": {}, "clipped": ["a.py"]}, "needs_review", id="clipped-file"),
        pytest.param({"chunk": {}, "unreadable": True}, "needs_review", id="unreadable-chunk-file"),
        pytest.param({"chunk": {}}, "no_concerns_found", id="complete-chunks"),
        pytest.param({"ci": "failed"}, "needs_review", id="failed-ci"),
        pytest.param({"ci": None}, "needs_review", id="unknown-ci"),
        pytest.param({"stale": True}, "needs_review", id="stale-head"),
        pytest.param({"human": False}, "needs_review", id="bot-author"),
        pytest.param({"filename": ".github/workflows/ci.yml"}, "needs_review", id="sensitive-path"),
        pytest.param({"patch": "@@ -1 +0,0 @@\n-    def run(self):"}, "needs_review", id="removed-method"),
        pytest.param({"edit_type": EDIT_TYPE.DELETED}, "needs_review", id="deleted-file"),
        pytest.param({"added": 101}, "needs_review", id="oversized-diff"),
        pytest.param({"recommendation": "needs_review"}, "needs_review", id="model-needs-review"),
        pytest.param({"risk": "high"}, "changes_required", id="model-high-risk"),
        pytest.param({"enable_approval": False}, "no_concerns_found", id="approval-off"),
        pytest.param({"publish": False}, "no_concerns_found", id="dry-run"),
        pytest.param({"require_verdict": False}, None, id="verdict-off"),
    ],
)
@pytest.mark.asyncio
async def test_run_reconciles_auto_approval_from_computed_verdict(monkeypatch, overrides, expected_verdict):
    settings = get_settings()
    publish = overrides.get("publish", True)
    enable_approval = overrides.get("enable_approval", True)
    require_verdict = overrides.get("require_verdict", True)
    monkeypatch.setitem(settings.config, "publish_output", publish)
    monkeypatch.setitem(settings.config, "enable_auto_approval", enable_approval)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings, "data", {})
    monkeypatch.setitem(settings.pr_reviewer, "require_merge_recommendation", require_verdict)
    monkeypatch.setitem(settings.pr_reviewer, "max_changed_lines", 100)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", "chunk" in overrides)
    monkeypatch.setitem(settings.pr_reviewer, "require_ticket_analysis_review", False)

    file = FilePatchInfo(
        base_file="",
        head_file="",
        patch=overrides.get("patch", "@@ -0,0 +1 @@\n+value = 1"),
        filename=overrides.get("filename", "app.py"),
        edit_type=overrides.get("edit_type", EDIT_TYPE.MODIFIED),
        content_fetch_failed=overrides.get("unreadable", False),
        num_plus_lines=overrides.get("added", 1),
        num_minus_lines=0,
    )
    provider = MagicMock()
    provider.get_files.return_value = [file.filename]
    provider.get_pr_file_paths.return_value = [file.filename]
    provider.get_diff_files.return_value = [file]
    provider.get_verdict_diff_files.return_value = [file]
    provider.get_head_ci_status.return_value = overrides.get("ci", "passed")
    provider.is_head_stale_against_base.return_value = overrides.get("stale", False)
    provider.are_all_authors_human.return_value = overrides.get("human", True)
    provider.should_publish_review_as_thread.return_value = False
    provider.auto_approve.return_value = True
    provider.revoke_auto_approval.return_value = True
    reviewer = _reviewer(verdict=None, model_fields=(None, None), provider=provider)
    reviewer.vars = {"require_merge_recommendation": require_verdict}
    reviewer.remaining_files_list = []

    async def reply(*args, **kwargs):
        if "chunk" in overrides:
            reviewer.vars["require_risk_assessment"] = overrides.get("require_risk", True)
            first = {"merge_recommendation": "no_concerns_found", "risk_level": overrides.get("risk", "low"),
                     "key_issues_to_review": []}
            reviewer._chunked_results = {0: ("a", {"review": first}, "model")}
            reviewer._chunked_patches_diff_list = ["a", "b"]
            reviewer._chunked_primary_model = "model"
            reviewer._chunked_remaining_files_list = overrides.get("omitted", [])
            reviewer._chunked_partial_files_list = overrides.get("clipped", [])
            if overrides["chunk"] is None:
                raise RuntimeError("second chunk failed")
            reviewer._chunked_results[1] = ("b", {"review": {**first, **overrides["chunk"]}}, "model")
            assert reviewer._merge_cached_review_chunks()
            return
        reviewer.remaining_files_list = overrides.get("omitted", [])
        reviewer.partial_files_list = overrides.get("clipped", [])
        reviewer.prediction = (
            "review:\n"
            f"  merge_recommendation: {overrides.get('recommendation', 'no_concerns_found')}\n"
            f"  risk_level: {overrides.get('risk', 'low')}\n"
            "  key_issues_to_review: []\n"
        )

    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", reply)

    await reviewer.run()

    assert reviewer._review_done
    assert reviewer._merge_recommendation_status == expected_verdict
    if "chunk" in overrides:
        provider.publish_merge_recommendation_status.assert_called_once_with(expected_verdict)
        assert reviewer.prediction_data["review"]["merge_recommendation"] == expected_verdict
    else:
        assert reviewer._review_published is publish
    writes = [
        name for name, *_ in provider.mock_calls
        if name in {"publish_comment", "auto_approve", "revoke_auto_approval"}
    ]
    if not publish:
        assert writes == []
    elif not enable_approval:
        assert writes == ["publish_comment"]
    elif expected_verdict == "no_concerns_found":
        assert writes == ["revoke_auto_approval", "publish_comment", "auto_approve"]
        assert "no_concerns_found" in provider.auto_approve.call_args.kwargs["body"]
    else:
        assert writes == ["revoke_auto_approval", "publish_comment", "revoke_auto_approval"]


@pytest.mark.asyncio
async def test_run_reconciles_once_on_the_path_that_does_not_publish(monkeypatch, approval_on):
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.auto_approve.return_value = True
    reviewer = _reviewer(provider=provider)
    reviewer.vars = {}
    reviewer.prediction = None

    def prepare():
        reviewer._merge_recommendation_status = "no_concerns_found"
        reviewer._approval_model_fields = ("no_concerns_found", "low")
        return "No major issues detected"

    reviewer._prepare_pr_review = prepare

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)
    monkeypatch.setitem(get_settings().config, "is_auto_command", False)
    monkeypatch.setitem(get_settings().pr_reviewer, "publish_output_no_suggestions", False)

    await reviewer.run()

    # The earlier approval is withdrawn when the run starts, and the new one is given only at its end.
    assert [name for name, *_ in provider.mock_calls
            if name in ("revoke_auto_approval", "auto_approve")] == ["revoke_auto_approval", "auto_approve"]
    assert "a new review started" in provider.revoke_auto_approval.call_args.args[0]


def test_files_left_out_of_the_review_dismiss(approval_on):
    reviewer = _reviewer()
    reviewer.remaining_files_list = ["big.py"]

    reviewer.auto_approve_logic(review_completed=True)

    reviewer.git_provider.auto_approve.assert_not_called()
    reviewer.git_provider.revoke_auto_approval.assert_called_once()


def test_dry_run_writes_nothing(monkeypatch, approval_on):
    monkeypatch.setitem(get_settings().config, "publish_output", False)
    reviewer = _reviewer(verdict="needs_review")

    reviewer.auto_approve_logic(review_completed=True)

    reviewer.git_provider.auto_approve.assert_not_called()
    reviewer.git_provider.revoke_auto_approval.assert_not_called()


@pytest.mark.asyncio
async def test_failed_run_withdraws_an_earlier_approval(monkeypatch, approval_on):
    provider = MagicMock()
    provider.get_files.side_effect = RuntimeError("provider down")
    reviewer = _reviewer(provider=provider)
    reviewer.vars = {}
    monkeypatch.setitem(get_settings().pr_reviewer, "publish_review_failure_comment", False)

    await reviewer.run()

    provider.auto_approve.assert_not_called()
    # Once when the run starts, and again when it ends without a clean verdict.
    assert provider.revoke_auto_approval.call_count == 2


@pytest.mark.asyncio
async def test_cancelled_publish_does_not_approve(monkeypatch, approval_on):
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.should_publish_review_as_thread.return_value = False
    provider.publish_comment.side_effect = asyncio.CancelledError()
    reviewer = _reviewer(provider=provider)
    reviewer.vars = {}
    reviewer.prediction = None

    def prepare():
        reviewer._merge_recommendation_status = "no_concerns_found"
        reviewer._approval_model_fields = ("no_concerns_found", "low")
        return "A major issue was detected"

    reviewer._prepare_pr_review = prepare
    reviewer._should_publish_review_no_suggestions = lambda _: True

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)
    monkeypatch.setitem(get_settings().pr_reviewer, "persistent_comment", False)

    with pytest.raises(asyncio.CancelledError):
        await reviewer.run()

    provider.auto_approve.assert_not_called()
    assert provider.revoke_auto_approval.call_count == 2


def _model_file(filename="app.py"):
    return FilePatchInfo(base_file="", head_file="", patch="@@ -0,0 +1 @@\n+value = 1", filename=filename,
                         edit_type=EDIT_TYPE.MODIFIED, num_plus_lines=1, num_minus_lines=0)


def _gitlab_change(new_path, old_path=None, **flags):
    return {"new_path": new_path, "old_path": old_path or new_path, "diff": "@@ -0,0 +1 @@\n+value = 1\n",
            "new_file": False, "deleted_file": False, "renamed_file": False, **flags}


@pytest.mark.parametrize(
    ("model_files", "verdict_files", "approves"),
    [
        pytest.param([_model_file()], [_model_file()], True, id="every-file-read"),
        pytest.param([_model_file()], [_model_file(), _model_file("vendor/lib.py")], False, id="github-ignored-file"),
        pytest.param([_model_file()], [_model_file(), _model_file("bun.lock")], False, id="github-filtered-type"),
        pytest.param([], [_model_file("vendor/lib.py")], False, id="github-every-file-ignored"),
        pytest.param(None, [_model_file()], False, id="model-diff-unavailable"),
        pytest.param([_model_file()], [_gitlab_change("app.py")], True, id="gitlab-every-file-read"),
        pytest.param([_model_file()], [_gitlab_change("app.py"), _gitlab_change("vendor/lib.py")], False,
                     id="gitlab-ignored-file"),
        pytest.param([_model_file("new.py")], [_gitlab_change("new.py", "old.py", renamed_file=True)], True,
                     id="gitlab-rename-read"),
        pytest.param([_model_file("vendor/lib.py")], [_model_file("vendor/lib.py"), _model_file("vendor\\lib.py")],
                     False, id="backslash-twin"),
        pytest.param([_model_file("vendor/lib.py")], [_model_file("vendor/lib.py"), _model_file("vendor/lib.py ")],
                     False, id="trailing-space-twin"),
        pytest.param([replace(_model_file("new.py"), old_filename="old.py")],
                     [replace(_model_file("new.py"), old_filename="old.py"), _model_file("old.py")], False,
                     id="github-recreated-at-renamed-path"),
        pytest.param([replace(_model_file("new.py"), old_filename="old.py")],
                     [_gitlab_change("new.py", "old.py", renamed_file=True), _gitlab_change("old.py", new_file=True)],
                     False, id="gitlab-recreated-at-renamed-path"),
    ],
)
@pytest.mark.asyncio
async def test_files_the_model_never_read_block_approval(monkeypatch, approval_on, model_files, verdict_files,
                                                         approves):
    settings = get_settings()
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings, "data", {})
    monkeypatch.setitem(settings.pr_reviewer, "require_merge_recommendation", True)
    monkeypatch.setitem(settings.pr_reviewer, "max_changed_lines", 100)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", False)
    monkeypatch.setitem(settings.pr_reviewer, "require_ticket_analysis_review", False)

    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.get_pr_file_paths.return_value = ["app.py"]
    provider.get_filtered_diff_file_names.return_value = []
    provider.get_diff_files.return_value = model_files
    provider.get_verdict_diff_files.return_value = verdict_files
    provider.get_head_ci_status.return_value = "passed"
    provider.is_head_stale_against_base.return_value = False
    provider.are_all_authors_human.return_value = True
    provider.should_publish_review_as_thread.return_value = False
    provider.auto_approve.return_value = True
    provider.revoke_auto_approval.return_value = True
    reviewer = _reviewer(verdict=None, model_fields=(None, None), provider=provider)
    reviewer.vars = {"require_merge_recommendation": True}
    reviewer.remaining_files_list = []

    async def reply(*args, **kwargs):
        reviewer.prediction = (
            "review:\n  merge_recommendation: no_concerns_found\n  risk_level: low\n  key_issues_to_review: []\n"
        )

    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", reply)

    await reviewer.run()

    assert reviewer._review_done
    assert provider.auto_approve.called is approves
