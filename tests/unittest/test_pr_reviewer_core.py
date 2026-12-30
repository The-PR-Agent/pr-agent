import asyncio
import copy
import gc
import json
import re
import threading
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from atlassian.bitbucket import Bitbucket
from requests.exceptions import ReadTimeout, RequestException
from starlette_context import request_cycle_context

from pr_agent.algo.comment_identity import PRReviewHeader, PRReviewIdentity
from pr_agent.algo.inline_comment_dedup import (
    body_with_markers,
    get_inline_comment_store,
    key_issue_body_with_markers,
    key_issue_fingerprint,
    key_issue_location_fingerprint,
    marker_fingerprints,
)
from pr_agent.algo.review_json_output import review_json_output_path
from pr_agent.algo.run_details import command_failed
from pr_agent.algo.token_budget import FallbackEligibleError
from pr_agent.algo.types import FilePatchInfo
from pr_agent.algo.utils import convert_to_markdown_v2
from pr_agent.commands.pr_reviewer import PRReviewer, _code_lines, _review_failure_comment
from pr_agent.config_loader import get_settings, safe_request_cycle_context
from pr_agent.git_providers.azuredevops_provider import AzureDevopsProvider
from pr_agent.git_providers.bitbucket_server_provider import BitbucketServerProvider
from pr_agent.git_providers.git_provider import (
    GitProvider,
    IncompleteBitbucketPullRequestFilesError,
    IncompletePullRequestFilesError,
)
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider

_VALID_PREDICTION = "review:\n  summary: prediction"


def _make_reviewer(git_provider=None):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = git_provider or MagicMock()
    reviewer.pr_url = "https://example/pr/1"
    return reviewer


def _make_prediction_reviewer(git_provider=None):
    reviewer = _make_reviewer(git_provider)
    reviewer.token_handler = MagicMock()
    reviewer.remaining_files_list = []
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.prediction = None
    return reviewer


def test_merge_recommendation_status_is_opt_in(monkeypatch):
    settings = get_settings()
    provider = MagicMock()
    reviewer = _make_reviewer(provider)
    reviewer._merge_recommendation_status = "needs_review"

    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", False)
    reviewer._publish_merge_recommendation_status()
    provider.publish_merge_recommendation_status.assert_not_called()

    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", True)
    reviewer._publish_merge_recommendation_status()
    provider.publish_merge_recommendation_status.assert_called_once_with("needs_review")

    provider.publish_merge_recommendation_status.reset_mock()
    monkeypatch.setitem(settings.config, "publish_output", False)
    reviewer._publish_merge_recommendation_status()
    provider.publish_merge_recommendation_status.assert_not_called()


@pytest.mark.asyncio
async def test_merge_recommendation_status_published_once_when_review_comment_suppressed(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = []
    provider.publish_merge_recommendation_status.return_value = True

    reviewer = _make_reviewer(provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}

    def prepare_review():
        reviewer._merge_recommendation_status = "no_concerns_found"
        return "## PR Reviewer Guide\n\nNo major issues detected"

    async def predict(*args, **kwargs):
        reviewer.prediction = "review:\n  key_issues_to_review: []\n"

    reviewer._prepare_pr_review = prepare_review
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)

    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", True)

    await reviewer._run_review()

    provider.publish_comment.assert_not_called()
    provider.publish_merge_recommendation_status.assert_called_once_with("no_concerns_found")


@pytest.mark.asyncio
async def test_merge_recommendation_status_error_does_not_skip_finalizer(monkeypatch, tmp_path):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    output = tmp_path / "review.json"
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = []
    provider.publish_merge_recommendation_status.side_effect = RuntimeError("status API down")

    reviewer = _make_reviewer(provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    expected = {"review": {"merge_recommendation": "no_concerns_found"}, "usage": {}}

    def prepare_review():
        reviewer._merge_recommendation_status = "no_concerns_found"
        reviewer._structured_review_data = expected
        return "## PR Reviewer Guide\n\nNo major issues detected"

    async def predict(*args, **kwargs):
        reviewer.prediction = "review:\n  key_issues_to_review: []\n"

    reviewer._prepare_pr_review = prepare_review
    reviewer.auto_approve_logic = MagicMock()
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)

    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", True)

    token = review_json_output_path.set(str(output))
    try:
        await reviewer._run_review()
    finally:
        review_json_output_path.reset(token)

    provider.publish_merge_recommendation_status.assert_called_once_with("no_concerns_found")
    reviewer.auto_approve_logic.assert_called_once_with(None, review_completed=True)
    assert json.loads(output.read_text(encoding="utf-8")) == expected


@pytest.mark.asyncio
async def test_pr_review_json_is_written_after_publication(monkeypatch, tmp_path):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    output = tmp_path / "review.json"
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.should_publish_review_as_thread.return_value = False

    def publish_comment(*args, **kwargs):
        if not kwargs.get("is_temporary"):
            assert not output.exists()

    provider.publish_comment.side_effect = publish_comment

    reviewer = _make_reviewer(provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._should_publish_review_no_suggestions = lambda _: True
    expected = {"review": {"merge_recommendation": "needs_review"}, "usage": {}}

    def prepare_review():
        reviewer._structured_review_data = expected
        return "## Review"

    async def predict(*args, **kwargs):
        reviewer.prediction = "review: valid"

    reviewer._prepare_pr_review = prepare_review
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)
    settings = get_settings()
    previous_publish = settings.config.publish_output
    previous_persistent = settings.pr_reviewer.persistent_comment
    token = review_json_output_path.set(str(output))
    try:
        settings.config.publish_output = True
        settings.pr_reviewer.persistent_comment = False
        await reviewer.run()
    finally:
        review_json_output_path.reset(token)
        settings.config.publish_output = previous_publish
        settings.pr_reviewer.persistent_comment = previous_persistent

    assert json.loads(output.read_text(encoding="utf-8")) == expected
    provider.publish_comment.assert_any_call("## Review")


def _make_moved_head_reviewer(monkeypatch, *, head_current):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = []
    provider.get_pr_head_sha.return_value = "abc123"
    provider.is_pr_head_current.return_value = head_current
    provider.should_publish_review_as_thread.return_value = False

    reviewer = _make_reviewer(provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._prepare_pr_review = MagicMock(return_value="## Review")

    async def predict(*args, **kwargs):
        reviewer.prediction = "review:\n  key_issues_to_review: []\n"

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)
    return reviewer, provider


@pytest.mark.asyncio
async def test_review_skipped_when_head_moves_during_model_call(monkeypatch):
    # Issue #5270: a push during the model call must not publish a summary that
    # describes a commit which is no longer the head.
    reviewer, provider = _make_moved_head_reviewer(monkeypatch, head_current=False)

    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", True)

    await reviewer._run_review()

    reviewer._prepare_pr_review.assert_not_called()
    provider.publish_comment.assert_not_called()
    provider.publish_persistent_comment.assert_not_called()
    assert reviewer._review_done is True


@pytest.mark.asyncio
async def test_review_publishes_when_head_is_current(monkeypatch):
    reviewer, provider = _make_moved_head_reviewer(monkeypatch, head_current=True)

    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", False)
    reviewer._should_publish_review_no_suggestions = lambda _: True

    await reviewer._run_review()

    reviewer._prepare_pr_review.assert_called_once()
    provider.publish_comment.assert_any_call("## Review")


@pytest.mark.asyncio
async def test_review_publishes_when_head_cannot_be_verified(monkeypatch):
    # An unverifiable live head keeps the current behaviour instead of dropping
    # a review on a transient provider error.
    reviewer, provider = _make_moved_head_reviewer(monkeypatch, head_current=None)

    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", False)
    reviewer._should_publish_review_no_suggestions = lambda _: True

    await reviewer._run_review()

    reviewer._prepare_pr_review.assert_called_once()
    provider.publish_comment.assert_any_call("## Review")


def test_github_is_pr_head_current_detects_moved_head():
    provider = GithubProvider.__new__(GithubProvider)
    provider._pr_revision_loaded = ("abc123", "base123")
    provider._get_pr = lambda: SimpleNamespace(
        head=SimpleNamespace(sha="def456"), base=SimpleNamespace(sha="base123"))

    assert provider.is_pr_head_current("abc123") is False


def test_github_is_pr_head_current_accepts_current_head():
    provider = GithubProvider.__new__(GithubProvider)
    provider._pr_revision_loaded = ("abc123", "base123")
    provider._get_pr = lambda: SimpleNamespace(
        head=SimpleNamespace(sha="abc123"), base=SimpleNamespace(sha="base123"))

    assert provider.is_pr_head_current("abc123") is True


def test_github_is_pr_head_current_returns_none_on_unreadable_pr():
    provider = GithubProvider.__new__(GithubProvider)
    provider._pr_revision_loaded = ("abc123", "base123")

    def _raise():
        raise RuntimeError("API down")

    provider._get_pr = _raise

    assert provider.is_pr_head_current("abc123") is None


def test_review_failure_comment_publishes_known_reason_without_raw_error():
    settings = get_settings()
    original = settings.pr_reviewer.get("publish_error_details", False)
    provider_error = RuntimeError(
        "AnthropicException: Your credit balance is too low; key=sk-ant-secret; request_id=req_sensitive"
    )
    review_error = RuntimeError("Failed to generate prediction with any model")
    review_error.__cause__ = provider_error
    try:
        settings.pr_reviewer.publish_error_details = True
        comment = _review_failure_comment(review_error)
    finally:
        settings.pr_reviewer.publish_error_details = original

    assert comment == (
        "Failed to review PR\n\n"
        "**Reason:** The model provider rejected the request because the API account has insufficient credits. "
        "Add credits, then retry the command."
    )
    assert "sk-ant-secret" not in comment
    assert "req_sensitive" not in comment


def test_review_failure_comment_does_not_publish_unknown_exception_text():
    settings = get_settings()
    original = settings.pr_reviewer.get("publish_error_details", False)
    try:
        settings.pr_reviewer.publish_error_details = True
        comment = _review_failure_comment(RuntimeError("Authorization: Bearer secret-token user@example.com"))
    finally:
        settings.pr_reviewer.publish_error_details = original

    assert comment == (
        "Failed to review PR\n\n"
        "**Reason:** PR-Agent encountered an unexpected internal error. "
        "Check the PR-Agent service logs for details."
    )
    assert "secret-token" not in comment
    assert "user@example.com" not in comment


def test_review_failure_comment_uses_configured_bot_display_name(monkeypatch):
    settings = get_settings()
    original = settings.pr_reviewer.get("publish_error_details", False)
    monkeypatch.setitem(settings.config, "bot_display_name", "Acme Bot")
    try:
        settings.pr_reviewer.publish_error_details = True
        comment = _review_failure_comment(RuntimeError("AuthenticationError: invalid api key"))
        unknown_comment = _review_failure_comment(RuntimeError("opaque provider failure"))
    finally:
        settings.pr_reviewer.publish_error_details = original

    assert "Acme Bot could not authenticate with the model provider" in comment
    assert "PR-Agent" not in comment
    assert unknown_comment == (
        "Failed to review PR\n\n"
        "**Reason:** Acme Bot encountered an unexpected internal error. "
        "Check the Acme Bot service logs for details."
    )


def test_non_authoritative_review_uses_configured_bot_display_name(monkeypatch):
    default_review = PRReviewer._as_non_authoritative_review("## Review\n\nBody")
    assert (
        "_PR-Agent could not safely update the persistent review. "
        "This standalone result will not replace the canonical review._"
    ) in default_review

    monkeypatch.setitem(get_settings().config, "bot_display_name", "Acme Bot")

    review = PRReviewer._as_non_authoritative_review("## Review\n\nBody")

    assert "_Acme Bot could not safely update the persistent review." in review
    assert "PR-Agent" not in review
    assert review.startswith("## Standalone PR Review\n\n")
    assert review.endswith("## Review\n\nBody")


def test_review_failure_comment_treats_quoted_false_as_disabled():
    settings = get_settings()
    original = settings.pr_reviewer.get("publish_error_details", False)
    try:
        settings.pr_reviewer.publish_error_details = "false"
        comment = _review_failure_comment(RuntimeError("Your credit balance is too low"))
    finally:
        settings.pr_reviewer.publish_error_details = original

    assert comment == "Failed to review PR"


@pytest.mark.asyncio
async def test_prepare_prediction_requests_remaining_files_and_preserves_tuple_result():
    reviewer = _make_prediction_reviewer()
    reviewer._get_prediction = AsyncMock(return_value=_VALID_PREDICTION)

    with patch(
        "pr_agent.commands.pr_reviewer.get_pr_diff",
        return_value=("diff", ["src/one.py", "docs/two.md"]),
    ) as get_pr_diff:
        await reviewer._prepare_prediction("model")

    get_pr_diff.assert_called_once_with(
        reviewer.git_provider,
        reviewer.token_handler,
        "model",
        add_line_numbers_to_hunks=True,
        disable_extra_lines=False,
        return_remaining_files=True,
        return_prepared=True,
        defer_file_notices=True,
    )
    assert reviewer.patches_diff == "diff"
    assert reviewer.remaining_files_list == ["src/one.py", "docs/two.md"]
    assert reviewer.prediction == _VALID_PREDICTION


@pytest.mark.asyncio
@pytest.mark.parametrize("request_scoped", [False, True], ids=["shared-settings", "request-settings"])
async def test_prepare_prediction_offloads_diff_only_with_request_settings(request_scoped):
    reviewer = _make_prediction_reviewer()
    reviewer._get_prediction = AsyncMock(return_value=_VALID_PREDICTION)
    settings = copy.deepcopy(get_settings()) if request_scoped else get_settings()
    seen = []
    loop_thread = threading.get_ident()

    def get_diff(*_args, **_kwargs):
        seen.append((threading.get_ident(), get_settings()))
        return "diff", ["src/one.py"]

    scope = request_cycle_context({"settings": settings}) if request_scoped else nullcontext()
    with scope, patch("pr_agent.commands.pr_reviewer.get_pr_diff", side_effect=get_diff) as get_pr_diff:
        await reviewer._prepare_prediction("model")

    get_pr_diff.assert_called_once()
    assert len(seen) == 1
    assert (seen[0][0] != loop_thread) is request_scoped
    assert seen[0][1] is settings
    assert reviewer.patches_diff == "diff"
    assert reviewer.remaining_files_list == ["src/one.py"]
    assert reviewer.prediction == _VALID_PREDICTION


def _clone_request_settings():
    base = get_settings(use_context=False)
    _ = base.config
    return copy.deepcopy(base)


def _make_run_review_reviewer(provider, prediction: str, *, reviewer_cls=PRReviewer):
    reviewer = reviewer_cls.__new__(reviewer_cls)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example/pr/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {"require_merge_recommendation": False}
    reviewer.prediction = None
    reviewer.prediction_data = None
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.review_chunk_count = 1
    reviewer.review_failed_chunk_count = 0
    reviewer.low_confidence_filtered_count = 0
    reviewer.alias_notice = ""
    reviewer._review_commit = None

    async def predict(*_args, **_kwargs):
        reviewer.prediction = prediction

    return reviewer, predict


@pytest.mark.asyncio
@pytest.mark.parametrize("request_scoped", [False, True], ids=["shared-settings", "request-settings"])
async def test_run_review_offloads_prepare_pr_review_only_with_request_settings(monkeypatch, request_scoped):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    diff_file = FilePatchInfo(
        base_file="x = 1\n",
        head_file="x = 2\n",
        patch="@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n",
        filename="app.py",
    )
    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = [diff_file]
    provider.get_pr_file_paths.return_value = ["app.py"]
    provider.get_filtered_diff_file_names.return_value = []
    provider.is_supported.side_effect = lambda cap: cap in {"gfm_markdown", "get_labels"}
    provider.supports_review_finding_state.return_value = False
    provider.supports_review_comment_identity.return_value = False
    provider.should_publish_review_as_thread.return_value = False

    events = []
    started = threading.Event()
    release = threading.Event()
    loop_thread = threading.get_ident()
    seen = []

    def fetch_labels(update=True):
        seen.append((threading.get_ident(), get_settings(), update))
        started.set()
        if request_scoped:
            assert release.wait(timeout=5)
        return []

    provider.get_pr_labels.side_effect = fetch_labels
    provider.publish_labels.side_effect = lambda labels: events.append(("labels", labels))
    provider.publish_comment.side_effect = lambda body, **_kw: events.append(("comment", body))

    prediction = (
        "review:\n"
        "  estimated_effort_to_review_[1-5]: 2, concise\n"
        "  relevant_tests: 'No'\n"
        "  possible_issues: 'No'\n"
        "  security_concerns: 'No'\n"
    )
    reviewer, predict = _make_run_review_reviewer(provider, prediction)
    reviewer._should_publish_review_no_suggestions = lambda _: True
    reviewer._deliver_sink_output = AsyncMock(side_effect=lambda: events.append(("sink", None)))

    settings = _clone_request_settings() if request_scoped else get_settings()
    if request_scoped:
        settings.config.publish_output = True
        settings.config.is_auto_command = True
        settings.pr_reviewer.persistent_comment = False
        settings.pr_reviewer.inline_key_issues = False
        settings.pr_reviewer.require_estimate_effort_to_review = True
        settings.pr_reviewer.require_security_review = False
        settings.pr_reviewer.enable_review_labels_effort = True
        settings.pr_reviewer.enable_review_labels_security = False
        settings.pr_reviewer.enable_help_text = False
    else:
        monkeypatch.setitem(settings.config, "publish_output", True)
        monkeypatch.setitem(settings.config, "is_auto_command", True)
        monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", False)
        monkeypatch.setitem(settings.pr_reviewer, "inline_key_issues", False)
        monkeypatch.setitem(settings.pr_reviewer, "require_estimate_effort_to_review", True)
        monkeypatch.setitem(settings.pr_reviewer, "require_security_review", False)
        monkeypatch.setitem(settings.pr_reviewer, "enable_review_labels_effort", True)
        monkeypatch.setitem(settings.pr_reviewer, "enable_review_labels_security", False)
        monkeypatch.setitem(settings.pr_reviewer, "enable_help_text", False)

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)

    scope = safe_request_cycle_context({"settings": settings}) if request_scoped else nullcontext()
    with scope:
        if request_scoped:
            task = asyncio.create_task(reviewer._run_review())
            try:
                # Confirm the event loop stays responsive while _prepare_pr_review blocks in the worker.
                await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=5)
                assert started.is_set()
                await asyncio.sleep(0)
                assert not task.done()
                release.set()
                await asyncio.wait_for(task, timeout=5)
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        else:
            await reviewer._run_review()

    assert len(seen) == 1
    assert (seen[0][0] != loop_thread) is request_scoped
    assert seen[0][1] is settings
    assert seen[0][2] is True
    assert [kind for kind, _ in events] == ["labels", "sink", "comment"]


@pytest.mark.asyncio
async def test_run_review_offloads_overridden_prepare_pr_review_hooks(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = MagicMock()
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = []
    provider.get_pr_file_paths.return_value = ["app.py"]
    provider.get_filtered_diff_file_names.return_value = []
    provider.is_supported.return_value = False
    provider.supports_review_finding_state.return_value = False
    provider.supports_review_comment_identity.return_value = False
    provider.should_publish_review_as_thread.return_value = False

    loop_thread = threading.get_ident()
    hook_threads = []

    class CustomReviewer(PRReviewer):
        def _prepare_review_finding_state(self, data: dict) -> None:
            hook_threads.append(("finding_state", threading.get_ident()))
            super()._prepare_review_finding_state(data)

        def _publish_key_issues_as_inline_comments(self, data: dict) -> dict:
            hook_threads.append(("inline", threading.get_ident()))
            return super()._publish_key_issues_as_inline_comments(data)

    prediction = (
        "review:\n"
        "  estimated_effort_to_review_[1-5]: 1, simple\n"
        "  key_issues_to_review:\n"
        "    - relevant_file: app.py\n"
        "      issue_header: Bug\n"
        "      issue_content: Fix it\n"
        "      start_line: 1\n"
        "      end_line: 1\n"
    )
    reviewer, predict = _make_run_review_reviewer(provider, prediction, reviewer_cls=CustomReviewer)
    reviewer._should_publish_review_no_suggestions = lambda _: True
    reviewer._deliver_sink_output = AsyncMock()

    settings = _clone_request_settings()
    settings.config.publish_output = True
    settings.config.is_auto_command = True
    settings.pr_reviewer.persistent_comment = False
    settings.pr_reviewer.inline_key_issues = True
    settings.pr_reviewer.enable_review_labels_effort = False
    settings.pr_reviewer.enable_review_labels_security = False
    settings.pr_reviewer.enable_help_text = False

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)

    with safe_request_cycle_context({"settings": settings}):
        await reviewer._run_review()

    assert [name for name, _ in hook_threads] == ["finding_state", "inline"]
    assert all(tid != loop_thread for _, tid in hook_threads)


@pytest.mark.asyncio
@pytest.mark.parametrize("block_stage", ["file_paths", "labels"])
async def test_run_review_cancellation_drains_real_prepare_pr_review_and_skips_writes(
    monkeypatch, tmp_path, block_stage
):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    output = tmp_path / "review.json"
    diff_file = FilePatchInfo(
        base_file="x = 1\n",
        head_file="x = 2\n",
        patch="@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n",
        filename="app.py",
    )
    provider = MagicMock()
    del provider.get_unfiltered_files
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = [diff_file]
    provider.get_filtered_diff_file_names.return_value = []
    provider.is_supported.side_effect = lambda cap: cap in {"gfm_markdown", "get_labels"}
    provider.supports_review_finding_state.return_value = False
    provider.supports_review_comment_identity.return_value = False
    provider.should_publish_review_as_thread.return_value = False
    provider.get_pr_url.return_value = "https://example/pr/1"
    provider.publish_comment.return_value = "progress-handle"

    started = threading.Event()
    release = threading.Event()
    events = []

    def wait_for_cancel():
        started.set()
        assert release.wait(timeout=5)
        events.append("worker_exit")

    def get_pr_file_paths():
        if block_stage == "file_paths":
            wait_for_cancel()
            return None
        return ["app.py"]

    def get_pr_labels(update=True):
        if block_stage == "labels":
            wait_for_cancel()
        return []

    provider.get_pr_file_paths.side_effect = get_pr_file_paths
    provider.get_pr_labels.side_effect = get_pr_labels
    provider.remove_comment.side_effect = lambda handle: events.append(("remove_comment", handle))

    prediction = (
        "review:\n"
        "  estimated_effort_to_review_[1-5]: 2, concise\n"
        "  relevant_tests: 'No'\n"
        "  possible_issues: 'No'\n"
        "  security_concerns: 'No'\n"
        "  merge_recommendation: ready_to_merge\n"
        "  risk_level: low\n"
    )
    reviewer, _ = _make_run_review_reviewer(provider, prediction)
    reviewer.vars = {"require_merge_recommendation": True}
    reviewer._should_publish_review_no_suggestions = lambda _: True
    reviewer._deliver_sink_output = AsyncMock()

    async def fail_with_partial_chunks(*_args, **_kwargs):
        raise RuntimeError("chunk 2 failed")

    def merge_cached_chunks():
        reviewer.prediction = prediction
        return True

    reviewer._merge_cached_review_chunks = merge_cached_chunks

    settings = _clone_request_settings()
    settings.config.publish_output = True
    settings.config.is_auto_command = False
    settings.config.propagate_command_errors = True
    settings.pr_reviewer.persistent_comment = False
    settings.pr_reviewer.inline_key_issues = False
    settings.pr_reviewer.require_estimate_effort_to_review = True
    settings.pr_reviewer.require_security_review = False
    settings.pr_reviewer.enable_review_labels_effort = True
    settings.pr_reviewer.enable_review_labels_security = False
    settings.pr_reviewer.enable_help_text = False
    settings.pr_reviewer.publish_merge_recommendation_status = True

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fail_with_partial_chunks)

    token = review_json_output_path.set(str(output))
    try:
        with safe_request_cycle_context({"settings": settings}):
            task = asyncio.create_task(reviewer._run_review())
            try:
                await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=5)
                assert started.is_set()
                task.cancel()
                # Cleanup must wait until the worker thread drains instead of racing with it.
                await asyncio.sleep(0.05)
                assert not task.done()
                assert events == []
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
            finally:
                release.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
    finally:
        review_json_output_path.reset(token)

    assert events == ["worker_exit", ("remove_comment", "progress-handle")]
    if block_stage == "file_paths":
        # Only _run_review()'s pre-prediction file check ran; the get_files() fallback after
        # get_pr_file_paths() returned None was skipped on cancellation.
        assert provider.get_files.call_count == 1
        provider.get_head_ci_status.assert_not_called()
        provider.is_head_stale_against_base.assert_not_called()
        provider.are_all_authors_human.assert_not_called()
        provider.publish_structured_review.assert_not_called()
    provider.publish_labels.assert_not_called()
    provider.publish_merge_recommendation_status.assert_not_called()
    reviewer._deliver_sink_output.assert_not_awaited()
    assert getattr(reviewer, "_pending_sink_output", None) is None
    # Only the initial temporary progress comment was published.
    assert provider.publish_comment.call_count == 1
    assert not output.exists()


@pytest.mark.asyncio
async def test_run_review_cancellation_during_inline_batch_skips_retries_and_verification(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    diff_file = FilePatchInfo(
        base_file="x = 1\ny = 2\n",
        head_file="x = 10\ny = 20\n",
        patch="@@ -1,2 +1,2 @@\n-x = 1\n-y = 2\n+x = 10\n+y = 20\n",
        filename="app.py",
    )
    provider = MagicMock()
    provider._inline_comment_store = None
    del provider.get_existing_inline_comment_fingerprints
    provider.get_files.return_value = ["app.py"]
    provider.get_diff_files.return_value = [diff_file]
    provider.get_pr_file_paths.return_value = ["app.py"]
    provider.get_filtered_diff_file_names.return_value = []
    provider.is_supported.return_value = False
    provider.supports_review_finding_state.return_value = False
    provider.supports_review_comment_identity.return_value = False
    provider.should_publish_review_as_thread.return_value = False
    provider.get_recent_inline_comment_bodies.return_value = []

    started = threading.Event()
    release = threading.Event()
    publish_sizes = []

    def publish_batch(comments):
        publish_sizes.append(len(comments))
        started.set()
        assert release.wait(timeout=5)
        return False

    provider.publish_code_suggestions.side_effect = publish_batch

    prediction = (
        "review:\n"
        "  estimated_effort_to_review_[1-5]: 2, concise\n"
        "  key_issues_to_review:\n"
        "    - relevant_file: app.py\n"
        "      issue_header: First\n"
        "      issue_content: Fix x\n"
        "      start_line: 1\n"
        "      end_line: 1\n"
        "    - relevant_file: app.py\n"
        "      issue_header: Second\n"
        "      issue_content: Fix y\n"
        "      start_line: 2\n"
        "      end_line: 2\n"
    )
    reviewer, predict = _make_run_review_reviewer(provider, prediction)
    reviewer._can_verify_inline_key_issue_publication = lambda: True
    reviewer._should_publish_review_no_suggestions = lambda _: True
    reviewer._deliver_sink_output = AsyncMock()

    settings = _clone_request_settings()
    settings.config.publish_output = True
    settings.config.is_auto_command = True
    settings.pr_reviewer.persistent_comment = False
    settings.pr_reviewer.inline_key_issues = True
    settings.pr_reviewer.enable_review_labels_effort = False
    settings.pr_reviewer.enable_review_labels_security = False
    settings.pr_reviewer.enable_help_text = False

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)
    monkeypatch.setattr(
        "pr_agent.algo.inline_comment_dedup.iter_existing_inline_comment_bodies",
        lambda _provider: iter(()),
    )

    with safe_request_cycle_context({"settings": settings}):
        task = asyncio.create_task(reviewer._run_review())
        try:
            await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=5)
            task.cancel()
            await asyncio.sleep(0.05)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    # Only the in-flight batch call ran; per-comment retries, post-publish verification,
    # and trailing markdown/sink work were skipped.
    assert publish_sizes == [2]
    provider.get_recent_inline_comment_bodies.assert_not_called()
    provider.get_latest_commit_url.assert_not_called()
    assert getattr(reviewer, "_pending_sink_output", None) is None


@pytest.mark.asyncio
async def test_run_prepare_pr_review_drains_worker_when_inner_task_cancelled(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = MagicMock()
    reviewer, _ = _make_run_review_reviewer(provider, _VALID_PREDICTION)

    loop = asyncio.get_running_loop()
    started = threading.Event()
    release = threading.Event()
    loop_callback_ran = threading.Event()
    events = []

    def slow_prepare():
        started.set()
        assert release.wait(timeout=5)
        # Verify the event loop remains unblocked while draining an independently cancelled inner task.
        loop.call_soon_threadsafe(loop_callback_ran.set)
        assert loop_callback_ran.wait(timeout=5)
        events.append("worker_exit")
        return "## Review"

    reviewer._prepare_pr_review = slow_prepare

    inner_tasks = []
    real_create_task = asyncio.create_task

    def capture_task(coro, *args, **kwargs):
        created = real_create_task(coro, *args, **kwargs)
        inner_tasks.append(created)
        return created

    monkeypatch.setattr(pr_reviewer_module.asyncio, "create_task", capture_task)

    settings = _clone_request_settings()
    with safe_request_cycle_context({"settings": settings}):
        outer = real_create_task(reviewer._run_prepare_pr_review())
        try:
            await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=5)
            assert len(inner_tasks) == 1
            inner_tasks[0].cancel()
            await asyncio.sleep(0.02)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(outer, timeout=5)
            events.append("after_outer_cancelled")
        finally:
            release.set()
            if not outer.done():
                outer.cancel()
                await asyncio.gather(outer, return_exceptions=True)

    assert loop_callback_ran.is_set()
    assert events == ["worker_exit", "after_outer_cancelled"]


@pytest.mark.asyncio
async def test_run_prepare_pr_review_cancellation_does_not_wait_for_saturated_executor():
    from concurrent.futures import ThreadPoolExecutor

    provider = MagicMock()
    reviewer, _ = _make_run_review_reviewer(provider, _VALID_PREDICTION)
    prepare_called = threading.Event()

    def prepare():
        prepare_called.set()
        return "## Review"

    reviewer._prepare_pr_review = prepare

    loop = asyncio.get_running_loop()
    blocker_started = loop.create_future()
    blocker_release = threading.Event()

    def occupy_pool():
        loop.call_soon_threadsafe(blocker_started.set_result, None)
        blocker_release.wait(timeout=5)

    executor = ThreadPoolExecutor(max_workers=1)
    previous_executor = loop._default_executor
    loop.set_default_executor(executor)
    settings = _clone_request_settings()
    try:
        blocker_future = loop.run_in_executor(None, occupy_pool)
        await asyncio.wait_for(blocker_started, timeout=5)

        with safe_request_cycle_context({"settings": settings}):
            task = asyncio.create_task(reviewer._run_prepare_pr_review())
            try:
                await asyncio.sleep(0.02)
                task.cancel()
                # Must unwind immediately while the executor is still saturated.
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        blocker_release.set()
        await asyncio.wait_for(blocker_future, timeout=5)
        # Drain any queued executor work before asserting _prepare_pr_review never ran.
        await asyncio.wait_for(loop.run_in_executor(None, lambda: None), timeout=5)
    finally:
        blocker_release.set()
        if previous_executor is None:
            loop._default_executor = None
        else:
            loop.set_default_executor(previous_executor)
        executor.shutdown(wait=True)

    assert not prepare_called.is_set()


@pytest.mark.asyncio
async def test_run_prepare_pr_review_propagates_worker_exception_unless_cancelled():
    provider = MagicMock()
    reviewer, _ = _make_run_review_reviewer(provider, _VALID_PREDICTION)

    def failing_prepare():
        raise RuntimeError("boom")

    reviewer._prepare_pr_review = failing_prepare
    settings = _clone_request_settings()
    with safe_request_cycle_context({"settings": settings}):
        with pytest.raises(RuntimeError, match="boom"):
            await reviewer._run_prepare_pr_review()

    started = threading.Event()
    release = threading.Event()

    def failing_after_cancel():
        started.set()
        assert release.wait(timeout=5)
        raise RuntimeError("boom after cancel")

    reviewer._prepare_pr_review = failing_after_cancel
    with safe_request_cycle_context({"settings": settings}):
        task = asyncio.create_task(reviewer._run_prepare_pr_review())
        try:
            await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=5)
            task.cancel()
            await asyncio.sleep(0.02)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
        finally:
            release.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_prepare_prediction_accepts_full_diff_string_when_token_budget_is_sufficient():
    reviewer = _make_prediction_reviewer()
    reviewer._get_prediction = AsyncMock(return_value=_VALID_PREDICTION)

    with patch("pr_agent.commands.pr_reviewer.get_pr_diff", return_value="diff"):
        await reviewer._prepare_prediction("model")

    assert reviewer.patches_diff == "diff"
    assert reviewer.remaining_files_list == []
    assert reviewer.prediction == _VALID_PREDICTION


@pytest.mark.asyncio
async def test_prepare_prediction_keeps_incremental_review_compatible_with_tuple_result():
    reviewer = _make_prediction_reviewer()
    reviewer.incremental = SimpleNamespace(is_incremental=True)
    reviewer._get_prediction = AsyncMock(return_value=_VALID_PREDICTION)

    with patch("pr_agent.commands.pr_reviewer.get_pr_diff", return_value=("diff", ["skipped.py"])):
        await reviewer._prepare_prediction("model")

    assert reviewer.patches_diff == "diff"
    assert reviewer.remaining_files_list == ["skipped.py"]
    assert reviewer.prediction == _VALID_PREDICTION


@pytest.mark.asyncio
async def test_prepare_prediction_skips_when_all_changed_files_are_filtered():
    reviewer = _make_prediction_reviewer()
    reviewer._get_prediction = AsyncMock(return_value=_VALID_PREDICTION)

    with patch("pr_agent.commands.pr_reviewer.get_pr_diff", return_value=("", [])):
        await reviewer._prepare_prediction("model")

    assert reviewer.patches_diff == ""
    assert reviewer.prediction is None
    reviewer._get_prediction.assert_not_awaited()


@pytest.mark.asyncio
async def test_prepare_prediction_keeps_fallback_when_filtered_files_remain():
    reviewer = _make_prediction_reviewer()
    reviewer._get_prediction = AsyncMock(return_value=_VALID_PREDICTION)

    with patch("pr_agent.commands.pr_reviewer.get_pr_diff", return_value=("", ["package-lock.json"])):
        with pytest.raises(FallbackEligibleError, match="No PR diff fits the /review request"):
            await reviewer._prepare_prediction("model")

    reviewer._get_prediction.assert_not_awaited()


@pytest.mark.asyncio
async def test_final_review_fit_rejects_untracked_diff_clipping():
    reviewer = _make_prediction_reviewer()
    reviewer.vars = {"diff": ""}
    reviewer.ai_handler = SimpleNamespace(chat_completion=AsyncMock())

    class ClippingBudget:
        def fit_prompt_variable(self, _variables, _name, optional_text, **_kwargs):
            assert _kwargs["require_full_text"] is True
            return SimpleNamespace(
                optional_text=optional_text[:-1],
                system_prompt="system",
                user_prompt="user",
            )

    with patch(
        "pr_agent.commands.pr_reviewer.AttemptTokenBudget.for_attempt",
        return_value=ClippingBudget(),
    ):
        with pytest.raises(ValueError, match="complete packed review diff"):
            await reviewer._get_prediction("fallback-model", "complete-diff")

    reviewer.ai_handler.chat_completion.assert_not_awaited()


def _render_review(reviewer, remaining_files, supports_gfm_markdown=False):
    reviewer.prediction = "review:\n  summary: test"
    reviewer.remaining_files_list = remaining_files
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.is_supported.return_value = supports_gfm_markdown
    reviewer.set_review_labels = MagicMock()

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"summary": "test"}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="original review"),
    ):
        return reviewer._prepare_pr_review()


def test_prepare_pr_review_appends_complete_coverage_footer():
    reviewer = _make_prediction_reviewer()
    settings = get_settings()
    original_enable_review_coverage_footer = settings.pr_reviewer.enable_review_coverage_footer

    try:
        settings.pr_reviewer.enable_review_coverage_footer = True
        review = _render_review(reviewer, ["src/one.py", "nested/two.md"])
    finally:
        settings.pr_reviewer.enable_review_coverage_footer = original_enable_review_coverage_footer

    assert review.startswith("original review")
    assert "⚠️ **Review coverage:**" in review
    assert "- `src/one.py`" in review
    assert "- `nested/two.md`" in review
    assert "\n\n<hr>\n\n" in review
    assert "\n\n---\n\n" not in review


def test_prepare_pr_review_hides_coverage_footer_when_disabled():
    reviewer = _make_prediction_reviewer()
    settings = get_settings()
    original_enable_review_coverage_footer = settings.pr_reviewer.enable_review_coverage_footer

    try:
        settings.pr_reviewer.enable_review_coverage_footer = False
        review = _render_review(reviewer, ["skipped.py"])
    finally:
        settings.pr_reviewer.enable_review_coverage_footer = original_enable_review_coverage_footer

    assert review == "original review"
    assert "Review coverage" not in review


def test_prepare_pr_review_places_coverage_footer_before_help_text():
    reviewer = _make_prediction_reviewer()
    settings = get_settings()
    original_enable_review_coverage_footer = settings.pr_reviewer.enable_review_coverage_footer
    original_enable_help_text = settings.pr_reviewer.enable_help_text

    try:
        settings.pr_reviewer.enable_review_coverage_footer = True
        settings.pr_reviewer.enable_help_text = True
        with patch("pr_agent.commands.pr_reviewer.HelpMessage.get_review_usage_guide", return_value="help text"):
            review = _render_review(reviewer, ["skipped.py"], supports_gfm_markdown=True)
    finally:
        settings.pr_reviewer.enable_review_coverage_footer = original_enable_review_coverage_footer
        settings.pr_reviewer.enable_help_text = original_enable_help_text

    assert review.index("⚠️ **Review coverage:**") < review.index("help text")


def test_prepare_pr_review_leaves_original_content_unchanged_without_remaining_files():
    reviewer = _make_prediction_reviewer()

    review = _render_review(reviewer, [])

    assert review == "original review"
    assert "Review coverage" not in review


def test_prepare_pr_review_warns_on_invalid_model_output_without_changing_markdown():
    reviewer = _make_prediction_reviewer()
    reviewer.prediction = "review:\n  key_issues_to_review: wrong"
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.is_supported.return_value = False
    reviewer.set_review_labels = MagicMock()

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"key_issues_to_review": "wrong"}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="original review"),
        patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger,
    ):
        review = reviewer._prepare_pr_review()

    assert review == "original review"
    get_logger.return_value.warning.assert_called_once()
    warning = get_logger.return_value.warning.call_args.kwargs
    assert warning["artifact"] == {"field": "review.key_issues_to_review", "value": "wrong"}


def test_prepare_pr_review_does_not_warn_for_valid_model_output():
    reviewer = _make_prediction_reviewer()
    reviewer.prediction = "review:\n  key_issues_to_review: []"
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.is_supported.return_value = False
    reviewer.set_review_labels = MagicMock()

    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"key_issues_to_review": []}}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="original review"),
        patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger,
    ):
        review = reviewer._prepare_pr_review()

    assert review == "original review"
    get_logger.return_value.warning.assert_not_called()


def test_review_schema_requires_enabled_prompt_fields_only():
    reviewer = _make_prediction_reviewer()
    reviewer.vars = {"require_tests": True}
    with patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger:
        assert reviewer._validate_review_schema({"review": {"key_issues_to_review": []}}) is False

    warning = get_logger.return_value.warning.call_args.kwargs
    assert warning["artifact"] == {"field": "review.relevant_tests", "value": None}

    reviewer.vars = {"require_tests": False}
    get_logger.return_value.warning.reset_mock()
    assert reviewer._validate_review_schema({"review": {"key_issues_to_review": []}}) is True
    get_logger.return_value.warning.assert_not_called()


def test_load_review_yaml_preserves_failure_modes_during_scalar_repair():
    prediction = """review:
  security_concerns: Risk: unexpected input
  key_issues_to_review: []
  failure_modes:
    - what: Lost update
      where: app.py:10
      trigger: Concurrent requests
      detected_by: A failing test
      covered_in_this_pr: false
"""
    review = PRReviewer._load_review_yaml(prediction)["review"]

    assert review["security_concerns"].strip() == "Risk: unexpected input"
    assert review["failure_modes"] == [{
        "what": "Lost update",
        "where": "app.py:10",
        "trigger": "Concurrent requests",
        "detected_by": "A failing test",
        "covered_in_this_pr": False,
    }]
    assert review["failure_modes"][0]["covered_in_this_pr"] is False


def test_review_yaml_with_fix_block_scalars_loads():
    prediction = """review:
  key_issues_to_review:
    - relevant_file: |
        src/app.py
      issue_header: |
        Possible Bug
      issue_content: |
        The lock is never released.
      start_line: 4
      end_line: 5
      existing_code: |
        lock.acquire()  # take it
      improved_code: |
        with lock:  # release on exit
            data = {"key": 1}
  security_concerns: |
    No
"""
    issue = PRReviewer._load_review_yaml(prediction)["review"]["key_issues_to_review"][0]

    assert issue["existing_code"] == "lock.acquire()  # take it\n"
    assert issue["improved_code"] == 'with lock:  # release on exit\n    data = {"key": 1}\n'


@pytest.mark.parametrize("enabled", [False, True])
def test_review_schema_requires_failure_modes_only_when_enabled(enabled):
    reviewer = _make_reviewer()
    reviewer.vars = {"require_failure_modes": enabled}
    assert reviewer._validate_review_schema({"review": {"key_issues_to_review": []}}) is not enabled
    assert reviewer._validate_review_schema({"review": {"key_issues_to_review": [], "failure_modes": []}}) is True


@pytest.mark.parametrize("enabled", [False, True])
async def test_failure_modes_reach_output_consumers_only_when_enabled(enabled):
    reviewer = _make_prediction_reviewer()
    reviewer.vars = {"require_failure_modes": enabled}
    mode = {"what": "Partial write", "where": "app.py:save", "trigger": "Write fails",
            "detected_by": "Write failure test", "covered_in_this_pr": False}
    modes = [{**mode, "what": name} for name in ("Partial write", "Stale read", "Lost retry", "Missing receipt")]
    raw_modes = [{**mode, "covered_in_this_pr": "false"}, "bad", modes[0], modes[0], *modes[1:]]
    reviewer.prediction = "unused prediction"
    data = {"review": {"key_issues_to_review": [], "failure_modes": raw_modes}}
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.is_supported.return_value = False
    reviewer.set_review_labels = MagicMock()
    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value=data),
        patch("pr_agent.commands.pr_reviewer.github_action_output") as action_output,
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="review") as render,
        patch("pr_agent.commands.pr_reviewer.push_outputs_async") as push,
    ):
        reviewer._prepare_pr_review()
        await reviewer._deliver_sink_output()
    assert ("failure_modes" in action_output.call_args.args[0]["review"]) is enabled
    assert ("failure_modes" in reviewer.git_provider.publish_structured_review.call_args.args[0]["review"]) is enabled
    assert ("failure_modes" in render.call_args.args[0]["review"]) is enabled
    if push.called:
        assert ("failure_modes" in push.call_args.kwargs["payload"]) is enabled
    if enabled:
        expected = modes[:3]
        assert action_output.call_args.args[0]["review"]["failure_modes"] == expected
        assert reviewer.git_provider.publish_structured_review.call_args.args[0]["review"]["failure_modes"] == expected
        assert render.call_args.args[0]["review"]["failure_modes"] == expected
        if push.called:
            assert push.call_args.kwargs["payload"]["failure_modes"] == expected


@pytest.mark.parametrize("enabled", [False, True])
async def test_artifact_findings_reach_output_consumers_only_when_enabled(enabled):
    reviewer = _make_prediction_reviewer()
    reviewer.vars = {"require_artifact_findings": enabled,
                     "artifact_context": {"content": "FAILED tests/test_a.py::test_save - KeyError"}}
    quoted = {"kind": "test_failure", "fact": "test_save fails.", "evidence": "FAILED tests/test_a.py::test_save"}
    invented = {**quoted, "evidence": "FAILED tests/test_b.py::test_load"}
    reviewer.prediction = "unused prediction"
    data = {"review": {"key_issues_to_review": [], "artifact_findings": [quoted, "bad", invented]}}
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.is_supported.return_value = False
    reviewer.set_review_labels = MagicMock()
    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value=data),
        patch("pr_agent.commands.pr_reviewer.github_action_output") as action_output,
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="review") as render,
        patch("pr_agent.commands.pr_reviewer.push_outputs_async"),
    ):
        reviewer._prepare_pr_review()
        await reviewer._deliver_sink_output()
    assert ("artifact_findings" in action_output.call_args.args[0]["review"]) is enabled
    assert ("artifact_findings" in render.call_args.args[0]["review"]) is enabled
    if enabled:
        assert render.call_args.args[0]["review"]["artifact_findings"] == [
            {**quoted, "quoted": True}, {**invented, "quoted": False}]


def test_review_schema_allows_fields_requested_through_extra_instructions():
    reviewer = _make_prediction_reviewer()
    with patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger:
        assert reviewer._validate_review_schema({
            "review": {"key_issues_to_review": [], "pipeline_status": [{"job": "unit", "status": "failed"}]},
        }) is True

    get_logger.return_value.warning.assert_not_called()


def test_review_schema_reports_none_for_missing_fields():
    reviewer = _make_prediction_reviewer()
    with patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger:
        assert reviewer._validate_review_schema({"review": {}}) is False

    warning = get_logger.return_value.warning.call_args.kwargs
    assert warning["artifact"]["field"] == "review.key_issues_to_review"
    assert warning["artifact"]["value"] is None


def test_review_schema_logs_all_pydantic_validation_errors():
    reviewer = _make_prediction_reviewer()
    with patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger:
        assert reviewer._validate_review_schema({"review": {
            "key_issues_to_review": [],
            "risk_level": "critical",
            "merge_recommendation": "approve",
        }}) is False

    warnings = [call.kwargs for call in get_logger.return_value.warning.call_args_list]
    logged_fields = [w["artifact"]["field"] for w in warnings]
    assert "review.risk_level" in logged_fields
    assert "review.merge_recommendation" in logged_fields


def test_review_schema_runs_require_checks_when_pydantic_validation_fails():
    reviewer = _make_prediction_reviewer()
    reviewer.vars = {"require_score": True}
    with patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger:
        assert reviewer._validate_review_schema({
            "review": {
                "key_issues_to_review": [],
                "risk_level": "critical",
            }
        }) is False

    warnings = [call.kwargs for call in get_logger.return_value.warning.call_args_list]
    logged_fields = [w["artifact"]["field"] for w in warnings]
    assert "review.risk_level" in logged_fields
    assert "review.score" in logged_fields


def test_review_schema_logs_all_missing_required_fields():
    reviewer = _make_prediction_reviewer()
    reviewer.vars = {"require_score": True, "require_tests": True}
    with patch("pr_agent.commands.pr_reviewer.get_logger") as get_logger:
        assert reviewer._validate_review_schema({"review": {"key_issues_to_review": []}}) is False

    warnings = [call.kwargs for call in get_logger.return_value.warning.call_args_list]
    logged_fields = [w["artifact"]["field"] for w in warnings]
    assert "review.score" in logged_fields
    assert "review.relevant_tests" in logged_fields


def test_prepare_pr_review_limits_coverage_footer_to_50_files():
    reviewer = _make_prediction_reviewer()
    remaining_files = [f"file_{index}.py" for index in range(51)]

    review = _render_review(reviewer, remaining_files)

    assert review.count("- `file_") == 50
    assert "- `file_0.py`" in review
    assert "- `file_49.py`" in review
    assert "- `file_50.py`" not in review


def test_prepare_pr_review_reports_number_of_files_beyond_coverage_limit():
    reviewer = _make_prediction_reviewer()
    remaining_files = [f"file_{index}.py" for index in range(53)]

    review = _render_review(reviewer, remaining_files)

    assert "... and 3 more" in review
    assert "- `file_50.py`" not in review


def _key_issue(**overrides):
    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Issue",
        "issue_content": "The new branch never releases the lock.",
        "start_line": 2,
        "end_line": 3,
    }
    issue.update(overrides)
    return issue


def _reviewer_with_findings(
    *issues, head_file="one\ntwo\nthree\nfour\n", patch="", head_file_is_complete=True
):
    git_provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    git_provider.azure_devops_client = MagicMock()
    git_provider.azure_devops_client.get_threads.return_value = []
    git_provider.repo_slug = "repo"
    git_provider.workspace_slug = "project"
    git_provider.pr_num = 1
    git_provider.get_diff_files = MagicMock()
    git_provider.get_diff_files.return_value = [
        FilePatchInfo(
            base_file="",
            head_file=head_file,
            patch=patch,
            filename="app.py",
            head_file_is_complete=head_file_is_complete,
        )
    ]
    git_provider.publish_code_suggestions = MagicMock(return_value=True)
    git_provider.max_comment_chars = None
    git_provider._inline_comment_store = None
    reviewer = _make_reviewer(git_provider)
    reviewer._published_inline_key_issue_fingerprints = MagicMock(
        side_effect=lambda _store, fingerprints: fingerprints
    )
    return reviewer, {"review": {"key_issues_to_review": list(issues)}}


def _published_comment(git_provider):
    published = git_provider.publish_code_suggestions.call_args_list[0].args[0]
    assert len(published) == 1
    return published[0]


def test_key_issues_are_published_on_their_lines_and_leave_the_summary():
    reviewer, data = _reviewer_with_findings(_key_issue())

    result = reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert comment["relevant_file"] == "app.py"
    assert comment["relevant_lines_start"] == 2
    assert comment["relevant_lines_end"] == 3
    assert "The new branch never releases the lock." in comment["body"]
    assert "```suggestion" not in comment["body"]
    assert "key_issues_to_review" not in result["review"]
    assert len(data["review"]["key_issues_to_review"]) == 1


def test_github_key_issue_is_published_inline_and_removed_from_summary():
    provider = GithubProvider.__new__(GithubProvider)
    provider.pr = MagicMock()
    provider.pr.get_comments.return_value = []
    provider.last_commit_id = "head-sha"
    provider.max_comment_chars = 65000
    provider.get_diff_files = MagicMock(return_value=[
        FilePatchInfo(base_file="", head_file="one\ntwo\nthree\nfour\n", patch="", filename="app.py")
    ])
    provider.validate_comments_inside_hunks = lambda comments: comments
    reviewer = _make_reviewer(provider)
    data = {"review": {"key_issues_to_review": [_key_issue()]}}

    result = reviewer._publish_key_issues_as_inline_comments(data)

    posted = provider.pr.create_review.call_args.kwargs["comments"]
    assert len(posted) == 1
    assert posted[0]["path"] == "app.py"
    assert "The new branch never releases the lock." in posted[0]["body"]
    assert "key_issues_to_review" not in result["review"]


def test_prepare_pr_review_does_not_publish_key_issues_inline_when_disabled(monkeypatch):
    reviewer = _make_prediction_reviewer()
    monkeypatch.setitem(get_settings().pr_reviewer, "inline_key_issues", False)
    reviewer._publish_key_issues_as_inline_comments = MagicMock()

    review = _render_review(reviewer, [])

    assert review == "original review"
    reviewer._publish_key_issues_as_inline_comments.assert_not_called()


def test_inline_key_issues_is_on_by_default():
    assert get_settings().pr_reviewer.inline_key_issues is True


def test_prepare_pr_review_publishes_key_issues_inline_when_enabled():
    reviewer = _make_prediction_reviewer()
    settings = get_settings()
    original_inline_key_issues = settings.pr_reviewer.get("inline_key_issues", False)
    reviewer._publish_key_issues_as_inline_comments = MagicMock(return_value={"review": {}})

    try:
        settings.pr_reviewer.inline_key_issues = True
        _render_review(reviewer, [])
    finally:
        settings.pr_reviewer.inline_key_issues = original_inline_key_issues

    reviewer._publish_key_issues_as_inline_comments.assert_called_once()


@pytest.mark.parametrize("issue", [
    _key_issue(relevant_file="not_in_the_diff.py"),
    _key_issue(start_line=0, end_line=0),
    _key_issue(start_line=3, end_line=2),
    _key_issue(start_line=40, end_line=41),
    _key_issue(issue_content=""),
])
def test_unanchorable_key_issue_stays_in_the_summary(issue):
    reviewer, data = _reviewer_with_findings(issue)

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert result["review"]["key_issues_to_review"] == [issue]


def test_key_issue_that_fails_to_publish_stays_in_the_summary():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue)
    reviewer.git_provider.publish_code_suggestions.return_value = False
    reviewer._published_inline_key_issue_fingerprints.side_effect = None
    reviewer._published_inline_key_issue_fingerprints.return_value = set()

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert result["review"]["key_issues_to_review"] == [issue]


def test_key_issue_that_cannot_be_verified_stays_in_the_summary():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue)
    reviewer._published_inline_key_issue_fingerprints.side_effect = None
    reviewer._published_inline_key_issue_fingerprints.return_value = set()

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert result["review"]["key_issues_to_review"] == [issue]


def test_key_issue_without_file_content_stays_in_the_summary():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue, head_file="")

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert result["review"]["key_issues_to_review"] == [issue]


def test_key_issue_is_not_published_when_the_provider_cannot_verify_it():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue)
    reviewer._can_verify_inline_key_issue_publication = MagicMock(return_value=False)

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert result is data


def test_gitlab_can_verify_inline_key_issue_publication():
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.mr = MagicMock()
    provider.mr.discussions.list.return_value = []
    provider.mr.notes.list.return_value = []
    provider.mr.draft_notes.list.return_value = []

    reviewer = _make_reviewer(provider)

    assert reviewer._can_verify_inline_key_issue_publication() is True


@pytest.mark.parametrize("as_review", [False, True])
def test_gitlab_unconfirmed_inline_write_only_prunes_published_findings(monkeypatch, as_review):
    provider = GitLabProvider.__new__(GitLabProvider)
    provider.RE_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[ ]?(.*)")
    provider.id_mr = 1
    provider.mr = MagicMock()
    provider.mr.discussions.list.return_value = []
    provider.mr.draft_notes.list.return_value = []
    drafts = []
    if as_review:
        def create_draft(payload):
            drafts.append(SimpleNamespace(note=payload["note"]))
            raise ReadTimeout("response lost after draft was queued")

        provider.mr.draft_notes.create.side_effect = create_draft
        provider.mr.draft_notes.list.side_effect = lambda **kwargs: list(drafts)
        provider.mr.draft_notes.bulk_publish.side_effect = RequestException("draft publication unavailable")
    else:
        provider.mr.discussions.create.side_effect = ReadTimeout("response lost after write")
    provider.resolve_outdated_inline_threads = MagicMock()
    provider.reconcile_code_suggestion_threads = MagicMock()
    provider.get_relevant_diff = MagicMock(return_value=SimpleNamespace(
        base_commit_sha="base", start_commit_sha="start", head_commit_sha="head"))
    provider.get_diff_files = MagicMock(return_value=[FilePatchInfo(
        base_file="", head_file="one\ntwo\nthree\nfour\n", filename="app.py",
        patch="@@ -1,4 +1,4 @@\n one\n two\n three\n four\n")])
    provider.max_comment_chars = None
    provider._inline_comment_store = None
    reviewer = _make_reviewer(provider)
    monkeypatch.setitem(get_settings().config, "persistent_inline_comments", False)
    monkeypatch.setitem(get_settings().gitlab, "publish_code_suggestions_as_review", as_review)

    result = reviewer._publish_key_issues_as_inline_comments({
        "review": {"key_issues_to_review": [_key_issue()]}})

    if as_review:
        assert result["review"]["key_issues_to_review"] == [_key_issue()]
        provider.mr.draft_notes.create.assert_called_once()
        assert len(drafts) == 1
    else:
        assert "key_issues_to_review" not in result["review"]
        provider.mr.discussions.create.assert_called_once()
        provider.mr.notes.create.assert_not_called()


def test_same_key_issue_on_different_lines_is_published_at_each_location():
    first = _key_issue(start_line=1, end_line=1)
    second = _key_issue(start_line=3, end_line=3)
    reviewer, data = _reviewer_with_findings(first, second)

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert reviewer.git_provider.publish_code_suggestions.call_count == 1
    assert len(reviewer.git_provider.publish_code_suggestions.call_args.args[0]) == 2
    assert "key_issues_to_review" not in result["review"]


def test_duplicate_key_issue_is_published_once():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue, issue.copy())

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert len(reviewer.git_provider.publish_code_suggestions.call_args.args[0]) == 1
    assert "key_issues_to_review" not in result["review"]


def test_key_issues_that_diverge_after_eighty_characters_are_both_published():
    prefix = "x" * 100
    first = _key_issue(issue_content=f"{prefix}a")
    second = _key_issue(issue_content=f"{prefix}b")
    reviewer, data = _reviewer_with_findings(first, second)

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert len(reviewer.git_provider.publish_code_suggestions.call_args.args[0]) == 2
    assert "key_issues_to_review" not in result["review"]


def test_unverified_duplicate_key_issue_stays_in_the_summary():
    issue = _key_issue()
    duplicate = issue.copy()
    reviewer, data = _reviewer_with_findings(issue, duplicate)
    reviewer._published_inline_key_issue_fingerprints.side_effect = None
    reviewer._published_inline_key_issue_fingerprints.return_value = set()

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert result is data
    assert result["review"]["key_issues_to_review"] == [issue, duplicate]


def test_batch_publish_failure_keeps_unverified_findings_in_the_summary():
    failing = _key_issue(issue_content="This one raises.")
    working = _key_issue(issue_content="This one publishes.", start_line=1, end_line=1)
    reviewer, data = _reviewer_with_findings(failing, working)
    reviewer.git_provider.publish_code_suggestions.side_effect = RuntimeError("API rejected the comments")
    reviewer._published_inline_key_issue_fingerprints.side_effect = None
    reviewer._published_inline_key_issue_fingerprints.return_value = set()

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert reviewer.git_provider.publish_code_suggestions.call_count == 3
    assert result["review"]["key_issues_to_review"] == [failing, working]


def test_batch_that_raises_retries_only_the_comments_it_did_not_post():
    posted = _key_issue(issue_content="This one was posted before the batch raised.")
    unposted = _key_issue(issue_content="This one was not.", start_line=1, end_line=1)
    reviewer, data = _reviewer_with_findings(posted, unposted)
    provider = reviewer.git_provider
    provider.publish_code_suggestions.side_effect = [RuntimeError("API died mid-batch"), True]

    def location(issue, start, end):
        body = f"**Possible Issue**\n\n{issue['issue_content']}"
        return key_issue_location_fingerprint(key_issue_fingerprint("app.py", body), start, end)

    posted_location = location(posted, 2, 3)
    reviewer._published_inline_key_issue_fingerprints.side_effect = [
        {posted_location}, {posted_location, location(unposted, 1, 1)}]

    result = reviewer._publish_key_issues_as_inline_comments(data)

    calls = provider.publish_code_suggestions.call_args_list
    assert [len(call.args[0]) for call in calls] == [2, 1]
    assert "This one was not." in calls[1].args[0][0]["body"]
    assert "key_issues_to_review" not in result["review"]


def test_review_sinks_receive_findings_published_inline(monkeypatch):
    monkeypatch.setitem(get_settings().config, "publish_output", True)
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = MagicMock()
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.publish_structured_review = None
    reviewer.pr_url = "https://example/pr/1"
    reviewer.token_handler = MagicMock()
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer.prediction_data = {"review": {"key_issues_to_review": [_key_issue()]}}
    reviewer.review_chunk_count = 1
    reviewer.review_failed_chunk_count = 0

    def publish_inline(data):
        data = copy.deepcopy(data)
        data["review"].pop("key_issues_to_review")
        return data

    reviewer._publish_key_issues_as_inline_comments = publish_inline
    with patch("pr_agent.commands.pr_reviewer.github_action_output"):
        summary = reviewer._prepare_pr_review()

    message_type, payload, markdown = reviewer._pending_sink_output
    assert "The new branch never releases the lock." not in summary
    assert payload["key_issues_to_review"] == [_key_issue()]
    assert "The new branch never releases the lock." in markdown


def test_failed_single_retry_does_not_stop_the_remaining_retries():
    first = _key_issue(issue_content="This one raises.")
    second = _key_issue(issue_content="This one publishes.", start_line=1, end_line=1)
    reviewer, data = _reviewer_with_findings(first, second)
    reviewer.git_provider.publish_code_suggestions.side_effect = [False, RuntimeError("rejected"), True]
    reviewer._published_inline_key_issue_fingerprints.side_effect = None
    reviewer._published_inline_key_issue_fingerprints.return_value = set()

    reviewer._publish_key_issues_as_inline_comments(data)

    assert reviewer.git_provider.publish_code_suggestions.call_count == 3


def test_existing_comment_load_failure_skips_inline_publishing():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue)
    reviewer.git_provider.azure_devops_client.get_threads.side_effect = RuntimeError("request failed")

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert result is data


def test_publish_without_a_success_record_keeps_findings_in_the_summary():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue)
    reviewer.git_provider.azure_devops_client.get_threads.return_value = []
    reviewer._published_inline_key_issue_fingerprints = (
        PRReviewer._published_inline_key_issue_fingerprints.__get__(reviewer)
    )

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert result["review"]["key_issues_to_review"] == [issue]


def test_existing_azure_thread_removes_finding_from_summary():
    reviewer, data = _reviewer_with_findings(_key_issue())
    body = "**Possible Issue**\n\nThe new branch never releases the lock."
    fingerprint = key_issue_fingerprint("app.py", body)
    reviewer.git_provider.azure_devops_client.get_threads.return_value = [
        SimpleNamespace(
            thread_context=SimpleNamespace(
                file_path="app.py",
                right_file_start=SimpleNamespace(line=2),
            ),
            comments=[SimpleNamespace(content=body_with_markers(body, fingerprint, None))],
        )
    ]

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert "key_issues_to_review" not in result["review"]


def test_recent_azure_post_is_verified_before_thread_listing_catches_up():
    reviewer, data = _reviewer_with_findings(_key_issue())
    reviewer.git_provider.publish_code_suggestions = (
        AzureDevopsProvider.publish_code_suggestions.__get__(reviewer.git_provider)
    )
    reviewer._published_inline_key_issue_fingerprints = (
        PRReviewer._published_inline_key_issue_fingerprints.__get__(reviewer)
    )

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert reviewer.git_provider.azure_devops_client.create_thread.call_count == 1
    assert "key_issues_to_review" not in result["review"]


def test_recent_azure_post_does_not_reload_threads_for_verification():
    reviewer, data = _reviewer_with_findings(_key_issue())
    reviewer.git_provider.publish_code_suggestions = (
        AzureDevopsProvider.publish_code_suggestions.__get__(reviewer.git_provider)
    )
    reviewer._published_inline_key_issue_fingerprints = (
        PRReviewer._published_inline_key_issue_fingerprints.__get__(reviewer)
    )

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert reviewer.git_provider.azure_devops_client.get_threads.call_count == 1
    assert "key_issues_to_review" not in result["review"]


def test_same_finding_at_failed_location_stays_in_the_summary():
    published = _key_issue(start_line=1, end_line=1)
    failed = _key_issue(start_line=3, end_line=3)
    reviewer, data = _reviewer_with_findings(published, failed)
    reviewer.git_provider.publish_code_suggestions = (
        AzureDevopsProvider.publish_code_suggestions.__get__(reviewer.git_provider)
    )
    reviewer.git_provider.azure_devops_client.create_thread.side_effect = [MagicMock(), RuntimeError("failed")]
    reviewer._published_inline_key_issue_fingerprints = (
        PRReviewer._published_inline_key_issue_fingerprints.__get__(reviewer)
    )

    result = reviewer._publish_key_issues_as_inline_comments(data)

    assert reviewer.git_provider.azure_devops_client.create_thread.call_count == 2
    assert result["review"]["key_issues_to_review"] == [failed]


def test_key_issue_already_anchored_on_the_pr_is_not_published_again():
    issue = _key_issue()
    reviewer, data = _reviewer_with_findings(issue)
    store = get_inline_comment_store(reviewer.git_provider)
    store.add(key_issue_fingerprint(
        "app.py", "**Possible Issue**\n\nThe new branch never releases the lock."
    ))

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert "key_issues_to_review" not in result["review"]


def test_key_issue_path_without_leading_slash_uses_azure_diff_path():
    reviewer, data = _reviewer_with_findings(_key_issue())
    reviewer.git_provider.get_diff_files.return_value[0].filename = "/app.py"

    reviewer._publish_key_issues_as_inline_comments(data)

    assert _published_comment(reviewer.git_provider)["relevant_file"] == "/app.py"


def test_key_issue_suggestion_fence_is_published_as_plain_code():
    issue = _key_issue(issue_content="Use this code:\n```suggestion\nlock.release()\n```")
    reviewer, data = _reviewer_with_findings(issue)

    reviewer._publish_key_issues_as_inline_comments(data)

    body = _published_comment(reviewer.git_provider)["body"]
    assert "```suggestion" not in body
    assert "```text" in body


def test_should_publish_review_no_suggestions_respects_config():
    reviewer = _make_reviewer()
    settings = get_settings()
    original_publish_no_suggestions = settings.pr_reviewer.publish_output_no_suggestions

    try:
        settings.pr_reviewer.publish_output_no_suggestions = False
        assert reviewer._should_publish_review_no_suggestions("No major issues detected") is False
        assert reviewer._should_publish_review_no_suggestions("A major issue was detected") is True

        settings.pr_reviewer.publish_output_no_suggestions = True
        assert reviewer._should_publish_review_no_suggestions("No major issues detected") is True
    finally:
        settings.pr_reviewer.publish_output_no_suggestions = original_publish_no_suggestions


@pytest.mark.asyncio
async def test_run_prefetches_diff_off_the_event_loop(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    started = threading.Event()
    release = threading.Event()
    fetch_thread_ids = []
    prefetched_file_ref = None
    retained_during_prediction = []

    def fetch_diff():
        nonlocal prefetched_file_ref
        fetch_thread_ids.append(threading.get_ident())
        started.set()
        assert release.wait(10)
        file = FilePatchInfo(base_file="", head_file="", patch="", filename="app.py")
        prefetched_file_ref = weakref.ref(file)
        return [file]

    async def predict(*args, **kwargs):
        # Let the completed worker future release its result before checking ownership.
        await asyncio.sleep(0)
        gc.collect()
        retained_during_prediction.append(prefetched_file_ref() is not None)

    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.get_diff_files.side_effect = fetch_diff
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", predict)
    monkeypatch.setitem(get_settings().config, "publish_output", False)

    run = asyncio.create_task(reviewer.run())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 5), 10)
        assert not run.done()
    finally:
        release.set()
        await asyncio.wait_for(run, 10)

    assert len(fetch_thread_ids) == 1
    assert fetch_thread_ids[0] != threading.get_ident()
    git_provider.get_diff_files.assert_called_once_with()
    assert retained_during_prediction == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_new_files", "valid_anchor"),
    [(False, True), (True, True), (False, False)],
    ids=["empty-incremental", "active-incremental", "fallback-full-review"],
)
async def test_run_extracts_tickets_only_when_incremental_review_proceeds(monkeypatch, has_new_files, valid_anchor):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    git_provider = MagicMock()
    # GitHub can return the full PR file list when its incremental file map is empty.
    git_provider.get_files.return_value = ["app.py"]
    git_provider.get_diff_files.return_value = [
        FilePatchInfo(base_file="", head_file="", patch="", filename="app.py")
    ]
    git_provider.unreviewed_files_map = {"app.py": "patch"} if has_new_files else {}
    previous_review_url = "https://example/pr/1#previous-review"
    git_provider.previous_review = SimpleNamespace(html_url=previous_review_url)
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(
        is_incremental=True, commits_range=[] if valid_anchor else None, last_seen_commit=None,
    )
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._load_previous_findings_context = MagicMock(return_value="Previous findings")
    git_provider.get_commit_messages.return_value = "1. Fix the parser"

    async def extract_tickets(provider, variables):
        variables["related_tickets"] = [{"ticket_url": "https://example/issues/42"}]

    async def predict(*args, **kwargs):
        extract.assert_awaited_once_with(git_provider, reviewer.vars)
        assert reviewer._raw_prompt_vars["related_tickets"] == reviewer.vars["related_tickets"]
        assert reviewer._raw_prompt_vars.get("commit_messages_str", "") == ("" if valid_anchor else "1. Fix the parser")
        if not valid_anchor:
            assert reviewer._raw_prompt_vars["previous_findings"] == "Previous findings"

    extract = AsyncMock(side_effect=extract_tickets)
    retry = AsyncMock(side_effect=predict)
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", extract)
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", retry)
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.config, "propagate_command_errors", True)
    monkeypatch.setitem(settings.pr_reviewer, "minimal_commits_for_incremental_review", 0)

    await reviewer.run()

    if has_new_files or not valid_anchor:
        extract.assert_awaited_once_with(git_provider, reviewer.vars)
        retry.assert_awaited_once()
        assert reviewer.incremental.is_incremental is valid_anchor
        git_provider.get_diff_files.assert_called_once_with()
    else:
        extract.assert_not_called()
        retry.assert_not_called()
        git_provider.get_diff_files.assert_not_called()
        git_provider.publish_comment.assert_called_once_with(
            "Incremental Review Skipped\n"
            f"No files were changed since the [previous PR Review]({previous_review_url})"
        )


@pytest.mark.asyncio
async def test_run_removes_its_progress_comment_when_quiet_output_suppresses_review(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._prepare_pr_review = lambda: "No major issues detected"

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "publish_output_no_suggestions": settings.pr_reviewer.publish_output_no_suggestions,
        "is_auto_command": settings.config.get("is_auto_command", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.pr_reviewer.publish_output_no_suggestions = False

        await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.pr_reviewer.publish_output_no_suggestions = original["publish_output_no_suggestions"]

    git_provider.publish_comment.assert_called_once_with("Preparing review...", is_temporary=True)
    git_provider.remove_comment.assert_called_once_with(progress_comment)
    git_provider.remove_initial_comment.assert_not_called()
    git_provider.publish_persistent_comment.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_filters_files", [True, False], ids=["provider-filter", "shared-filter"])
async def test_run_skips_without_recording_failure_when_all_changed_files_are_filtered(
    monkeypatch, provider_filters_files,
):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    # The no-files guard reads the unfiltered file list, so a lockfile-only PR still passes it.
    git_provider.get_files.return_value = ["package-lock.json"]
    git_provider.get_diff_files.return_value = [] if provider_filters_files else [
        FilePatchInfo(base_file="", head_file="", patch="", filename="package-lock.json")
    ]
    git_provider.diff_files = git_provider.get_diff_files.return_value
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        await prepare_fn("primary-model")

    extract_tickets = AsyncMock()
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", extract_tickets)
    monkeypatch.setattr(
        pr_reviewer_module,
        "fit_related_tickets_to_prompt_budget",
        lambda _pr, raw_vars, _system, _user, _model, **_kwargs: (raw_vars, MagicMock()),
    )
    monkeypatch.setattr(pr_reviewer_module, "get_pr_diff", MagicMock(return_value=("", [])))
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False

        await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]

    assert command_failed() is False
    extract_tickets.assert_not_awaited()
    git_provider.publish_comment.assert_called_once_with("Preparing review...", is_temporary=True)
    git_provider.remove_comment.assert_called_once_with(progress_comment)
    git_provider.publish_persistent_comment.assert_not_called()


@pytest.mark.asyncio
async def test_run_extracts_tickets_for_provisional_empty_diff(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = MagicMock()
    provider.get_files.return_value = ["src/ready.py"]
    provider.get_diff_files.return_value = []
    # GitLab keeps this unset until an empty diff has a verified change count.
    provider.diff_files = None
    reviewer = _make_reviewer(provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    extract_tickets = AsyncMock()
    retry = AsyncMock()
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", extract_tickets)
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", retry)
    monkeypatch.setitem(get_settings().config, "publish_output", False)

    await reviewer.run()

    extract_tickets.assert_awaited_once_with(provider, reviewer.vars)
    retry.assert_awaited_once()
    provider.get_diff_files.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("propagate_command_errors", [False, True])
@pytest.mark.parametrize(
    ("publish_review_failure_comment", "expect_failure_comment"),
    [(None, True), (False, False), ("false", False)],
    ids=["default", "disabled", "quoted-false"],
)
async def test_run_removes_its_progress_comment_when_review_generation_fails(
        monkeypatch, propagate_command_errors, publish_review_failure_comment, expect_failure_comment):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    review_error = RuntimeError("model unavailable")
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=review_error),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
        "publish_review_failure_comment": settings.pr_reviewer.get("publish_review_failure_comment", True),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = propagate_command_errors
        if publish_review_failure_comment is not None:
            settings.pr_reviewer.publish_review_failure_comment = publish_review_failure_comment

        if propagate_command_errors:
            with pytest.raises(RuntimeError, match="model unavailable") as exc_info:
                await reviewer.run()
            assert exc_info.value is review_error
        else:
            await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]
        settings.pr_reviewer.publish_review_failure_comment = original["publish_review_failure_comment"]

    expected_comments = [(("Preparing review...",), {"is_temporary": True})]
    if expect_failure_comment:
        expected_comments.append((("Failed to review PR",), {}))
    assert git_provider.publish_comment.call_args_list == expected_comments
    git_provider.remove_comment.assert_called_once_with(progress_comment)
    git_provider.remove_initial_comment.assert_not_called()
    assert command_failed() is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "incomplete_error_class", [IncompleteBitbucketPullRequestFilesError, IncompletePullRequestFilesError]
)
async def test_run_re_raises_incomplete_provider_diff_after_progress_cleanup(monkeypatch, incomplete_error_class):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    incomplete_diff_error = incomplete_error_class("incomplete aggregate diff")
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=incomplete_diff_error),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = False

        with pytest.raises(incomplete_error_class) as exc_info:
            await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]

    assert exc_info.value is incomplete_diff_error
    git_provider.remove_comment.assert_called_once_with(progress_comment)
    git_provider.publish_comment.assert_called_once_with("Preparing review...", is_temporary=True)


@pytest.mark.asyncio
async def test_run_publishes_sanitized_failure_reason_when_enabled(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    provider_error = RuntimeError("Your credit balance is too low; token=sk-ant-secret")
    review_error = RuntimeError("Failed to generate prediction with any model")
    review_error.__cause__ = provider_error
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=review_error),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
        "publish_error_details": settings.pr_reviewer.get("publish_error_details", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = False
        settings.pr_reviewer.publish_error_details = True

        await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]
        settings.pr_reviewer.publish_error_details = original["publish_error_details"]

    assert git_provider.publish_comment.call_args_list == [
        (("Preparing review...",), {"is_temporary": True}),
        ((
            "Failed to review PR\n\n"
            "**Reason:** The model provider rejected the request because the API account has insufficient credits. "
            "Add credits, then retry the command.",
        ), {}),
    ]
    git_provider.remove_comment.assert_called_once_with(progress_comment)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prediction", "expected_action_data"),
    [
        ("::: not : valid : yaml :::\n\t- [", {}),
        ("review: {}", {"review": {}}),
        ("review: [invalid]", {"review": ["invalid"]}),
    ],
    ids=["unparseable", "empty-review", "invalid-review-shape"],
)
@pytest.mark.parametrize("persistent_comment", [False, True])
@pytest.mark.parametrize("propagate_command_errors", [False, True])
async def test_run_does_not_publish_an_empty_review(
    monkeypatch,
    prediction,
    expected_action_data,
    persistent_comment,
    propagate_command_errors,
):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer.prediction_data = None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = prediction

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)
    action_output = MagicMock()
    push_output = AsyncMock()
    monkeypatch.setattr(pr_reviewer_module, "github_action_output", action_output)
    monkeypatch.setattr(pr_reviewer_module, "push_outputs_async", push_output)

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
        "persistent_comment": settings.pr_reviewer.persistent_comment,
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = propagate_command_errors
        settings.pr_reviewer.persistent_comment = persistent_comment

        if propagate_command_errors:
            with pytest.raises(ValueError, match="Failed to prepare review output"):
                await reviewer.run()
        else:
            await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]
        settings.pr_reviewer.persistent_comment = original["persistent_comment"]

    assert git_provider.publish_comment.call_args_list == [
        (("Preparing review...",), {"is_temporary": True}),
        (("Failed to review PR",), {}),
    ]
    git_provider.publish_persistent_comment.assert_not_called()
    git_provider.publish_structured_review.assert_not_called()
    action_output.assert_called_once_with(expected_action_data, "review")
    push_output.assert_not_called()
    git_provider.remove_comment.assert_called_once_with(progress_comment)


def test_github_action_output_uses_computed_merge_verdict():
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = MagicMock()
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.get_verdict_diff_files.return_value = []
    reviewer.git_provider.get_pr_file_paths.return_value = ["src/app.py"]
    reviewer.git_provider.get_filtered_diff_file_names.return_value = []
    reviewer.git_provider.is_supported.return_value = False
    reviewer.git_provider.publish_structured_review = None
    reviewer.pr_url = "https://example/pr/1"
    reviewer.token_handler = MagicMock()
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {"require_merge_recommendation": True}
    reviewer.prediction = (
        "review:\n"
        "  merge_recommendation: no_concerns_found\n"
        "  risk_level: low\n"
        "  key_issues_to_review: []\n"
    )
    reviewer.prediction_data = None
    reviewer.review_chunk_count = 1
    reviewer.review_failed_chunk_count = 0
    checks = [{"name": "CI status", "passed": False, "details": "failed"}]
    snapshots = []

    def snapshot_action_output(data, key_name):
        snapshots.append(copy.deepcopy(data))

    with (
        patch(
            "pr_agent.commands.pr_reviewer.github_action_output",
            side_effect=snapshot_action_output,
        ) as action_output,
        patch(
            "pr_agent.commands.pr_reviewer.compute_merge_verdict",
            return_value={"recommendation": "needs_review", "checks": checks, "decided_by": ["CI status"]},
        ),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="review"),
    ):
        reviewer._prepare_pr_review()

    action_output.assert_called_once()
    review = snapshots[0]["review"]
    assert review["merge_recommendation"] == "needs_review"
    assert review["merge_recommendation_checks"] == checks


@pytest.mark.asyncio
async def test_run_publishes_failure_result_when_progress_comment_has_no_handle(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.side_effect = [None, MagicMock()]
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=RuntimeError("model unavailable")),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = False

        await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]

    assert git_provider.publish_comment.call_args_list == [
        (("Preparing review...",), {"is_temporary": True}),
        (("Failed to review PR",), {}),
    ]
    git_provider.remove_comment.assert_not_called()
    git_provider.remove_initial_comment.assert_not_called()


@pytest.mark.asyncio
async def test_run_publishes_failure_result_when_review_fails_before_progress_comment():
    review_error = RuntimeError("files unavailable")
    git_provider = MagicMock()
    git_provider.get_files.side_effect = review_error
    reviewer = _make_reviewer(git_provider)

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = False

        await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]

    git_provider.publish_comment.assert_called_once_with("Failed to review PR")
    git_provider.remove_comment.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("publish_output", "is_auto_command", "propagate_command_errors"),
    [
        (False, False, False),
        (False, False, True),
        (True, True, False),
        (True, True, True),
    ],
)
async def test_run_does_not_publish_failure_result_when_output_disabled_or_auto(
        monkeypatch, publish_output, is_auto_command, propagate_command_errors):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    review_error = RuntimeError("model unavailable")
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=review_error),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
    }
    try:
        settings.config.publish_output = publish_output
        settings.config.is_auto_command = is_auto_command
        settings.config.propagate_command_errors = propagate_command_errors

        if propagate_command_errors:
            with pytest.raises(RuntimeError, match="model unavailable") as exc_info:
                await reviewer.run()
            assert exc_info.value is review_error
        else:
            await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]

    git_provider.publish_comment.assert_not_called()
    git_provider.remove_comment.assert_not_called()
    git_provider.remove_initial_comment.assert_not_called()


@pytest.mark.asyncio
async def test_run_publishes_failure_result_when_progress_cleanup_fails(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.return_value = progress_comment
    git_provider.remove_comment.side_effect = RuntimeError("cleanup failed")
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    review_error = RuntimeError("model unavailable")
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=review_error),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = True

        with pytest.raises(RuntimeError, match="model unavailable") as exc_info:
            await reviewer.run()
        assert exc_info.value is review_error
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]

    assert git_provider.publish_comment.call_args_list == [
        (("Preparing review...",), {"is_temporary": True}),
        (("Failed to review PR",), {}),
    ]
    git_provider.remove_comment.assert_called_once_with(progress_comment)


@pytest.mark.asyncio
@pytest.mark.parametrize("propagate_command_errors", [False, True])
async def test_run_failure_result_publication_does_not_mask_review_error(
        monkeypatch, propagate_command_errors):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    publication_error = RuntimeError("comment unavailable")
    git_provider = MagicMock()
    git_provider.get_files.return_value = ["app.py"]
    git_provider.publish_comment.side_effect = [progress_comment, publication_error]
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None

    review_error = RuntimeError("model unavailable")
    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(
        pr_reviewer_module,
        "retry_with_fallback_models",
        AsyncMock(side_effect=review_error),
    )

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "is_auto_command": settings.config.get("is_auto_command", False),
        "propagate_command_errors": settings.config.get("propagate_command_errors", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.config.propagate_command_errors = propagate_command_errors

        if propagate_command_errors:
            with pytest.raises(RuntimeError, match="model unavailable") as exc_info:
                await reviewer.run()
            assert exc_info.value is review_error
        else:
            await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.config.propagate_command_errors = original["propagate_command_errors"]

    assert git_provider.publish_comment.call_args_list == [
        (("Preparing review...",), {"is_temporary": True}),
        (("Failed to review PR",), {}),
    ]
    git_provider.remove_comment.assert_called_once_with(progress_comment)


def test_prepare_review_publishes_provider_neutral_structured_data(monkeypatch):
    git_provider = MagicMock()
    git_provider.is_supported.return_value = False
    git_provider.get_diff_files.return_value = []
    reviewer = _make_prediction_reviewer(git_provider)
    reviewer.prediction = """review:
  key_issues_to_review: []
  security_concerns: no
"""
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.set_review_labels = MagicMock()
    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
        lambda *args, **kwargs: "## Review",
    )

    from pr_agent.algo.run_details import add_token_usage, init_run_details

    init_run_details()
    add_token_usage({"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42})

    reviewer._prepare_pr_review()

    git_provider.publish_structured_review.assert_called_once_with({
        "review": {
            "key_issues_to_review": [],
            "security_concerns": False,
        },
        "usage": {"prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42},
        "coverage": {
            "total_chunks": 1, "failed_chunks": 0,
            "files_not_reviewed": [], "files_partially_reviewed": [],
        },
    })
    # Assert key order to prove the snapshot is isolated: _prepare_pr_review moves
    # key_issues_to_review to the end of its own dict after the hook fires, so an
    # aliased snapshot ends with it while a deep copy keeps the original order.
    # (assert_called_once_with cannot catch this: dict equality ignores key order.)
    published = git_provider.publish_structured_review.call_args[0][0]
    assert list(published["review"].keys()) == ["key_issues_to_review", "security_concerns"]


def test_prepare_review_captures_json_without_provider_hook(monkeypatch, tmp_path):
    provider = MagicMock()
    provider.publish_structured_review = None
    provider.is_supported.return_value = False
    provider.get_diff_files.return_value = []
    reviewer = _make_prediction_reviewer(provider)
    reviewer.prediction = "review:\n  merge_recommendation: needs_review\n  key_issues_to_review: []\n"
    reviewer.vars = {}
    reviewer.set_review_labels = MagicMock()
    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
        lambda *args, **kwargs: "## Review",
    )

    from pr_agent.algo.run_details import init_run_details

    init_run_details()
    token = review_json_output_path.set(str(tmp_path / "review.json"))
    try:
        reviewer._prepare_pr_review()
    finally:
        review_json_output_path.reset(token)

    assert reviewer._structured_review_data == {
        "review": {"merge_recommendation": "needs_review", "key_issues_to_review": []},
        "usage": {},
        "coverage": {
            "total_chunks": 1, "failed_chunks": 0,
            "files_not_reviewed": [], "files_partially_reviewed": [],
        },
    }


def test_prepare_review_json_lists_files_left_out_by_the_token_budget(monkeypatch, tmp_path):
    provider = MagicMock()
    provider.publish_structured_review = None
    provider.is_supported.return_value = False
    provider.get_diff_files.return_value = []
    reviewer = _make_prediction_reviewer(provider)
    reviewer.prediction = "review:\n  key_issues_to_review: []\n"
    reviewer.vars = {}
    reviewer.set_review_labels = MagicMock()
    reviewer.remaining_files_list = ["src/large.py", "docs/guide.md"]
    reviewer.partial_files_list = ("src/clipped.py",)
    monkeypatch.setattr(
        "pr_agent.commands.pr_reviewer.convert_to_markdown_v2",
        lambda *args, **kwargs: "## Review",
    )

    from pr_agent.algo.run_details import init_run_details

    init_run_details()
    token = review_json_output_path.set(str(tmp_path / "review.json"))
    try:
        reviewer._prepare_pr_review()
    finally:
        review_json_output_path.reset(token)

    assert reviewer._structured_review_data["coverage"] == {
        "total_chunks": 1,
        "failed_chunks": 0,
        "files_not_reviewed": ["src/large.py", "docs/guide.md"],
        "files_partially_reviewed": ["src/clipped.py"],
    }


@pytest.fixture
def review_label_settings():
    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "require_estimate_effort_to_review": settings.pr_reviewer.require_estimate_effort_to_review,
        "require_security_review": settings.pr_reviewer.require_security_review,
        "enable_review_labels_effort": settings.pr_reviewer.enable_review_labels_effort,
        "enable_review_labels_security": settings.pr_reviewer.enable_review_labels_security,
    }
    settings.config.publish_output = True
    settings.pr_reviewer.require_estimate_effort_to_review = True
    settings.pr_reviewer.require_security_review = True
    settings.pr_reviewer.enable_review_labels_effort = True
    settings.pr_reviewer.enable_review_labels_security = True
    yield
    settings.config.publish_output = original["publish_output"]
    settings.pr_reviewer.require_estimate_effort_to_review = original["require_estimate_effort_to_review"]
    settings.pr_reviewer.require_security_review = original["require_security_review"]
    settings.pr_reviewer.enable_review_labels_effort = original["enable_review_labels_effort"]
    settings.pr_reviewer.enable_review_labels_security = original["enable_review_labels_security"]


@pytest.mark.parametrize("stale_effort", ["REVIEW EFFORT 1/5", "Review effort: 1/5", "Review effort [1-5]: 1"])
def test_set_review_labels_replaces_stale_review_labels_and_keeps_user_labels(review_label_settings, stale_effort):
    git_provider = MagicMock()
    user_labels = ["Review effort::high", "Possible security concern: triaged", "keep-me"]
    git_provider.get_pr_labels.return_value = [stale_effort, "Possible security concern", *user_labels]
    reviewer = _make_reviewer(git_provider)
    data = {
        "review": {
            "estimated_effort_to_review_[1-5]": "3, moderate",
            "security_concerns": "SQL injection: the order id is concatenated into the query\n",
        }
    }

    reviewer.set_review_labels(data)

    git_provider.publish_labels.assert_called_once_with([
        "Review effort 3/5",
        "Possible security concern",
        *user_labels,
    ])


@pytest.mark.parametrize(
    "disabled_setting, effort",
    [
        ("enable_review_labels_effort", "2"),
        ("require_estimate_effort_to_review", "2"),
        (None, None),
        (None, "unknown"),
        (None, "4"),
    ],
    ids=["labels-disabled", "estimate-disabled", "missing", "invalid", "unchanged"],
)
def test_set_review_labels_keeps_effort_label_without_replacement(
    monkeypatch, review_label_settings, disabled_setting, effort
):
    if disabled_setting:
        monkeypatch.setitem(get_settings().pr_reviewer, disabled_setting, False)
    git_provider = MagicMock()
    git_provider.get_pr_labels.return_value = ["Review effort 4/5", "keep-me"]
    reviewer = _make_reviewer(git_provider)
    data = {"review": {"security_concerns": "No"}}
    if effort is not None:
        data["review"]["estimated_effort_to_review_[1-5]"] = effort

    reviewer.set_review_labels(data)

    git_provider.get_pr_labels.assert_called_once_with(update=True)
    git_provider.publish_labels.assert_not_called()


@pytest.mark.parametrize(
    "security_concerns, expect_label",
    [
        ("SQL injection: the order id is concatenated into the query\n", True),
        ("Sensitive information exposure: the API key is written to the log\n", True),
        ("No\n", False),
        ("no", False),
        ("  No  \n", False),
        ("", False),
        (None, False),
        # A punctuated negative is not a recognised "no", so it labels and renders as a concern.
        ("No.", True),
    ],
)
def test_set_review_labels_security_label_matches_the_rendered_review_body(
    review_label_settings, security_concerns, expect_label
):
    git_provider = MagicMock()
    git_provider.get_pr_labels.return_value = []
    reviewer = _make_reviewer(git_provider)
    data = {"review": {"estimated_effort_to_review_[1-5]": "2", "security_concerns": security_concerns}}

    reviewer.set_review_labels(data)

    published = git_provider.publish_labels.call_args[0][0]
    assert ("Possible security concern" in published) is expect_label

    body = convert_to_markdown_v2(data)
    assert ("<strong>Security concerns</strong>" in body) is expect_label


@pytest.mark.parametrize("missing_value", [None, ""])
def test_set_review_labels_keeps_existing_security_label_when_verdict_is_missing(
    review_label_settings, missing_value
):
    # A truncated model response leaves security_concerns missing (None), which
    # is not a valid negative verdict, so an already published security alert
    # label must be preserved instead of being filtered out. An empty string is
    # a recognised negative and does clear the stale label, matching the body.
    git_provider = MagicMock()
    git_provider.get_pr_labels.return_value = ["Possible security concern", "keep-me"]
    reviewer = _make_reviewer(git_provider)
    data = {"review": {"estimated_effort_to_review_[1-5]": "2", "security_concerns": missing_value}}

    reviewer.set_review_labels(data)

    published = git_provider.publish_labels.call_args[0][0]
    if missing_value is None:
        assert "Possible security concern" in published
    else:
        assert "Possible security concern" not in published
    assert "keep-me" in published


@pytest.mark.parametrize("current_labels", [[], ["Review effort 4/5", "keep-me"]])
def test_set_review_labels_still_publishes_when_effort_field_is_missing(review_label_settings, current_labels):
    # estimated_effort_to_review_[1-5] is optional in the review schema, and a
    # chunked review only carries the keys its chunks emitted, so it can be
    # absent. A missing effort must not abort the whole label update and
    # silently drop the security label along with it.
    git_provider = MagicMock()
    git_provider.get_pr_labels.return_value = current_labels
    reviewer = _make_reviewer(git_provider)
    data = {"review": {"security_concerns": "SQL injection: the order id is concatenated into the query\n"}}

    reviewer.set_review_labels(data)

    git_provider.publish_labels.assert_called_once_with(["Possible security concern", *current_labels])


def test_set_review_labels_does_not_label_security_free_localized_review(review_label_settings):
    # With a non-English response language the model is told to keep the exact
    # English 'No' sentinel, so a security-free review must not get the label.
    settings = get_settings()
    original_language = settings.config.response_language
    settings.config.response_language = "de-DE"
    try:
        git_provider = MagicMock()
        git_provider.get_pr_labels.return_value = []
        reviewer = _make_reviewer(git_provider)
        data = {"review": {"estimated_effort_to_review_[1-5]": "2", "security_concerns": "No"}}

        reviewer.set_review_labels(data)

        published = git_provider.publish_labels.call_args[0][0]
        assert "Possible security concern" not in published
    finally:
        settings.config.response_language = original_language


def test_security_concerns_field_prompt_preserves_no_sentinel_for_localized_responses():
    # The prompt must keep the exact English 'No' sentinel even when the
    # response language instructs the model to localize its answer, otherwise
    # localized negatives are treated as security concerns by the label and the
    # rendered body.
    prompt = get_settings().pr_review_prompt.system
    security_field = prompt.split("security_concerns: str = Field(description=")[1].split("\n")[0]
    assert "Answer 'No'" in security_field
    assert "do not translate it into another language" in security_field


def test_set_review_labels_skips_providers_without_label_support(review_label_settings):
    git_provider = MagicMock()
    git_provider.is_supported.return_value = False
    reviewer = _make_reviewer(git_provider)
    data = {
        "review": {
            "estimated_effort_to_review_[1-5]": "3, moderate",
            "security_concerns": "SQL injection: the order id is concatenated into the query\n",
        }
    }

    reviewer.set_review_labels(data)

    git_provider.get_pr_labels.assert_not_called()
    git_provider.publish_labels.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.parametrize("thread_enabled", [True, False])
async def test_run_threads_only_the_final_review_comment(monkeypatch, persistent, thread_enabled):
    """`as_thread` is forwarded to the review's final publish call only when the provider opts in
    (should_publish_review_as_thread), and is omitted entirely otherwise - other providers'
    publish methods don't accept it. Status/progress comments are never threaded.
    """
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.should_publish_review_as_thread.return_value = thread_enabled
    git_provider.supports_review_finding_state.return_value = True
    git_provider.is_supported.return_value = True
    git_provider.supports_review_comment_identity.return_value = False
    git_provider.publish_comment.return_value = progress_comment
    git_provider.publish_persistent_comment_full.return_value = object()
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.vars = {}
    reviewer.prediction = None
    review_text = "## PR Reviewer Guide 🔍\n\nsome findings"
    reviewer._prepare_pr_review = lambda: review_text

    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", fake_extract_tickets)
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)

    settings = get_settings()
    original = {
        "publish_output": settings.config.publish_output,
        "persistent_comment": settings.pr_reviewer.persistent_comment,
        "is_auto_command": settings.config.get("is_auto_command", False),
    }
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.pr_reviewer.persistent_comment = persistent

        await reviewer.run()
    finally:
        settings.config.publish_output = original["publish_output"]
        settings.config.is_auto_command = original["is_auto_command"]
        settings.pr_reviewer.persistent_comment = original["persistent_comment"]

    if persistent:
        publish = git_provider.publish_persistent_comment_full
        publish.assert_called_once()
        assert publish.call_args.kwargs["require_agent_authorship"] is True
        assert publish.call_args.kwargs["fallback_on_error"] is False
        git_provider.publish_persistent_comment.assert_not_called()
        assert publish.call_args.kwargs["identity_marker"] == PRReviewIdentity.REGULAR.value
        assert publish.call_args.kwargs["legacy_initial_header"] == f"{PRReviewHeader.REGULAR.value} 🔍"
    else:
        publish = git_provider.publish_comment
    assert publish.call_args.args[0] == review_text
    if thread_enabled:
        assert publish.call_args.kwargs.get("as_thread") is True
    else:
        assert "as_thread" not in publish.call_args.kwargs
    # The temporary progress comment is published without as_thread regardless of the flag.
    git_provider.publish_comment.assert_any_call("Preparing review...", is_temporary=True)
    git_provider.remove_comment.assert_called_once_with(progress_comment)
    git_provider.remove_initial_comment.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_incremental", "expected_identity"),
    [
        (False, PRReviewIdentity.REGULAR.value),
        (True, PRReviewIdentity.INCREMENTAL.value),
    ],
)
async def test_nonpersistent_review_adds_identity_for_incremental_capable_provider(
    monkeypatch,
    is_incremental,
    expected_identity,
):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    progress_comment = MagicMock()
    git_provider = MagicMock()
    git_provider.should_publish_review_as_thread.return_value = False
    git_provider.supports_review_comment_identity.return_value = True
    git_provider.publish_comment.return_value = progress_comment
    reviewer = _make_reviewer(git_provider)
    reviewer.incremental = SimpleNamespace(is_incremental=is_incremental)
    if is_incremental:
        reviewer._can_run_incremental_review = lambda: True
    reviewer.vars = {}
    reviewer.prediction = None
    reviewer._prepare_pr_review = lambda: "## Team Review 🔍\n\nsome findings"

    async def fake_extract_tickets(git_provider, vars):
        return None

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        reviewer.prediction = "prediction"

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", fake_extract_tickets)
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)

    settings = get_settings()
    original_publish_output = settings.config.publish_output
    original_persistent_comment = settings.pr_reviewer.persistent_comment
    original_auto_command = settings.config.get("is_auto_command", False)
    try:
        settings.config.publish_output = True
        settings.config.is_auto_command = False
        settings.pr_reviewer.persistent_comment = False

        await reviewer.run()
    finally:
        settings.config.publish_output = original_publish_output
        settings.config.is_auto_command = original_auto_command
        settings.pr_reviewer.persistent_comment = original_persistent_comment

    published_review = [
        call
        for call in git_provider.publish_comment.call_args_list
        if call.args and call.args[0].startswith("## Team Review")
    ]
    assert len(published_review) == 1
    assert expected_identity in published_review[0].args[0]


@pytest.mark.parametrize("persistent", [True, False], ids=["persistent", "nonpersistent"])
async def test_bitbucket_server_publishes_review_with_markdown_identity(monkeypatch, persistent):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    client = MagicMock(spec=Bitbucket)
    client.url = "https://git.example.com"
    client.get.return_value = {"version": "10.2.8"}
    client.get_pull_request.return_value = {"fromRef": {"latestCommit": "head"}}
    client.get_pull_requests_changes.return_value = [{"path": {"toString": "example.py"}, "type": "ADD"}]
    client.get_content_of_file.return_value = "value = 1\n"
    client.get_pull_requests_activities.return_value = []
    provider = BitbucketServerProvider(
        f"{client.url}/projects/PROJ/repos/repo/pull-requests/1", bitbucket_client=client,
    )
    reviewer = _make_prediction_reviewer(provider)
    reviewer.vars = {}
    header = "## PR Reviewer Guide 🔍"
    reviewer._prepare_pr_review = lambda: f"{header}\n\nSome findings"

    async def fake_retry(*args, **kwargs):
        reviewer.prediction = _VALID_PREDICTION

    monkeypatch.setattr(pr_reviewer_module, "extract_and_cache_pr_tickets", AsyncMock())
    monkeypatch.setattr(pr_reviewer_module, "retry_with_fallback_models", fake_retry)
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "propagate_command_errors", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", persistent)

    await reviewer.run()

    marker = "[pr-agent:review:full]: https://github.com/The-PR-Agent/pr-agent"
    client.add_pull_request_comment.assert_called_once_with("PROJ", "repo", 1, f"{header}\n\n{marker}\n\nSome findings")


async def _render_review_capturing_push(reviewer, publish_output):
    reviewer.prediction = "review: {}"
    reviewer.remaining_files_list = []
    reviewer.git_provider.get_diff_files.return_value = []
    reviewer.git_provider.is_supported.return_value = False
    reviewer.set_review_labels = MagicMock()

    settings = get_settings()
    original_publish_output = settings.config.publish_output
    try:
        settings.config.publish_output = publish_output
        with (
            patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": {"score": "1"}}),
            patch("pr_agent.commands.pr_reviewer.github_action_output"),
            patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="original review"),
            patch("pr_agent.commands.pr_reviewer.push_outputs_async") as push,
        ):
            reviewer._prepare_pr_review()
            await reviewer._deliver_sink_output()
        return push
    finally:
        settings.config.publish_output = original_publish_output


async def test_prepare_pr_review_does_not_push_outputs_on_a_dry_run():
    # publish_output=false is used by the CLI and by mosaico's dispatch to render a review
    # without touching the PR; it must not reach an external sink either.
    push = await _render_review_capturing_push(_make_prediction_reviewer(), publish_output=False)
    push.assert_not_called()


async def test_prepare_pr_review_pushes_outputs_when_publishing():
    push = await _render_review_capturing_push(_make_prediction_reviewer(), publish_output=True)
    push.assert_called_once()
    assert push.call_args.args[0] == "review"
    assert push.call_args.kwargs["payload"] == {"score": "1"}
    assert push.call_args.kwargs["markdown"] == "original review"


def _make_git_provider_for_init(files=("a.py", "b.py")):
    provider = MagicMock()
    provider.is_supported.return_value = False
    provider.get_languages.return_value = {"Python": 100}
    provider.get_files.return_value = list(files)
    provider.get_pr_description.return_value = ("desc", [])
    provider.get_pr_branch.return_value = "feature"
    provider.get_commit_messages.return_value = ""
    provider.get_num_of_files.side_effect = lambda: GitProvider.get_num_of_files(provider)
    return provider


@pytest.mark.asyncio
async def test_init_counts_files_without_fetching_diff_before_skipped_incremental_review(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = _make_git_provider_for_init(("a.py", "b.py"))
    provider.is_supported.side_effect = lambda cap: cap == "get_Commit_Messages"
    provider.unreviewed_files_map = {}
    provider.previous_review = SimpleNamespace(html_url="https://gitlab.example/mr/1#note_1")
    monkeypatch.setattr(pr_reviewer_module, "get_git_provider_with_context", lambda pr_url: provider)
    monkeypatch.setitem(get_settings().config, "publish_output", True)
    monkeypatch.setitem(get_settings().config, "is_auto_command", False)
    monkeypatch.setitem(get_settings().pr_reviewer, "minimal_commits_for_incremental_review", 0)

    reviewer = PRReviewer(
        "https://gitlab.example/group/repo/-/merge_requests/1",
        args=["-i"],
        ai_handler=lambda: SimpleNamespace(main_pr_language=None),
    )
    reviewer.incremental.commits_range = []

    assert reviewer.vars["num_pr_files"] == 2
    provider.get_diff_files.assert_not_called()

    await reviewer.run()

    provider.get_diff_files.assert_not_called()


@pytest.mark.asyncio
async def test_init_does_not_pre_invoke_failing_get_diff_files_before_run(monkeypatch):
    from pr_agent.commands import pr_reviewer as pr_reviewer_module

    provider = _make_git_provider_for_init(("a.py",))
    incomplete_error = IncompletePullRequestFilesError("diff not ready")
    provider.get_diff_files.side_effect = incomplete_error
    monkeypatch.setattr(pr_reviewer_module, "get_git_provider_with_context", lambda pr_url: provider)
    monkeypatch.setitem(get_settings().config, "publish_output", False)

    reviewer = PRReviewer(
        "https://gitlab.example/group/repo/-/merge_requests/1",
        ai_handler=lambda: SimpleNamespace(main_pr_language=None),
    )

    assert reviewer.vars["num_pr_files"] == 1
    provider.get_diff_files.assert_not_called()

    with pytest.raises(IncompletePullRequestFilesError) as exc_info:
        await reviewer.run()

    assert exc_info.value is incomplete_error
    provider.get_diff_files.assert_called_once_with()


_FIX_ISSUE = {"existing_code": "two\nthree", "improved_code": "TWO\nTHREE"}


@pytest.fixture
def committable_on(monkeypatch):
    monkeypatch.setitem(get_settings().pr_code_suggestions, "committable_code_suggestions", True)


def test_fix_with_matching_lines_is_committable(committable_on):
    reviewer, data = _reviewer_with_findings(_key_issue(**_FIX_ISSUE))

    result = reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "The new branch never releases the lock." in comment["body"]
    assert "```suggestion\nTWO\nTHREE\n```" in comment["body"]
    assert comment["original_suggestion"] == {
        "existing_code": "two\nthree",
        "improved_code": "TWO\nTHREE",
        "relevant_file": "app.py",
        "relevant_lines_start": 2,
        "relevant_lines_end": 3,
        "suggestion_content": "The new branch never releases the lock.",
        "label": "Possible Issue",
    }
    assert "key_issues_to_review" not in result["review"]


def test_fix_with_mismatched_existing_code_is_plain(committable_on):
    issue = _key_issue(existing_code="not\nthe file", improved_code="TWO\nTHREE")
    reviewer, data = _reviewer_with_findings(issue)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion" not in comment["body"]
    assert "```text fix\nTWO\nTHREE\n```" in comment["body"]
    assert "original_suggestion" not in comment


def test_fix_longer_than_ten_lines_is_not_committable(committable_on):
    improved = "\n".join(f"line{i}" for i in range(11))
    reviewer, data = _reviewer_with_findings(_key_issue(existing_code="two\nthree", improved_code=improved))

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion" not in comment["body"]
    assert "line10" in comment["body"]
    assert "original_suggestion" not in comment


def test_fix_not_committable_when_setting_off(monkeypatch):
    monkeypatch.setitem(get_settings().pr_code_suggestions, "committable_code_suggestions", False)
    monkeypatch.setitem(get_settings().pr_code_suggestions, "commitable_code_suggestions", False)
    reviewer, data = _reviewer_with_findings(_key_issue(**_FIX_ISSUE))

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion" not in comment["body"]
    assert "```text fix\nTWO\nTHREE\n```" in comment["body"]
    assert "original_suggestion" not in comment


def test_fix_identical_to_existing_code_is_dropped(committable_on):
    reviewer, data = _reviewer_with_findings(_key_issue(existing_code="two\nthree", improved_code="two\nthree\n"))

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```" not in comment["body"]
    assert "original_suggestion" not in comment


def test_indentation_only_fix_is_kept(committable_on):
    reviewer, data = _reviewer_with_findings(_key_issue(existing_code="    three", improved_code="three"))

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```" in comment["body"]


def test_numbered_existing_code_is_stripped(committable_on):
    issue = _key_issue(existing_code="2  two\n3  three", improved_code="TWO\nTHREE")
    reviewer, data = _reviewer_with_findings(issue)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion\nTWO\nTHREE\n```" in comment["body"]
    assert comment["original_suggestion"]["existing_code"] == "two\nthree"


def test_numbered_existing_code_with_unicode_line_separator_is_stripped(committable_on):
    head_file = "one\ns = 'a\u2028b'\nthree\n"
    issue = _key_issue(existing_code="2  s = 'a\u2028b'\n3  three", improved_code="s = 'ab'\nthree")
    reviewer, data = _reviewer_with_findings(issue, head_file=head_file)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion\ns = 'ab'\nthree\n```" in comment["body"]
    assert comment["original_suggestion"]["existing_code"] == "s = 'a\u2028b'\nthree"


@pytest.mark.parametrize(
    "head_file,head_file_is_complete,patch,start_line,end_line",
    [
        ("", True, "@@ -1,3 +1,3 @@\n one\n-    old_two\n+    two\n     three\n", 2, 3),
        (
            "    two\n    three\n",
            False,
            "@@ -19,3 +19,3 @@\n one\n-    old_two\n+    two\n     three\n",
            20,
            21,
        ),
    ],
)
def test_patch_only_file_finding_and_committable_fix_are_published(
    committable_on, head_file, head_file_is_complete, patch, start_line, end_line
):
    issue = _key_issue(
        start_line=start_line, end_line=end_line, existing_code="two\nthree", improved_code="TWO\nTHREE"
    )
    reviewer, data = _reviewer_with_findings(
        issue, head_file=head_file, patch=patch, head_file_is_complete=head_file_is_complete
    )
    reviewer.git_provider.publish_code_suggestions = (
        AzureDevopsProvider.publish_code_suggestions.__get__(reviewer.git_provider)
    )
    reviewer._published_inline_key_issue_fingerprints = (
        PRReviewer._published_inline_key_issue_fingerprints.__get__(reviewer)
    )

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.azure_devops_client.create_thread.assert_called_once()
    thread = reviewer.git_provider.azure_devops_client.create_thread.call_args.kwargs["comment_thread"]
    assert thread.thread_context.right_file_start.line == start_line
    assert thread.thread_context.right_file_end.line == end_line
    assert thread.thread_context.right_file_end.offset == len("    three") + 1
    assert "```suggestion\n    TWO\n    THREE\n```" in thread.comments[0].content
    assert "key_issues_to_review" not in result["review"]


def test_patch_only_file_finding_outside_hunk_stays_in_summary(committable_on):
    patch = "@@ -2,2 +2,2 @@\n-old_two\n+two\n three\n"
    issue = _key_issue(start_line=1, end_line=2, **_FIX_ISSUE)
    reviewer, data = _reviewer_with_findings(issue, head_file="", patch=patch)

    result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert result["review"]["key_issues_to_review"] == [issue]
    assert reviewer.git_provider._get_suggestion_end_offset("app.py", 2, 1) is None


def test_fix_with_backticks_gets_longer_fence(committable_on):
    issue = _key_issue(existing_code="two\nthree", improved_code="s = '''\n```\n'''")
    reviewer, data = _reviewer_with_findings(issue)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "````suggestion\ns = '''\n```\n'''\n````" in comment["body"]


def test_indented_fix_after_dedent_still_matches(committable_on):
    head_file = "def f():\n    a = 1\n    b = 2\n    return a\n"
    issue = _key_issue(start_line=2, end_line=3, existing_code="a = 1\nb = 2", improved_code="a = 2\nb = 3")
    reviewer, data = _reviewer_with_findings(issue, head_file=head_file)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion\n    a = 2\n    b = 3\n```" in comment["body"]


def test_fix_that_changes_indentation_keeps_the_change(committable_on):
    head_file = "def f(x):\n    if x:\n        a = 1\n        b = 2\n    return a\n"
    issue = _key_issue(start_line=4, end_line=4, existing_code="        b = 2", improved_code="    b = 2")
    reviewer, data = _reviewer_with_findings(issue, head_file=head_file)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion\n    b = 2\n```" in comment["body"]


def test_fix_that_breaks_python_syntax_is_plain(committable_on):
    head_file = "def f():\n    a = 1\n    return a\n"
    issue = _key_issue(start_line=2, end_line=2, existing_code="a = 1", improved_code="a = (")
    reviewer, data = _reviewer_with_findings(issue, head_file=head_file)

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion" not in comment["body"]
    assert "```text fix\n    a = (\n```" in comment["body"]


def test_gitlab_position_fallback_posts_fix(committable_on):
    from gitlab import GitlabError

    reviewer, data = _reviewer_with_findings(_key_issue(**_FIX_ISSUE))
    reviewer._publish_key_issues_as_inline_comments(data)
    comment = _published_comment(reviewer.git_provider)

    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_mr = 1
    provider.mr = MagicMock()
    provider.mr.discussions.create.side_effect = GitlabError("position rejected", response_code=400)
    provider.get_relevant_diff = MagicMock(return_value=SimpleNamespace(
        base_commit_sha="b", start_commit_sha="s", head_commit_sha="h"))
    provider.get_line_link = MagicMock(return_value="https://gitlab/link")
    target_file = SimpleNamespace(filename="app.py", old_filename="app.py")

    created = provider.send_inline_comment(
        body=comment["body"], edit_type="addition", found=True, relevant_file="app.py",
        relevant_line_in_file="two", source_line_no=2, target_file=target_file, target_line_no=2,
        original_suggestion=comment["original_suggestion"])

    assert created is True
    note = provider.mr.notes.create.call_args.args[0]["body"]
    assert "The new branch never releases the lock." in note
    assert "Possible Issue" in note
    assert "+TWO" in note


def test_gitlab_position_fallback_keeps_the_review_markers(committable_on):
    from gitlab import GitlabError

    reviewer, data = _reviewer_with_findings(_key_issue(**_FIX_ISSUE))
    reviewer._publish_key_issues_as_inline_comments(data)
    comment = _published_comment(reviewer.git_provider)
    body = key_issue_body_with_markers(comment["body"], "aabbccddeeff", "112233445566")

    provider = GitLabProvider.__new__(GitLabProvider)
    provider.id_mr = 1
    provider.mr = MagicMock()
    provider.mr.discussions.create.side_effect = GitlabError("position rejected", response_code=400)
    provider.get_relevant_diff = MagicMock(return_value=SimpleNamespace(
        base_commit_sha="b", start_commit_sha="s", head_commit_sha="h"))
    provider.get_line_link = MagicMock(return_value="https://gitlab/link")
    target_file = SimpleNamespace(filename="app.py", old_filename="app.py")

    provider.send_inline_comment(
        body=body, edit_type="addition", found=True, relevant_file="app.py",
        relevant_line_in_file="two", source_line_no=2, target_file=target_file, target_line_no=2,
        original_suggestion=comment["original_suggestion"])

    note = provider.mr.notes.create.call_args.args[0]["body"]
    assert {"aabbccddeeff", "112233445566"} <= marker_fingerprints(note)


def test_github_rejected_committable_finding_keeps_its_fix_as_text(committable_on):
    reviewer, data = _reviewer_with_findings(_key_issue(**_FIX_ISSUE))
    reviewer._publish_key_issues_as_inline_comments(data)
    body = key_issue_body_with_markers(
        _published_comment(reviewer.git_provider)["body"], "aabbccddeeff", "112233445566")
    provider = GithubProvider.__new__(GithubProvider)

    fixed = provider._try_fix_invalid_inline_comments([{"path": "app.py", "line": 3, "start_line": 2, "body": body}])

    assert "```suggestion" not in fixed[0]["body"]
    assert "```text fix\nTWO\nTHREE\n```" in fixed[0]["body"]
    assert "112233445566" in fixed[0]["body"]


def test_code_lines_split_only_on_newlines():
    assert _code_lines("a\r\nb\t \n") == ["a", "b"]
    assert _code_lines("s = 'x y'") != _code_lines("s = 'x\ny'")


def test_rerun_with_changed_fix_does_not_repost(committable_on):
    changed = _key_issue(existing_code="two\nthree", improved_code="other\nfix")
    reviewer, data = _reviewer_with_findings(changed)
    store = MagicMock()
    store.load_failed = False
    store.seen.side_effect = lambda fingerprint: fingerprint == key_issue_fingerprint(
        "app.py", "**Possible Issue**\n\nThe new branch never releases the lock.")
    with patch("pr_agent.commands.pr_reviewer.get_inline_comment_store", return_value=store):
        result = reviewer._publish_key_issues_as_inline_comments(data)

    reviewer.git_provider.publish_code_suggestions.assert_not_called()
    assert "key_issues_to_review" not in result["review"]


def test_batch_failure_retries_per_comment(committable_on):
    first = _key_issue(**_FIX_ISSUE)
    second = _key_issue(start_line=1, end_line=1, issue_content="Another problem.")
    reviewer, data = _reviewer_with_findings(first, second)
    reviewer.git_provider.publish_code_suggestions.side_effect = [False, True, True]

    result = reviewer._publish_key_issues_as_inline_comments(data)

    calls = reviewer.git_provider.publish_code_suggestions.call_args_list
    assert [len(call.args[0]) for call in calls] == [2, 1, 1]
    assert "key_issues_to_review" not in result["review"]


def test_github_publish_gets_full_original_suggestion(committable_on):
    head_file = "\n".join(f"line{i}" for i in range(1, 31)) + "\n"
    issue = _key_issue(start_line=8, end_line=9, existing_code="line8\nline9", improved_code="LINE8\nLINE9")
    reviewer, data = _reviewer_with_findings(issue, head_file=head_file)
    reviewer._publish_key_issues_as_inline_comments(data)
    comment = _published_comment(reviewer.git_provider)

    provider = GithubProvider.__new__(GithubProvider)
    provider.get_diff_files = MagicMock(return_value=[FilePatchInfo(
        base_file="", head_file=head_file, filename="app.py",
        patch="@@ -1,4 +1,4 @@\n line1\n+line2\n line3\n line4\n")])
    validated = provider.validate_comments_inside_hunks([comment])

    assert len(validated) == 1
    assert "```suggestion" not in validated[0]["body"]
    assert "-line8" in validated[0]["body"] and "+LINE8" in validated[0]["body"]


@pytest.mark.parametrize(
    "threshold,expected_contents,expected_dropped",
    [
        (0, ["high", "low", "none", "string", "garbage", "float", "float-string", "out-of-range"], 0),
        (6, ["high", "none", "string", "garbage", "float-string", "out-of-range"], 2),
        (8, ["high", "none", "garbage", "float-string", "out-of-range"], 3),
        ("not-a-number", ["high", "low", "none", "string", "garbage", "float", "float-string", "out-of-range"], 0),
        (70, ["high", "low", "none", "string", "garbage", "float", "float-string", "out-of-range"], 0),
        (-3, ["high", "low", "none", "string", "garbage", "float", "float-string", "out-of-range"], 0),
        ("inf", ["high", "low", "none", "string", "garbage", "float", "float-string", "out-of-range"], 0),
        ("nan", ["high", "low", "none", "string", "garbage", "float", "float-string", "out-of-range"], 0),
    ],
)
def test_filter_low_confidence_findings(monkeypatch, threshold, expected_contents, expected_dropped):
    monkeypatch.setitem(get_settings().pr_reviewer, "min_finding_confidence", threshold)
    reviewer = _make_reviewer()
    data = {"review": {"key_issues_to_review": [
        _key_issue(issue_content="high", confidence=9),
        _key_issue(issue_content="low", confidence=4),
        _key_issue(issue_content="none"),
        _key_issue(issue_content="string", confidence=" 7 "),
        _key_issue(issue_content="garbage", confidence="very"),
        _key_issue(issue_content="float", confidence=5.9),
        _key_issue(issue_content="float-string", confidence="8.5"),
        _key_issue(issue_content="out-of-range", confidence=15),
    ]}}

    reviewer._filter_low_confidence_findings(data)

    assert [issue["issue_content"] for issue in data["review"]["key_issues_to_review"]] == expected_contents
    assert reviewer.low_confidence_filtered_count == expected_dropped


@pytest.mark.parametrize("threshold,rendered", [(5, True), (0, False)])
def test_convert_to_markdown_renders_the_confidence_the_filter_compares(monkeypatch, threshold, rendered):
    monkeypatch.setitem(get_settings().pr_reviewer, "min_finding_confidence", threshold)
    output = {"review": {"key_issues_to_review": [
        _key_issue(issue_content="whole", confidence=8),
        _key_issue(issue_content="fractional", confidence=8.5),
        _key_issue(issue_content="string", confidence="7"),
        _key_issue(issue_content="garbage", confidence="high"),
        _key_issue(issue_content="out-of-range", confidence=15),
    ]}}

    markdown = convert_to_markdown_v2(output, gfm_supported=True)

    assert ("Possible Issue (confidence: 8)" in markdown) is rendered
    assert ("Possible Issue (confidence: 8.5)" in markdown) is rendered
    assert ("Possible Issue (confidence: 7)" in markdown) is rendered
    assert markdown.count("confidence:") == (3 if rendered else 0)


def test_fix_keeps_git_line_numbers_around_unicode_separators(committable_on):
    issue = _key_issue(start_line=3, end_line=3, existing_code="c = 3", improved_code="c = 4")
    reviewer, data = _reviewer_with_findings(issue, head_file="a = 1\nb = '\u2028'\nc = 3\n")

    reviewer._publish_key_issues_as_inline_comments(data)

    comment = _published_comment(reviewer.git_provider)
    assert "```suggestion\nc = 4\n```" in comment["body"]
    assert comment["original_suggestion"]["existing_code"] == "c = 3"
