import asyncio
import copy
import json
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from requests.structures import CaseInsensitiveDict

from pr_agent.algo.bitbucket_review import digest, expected_file
from pr_agent.algo.findings import Finding
from pr_agent.algo.inline_comment_dedup import (
    get_inline_comment_store,
    key_issue_body_with_markers,
    key_issue_fingerprint,
    key_issue_location_fingerprint,
)
from pr_agent.algo.review_finding_state import ParsedReviewState, parse_review_state, reconcile_review_findings
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings, safe_request_cycle_context
from pr_agent.git_providers.bitbucket_provider import BitbucketProvider

OLD = "def load():\n    return lookup()\n"
NEW = "def load():\n    return lookup(default=0)\n"
FINDING = Finding("app.py", "Missing default", 2, 2, existing_code="    return lookup()",
                  improved_code="    return lookup(default=0)")


@pytest.fixture
def cloud(monkeypatch):
    settings = get_settings()
    monkeypatch.setitem(settings.bitbucket, "enable_review_finding_state", True)
    monkeypatch.setitem(settings.bitbucket, "auto_resolve_fixed_inline_threads", True)
    for key in ("inline_key_issues", "persistent_comment", "persistent_finding_state"):
        monkeypatch.setitem(settings.pr_reviewer, key, True)
    monkeypatch.setitem(settings.config, "publish_output", True)
    provider = BitbucketProvider.__new__(BitbucketProvider)
    provider.pr = Mock()
    provider.pr.data = {"state": "OPEN", "source": {"commit": {"hash": "a"}},
                        "destination": {"commit": {"hash": "base"}}}
    provider._agent_account_id = "bot"
    provider.headers = {}
    provider._fresh_review_revision = Mock(return_value=("b", "base"))
    provider.bitbucket_comment_api_url = "https://example.test/comments"
    provider.bitbucket_pull_request_api_url = "https://example.test/pr"
    provider.max_comment_length = 31000
    provider.get_latest_commit_url = Mock(return_value="https://example.test/a")
    provider.get_diff_files = Mock(return_value=[FilePatchInfo("", OLD, "@@ -0,0 +1,2 @@\n+def load():\n"
                                                              "+    return lookup()", "app.py",
                                                              edit_type=EDIT_TYPE.ADDED, num_plus_lines=2,
                                                              num_minus_lines=0)])
    provider.pr.comments.return_value = []
    return provider


def publish(cloud, monkeypatch):
    fp = key_issue_fingerprint(FINDING.path, FINDING.rendered_body)
    body = key_issue_body_with_markers("finding", fp, key_issue_location_fingerprint(fp, 2, 2), git_provider=cloud)
    item = {"id": 13, "inline": {"path": "app.py", "to": 2}, "user": {"account_id": "bot"},
            "content": {"raw": body}}
    request = Mock()
    request.return_value.json.return_value = item
    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    assert cloud._post_inline_comment(body, "app.py", 2)
    state = reconcile_review_findings(None, [FINDING], allow_resolution=True, head_sha="a").state
    cloud.bind_review_fixes(state, [FINDING])
    assert state["findings"][0]["bitbucket_fix"]["id"] == 13
    cloud.pr.comments.return_value = [SimpleNamespace(data=item, raw=body)]
    cloud.pr.data["source"]["commit"]["hash"] = "b"
    cloud.get_diff_files.return_value[0].head_file = NEW
    cloud._published_inline_comment_bodies = []
    return item, state


def review(cloud, state):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = cloud
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.prediction = "review: {key_issues_to_review: []}"
    reviewer._review_schema_valid = True
    reviewer._review_response_complete = True
    reviewer._load_review_finding_state = Mock(return_value=ParsedReviewState(state, True, True))
    return reviewer


def test_verified_fix_resolution_and_reappearance(cloud, monkeypatch):
    item, state = publish(cloud, monkeypatch)
    reviewer = review(cloud, state)
    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
    assert reviewer._resolution_plan
    current = reviewer._review_state_result.state
    assert current["findings"][0]["state"] == "ACTIVE"
    cloud.headers = CaseInsensitiveDict({"content-type": "application/json", "Authorization": "Basic test"})
    del cloud._fresh_review_revision
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url))
        response = Mock(status_code=200)
        if method == "GET":
            response.json.return_value = cloud.pr.data
        else:
            assert "Content-Type" not in kwargs["headers"]
            assert kwargs["headers"]["Accept"] == "application/json"
            assert kwargs["headers"]["Authorization"] == "Basic test"
            assert "data" not in kwargs and "json" not in kwargs
            assert kwargs["allow_redirects"] is False
            item["resolution"] = {"user": {"account_id": "bot"}}
            response.json.return_value = item["resolution"]
        return response

    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    cloud.resolve_review_findings(reviewer._resolution_plan)
    assert not cloud.prepare_review_resolutions(current)
    assert calls == [("GET", cloud.bitbucket_pull_request_api_url),
                     ("POST", cloud.bitbucket_comment_api_url + "/13/resolve"),
                     ("GET", cloud.bitbucket_pull_request_api_url)]
    assert cloud.headers["Content-Type"] == "application/json"
    assert cloud.confirmed_review_findings(current) == {current["findings"][0]["finding_id"]}
    assert cloud.get_persistent_comment_bodies() == []
    assert not get_inline_comment_store(cloud).seen(key_issue_fingerprint(FINDING.path, FINDING.rendered_body))
    item["resolution"]["user"]["account_id"] = "human"
    assert cloud.get_persistent_comment_bodies() == [item["content"]["raw"]]
    assert not cloud.confirmed_review_findings(current)
    assert list(cloud._iter_review_threads())[0].status == "resolved"


@pytest.mark.parametrize("change", ["unchanged", "moved", "other", "base", "edited", "human", "reply",
                                    "renamed", "missing", "partial", "truncated", "ignored", "same_head",
                                    "disabled", "identity"])
def test_insufficient_evidence(cloud, monkeypatch, change):
    item, state = publish(cloud, monkeypatch)
    file = cloud.get_diff_files.return_value[0]
    if change == "unchanged":
        file.head_file = OLD
    elif change == "moved":
        file.head_file = "\n" + NEW
    elif change == "other":
        file.head_file = NEW.replace("0", "1")
    elif change == "base":
        cloud.pr.data["destination"]["commit"]["hash"] = "updated"
    elif change == "edited":
        item["content"]["raw"] = "edited"
    elif change == "human":
        item["user"]["account_id"] = "human"
    elif change == "reply":
        cloud.pr.comments.return_value.append(SimpleNamespace(data={"id": 14, "parent": {"id": 13}}))
    elif change == "renamed":
        file.edit_type = EDIT_TYPE.RENAMED
    elif change == "missing":
        file.head_file = ""
    elif change == "partial":
        file.head_file_is_complete = False
    elif change == "truncated":
        file.num_plus_lines += 1
    elif change == "ignored":
        cloud._review_files_ignored = True
    elif change == "same_head":
        cloud.pr.data["source"]["commit"]["hash"] = "a"
    elif change == "disabled":
        monkeypatch.setitem(get_settings().bitbucket, "auto_resolve_fixed_inline_threads", False)
    elif change == "identity":
        cloud._get_authenticated_account_id = Mock(side_effect=RuntimeError)
    state["last_run"]["head_sha"] = cloud.get_pr_head_sha()
    cloud.resolve_comment_thread = Mock()
    if change == "identity":
        with pytest.raises(RuntimeError):
            cloud.resolve_review_findings(cloud.prepare_review_resolutions(state))
    else:
        cloud.resolve_review_findings(cloud.prepare_review_resolutions(state))
    cloud.resolve_comment_thread.assert_not_called()


@pytest.mark.parametrize(("name", "value"), [
    ("review_failed_chunk_count", 1), ("partial_files_list", ["app.py"]), ("remaining_files_list", ["other.py"]),
    ("low_confidence_filtered_count", 1), ("_review_response_complete", False), ("_review_schema_valid", False),
    ("incremental", SimpleNamespace(is_incremental=True)), ("prediction", None), ("review_chunk_hit_limit", True),
])
def test_incomplete_review_is_ineligible(cloud, monkeypatch, name, value):
    _, state = publish(cloud, monkeypatch)
    reviewer = review(cloud, state)
    setattr(reviewer, name, value)
    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
    assert not reviewer._resolution_plan


def test_exact_substitution_only():
    assert expected_file(OLD, 2, 2, FINDING.existing_code, FINDING.improved_code) == digest(NEW)
    for text in (OLD + OLD, "", NEW):
        assert expected_file(text, 2, 2, FINDING.existing_code, FINDING.improved_code) is None
    assert expected_file(OLD, 2, 2, FINDING.existing_code, None) is None


def test_duplicate_review_keeps_the_original_receipt(cloud, monkeypatch):
    _, state = publish(cloud, monkeypatch)
    cloud.get_diff_files.return_value[0].head_file = OLD
    repeated = reconcile_review_findings(state, [FINDING], allow_resolution=True, head_sha="b").state
    cloud.bind_review_fixes(repeated, [FINDING])
    assert repeated["findings"][0]["bitbucket_fix"]["id"] == 13
    assert repeated["findings"][0]["bitbucket_fix"]["head"] == "b"


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("per_commit", [True, False])
async def test_run_only_resolves_after_verified_persistent_write(cloud, monkeypatch, success, per_commit):
    monkeypatch.setitem(get_settings().pr_reviewer, "per_commit_review", per_commit)
    cloud.get_pr_commits = Mock(return_value=None)
    _, state = publish(cloud, monkeypatch)
    reviewer = review(cloud, state)
    reviewer.pr_url = "https://example.test/pr"
    reviewer.vars = {}
    reviewer._review_state_block_reason = None
    reviewer._review_state_preserved = False
    cloud.get_files = Mock(return_value=["app.py"])
    cloud.publish_persistent_comment_full = Mock(return_value=object() if success else None)
    cloud.resolve_review_findings = Mock()
    monkeypatch.setitem(get_settings().config, "is_auto_command", True)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.skip_unchanged_diff_configured", lambda: False)

    async def predict(*args, **kwargs):
        reviewer.prediction = "review: {key_issues_to_review: []}"

    def prepare():
        reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
        return reviewer._append_review_state_with_footer("review", reviewer._review_state_result.state)

    monkeypatch.setattr("pr_agent.commands.pr_reviewer.retry_with_fallback_models", predict)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets", predict)
    reviewer._prepare_pr_review = prepare
    reviewer._remove_review_failure_notices = Mock()
    reviewer.auto_approve_logic = Mock()
    await reviewer.run()
    cloud.publish_persistent_comment_full.assert_called_once()
    if success:
        cloud.resolve_review_findings.assert_called_once_with(reviewer._resolution_plan)
        assert 13 in reviewer._resolution_plan
    else:
        cloud.resolve_review_findings.assert_not_called()


@pytest.mark.parametrize(("resolver", "status"), [("bot", "auto_resolved"), ("human", "resolved")])
def test_sparse_resolution_uses_verified_detail(cloud, monkeypatch, resolver, status):
    item, state = publish(cloud, monkeypatch)
    item["resolution"] = {}
    request = Mock()
    response = request.return_value
    response.status_code = 200
    response.json.return_value = dict(item, resolution={"user": {"account_id": resolver}})
    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    assert cloud._cloud_review_threads()[13].status == status
    assert request.call_args.args == ("GET", cloud.bitbucket_comment_api_url + "/13")
    assert bool(cloud.confirmed_review_findings(state)) == (resolver == "bot")
    assert bool(cloud.get_persistent_comment_bodies()) == (resolver == "human")
    response.json.return_value = dict(item, id=14)
    with pytest.raises(RuntimeError):
        cloud._cloud_review_threads()
    response.json.return_value = item
    with pytest.raises(RuntimeError):
        cloud._cloud_review_threads()


@pytest.mark.parametrize("summary", ["", "## PR Reviewer Guide 🔍\n\nNo major issues detected"])
def test_persistent_update_keeps_bitbucket_state_readable(cloud, summary):
    from pr_agent.algo.comment_identity import PRReviewIdentity, format_pr_review_header

    state = reconcile_review_findings(None, [FINDING], allow_resolution=True, head_sha="a").state
    reviewer = review(cloud, state)
    identity = PRReviewIdentity.REGULAR.value
    header = format_pr_review_header()
    initial = reviewer._append_review_state_with_footer(header, state)
    cloud.publish_persistent_comment_full(initial, header, identity_marker=identity)
    comment = Mock(data={"user": {"account_id": "bot"}, "links": {"html": {"href": "https://example.test/c"}}})
    comment.raw = cloud.pr.comment.call_args.args[0]
    cloud.pr.comments.return_value = [comment]

    updated = reconcile_review_findings(state, [], allow_resolution=False, head_sha="b").state
    body = reviewer._append_review_state_with_footer(summary, updated)
    cloud.publish_persistent_comment_full(
        body, header, identity_marker=identity, final_update_message=False,
        require_agent_authorship=True, fallback_on_error=False,
    )
    comment.update.assert_called_once()
    comment.raw = comment.update.call_args.kwargs["content"]["raw"]
    assert cloud.get_latest_commit_url() in comment.raw
    assert comment.raw.rstrip().splitlines()[-1].startswith("[pr-agent-review-state]: #v1-")
    assert PRReviewer._load_review_finding_state(reviewer).state == updated


@pytest.mark.parametrize("value,expected", [("true", True), ("yes", True), (1, True), ("false", False),
                                            (0, False), ("invalid", False)])
def test_lifecycle_settings_accept_boolean_forms(cloud, monkeypatch, value, expected):
    settings = get_settings()
    for section, key in [(settings.bitbucket, "enable_review_finding_state"),
                         (settings.bitbucket, "auto_resolve_fixed_inline_threads"),
                         *((settings.pr_reviewer, k) for k in ("inline_key_issues", "persistent_comment",
                                                              "persistent_finding_state"))]:
        monkeypatch.setitem(section, key, value)
        assert cloud.auto_resolve_review_findings() is expected
        monkeypatch.setitem(section, key, True)


@pytest.mark.parametrize("change", ["stale", "base", "content", "partial", "moved", "filtered", "same_head"])
def test_confirmation_requires_current_fix_evidence(cloud, monkeypatch, change):
    item, state = publish(cloud, monkeypatch)
    item["resolution"] = {"user": {"account_id": "bot"}}
    file = cloud.get_diff_files.return_value[0]
    if change == "stale":
        state["findings"][0]["last_seen_head_sha"] = "other"
    elif change == "base":
        cloud.pr.data["destination"]["commit"]["hash"] = "other"
    elif change == "content":
        file.head_file = OLD
    elif change == "partial":
        file.content_fetch_failed = True
    elif change == "moved":
        item["inline"]["to"] = 3
    elif change == "filtered":
        cloud.filtered_diff_file_names = ["skipped"]
    else:
        cloud.pr.data["source"]["commit"]["hash"] = "a"
    assert not cloud.confirmed_review_findings(state)


def test_failed_republication_cannot_reuse_a_resolved_receipt(cloud, monkeypatch):
    item, state = publish(cloud, monkeypatch)
    item["resolution"] = {"user": {"account_id": "bot"}}
    cloud.get_diff_files.return_value[0].head_file = OLD
    repeated = reconcile_review_findings(state, [FINDING], allow_resolution=True, head_sha="b").state
    cloud.bind_review_fixes(repeated, [FINDING])
    assert "bitbucket_fix" not in repeated["findings"][0]
    state["findings"][0]["state"] = "RESOLVED"
    reopened = reconcile_review_findings(state, [FINDING], allow_resolution=True, head_sha="b").state
    assert "bitbucket_fix" not in reopened["findings"][0]


@pytest.mark.parametrize("change", ["none", "edited", "reply", "head", "base"])
def test_missing_fix_fields_preserve_only_verified_same_revision(cloud, monkeypatch, change):
    item, state = publish(cloud, monkeypatch)
    cloud.pr.data["source"]["commit"]["hash"] = "b" if change == "head" else "a"
    cloud.get_diff_files.return_value[0].head_file = OLD
    if change == "edited":
        item["content"]["raw"] = "changed"
    if change == "reply":
        cloud.pr.comments.return_value.append(SimpleNamespace(data={"id": 14, "parent": {"id": 13}}))
    if change == "base":
        cloud.pr.data["destination"]["commit"]["hash"] = "moved"
    cloud.bind_review_fixes(state, [Finding("app.py", "Missing default", 2, 2)])
    assert ("bitbucket_fix" in state["findings"][0]) == (change == "none")


@pytest.mark.parametrize("revision,exists,expected", [("b", True, True), ("b", False, False), ("other", True, False)])
def test_reverted_file_uses_pinned_snapshot(cloud, monkeypatch, revision, exists, expected):
    item, state = publish(cloud, monkeypatch)
    cloud.get_diff_files.return_value = []
    cloud._pr_head_in_base_repo = Mock(return_value=True)
    cloud.get_pr_file_content_snapshot = Mock(return_value=SimpleNamespace(
        contents=NEW, exists=exists, revision=revision))
    state["last_run"]["head_sha"] = "b"
    cloud.resolve_comment_thread = Mock(return_value=True)
    cloud.resolve_review_findings(cloud.prepare_review_resolutions(state))
    assert cloud.resolve_comment_thread.called is expected
    item["resolution"] = {"user": {"account_id": "bot"}}
    assert bool(cloud.confirmed_review_findings(state)) is expected
    cloud._review_files_ignored = True
    assert not cloud.confirmed_review_findings(state)
    assert cloud.get_pr_file_content_snapshot.call_count == 2


def test_unrelated_sparse_threads_need_no_detail_for_confirmation(cloud, monkeypatch):
    item, state = publish(cloud, monkeypatch)
    item["resolution"] = {"user": {"account_id": "bot"}}
    cloud.pr.comments.return_value.append(SimpleNamespace(data=dict(item, id=14, resolution={})))
    request = Mock(side_effect=AssertionError("unrelated detail request"))
    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    assert cloud.confirmed_review_findings(state)
    request.assert_not_called()


@pytest.mark.parametrize("generated", [True, False])
def test_dismissal_preserves_quoted_diffs(cloud, monkeypatch, generated):
    item, state = publish(cloud, monkeypatch)
    item["resolution"] = {"user": {"account_id": "human"}}
    prose = "Missing default\n\n```diff\n-quoted\n+example\n```"
    fp = key_issue_fingerprint("app.py", prose)
    text = prose + ("\n\n```suggestion\nreturn 1\n```" if generated else "")
    body = key_issue_body_with_markers(text, fp, key_issue_location_fingerprint(fp, 2, 2), git_provider=cloud)
    if generated:
        body = cloud._prepare_code_suggestion({
            "body": body, "original_suggestion": {"existing_code": "return 0", "improved_code": "return 1"},
        })["body"]
    item["content"]["raw"] = body
    assert review(cloud, state)._load_dismissed_key_issues()[0].body == prose


def test_capped_review_tracks_aligned_publication_without_resolving(cloud, monkeypatch):
    monkeypatch.setitem(get_settings().pr_reviewer, "num_max_findings", 1)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.get_committable_code_suggestions", lambda: True)
    reviewer = review(cloud, None)
    data = {"review": {"key_issues_to_review": [{
        "relevant_file": "app.py", "issue_content": FINDING.body, "start_line": 2, "end_line": 2,
        "existing_code": FINDING.existing_code.strip(), "improved_code": FINDING.improved_code.strip(),
    }]}}
    reviewer._prepare_review_finding_state(data)
    assert not reviewer._resolution_plan
    assert reviewer._review_fix_findings
    cloud.publish_code_suggestions = Mock(return_value=True)
    reviewer._publish_key_issues_as_inline_comments(data)
    assert reviewer._review_fix_findings == [FINDING]


@pytest.mark.parametrize("live", [("c", "base"), ("b", "other")])
def test_confirmation_discards_stale_snapshot(cloud, monkeypatch, live):
    item, state = publish(cloud, monkeypatch)
    item["resolution"] = {"user": {"account_id": "bot"}}
    cloud._fresh_review_revision.return_value = live
    reviewer = review(cloud, state)
    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
    cloud._fresh_review_revision.assert_called_once()
    assert not reviewer._review_state_result.resolved_ids
    assert reviewer._review_state_result.state["findings"][0]["state"] == "ACTIVE"


def test_reopened_thread_survives_a_fresh_review_before_confirmation(cloud, monkeypatch):
    item, state = publish(cloud, monkeypatch)
    reviewer = review(cloud, state)
    clean = {"review": {"key_issues_to_review": []}}
    reviewer._prepare_review_finding_state(clean)
    body = reviewer._append_review_state_with_footer("review", reviewer._review_state_result.state)
    persisted = parse_review_state(body, link_marker=True).state
    assert persisted["findings"][0]["bitbucket_fix"]["attempted"]
    cloud.resolve_comment_thread = Mock(return_value=True)
    cloud.resolve_review_findings(reviewer._resolution_plan)
    # The reviewer reopened the thread before the next run could observe its resolution.
    assert not item.get("resolution")
    cloud.pr.data["source"]["commit"]["hash"] = "c"
    later = review(cloud, persisted)
    later._prepare_review_finding_state(clean)
    assert not later._resolution_plan
    assert not later._review_state_result.resolved_ids
    cloud.resolve_comment_thread.assert_called_once()


@pytest.mark.parametrize("ending", ["\r\n", "\n"])
def test_exact_shortening_preserves_line_endings(ending):
    prefix = "other\n"
    suffix = "last\r\n"
    old = "return n + 1"
    assert expected_file(prefix + old + ending + suffix, 2, 2, old, "return n") == digest(
        prefix + "return n" + ending + suffix)
    old = "x = 2\nreturn x"
    new = "x = 1\nreturn x"
    assert expected_file(prefix + old.replace("\n", ending), 2, 3, old, new) == digest(
        prefix + new.replace("\n", ending))
    assert expected_file(old.replace("\n", ending) + ending + old, 1, 2, old, new) is None


@pytest.mark.parametrize("flag", ["_review_schema_valid", "_review_response_complete"])
def test_invalid_response_does_not_prune_pending_receipts(cloud, monkeypatch, flag):
    _, state = publish(cloud, monkeypatch)
    state["findings"].extend(
        dict(state["findings"][0], finding_id=str(i), last_seen="9999") for i in range(21)
    )
    reviewer = review(cloud, state)
    setattr(reviewer, flag, False)
    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
    result = reviewer._review_state_result.state
    assert not result["last_run"]["complete"]
    assert len(result["findings"]) == 22
    assert all(record["bitbucket_fix"]["id"] == 13 for record in result["findings"])


@pytest.mark.parametrize("chunked", [False, True])
def test_binding_uses_published_path_and_aligned_snippets(cloud, monkeypatch, chunked):
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.get_committable_code_suggestions", lambda: True)
    request = Mock()
    request.return_value.json.return_value = {"id": 42}
    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    reviewer = review(cloud, None)
    issue = {"relevant_file": "/app.py", "issue_content": FINDING.body, "start_line": 2, "end_line": 2,
             "existing_code": FINDING.existing_code.strip(), "improved_code": FINDING.improved_code.strip()}
    data = {"review": {"key_issues_to_review": [issue]}}
    if chunked:
        reviewer.review_all_issues = [issue, dict(issue, issue_content="cut from published review")]
    reviewer._prepare_review_finding_state(data)
    reviewer._publish_key_issues_as_inline_comments(data)
    assert len(reviewer._review_fix_findings) == 1
    cloud.bind_review_fixes(reviewer._review_state_result.state, reviewer._review_fix_findings)
    record, = reviewer._review_state_result.state["findings"]
    assert record["path"] == "app.py"
    assert record["bitbucket_fix"]["id"] == 42
    assert record["bitbucket_fix"]["expected"] == digest(NEW)
    body = cloud.get_recent_inline_comment_bodies()[0]
    assert "```diff" in body
    assert f"-{FINDING.existing_code}" in body
    assert f"+{FINDING.improved_code}" in body
    cloud.pr.comments.return_value = [SimpleNamespace(data={
        "id": 42, "inline": {"path": "app.py", "to": 2}, "user": {"account_id": "bot"}, "content": {"raw": body},
    })]
    cloud.pr.data["source"]["commit"]["hash"] = "b"
    cloud.get_diff_files.return_value[0].head_file = NEW
    later = review(cloud, reviewer._review_state_result.state)
    later._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
    assert later._resolution_plan == {42: body}


def empty_review(cloud, state, monkeypatch):
    reviewer = review(cloud, state)
    reviewer.pr_url = "https://example.test/pr"
    reviewer.prediction = None
    reviewer.auto_approve_logic = Mock()
    monkeypatch.setitem(get_settings().config, "is_auto_command", True)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.skip_unchanged_diff_configured", lambda: False)
    cloud.pr.data["source"]["repository"] = {"uuid": "repo"}
    cloud.pr.data["destination"]["repository"] = {"uuid": "repo"}
    cloud.get_files = Mock(return_value=[])
    cloud.get_diff_files.return_value = []
    cloud.pr.diff.return_value = ""
    cloud.get_pr_file_content_snapshot = Mock(return_value=SimpleNamespace(contents=NEW, exists=True, revision="b"))
    cloud.publish_persistent_comment_full = Mock(return_value=True)
    cloud.resolve_comment_thread = Mock(return_value=True)
    return reviewer


@pytest.mark.parametrize("case", ["success", "failed_write", "filtered", "nonempty", "changed", "fork", "disabled",
                                  "missing_identity"])
async def test_empty_review_requires_verified_revert_and_published_summary(cloud, monkeypatch, case):
    item, state = publish(cloud, monkeypatch)
    reviewer = empty_review(cloud, state, monkeypatch)
    cloud._review_files_ignored = case == "filtered"
    if case == "fork":
        cloud.pr.data["source"]["repository"]["uuid"] = "fork"
    if case == "missing_identity":
        del cloud.pr.data["source"]["repository"]
    cloud.pr.diff.return_value = "diff" if case == "nonempty" else ""
    if case == "changed":
        cloud._fresh_review_revision.return_value = ("c", "base")
    if case == "disabled":
        monkeypatch.setitem(get_settings().bitbucket, "auto_resolve_fixed_inline_threads", False)
    cloud.publish_persistent_comment_full.return_value = case != "failed_write"
    await reviewer.run()
    assert reviewer._review_done == (case in ("success", "disabled", "fork"))
    if case == "fork":
        cloud.pr.diff.assert_not_called()
        cloud.get_pr_file_content_snapshot.assert_not_called()
    assert cloud.publish_persistent_comment_full.called == (case in ("success", "failed_write"))
    if case == "success":
        cloud.resolve_comment_thread.assert_called_once_with(13, expected_body=item["content"]["raw"])
        summary = cloud.publish_persistent_comment_full.call_args.args[0]
        saved = parse_review_state(summary, link_marker=True).state
        assert saved["findings"][0]["bitbucket_fix"]["attempted"]
        item["resolution"] = {"user": {"account_id": "bot"}}
        reviewer._load_review_finding_state.return_value = ParsedReviewState(saved, True, True)
        await reviewer.run()
        assert "Resolved findings" in cloud.publish_persistent_comment_full.call_args.args[0]
        assert cloud.resolve_comment_thread.call_count == 1
    else:
        cloud.resolve_comment_thread.assert_not_called()


def test_unmarked_sparse_thread_skips_detail_unless_explicitly_requested(cloud, monkeypatch):
    item, _ = publish(cloud, monkeypatch)
    item["resolution"] = {}
    item["content"]["raw"] = "Unrelated suggestion"
    request = Mock()
    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    assert cloud.get_persistent_comment_bodies()
    assert list(cloud._iter_review_threads())[0].status == "unknown"
    request.assert_not_called()
    request.return_value.status_code = 200
    request.return_value.json.return_value = dict(item, resolution={"user": {"account_id": "human"}})
    assert cloud._cloud_review_threads(detail_ids={13})[13].status == "resolved"
    request.assert_called_once()


def two_open_findings(cloud, monkeypatch):
    item, state = publish(cloud, monkeypatch)
    other = copy.deepcopy(item)
    other["id"] = 14
    other["content"]["raw"] += " second"
    cloud.pr.comments.return_value.append(SimpleNamespace(data=other))
    record = copy.deepcopy(state["findings"][0])
    record["finding_id"] = "second"
    record["last_seen"] = "9999"
    record["bitbucket_fix"].update(id=14, body=digest(other["content"]["raw"]))
    state["findings"].append(record)
    return state


def test_plan_read_failure_keeps_all_receipts_and_summary(cloud, monkeypatch):
    state = two_open_findings(cloud, monkeypatch)
    cloud._review_content = Mock(side_effect=[NEW, RuntimeError("second file unavailable")])
    reviewer = review(cloud, state)
    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": []}})
    assert cloud._review_content.call_count == 2
    assert not reviewer._resolution_plan
    body = reviewer._append_review_state_with_footer("review", reviewer._review_state_result.state)
    saved = parse_review_state(body, link_marker=True).state
    assert saved["last_run"]["head_sha"] == "b"
    assert saved["findings"] == state["findings"]
    assert all("attempted" not in entry["bitbucket_fix"] for entry in saved["findings"])


@pytest.mark.parametrize("both_eligible", [True, False])
def test_resolution_plan_only_uses_reservations_that_fit(cloud, monkeypatch, both_eligible):
    from pr_agent.algo.comment_identity import format_pr_review_header

    state = two_open_findings(cloud, monkeypatch)
    reviewer = review(cloud, state)
    header = format_pr_review_header()
    if not both_eligible:
        cloud.pr.comments.return_value.pop()
    clean = {"review": {"key_issues_to_review": []}}
    reviewer._prepare_review_finding_state(clean)
    assert set(reviewer._resolution_plan) == ({13, 14} if both_eligible else {13})
    unreserved = copy.deepcopy(reviewer._review_state_result.state)
    for entry in unreserved["findings"]:
        entry["bitbucket_fix"].pop("attempted", None)
    size = len(reviewer._append_review_state_with_footer(header, unreserved))
    reviewer._review_comment_max_chars = Mock(return_value=size)
    reviewer._prepare_review_finding_state(clean)
    body = reviewer._append_review_state_with_footer(header, reviewer._review_state_result.state)
    assert len(body) <= size
    assert body.startswith(header)
    saved = parse_review_state(body, link_marker=True).state
    retained, = saved["findings"]
    assert retained["bitbucket_fix"]["attempted"]
    assert set(reviewer._resolution_plan) == {retained["bitbucket_fix"]["id"]}
    assert retained["bitbucket_fix"]["id"] == (14 if both_eligible else 13)


async def test_pr_lock_excludes_other_processes_but_not_other_prs(cloud):
    lock = cloud.review_finding_lock()
    script = """
import sys
from filelock import FileLock, Timeout
try:
    with FileLock(sys.argv[1], timeout=0):
        print("free")
except Timeout:
    print("busy")
"""

    async def probe():
        result = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", script, lock.lock_file],
                                         capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.strip()

    async with lock:
        assert await probe() == "busy"
        cloud.bitbucket_pull_request_api_url += "-other"
        async with asyncio.timeout(5), cloud.review_finding_lock():
            assert await probe() == "busy"
    assert await probe() == "free"


@pytest.mark.parametrize(("incremental", "per_commit"), [(False, False), (True, False), (True, True)])
async def test_queued_review_loads_prompt_after_acquiring_lock(cloud, monkeypatch, incremental, per_commit):
    _, state = publish(cloud, monkeypatch)
    monkeypatch.setitem(get_settings().pr_reviewer, "per_commit_review", per_commit)
    monkeypatch.setitem(get_settings().config, "is_auto_command", True)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.skip_unchanged_diff_configured", lambda: False)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.get_git_provider_with_context", lambda url: cloud)
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.build_repo_context", lambda provider: "")
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.extract_and_cache_pr_tickets", AsyncMock())
    predict = AsyncMock()
    monkeypatch.setattr("pr_agent.commands.pr_reviewer.retry_with_fallback_models", predict)
    cloud.pr.title = "Review"
    cloud.get_languages = Mock(return_value={})
    cloud.get_files = Mock(return_value=["app.py"])
    cloud.get_pr_description = Mock(return_value=("", []))
    cloud.get_pr_branch = Mock(return_value="feature")
    cloud.get_num_of_files = Mock(return_value=1)
    cloud.get_commit_messages = Mock(return_value="fix")
    cloud.get_pr_commits = Mock(return_value=None)
    load = Mock(return_value=ParsedReviewState(state, True, True))
    dismissed = Mock(return_value=[])
    monkeypatch.setattr(PRReviewer, "_load_review_finding_state", load)
    monkeypatch.setattr(PRReviewer, "_load_dismissed_key_issues", dismissed)

    async with cloud.review_finding_lock():
        cloud.review_finding_lock = Mock(wraps=cloud.review_finding_lock)
        reviewer = PRReviewer("https://example.test/pr", args=["-i"] if incremental else [], ai_handler=Mock)
        reviewer.auto_approve_logic = Mock()
        task = asyncio.create_task(reviewer.run())
        await asyncio.sleep(0)
        waited = cloud.review_finding_lock.called and not task.done()
        read_early = load.called or dismissed.called
        # A human dismissed the original issue and another review added a new one while queued.
        dismissed.return_value = [FINDING]
        updated = reconcile_review_findings(None, [Finding("app.py", "New issue", 1, 1)], allow_resolution=True)
        load.return_value = ParsedReviewState(updated.state, True, True)
    await asyncio.wait_for(task, 5)
    assert waited
    assert not read_early
    load.assert_called_once()
    dismissed.assert_called_once()
    predict.assert_awaited_once()
    findings = json.loads(reviewer._raw_prompt_vars["previous_findings"])
    assert [(entry["state"], entry["issue_content"]) for entry in findings] == [
        ("active", "New issue"), ("dismissed", FINDING.body),
    ]


@pytest.mark.parametrize("tracking", [False, True])
async def test_incremental_request_does_not_enable_tracking_on_its_own(cloud, monkeypatch, tracking):
    _, state = publish(cloud, monkeypatch)
    reviewer = empty_review(cloud, state, monkeypatch)
    reviewer.incremental = reviewer.parse_incremental(["-i"])
    monkeypatch.setitem(get_settings().bitbucket, "enable_review_finding_state", tracking)
    cloud.review_finding_lock = Mock(wraps=cloud.review_finding_lock)
    if tracking:
        # An initialized incremental review must not reconcile a full PR's findings.
        reviewer.incremental.commits_range = ["b"]
        monkeypatch.setitem(get_settings().pr_reviewer, "minimal_commits_for_incremental_review", 1)
    await reviewer.run()
    assert reviewer._review_done
    assert reviewer.incremental.is_incremental is tracking
    assert cloud.review_finding_lock.called is tracking
    reviewer._load_review_finding_state.assert_not_called()
    cloud.publish_persistent_comment_full.assert_not_called()
    cloud.resolve_comment_thread.assert_not_called()


@pytest.mark.parametrize("incremental", [False, True])
async def test_concurrent_review_waits_for_resolution_and_reloads_reservation(cloud, monkeypatch, incremental):
    _, state = publish(cloud, monkeypatch)
    first = empty_review(cloud, state, monkeypatch)
    second = empty_review(cloud, state, monkeypatch)
    second.incremental = second.parse_incremental(["-i"] if incremental else [])
    started, release = threading.Event(), threading.Event()

    def resolve(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return True

    def reload():
        body = cloud.publish_persistent_comment_full.call_args.args[0]
        return parse_review_state(body, link_marker=True)

    cloud.resolve_comment_thread.side_effect = resolve
    second._load_review_finding_state.side_effect = reload
    one = asyncio.create_task(first.run())
    try:
        assert await asyncio.to_thread(started.wait, 5)
        one.cancel()
        two = asyncio.create_task(second.run())
        await asyncio.sleep(0.1)
        second._load_review_finding_state.assert_not_called()
        assert not one.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await one
    await asyncio.wait_for(two, 5)
    assert not second.incremental.is_incremental
    second._load_review_finding_state.assert_called_once()
    assert not second._resolution_plan
    cloud.resolve_comment_thread.assert_called_once()
    cloud.publish_persistent_comment_full.assert_called_once()


async def test_cancel_empty_review_drains_worker_before_unlocking(cloud, monkeypatch):
    _, state = publish(cloud, monkeypatch)
    reviewer = empty_review(cloud, state, monkeypatch)
    started, release = threading.Event(), threading.Event()
    loop_thread = threading.get_ident()

    def snapshot(*args):
        assert threading.get_ident() != loop_thread
        started.set()
        assert release.wait(timeout=5)
        return SimpleNamespace(contents=NEW, exists=True, revision="b")

    cloud.get_pr_file_content_snapshot.side_effect = snapshot
    with safe_request_cycle_context({"settings": copy.deepcopy(get_settings())}):
        task = asyncio.create_task(reviewer.run())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    cloud.publish_persistent_comment_full.assert_not_called()
    cloud.resolve_comment_thread.assert_not_called()


@pytest.mark.parametrize("incremental", [False, True])
async def test_reverted_only_file_uses_empty_inventory_and_pinned_snapshot(cloud, monkeypatch, incremental):
    item, state = publish(cloud, monkeypatch)
    reviewer = empty_review(cloud, state, monkeypatch)
    reviewer.incremental = reviewer.parse_incremental(["-i"] if incremental else [])
    del cloud.get_files, cloud.get_diff_files, cloud.get_pr_file_content_snapshot
    cloud.git_files = cloud.diff_files = None
    cloud.workspace_slug, cloud.repo_slug = "workspace", "repo"
    cloud.pr.diffstat.return_value = []
    cloud.pr.source_branch = "feature"
    request = Mock(return_value=Mock(status_code=200, content=NEW.encode()))
    monkeypatch.setattr("pr_agent.git_providers.bitbucket_provider.requests.request", request)
    await reviewer.run()
    assert reviewer._review_done
    assert cloud.diff_files == []
    assert request.call_args.args == ("GET", "https://api.bitbucket.org/2.0/repositories/workspace/repo/src/b/app.py")
    cloud.publish_persistent_comment_full.assert_called_once()
    cloud.resolve_comment_thread.assert_called_once_with(13, expected_body=item["content"]["raw"])
