from types import SimpleNamespace
from unittest.mock import Mock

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
from pr_agent.algo.review_finding_state import ParsedReviewState, reconcile_review_findings
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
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
    assert reviewer._can_resolve_review_threads
    current = reviewer._review_state_result.state
    assert current["findings"][0]["state"] == "ACTIVE"
    cloud.headers = CaseInsensitiveDict({"content-type": "application/json", "Authorization": "Basic test"})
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
    cloud.resolve_review_findings(current)
    cloud.resolve_review_findings(current)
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
            cloud.resolve_review_findings(state)
    else:
        cloud.resolve_review_findings(state)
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
    assert not reviewer._can_resolve_review_threads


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
async def test_run_only_resolves_after_verified_persistent_write(cloud, monkeypatch, success):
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
        cloud.resolve_review_findings.assert_called_once_with(reviewer._review_state_result.state)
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
