"""Opt-in Bitbucket Cloud test. Use a sandbox without review webhooks.

Set BITBUCKET_LIFECYCLE_SANDBOX=workspace/repo to opt in. Set BITBUCKET_TEST_EMAIL
and BITBUCKET_TEST_TOKEN for a fixture account with repository and PR read/write
access. Configure the review bot separately as in the Bitbucket installation guide.
Run PYTHONPATH=. uv run pytest -q tests/e2e_tests/test_bitbucket_review_lifecycle.py.
The test creates a temporary branch and PR, then declines the PR and deletes the branch.
"""

import os
import re
import time
from contextlib import ExitStack
from uuid import uuid4

import pytest
import requests

from pr_agent.algo.comment_identity import PRReviewIdentity, format_pr_review_header
from pr_agent.algo.findings import Finding
from pr_agent.algo.inline_comment_dedup import (
    key_issue_body_with_markers,
    key_issue_fingerprint,
    key_issue_location_fingerprint,
)
from pr_agent.algo.review_finding_state import reconcile_review_findings
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.bitbucket_provider import BitbucketProvider

SANDBOX = os.getenv("BITBUCKET_LIFECYCLE_SANDBOX")
OLD = "    return sum(values) / (len(values) - 1)"
NEW = "    return sum(values) / len(values)"


@pytest.fixture
def sandbox():
    if not SANDBOX:
        pytest.skip("Set BITBUCKET_LIFECYCLE_SANDBOX to run against a disposable repository")
    assert re.fullmatch(r"[\w.-]+/[\w.-]+", SANDBOX) and ".." not in SANDBOX
    url = f"https://api.bitbucket.org/2.0/repositories/{SANDBOX}"
    branch = f"review-lifecycle-{uuid4().hex}"
    path = f"{branch}.py"

    with requests.Session() as session, ExitStack() as cleanup:
        session.auth = (os.environ["BITBUCKET_TEST_EMAIL"], os.environ["BITBUCKET_TEST_TOKEN"])

        def request(method, suffix, **kwargs):
            response = session.request(method, url + suffix, timeout=30, **kwargs)
            response.raise_for_status()
            return response

        def commit(line):
            content = f"def average(values):\n    if not values:\n        return 0\n{line}\n"
            request("POST", "/src", data={"branch": branch, "message": "Update average"}, files={path: content})

        base = request("GET", "").json()["mainbranch"]["name"]
        sha = request("GET", f"/refs/branches/{base}").json()["target"]["hash"]
        request("POST", "/refs/branches", json={"name": branch, "target": {"hash": sha}})
        cleanup.callback(request, "DELETE", f"/refs/branches/{branch}")
        commit(OLD)
        pr = request("POST", "/pullrequests", json={
            "title": branch, "source": {"branch": {"name": branch}}, "destination": {"branch": {"name": base}},
        }).json()
        cleanup.callback(request, "POST", f"/pullrequests/{pr['id']}/decline")
        yield f"https://bitbucket.org/{SANDBOX}/pull-requests/{pr['id']}", path, commit


def _publish(provider, state):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    header = format_pr_review_header()
    body = reviewer._append_review_state_with_footer(header, state)
    assert provider.publish_persistent_comment_full(
        body, header, identity_marker=PRReviewIdentity.REGULAR.value, require_agent_authorship=True,
        fallback_on_error=False, final_update_message=False,
    )
    assert reviewer._load_review_finding_state().state == state


def test_bitbucket_review_lifecycle(sandbox, monkeypatch):
    url, path, commit = sandbox
    settings = get_settings()
    for key in ("enable_review_finding_state", "auto_resolve_fixed_inline_threads"):
        monkeypatch.setitem(settings.bitbucket, key, True)
    for key in ("inline_key_issues", "persistent_comment", "persistent_finding_state"):
        monkeypatch.setitem(settings.pr_reviewer, key, True)

    provider = BitbucketProvider(url)
    head = provider.get_pr_head_sha()
    finding = Finding(path, "Incorrect denominator", 4, 4, existing_code=OLD, improved_code=NEW)
    fingerprint = key_issue_fingerprint(path, finding.rendered_body)
    body = key_issue_body_with_markers(
        finding.rendered_body, fingerprint, key_issue_location_fingerprint(fingerprint, 4, 4), git_provider=provider,
    )
    assert provider.publish_inline_comment(body, path, 4)
    state = reconcile_review_findings(None, [finding], allow_resolution=True, head_sha=head).state
    provider.bind_review_fixes(state, [finding])
    assert provider.has_review_resolution_candidates(state)
    _publish(provider, state)

    commit(NEW)
    for _ in range(15):
        provider = BitbucketProvider(url)
        if provider.get_pr_head_sha() != head:
            break
        time.sleep(2)
    else:
        pytest.fail("Bitbucket did not advance the pull request head")

    fixed = provider.get_pr_head_sha()
    pending = reconcile_review_findings(state, [], allow_resolution=True, head_sha=fixed, confirmed_ids=set()).state
    plan = provider.prepare_review_resolutions(pending)
    assert plan
    _publish(provider, pending)
    provider.resolve_review_findings(plan)
    confirmed = provider.confirmed_review_findings(pending)
    assert confirmed == {state["findings"][0]["finding_id"]}
    result = reconcile_review_findings(pending, [], allow_resolution=True, head_sha=fixed, confirmed_ids=confirmed)
    assert result.resolved_ids == (state["findings"][0]["finding_id"],)
    _publish(provider, result.state)
    summaries = [c.body for c in provider.get_issue_comments() if "[pr-agent-review-state]:" in c.body]
    assert len(summaries) == 1
    assert f"### `{path}:4`" in summaries[0]
    assert "<details>" not in summaries[0] and "<summary>" not in summaries[0]
