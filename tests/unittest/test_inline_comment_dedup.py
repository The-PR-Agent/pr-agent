from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from github import GithubException
from gitlab import GitlabCreateError

from pr_agent.algo import inline_comment_dedup as d
from pr_agent.algo.types import FilePatchInfo
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.git_providers.azuredevops_provider import AzureDevopsProvider
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider

_FLAG = "config.persistent_inline_comments"


def _flag_side_effect(value=True):
    def _get(key, default=None):
        return value if key == _FLAG else default
    return _get


# --------------------------------------------------------------------------- #
# fingerprints + markers
# --------------------------------------------------------------------------- #
def test_body_fingerprint_strips_lead_and_tag():
    a = d.body_fingerprint(
        "f.py", 10,
        "**Suggestion:** Do the thing [possible issue, importance: 7]")
    b = d.body_fingerprint("f.py", 10, "Do the thing")
    assert a == b
    assert len(a) == 12


def test_body_fingerprint_varies_by_file_and_line():
    assert d.body_fingerprint("f.py", 10, "x") != d.body_fingerprint("g.py", 10, "x")
    assert d.body_fingerprint("f.py", 10, "x") != d.body_fingerprint("f.py", 11, "x")


def test_key_issue_fingerprint_uses_path_and_full_body():
    prefix = "x" * 100

    assert d.key_issue_fingerprint("f.py", f"{prefix}a") != d.key_issue_fingerprint("f.py", f"{prefix}b")
    assert d.key_issue_fingerprint("f.py", prefix) != d.key_issue_fingerprint("g.py", prefix)


def test_key_issue_location_fingerprint_uses_the_full_range():
    fingerprint = d.key_issue_fingerprint("f.py", "finding")

    assert d.key_issue_location_fingerprint(fingerprint, 1, 2) != d.key_issue_location_fingerprint(
        fingerprint, 1, 3)


def test_key_issue_markers_survive_clipping_and_load_into_the_store():
    body_fingerprint = d.key_issue_fingerprint("f.py", "x" * 300)
    location_fingerprint = d.key_issue_location_fingerprint(body_fingerprint, 1, 2)
    body = d.key_issue_body_with_markers("x" * 300, body_fingerprint, location_fingerprint, 200)
    store = d.InlineCommentStore(_gh_provider([]))

    store.add_body(body)

    assert len(body) == 200
    assert store.seen(body_fingerprint)
    assert store.seen(location_fingerprint)


def test_code_fingerprint_none_without_block():
    assert d.code_fingerprint("f.py", 1, "no code here") is None
    assert d.code_fingerprint("f.py", 1, "```suggestion\n\n```") is None  # empty block


def test_code_fingerprint_whitespace_insensitive():
    fp1 = d.code_fingerprint("f.py", 1, "prose\n```suggestion\nfoo = 1\n```\n")
    fp2 = d.code_fingerprint("f.py", 1, "different prose\n```suggestion\n  foo   = 1  \n```")
    assert fp1 == fp2 and len(fp1) == 12


def test_extract_suggestion_code_reads_rendered_diff_blocks():
    body = ("**Suggestion:** use a set [best practice]\n\n\n"
            "```diff\n-values = []\n+values = set()\n```")
    assert d.extract_suggestion_code(body) == "values = set()"


def test_extract_suggestion_code_diff_keeps_context_and_drops_removed_lines():
    body = ("```diff\n"
            "-def old(a, b):\n"
            " def shared(x):\n"
            "+def shared(x, y):\n"
            "```")
    assert d.extract_suggestion_code(body) == "def shared(x):\ndef shared(x, y):"


def test_extract_suggestion_code_reads_four_backtick_diff_with_inner_fence():
    body = "````diff\n+```js\n+const x = 1\n+```\n````"
    assert d.extract_suggestion_code(body) == "```js\nconst x = 1\n```"


def test_extract_suggestion_code_requires_a_standalone_closing_fence():
    body = "````diff\n+```js\n+const x = 1\n+```\n````"
    assert d.extract_suggestion_code(body) == "```js\nconst x = 1\n```"


def test_extract_suggestion_code_ignores_a_long_backtick_run_without_diff():
    assert d.extract_suggestion_code("`" * 5000 + " no diff") is None


def test_extract_suggestion_code_ignores_repeated_unclosed_openers():
    assert d.extract_suggestion_code("```diff\n" * 8000) is None


def test_extract_suggestion_code_returns_none_for_empty_diff_block():
    assert d.extract_suggestion_code("prose\n```diff\n```") is None


def test_build_markers():
    assert d.build_markers("aaaaaaaaaaaa", None) == "<!-- pr-agent-dedup: aaaaaaaaaaaa -->"
    out = d.build_markers("aaaaaaaaaaaa", "bbbbbbbbbbbb")
    assert "<!-- pr-agent-dedup: aaaaaaaaaaaa -->" in out
    assert "<!-- pr-agent-dedup-code: bbbbbbbbbbbb -->" in out


def test_build_markers_uses_bitbucket_hidden_form():
    provider = MagicMock()
    provider.supports_html_comment_markers.return_value = False

    out = d.build_markers("aaaaaaaaaaaa", "bbbbbbbbbbbb", provider)

    assert "<!-- pr-agent-dedup:" not in out
    assert "[pr-agent-dedup: aaaaaaaaaaaa]: https://github.com/The-PR-Agent/pr-agent" in out
    assert "[pr-agent-dedup-code: bbbbbbbbbbbb]: https://github.com/The-PR-Agent/pr-agent" in out


def test_key_issue_markers_use_bitbucket_hidden_form():
    provider = MagicMock()
    provider.supports_html_comment_markers.return_value = False

    out = d.key_issue_body_with_markers("finding", "aaaaaaaaaaaa", "bbbbbbbbbbbb", git_provider=provider)

    assert "<!--" not in out
    assert "[pr-agent-dedup: aaaaaaaaaaaa]: https://github.com/The-PR-Agent/pr-agent" in out
    assert "[pr-agent-key-issue-location: bbbbbbbbbbbb]: https://github.com/The-PR-Agent/pr-agent" in out
    assert d.marker_fingerprints(out) == {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}


# --------------------------------------------------------------------------- #
# store
# --------------------------------------------------------------------------- #
class _GHComment:
    def __init__(self, body):
        self.body = body


def _gh_provider(existing_bodies):
    """Real GithubProvider instance with only the attributes the dedup path touches."""
    p = GithubProvider.__new__(GithubProvider)
    p.pr = MagicMock()
    p.pr.get_comments.return_value = [_GHComment(b) for b in existing_bodies]
    p.last_commit_id = "deadbeef"
    p.max_comment_chars = 65000
    return p


def test_store_scans_both_marker_forms():
    fp_body = d.body_fingerprint("a.py", 1, "alpha")
    fp_code = d.code_fingerprint("a.py", 1, "p\n```suggestion\nx = 1\n```")
    prov = _gh_provider([
        f"alpha\n\n<!-- pr-agent-dedup: {fp_body} -->",
        f"beta\n\n<!-- pr-agent-dedup-code: {fp_code} -->",
    ])
    store = d.InlineCommentStore(prov)
    assert store.seen(fp_body)
    assert store.seen(fp_code)
    assert not store.seen("ffffffffffff")
    assert store.seen(None) is False


def test_store_load_failure_degrades_to_empty():
    prov = _gh_provider([])
    prov.pr.get_comments.side_effect = RuntimeError("api down")
    store = d.InlineCommentStore(prov)
    assert store.load() == set()
    assert store.load_failed is True


def test_iter_unsupported_provider_raises():
    class FooProvider:
        pass
    with pytest.raises(NotImplementedError):
        list(d.iter_existing_inline_comment_bodies(FooProvider()))


def test_iter_provider_with_persistent_comment_capability():
    class Provider:
        def get_persistent_comment_bodies(self):
            return ["existing Bitbucket finding"]

    assert list(d.iter_existing_inline_comment_bodies(Provider())) == ["existing Bitbucket finding"]


def _azure_provider(existing_threads=None):
    provider = AzureDevopsProvider.__new__(AzureDevopsProvider)
    provider.azure_devops_client = MagicMock()
    provider.azure_devops_client.get_threads.return_value = existing_threads or []
    provider.repo_slug = "repo"
    provider.workspace_slug = "project"
    provider.pr_num = 1
    return provider


def test_inline_publication_verification_supports_providers_with_comment_capability():
    assert d.can_verify_inline_comment_publication(_azure_provider()) is True
    assert d.can_verify_inline_comment_publication(_gh_provider([])) is True
    assert d.can_verify_inline_comment_publication(_gl_provider([])) is True

    class FooProvider:
        pass

    assert d.can_verify_inline_comment_publication(FooProvider()) is False


# --------------------------------------------------------------------------- #
# GitHub provider integration
# --------------------------------------------------------------------------- #
def _patch_flag(value):
    gs = patch("pr_agent.git_providers.github_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(value)
    return gs


def test_github_filters_seen_and_marks_new():
    seen_fp = d.body_fingerprint("a.py", None, "old body")
    p = _gh_provider([f"old body\n\n<!-- pr-agent-dedup: {seen_fp} -->"])
    gs = _patch_flag(True)
    try:
        p.publish_inline_comments([
            {"path": "a.py", "line": 10, "body": "old body"},     # duplicate -> dropped
            {"path": "b.py", "line": 20, "body": "new body"},     # new -> kept + marker
        ])
    finally:
        gs.stop()
    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 1
    assert published[0]["path"] == "b.py"
    assert "<!-- pr-agent-dedup:" in published[0]["body"]


def test_github_all_duplicates_skips_publish():
    seen_fp = d.body_fingerprint("a.py", None, "old body")
    p = _gh_provider([f"old body\n\n<!-- pr-agent-dedup: {seen_fp} -->"])
    gs = _patch_flag(True)
    try:
        p.publish_inline_comments([{"path": "a.py", "line": 10, "body": "old body"}])
    finally:
        gs.stop()
    p.pr.create_review.assert_not_called()


def test_github_within_batch_duplicate_dropped():
    p = _gh_provider([])
    gs = _patch_flag(True)
    try:
        p.publish_inline_comments([
            {"path": "a.py", "line": 10, "body": "same finding"},
            {"path": "a.py", "line": 10, "body": "same finding"},
        ])
    finally:
        gs.stop()
    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 1


def test_github_flag_off_publishes_unmarked():
    p = _gh_provider([])
    gs = _patch_flag(False)
    try:
        p.publish_inline_comments([{"path": "a.py", "line": 10, "body": "x"}])
    finally:
        gs.stop()
    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 1
    assert "pr-agent-dedup" not in published[0]["body"]


def test_github_comment_reads_include_existing_and_only_successful_new_bodies():
    provider = _gh_provider(["existing inline body", "existing inline body", ""])
    assert provider.get_persistent_comment_bodies() == ["existing inline body"]
    assert provider.get_recent_inline_comment_bodies() == []

    settings_patch = _patch_flag(False)
    try:
        provider.publish_inline_comments([{"path": "a.py", "line": 10, "body": "new inline body"}])
    finally:
        settings_patch.stop()

    assert provider.get_recent_inline_comment_bodies() == ["new inline body"]
    assert provider.get_persistent_comment_bodies() == ["new inline body", "existing inline body"]


def test_github_failed_inline_publish_does_not_report_recent_body():
    provider = _gh_provider([])
    provider.pr.create_review.side_effect = RuntimeError("API unavailable")
    settings_patch = _patch_flag(False)
    try:
        with pytest.raises(RuntimeError, match="API unavailable"):
            provider.publish_inline_comments([{"path": "a.py", "line": 10, "body": "not posted"}])
    finally:
        settings_patch.stop()

    assert provider.get_recent_inline_comment_bodies() == []


def test_github_recent_inline_bodies_do_not_cross_prs():
    provider = _gh_provider([])
    provider.repo = "owner/repo"
    provider.pr_num = 1
    provider._published_inline_comment_bodies = ["from first PR"]
    provider._inline_comment_store = object()
    provider._get_pr = MagicMock(return_value=MagicMock())

    provider.set_pr("https://github.com/owner/repo/pull/2")

    assert provider.get_recent_inline_comment_bodies() == []
    assert provider._inline_comment_store is None


# --------------------------------------------------------------------------- #
# GitLab provider integration
# --------------------------------------------------------------------------- #
class _FakeDiff:
    base_commit_sha = "base"
    start_commit_sha = "start"
    head_commit_sha = "head"


class _FakeTargetFile:
    filename = "a.py"
    old_filename = "a.py"


def _gl_provider(existing_bodies):
    p = GitLabProvider.__new__(GitLabProvider)
    p.id_mr = 1
    p.mr = MagicMock()
    # existing discussions feed the store's marker scan
    discs = []
    for b in existing_bodies:
        disc = MagicMock()
        disc.attributes = {"notes": [{"body": b}]}
        discs.append(disc)
    p.mr.discussions.list.return_value = discs
    p.mr.notes.list.return_value = []
    p.mr.draft_notes.list.return_value = []
    p.get_relevant_diff = MagicMock(return_value=_FakeDiff())
    return p


def _send(p, body, edit_type="addition"):
    p.send_inline_comment(
        body=body, edit_type=edit_type, found=True,
        relevant_file="a.py", relevant_line_in_file="+x = 1",
        source_line_no=10, target_file=_FakeTargetFile(), target_line_no=10,
        original_suggestion=None,
    )


def test_gitlab_posts_new_with_marker_and_skips_duplicate():
    p = _gl_provider([])
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    try:
        _send(p, "**Suggestion:** fix it [possible issue, importance: 7]")
        first = p.mr.discussions.create.call_args.args[0]
        assert "<!-- pr-agent-dedup:" in first["body"]
        # same suggestion again in the same run -> recorded in store -> skipped
        _send(p, "**Suggestion:** fix it [possible issue, importance: 7]")
        assert p.mr.discussions.create.call_count == 1
    finally:
        gs.stop()


def test_gitlab_flag_off_posts_unmarked():
    p = _gl_provider([])
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(False)
    try:
        _send(p, "plain body")
        body = p.mr.discussions.create.call_args.args[0]["body"]
        assert "pr-agent-dedup" not in body
    finally:
        gs.stop()


def test_gitlab_recent_inline_bodies_start_empty():
    p = _gl_provider([])

    assert p.get_recent_inline_comment_bodies() == []


def test_gitlab_recent_inline_bodies_record_successful_posts():
    p = _gl_provider([])
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(False)
    try:
        # a repeated in-memory post is recalled only once
        _send(p, "inline finding")
        _send(p, "inline finding")
    finally:
        gs.stop()

    assert p.get_recent_inline_comment_bodies() == ["inline finding"]


def test_gitlab_recent_inline_bodies_include_marked_posts():
    p = _gl_provider([])
    gs = _flag_on_gitlab()
    try:
        _send(p, "**Suggestion:** fix it [possible issue, importance: 7]")
    finally:
        gs.stop()

    bodies = p.get_recent_inline_comment_bodies()
    assert len(bodies) == 1
    assert "**Suggestion:** fix it [possible issue, importance: 7]" in bodies[0]
    assert "<!-- pr-agent-dedup:" in bodies[0]


def test_gitlab_failed_create_does_not_record_a_recent_body():
    p = _gl_provider([])
    p.mr.discussions.create.side_effect = GitlabCreateError("position rejected", response_code=400)
    p.mr.notes.create.side_effect = GitlabCreateError("note rejected", response_code=400)
    p.get_line_link = MagicMock(return_value="http://link")
    original = {
        "relevant_lines_start": 10, "relevant_lines_end": 11,
        "existing_code": "a = 1", "improved_code": "a = 2",
        "suggestion_content": "fix it", "label": "possible issue", "score": 7,
    }
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(False)
    try:
        p.send_inline_comment(
            body="inline finding", edit_type="addition", found=True,
            relevant_file="a.py", relevant_line_in_file="+a = 2",
            source_line_no=10, target_file=_FakeTargetFile(), target_line_no=10,
            original_suggestion=original,
        )
    finally:
        gs.stop()

    assert p.get_recent_inline_comment_bodies() == []


def test_gitlab_recent_inline_bodies_exclude_unpublished_drafts():
    p = _gl_provider([])
    gs = _flag_on_gitlab()
    try:
        p.send_inline_comment(
            body="draft finding", edit_type="addition", found=True,
            relevant_file="a.py", relevant_line_in_file="+x = 1",
            source_line_no=10, target_file=_FakeTargetFile(), target_line_no=10,
            original_suggestion=None, as_draft=True,
        )
    finally:
        gs.stop()

    assert p.mr.draft_notes.create.called
    # pending drafts are not visible to reviewers yet, so they must not count as published
    assert p.get_recent_inline_comment_bodies() == []


def _gitlab_settings_get(key, default=None):
    if key == "gitlab.publish_code_suggestions_as_review":
        return True
    if key == "config.persistent_inline_comments":
        return False
    return default


@pytest.fixture
def _gl_review_provider():
    p = _gl_provider([])
    p.resolve_outdated_inline_threads = MagicMock(return_value=0)
    p.reconcile_code_suggestion_threads = MagicMock(return_value=None)
    p.get_diff_files = MagicMock(return_value=[MagicMock(filename="a.py", head_file="line\n", patch="")])
    p.send_inline_comment = MagicMock(return_value=True)
    return p


def test_gitlab_recent_inline_bodies_record_drafts_after_bulk_publish(_gl_review_provider):
    p = _gl_review_provider
    published_draft = MagicMock()
    published_draft.note = "draft finding"
    p.mr.draft_notes.list.return_value = [published_draft]

    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _gitlab_settings_get
    try:
        assert p.publish_code_suggestions([{
            "body": "draft finding", "relevant_file": "a.py", "relevant_lines_start": 1, "relevant_lines_end": 1,
        }]) is True
    finally:
        gs.stop()

    assert p.mr.draft_notes.bulk_publish.called
    assert p.get_recent_inline_comment_bodies() == ["draft finding"]


def test_gitlab_failed_bulk_publish_does_not_record_drafts(_gl_review_provider):
    p = _gl_review_provider
    pending_draft = MagicMock()
    pending_draft.note = "unpublished finding"
    p.mr.draft_notes.list.return_value = [pending_draft]
    p.mr.draft_notes.bulk_publish.side_effect = GitlabCreateError("cannot publish")

    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _gitlab_settings_get
    try:
        assert p.publish_code_suggestions([{
            "body": "unpublished finding", "relevant_file": "a.py", "relevant_lines_start": 1, "relevant_lines_end": 1,
        }]) is False
    finally:
        gs.stop()

    assert p.get_recent_inline_comment_bodies() == []


def test_gitlab_persistent_bodies_list_existing_mr_notes_without_duplicates():
    p = _gl_provider(["discussion finding", "discussion finding", "plain note finding"])
    note = MagicMock()
    note.body = "plain note finding"
    draft = MagicMock()
    draft.note = "pending draft finding"
    p.mr.notes.list.return_value = [note, note]
    p.mr.draft_notes.list.return_value = [draft]

    bodies = p.get_persistent_comment_bodies()

    assert bodies == ["discussion finding", "plain note finding", "pending draft finding"]
    p.mr.notes.list.assert_not_called()


def test_gitlab_persistent_bodies_include_recent_posts_only_once():
    p = _gl_provider([])
    p._published_inline_comment_bodies = ["just posted"]

    bodies = p.get_persistent_comment_bodies()

    assert "just posted" in bodies
    assert bodies.count("just posted") == 1


def test_gitlab_persistent_bodies_survive_draft_listing_failure():
    p = _gl_provider(["discussion finding"])
    p.mr.draft_notes.list.side_effect = GitlabCreateError("draft notes unavailable")

    bodies = p.get_persistent_comment_bodies()

    assert "discussion finding" in bodies


def test_gitlab_fallback_leaves_reduced_key_issue_in_summary():
    p = _gl_provider([])
    p.mr.discussions.create.side_effect = GitlabCreateError("position rejected", response_code=400)
    p.get_line_link = MagicMock(return_value="http://link")
    body = "**Possible Issue**\n\nfinding text"
    fingerprint = d.key_issue_fingerprint("a.py", body)
    location_fingerprint = d.key_issue_location_fingerprint(fingerprint, 2, 3)
    marked_body = d.key_issue_body_with_markers(body, fingerprint, location_fingerprint)
    gs = _flag_on_gitlab()
    try:
        published = p.send_inline_comment(
            body=marked_body, edit_type="addition", found=True,
            relevant_file="a.py", relevant_line_in_file="+x = 1",
            source_line_no=10, target_file=_FakeTargetFile(), target_line_no=10,
            original_suggestion={
                "relevant_file": "a.py",
                "relevant_lines_start": 2,
                "relevant_lines_end": 3,
                "body": body,
                "fallback_to_pr_comment": False,
            },
        )
    finally:
        gs.stop()

    # Reduced key-issue shapes carry no existing_code/improved_code/label, so the
    # general-note fallback cannot rebuild a suggestion from them: it fails and the
    # finding stays in the review summary (as the docs describe) instead of being
    # published with a misleading "Cannot implement directly" footer.
    assert published is False
    assert not p.mr.notes.create.called
    assert p.get_recent_inline_comment_bodies() == []


# --------------------------------------------------------------------------- #
# regression cases added after review
# --------------------------------------------------------------------------- #
def test_body_fingerprint_strips_non_standard_label():
    # hyphen/digit/capitalised labels must still be stripped so the body
    # fingerprint is stable across runs (review finding: tag regex too narrow)
    a = d.body_fingerprint(
        "f.py", 10,
        "**Suggestion:** Do the thing [best-practice, importance: 3]")
    b = d.body_fingerprint("f.py", 10, "Do the thing")
    assert a == b


def test_github_code_fingerprint_or_match_across_runs():
    # existing comment carries ONLY a code marker; a new comment with different
    # prose but the same suggestion block must be dropped via the code fp even
    # though its body fingerprint differs.
    code_fp = d.code_fingerprint("a.py", None, "p\n```suggestion\nx = 1\n```")
    p = _gh_provider([f"earlier wording\n\n<!-- pr-agent-dedup-code: {code_fp} -->"])
    gs = _patch_flag(True)
    try:
        p.publish_inline_comments([
            {"path": "a.py", "line": 10,
             "body": "totally different wording\n```suggestion\nx = 1\n```"},
        ])
    finally:
        gs.stop()
    p.pr.create_review.assert_not_called()


def test_github_preserves_code_fingerprint_when_hunk_validation_replaces_suggestion_block():
    original_body = "**Suggestion:** fix it\n```suggestion\nx = 1\n```"
    code_fp = d.code_fingerprint("a.py", None, original_body)
    p = _gh_provider([f"earlier wording\n\n<!-- pr-agent-dedup-code: {code_fp} -->"])

    def _replace_with_diff(suggestions):
        transformed = suggestions[0].copy()
        transformed["body"] = "**Suggestion:** fix it\n<details>\n```diff\n-x = 0\n+x = 1\n```\n</details>"
        return [transformed]

    p.validate_comments_inside_hunks = MagicMock(side_effect=_replace_with_diff)
    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions([{
            "body": original_body,
            "relevant_file": "a.py",
            "relevant_lines_start": 10,
            "relevant_lines_end": 10,
        }])
    finally:
        gs.stop()

    p.pr.create_review.assert_not_called()


def test_github_preserves_body_fingerprint_when_hunk_validation_rewrites_body():
    # Keep the pre-rewrite body fingerprint when hunk validation rewrites the body.
    original_body = (
        "**Suggestion:** Proposed documentation\n"
        "```suggestion\n"
        "def handle_request(request: Request) -> Response:\n"
        '    """Handle the incoming request."""\n'
        "```"
    )
    body_fp = d.body_fingerprint("a.py", None, original_body)
    code_fp = d.code_fingerprint("a.py", None, original_body)
    p = _gh_provider([f"earlier run\n\n{d.build_markers(body_fp, code_fp)}"])
    rerun_body = (
        "**Suggestion:** Proposed documentation\n"
        "```suggestion\n"
        "def handle_request(request: Request) -> Response:\n"
        '    """Process the incoming request."""\n'
        "```"
    )
    rewritten_body = (
        "**Suggestion:** Proposed documentation\n\n"
        "<details><summary>New proposed code:</summary>\n\n"
        "```diff\n"
        " def handle_request(request: Request) -> Response:\n"
        '+    """Process the incoming request."""\n'
        "```\n\n</details>"
    )
    assert d.body_fingerprint("a.py", None, rewritten_body) != body_fp
    assert d.code_fingerprint("a.py", None, rerun_body) != code_fp

    def _replace_with_diff(suggestions):
        transformed = suggestions[0].copy()
        transformed["body"] = rewritten_body
        return [transformed]

    p.validate_comments_inside_hunks = MagicMock(side_effect=_replace_with_diff)
    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions([{
            "body": rerun_body,
            "relevant_file": "a.py",
            "relevant_lines_start": 10,
            "relevant_lines_end": 10,
        }]) is True
    finally:
        gs.stop()

    p.validate_comments_inside_hunks.assert_called_once()
    p.pr.create_review.assert_not_called()


def test_github_preserves_body_fingerprint_when_oversized_suggestion_is_trimmed():
    p = _gh_provider([])
    p.max_comment_chars = 120
    p.limit_output_characters = lambda text, limit: text[:limit]
    p.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
    oversized_body = (
        "**Suggestion:** Validate request\n"
        "```suggestion\n"
        "def validate_payload(payload: dict) -> bool:\n"
        + ("    assert payload is not None\n" * 5)
        + "```"
    )
    expected_fp = d.body_fingerprint("a.py", None, oversized_body)
    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions([{
            "body": oversized_body,
            "relevant_file": "a.py",
            "relevant_lines_start": 20,
            "relevant_lines_end": 20,
        }]) is True
    finally:
        gs.stop()

    p.pr.create_review.assert_called_once()
    posted_body = p.pr.create_review.call_args.kwargs["comments"][0]["body"]
    assert f"<!-- pr-agent-dedup: {expected_fp} -->" in posted_body


def test_github_relocated_short_prose_suggestions_in_same_file_do_not_collide():
    # Compute body fingerprints before hunk relocation wraps distinct suggestions in <details>.
    p = _gh_provider([])
    p.diff_files = [SimpleNamespace(
        filename="app.py",
        patch="@@ -2,2 +2,2 @@\n-    return a\n+    return a + 1\n     pass\n"
              "@@ -12,2 +12,2 @@\n-    return b\n+    return b + 1\n     pass\n",
        language="python",
    )]
    p.get_diff_files = MagicMock(return_value=p.diff_files)

    alpha_body = '**Suggestion:** Proposed documentation\n```suggestion\ndef alpha(a):\n    """Add one."""\n```'
    beta_body = '**Suggestion:** Proposed documentation\n```suggestion\ndef beta(b):\n    """Increment."""\n```'
    expected_alpha_fp = d.body_fingerprint("app.py", None, alpha_body)
    expected_beta_fp = d.body_fingerprint("app.py", None, beta_body)
    assert expected_alpha_fp != expected_beta_fp

    suggestions = [
        {
            "body": alpha_body,
            "relevant_file": "app.py",
            "relevant_lines_start": 1,
            "relevant_lines_end": 1,
            "original_suggestion": {
                "existing_code": "def alpha(a):",
                "improved_code": 'def alpha(a):\n    """Add one."""',
            },
        },
        {
            "body": beta_body,
            "relevant_file": "app.py",
            "relevant_lines_start": 11,
            "relevant_lines_end": 11,
            "original_suggestion": {
                "existing_code": "def beta(b):",
                "improved_code": 'def beta(b):\n    """Increment."""',
            },
        },
    ]

    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions(suggestions) is True
    finally:
        gs.stop()

    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 2
    assert "<details><summary>New proposed code:</summary>" in published[0]["body"]
    assert "<details><summary>New proposed code:</summary>" in published[1]["body"]
    assert "def alpha(a):" in published[0]["body"]
    assert "def beta(b):" in published[1]["body"]
    assert f"<!-- pr-agent-dedup: {expected_alpha_fp} -->" in published[0]["body"]
    assert f"<!-- pr-agent-dedup: {expected_beta_fp} -->" in published[1]["body"]


def test_github_does_not_send_pre_transform_fingerprint_to_api():
    original_body = "**Suggestion:** fix it\n```suggestion\nx = 1\n```"
    expected_body_fp = d.body_fingerprint("a.py", None, original_body)
    p = _gh_provider([])

    def _replace_with_diff(suggestions):
        transformed = suggestions[0].copy()
        transformed["body"] = "**Suggestion:** fix it\n<details>\n```diff\n-x = 0\n+x = 1\n```\n</details>"
        return [transformed]

    p.validate_comments_inside_hunks = MagicMock(side_effect=_replace_with_diff)
    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions([{
            "body": original_body,
            "relevant_file": "a.py",
            "relevant_lines_start": 10,
            "relevant_lines_end": 10,
        }])
    finally:
        gs.stop()

    published = p.pr.create_review.call_args.kwargs["comments"]
    assert "_dedup_body_fp" not in published[0]
    assert "_dedup_code_fp" not in published[0]
    assert f"<!-- pr-agent-dedup: {expected_body_fp} -->" in published[0]["body"]
    assert "<!-- pr-agent-dedup-code:" in published[0]["body"]


def test_github_strips_pre_transform_fingerprint_when_feature_is_disabled():
    p = _gh_provider([])
    p.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
    gs = _patch_flag(False)
    try:
        assert p.publish_code_suggestions([{
            "body": "**Suggestion:** fix it\n```suggestion\nx = 1\n```",
            "relevant_file": "a.py",
            "relevant_lines_start": 10,
            "relevant_lines_end": 10,
        }])
    finally:
        gs.stop()

    published = p.pr.create_review.call_args.kwargs["comments"]
    assert "_dedup_body_fp" not in published[0]
    assert "_dedup_code_fp" not in published[0]
    assert "pr-agent-dedup" not in published[0]["body"]


def test_github_pre_marked_key_issues_sharing_opening_do_not_collide():
    shared_prefix = (
        "Unchecked response payload when decoding incoming webhook JSON request body — "
        "validation is bypassed before handler dispatch: "
    )
    first_issue = {
        "relevant_file": "api.py",
        "issue_header": "Bug",
        "issue_content": f"{shared_prefix}first endpoint drops empty bodies.",
        "start_line": 10,
        "end_line": 10,
    }
    second_issue = {
        "relevant_file": "api.py",
        "issue_header": "Bug",
        "issue_content": f"{shared_prefix}second endpoint drops malformed JSON.",
        "start_line": 30,
        "end_line": 30,
        "existing_code": "payload = None",
        "improved_code": "payload = {}",
    }

    head_lines = [f"line_{idx} = {idx}" for idx in range(1, 36)]
    head_lines[29] = "payload = None"
    p = _gh_provider([])
    p.diff_files = [
        FilePatchInfo(
            base_file="",
            head_file="\n".join(head_lines) + "\n",
            patch=(
                "@@ -10,2 +10,2 @@\n-line_10 = 0\n+line_10 = 10\n line_11 = 11\n"
                "@@ -31,2 +31,2 @@\n-line_31 = 0\n+line_31 = 31\n line_32 = 32\n"
            ),
            filename="api.py",
            head_file_is_complete=True,
        )
    ]
    p.get_diff_files = MagicMock(return_value=p.diff_files)

    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = p
    reviewer.pr_url = "https://example/pr/1"
    data = {"review": {"key_issues_to_review": [first_issue, second_issue]}}

    gs = _patch_flag(True)
    with patch("pr_agent.commands.pr_reviewer.get_committable_code_suggestions", return_value=True):
        try:
            result = reviewer._publish_key_issues_as_inline_comments(data)
            same_run_store = d.get_inline_comment_store(p)
        finally:
            gs.stop()

    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 2
    assert d.body_fingerprint("api.py", None, published[0]["body"]) == d.body_fingerprint(
        "api.py", None, published[1]["body"]
    )
    assert not same_run_store.seen(d.body_fingerprint("api.py", None, published[0]["body"]))
    assert "<details><summary>New proposed code:</summary>" in published[1]["body"]
    assert published[0]["body"].count("pr-agent-dedup:") == 1
    assert published[1]["body"].count("pr-agent-dedup:") == 1
    assert "key_issues_to_review" not in result["review"]
    for item in published:
        assert "_dedup_key_issue" not in item
        assert "_dedup_body_fp" not in item
        assert "_dedup_code_fp" not in item


def test_github_suggestion_ending_with_key_issue_markers_still_dedups():
    suggestion_body = (
        "**Suggestion:** remove stale marker fixtures\n"
        "```suggestion\n"
        "cleaned = raw\n"
        "```\n\n"
        "<!-- pr-agent-dedup: deadbeef1234 -->\n"
        "<!-- pr-agent-key-issue-location: 0123456789ab -->"
    )
    expected_body_fp = d.body_fingerprint("a.py", None, suggestion_body)
    expected_code_fp = d.code_fingerprint("a.py", None, suggestion_body)

    first_provider = _gh_provider([])
    first_provider.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
    gs = _patch_flag(True)
    try:
        assert first_provider.publish_code_suggestions([{
            "body": suggestion_body,
            "relevant_file": "a.py",
            "relevant_lines_start": 5,
            "relevant_lines_end": 5,
        }]) is True
        posted_body = first_provider.pr.create_review.call_args.kwargs["comments"][0]["body"]
        assert f"<!-- pr-agent-dedup: {expected_body_fp} -->" in posted_body
        assert f"<!-- pr-agent-dedup-code: {expected_code_fp} -->" in posted_body

        second_provider = _gh_provider([posted_body])
        second_provider.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
        assert second_provider.publish_code_suggestions([{
            "body": suggestion_body,
            "relevant_file": "a.py",
            "relevant_lines_start": 5,
            "relevant_lines_end": 5,
        }]) is True
    finally:
        gs.stop()

    second_provider.pr.create_review.assert_not_called()


def test_github_marker_literals_in_suggestion_code_are_preserved():
    other_body = "**Suggestion:** unrelated cleanup\n```suggestion\nclean = True\n```"
    other_fp = d.body_fingerprint("tests/test_dedup.py", None, other_body)
    code_block = (
        "```suggestion\n"
        f'marker = "<!-- pr-agent-dedup: {other_fp} -->"\n'
        f"<!-- pr-agent-dedup: {other_fp} -->\n"
        "<!-- pr-agent-key-issue-location: 0123456789ab -->\n"
        "```"
    )
    suggestion_body = f"**Suggestion:** keep literal marker fixtures\n{code_block}"
    expected_body_fp = d.body_fingerprint("tests/test_dedup.py", None, suggestion_body)
    expected_code_fp = d.code_fingerprint("tests/test_dedup.py", None, suggestion_body)

    p = _gh_provider([])
    p.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions([
            {
                "body": suggestion_body,
                "relevant_file": "tests/test_dedup.py",
                "relevant_lines_start": 5,
                "relevant_lines_end": 5,
            },
            {
                "body": other_body,
                "relevant_file": "tests/test_dedup.py",
                "relevant_lines_start": 20,
                "relevant_lines_end": 20,
            },
        ]) is True
    finally:
        gs.stop()

    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 2
    assert code_block in published[0]["body"]
    assert f"<!-- pr-agent-dedup: {expected_body_fp} -->" in published[0]["body"]
    assert f"<!-- pr-agent-dedup-code: {expected_code_fp} -->" in published[0]["body"]
    assert "clean = True" in published[1]["body"]


def _literal_marker_suggestions():
    path = "tests/test_markers.py"
    body_a = (
        "**Suggestion:** Use a valid body marker fixture.\n"
        "```suggestion\n"
        '    marker = "<!-- pr-agent-dedup: deadbeef1234 -->"\n'
        "```"
    )
    body_b = (
        "**Suggestion:** Exercise the code marker parser.\n"
        "```suggestion\n"
        '    marker = "<!-- pr-agent-dedup-code: 0123456789ab -->"\n'
        "```"
    )
    return path, body_a, body_b


def test_literal_dedup_markers_in_suggestion_code_stay_distinct():
    path, body_a, body_b = _literal_marker_suggestions()

    assert d.extract_suggestion_code(body_a) == '    marker = "<!-- pr-agent-dedup: deadbeef1234 -->"'
    assert d.extract_suggestion_code(body_b) == '    marker = "<!-- pr-agent-dedup-code: 0123456789ab -->"'
    assert d.code_fingerprint(path, None, body_a) != d.code_fingerprint(path, None, body_b)


def test_github_distinct_suggestions_with_literal_dedup_markers_both_publish():
    path, body_a, body_b = _literal_marker_suggestions()

    for rows in [[(2, body_a), (4, body_b)], [(4, body_b), (2, body_a)]]:
        p = _gh_provider([])
        p.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
        gs = _patch_flag(True)
        try:
            assert p.publish_code_suggestions([
                {
                    "body": body,
                    "relevant_file": path,
                    "relevant_lines_start": line,
                    "relevant_lines_end": line,
                }
                for line, body in rows
            ]) is True
        finally:
            gs.stop()

        published = p.pr.create_review.call_args.kwargs["comments"]
        assert [comment["line"] for comment in published] == [line for line, _ in rows]


def test_github_literal_marker_suggestion_is_not_suppressed_across_runs():
    path, body_a, body_b = _literal_marker_suggestions()
    suggestion_a = {
        "body": body_a,
        "relevant_file": path,
        "relevant_lines_start": 2,
        "relevant_lines_end": 2,
    }
    first = _gh_provider([])
    first.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
    gs = _patch_flag(True)
    try:
        assert first.publish_code_suggestions([suggestion_a]) is True
        posted_a = first.pr.create_review.call_args.kwargs["comments"][0]["body"]

        for line in (4, 2):
            second = _gh_provider([posted_a])
            second.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
            assert second.publish_code_suggestions([{
                "body": body_b,
                "relevant_file": path,
                "relevant_lines_start": line,
                "relevant_lines_end": line,
            }]) is True
            assert len(second.pr.create_review.call_args.kwargs["comments"]) == 1

        duplicate = _gh_provider([posted_a])
        duplicate.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
        assert duplicate.publish_code_suggestions([suggestion_a]) is True
        duplicate.pr.create_review.assert_not_called()
    finally:
        gs.stop()


def test_strip_markers_preserves_literal_markers_inside_fenced_blocks():
    literal = "<!-- pr-agent-dedup: 123456789abc -->"
    code_literal = "<!-- pr-agent-dedup-code: 0123456789ab -->"
    body = (
        "**Suggestion:** keep marker fixtures\n"
        "```suggestion\n"
        f'    marker = "{literal}"\n'
        "```\n"
        "```text\n"
        f"{code_literal}\n"
        "```"
    )
    marked = d.body_with_markers(body, "aaaaaaaaaaaa", "bbbbbbbbbbbb")

    stripped = d.strip_markers(marked)

    assert literal in stripped
    assert code_literal in stripped
    assert "<!-- pr-agent-dedup: aaaaaaaaaaaa -->" not in stripped
    assert "<!-- pr-agent-dedup-code: bbbbbbbbbbbb -->" not in stripped


@pytest.mark.parametrize("size", [65000, 65001])
def test_github_oversized_inline_body_preserves_literal_markers_in_code(size):
    path, body_a, _ = _literal_marker_suggestions()
    p = _gh_provider([])
    p.publish_inline_comments([
        {"path": path, "line": 2, "body": (body_a + "\n").ljust(size, "x")},
    ])

    published = p.pr.create_review.call_args.kwargs["comments"][0]["body"]
    assert '    marker = "<!-- pr-agent-dedup: deadbeef1234 -->"' in published.splitlines()[2]
    assert not published.endswith("<!-- pr-agent-dedup: deadbeef1234 -->")


def test_github_trailing_marker_literals_in_prose_and_indented_code_get_marked():
    seen_fp = "deadbeef1234"
    quoted_marker_body = (
        "**Suggestion:** remove copied marker comment\n"
        f"<!-- pr-agent-dedup: {seen_fp} -->"
    )
    indented_code_body = (
        "**Suggestion:** keep indented HTML comment fixture\n\n"
        f"    <!-- pr-agent-dedup: {seen_fp} -->\n"
        "    <!-- pr-agent-key-issue-location: 0123456789ab -->"
    )
    expected_quoted_fp = d.body_fingerprint("a.py", None, quoted_marker_body)
    expected_indented_fp = d.body_fingerprint("a.py", None, indented_code_body)

    p = _gh_provider([f"earlier body\n\n<!-- pr-agent-dedup: {seen_fp} -->"])
    p.validate_comments_inside_hunks = MagicMock(side_effect=lambda suggestions: suggestions)
    gs = _patch_flag(True)
    try:
        assert p.publish_code_suggestions([
            {"body": quoted_marker_body, "relevant_file": "a.py", "relevant_lines_start": 5, "relevant_lines_end": 5},
            {"body": indented_code_body, "relevant_file": "a.py", "relevant_lines_start": 9, "relevant_lines_end": 9},
        ]) is True
    finally:
        gs.stop()

    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 2
    assert f"<!-- pr-agent-dedup: {expected_quoted_fp} -->" in published[0]["body"]
    assert f"<!-- pr-agent-dedup: {expected_indented_fp} -->" in published[1]["body"]


def test_store_unsupported_provider_degrades():
    class FooProvider:
        pass
    store = d.InlineCommentStore(FooProvider())
    assert store.load() == set()
    assert store.seen("abcabcabcabc") is False


def test_gitlab_skips_when_existing_discussion_has_marker():
    body = "**Suggestion:** already here [possible issue, importance: 7]"
    seen_fp = d.body_fingerprint("a.py", 10, body)
    p = _gl_provider([f"already here\n\n<!-- pr-agent-dedup: {seen_fp} -->"])
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    try:
        _send(p, body)
        p.mr.discussions.create.assert_not_called()
    finally:
        gs.stop()


def test_gitlab_fallback_note_carries_marker_and_records():
    p = _gl_provider([])
    p.mr.discussions.create.side_effect = GitlabCreateError("position rejected", response_code=400)
    p.get_line_link = MagicMock(return_value="http://link")
    original = {
        "relevant_lines_start": 10, "relevant_lines_end": 11,
        "existing_code": "a = 1", "improved_code": "a = 2",
        "suggestion_content": "fix it", "label": "possible issue", "score": 7,
    }

    def _send_fb():
        p.send_inline_comment(
            body="**Suggestion:** fix it [possible issue, importance: 7]",
            edit_type="addition", found=True, relevant_file="a.py",
            relevant_line_in_file="+a = 2", source_line_no=10,
            target_file=_FakeTargetFile(), target_line_no=10,
            original_suggestion=original,
        )

    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    try:
        _send_fb()
        assert p.mr.notes.create.called
        note_body = p.mr.notes.create.call_args.args[0]["body"]
        assert "<!-- pr-agent-dedup:" in note_body
        # second identical send is skipped because the fallback recorded the fp
        _send_fb()
        assert p.mr.notes.create.call_count == 1
    finally:
        gs.stop()


def test_gitlab_skips_when_fallback_note_has_marker():
    # GitLab includes ordinary fallback notes as individual-note discussions.
    body = "**Suggestion:** from fallback [possible issue, importance: 7]"
    seen_fp = d.body_fingerprint("a.py", 10, body)
    p = _gl_provider([])
    note = MagicMock()
    note.body = f"from fallback\n\n<!-- pr-agent-dedup: {seen_fp} -->"
    p.mr.notes.list.return_value = [note]
    discussion = MagicMock()
    discussion.attributes = {"individual_note": True, "notes": [{"type": None, "body": note.body}]}
    p.mr.discussions.list.return_value = [discussion]
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    try:
        _send(p, body)
        p.mr.discussions.list.assert_called_once_with(get_all=True, per_page=100)
        p.mr.discussions.create.assert_not_called()
        p.mr.notes.list.assert_not_called()
    finally:
        gs.stop()


def test_gitlab_skips_when_pending_draft_note_has_marker():
    # gitlab.publish_code_suggestions_as_review queues suggestions as draft notes,
    # which are invisible via discussions/notes listings until published. A pending
    # draft's marker must still be found, so a suggestion isn't re-queued as a
    # duplicate while an earlier draft of it is still waiting to be published.
    body = "**Suggestion:** still pending [possible issue, importance: 7]"
    seen_fp = d.body_fingerprint("a.py", 10, body)
    p = _gl_provider([])
    draft = MagicMock()
    draft.note = f"still pending\n\n<!-- pr-agent-dedup: {seen_fp} -->"
    p.mr.draft_notes.list.return_value = [draft]
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    try:
        _send(p, body)
        p.mr.discussions.create.assert_not_called()
        p.mr.draft_notes.create.assert_not_called()
    finally:
        gs.stop()


def _flag_on_gitlab():
    gs = patch("pr_agent.git_providers.gitlab_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    return gs


def test_gitlab_deletion_anchored_on_source_line():
    # deletions anchor on the old (source) line; two deletions sharing a
    # target line but different source lines must not collide.
    p = _gl_provider([])
    gs = _flag_on_gitlab()
    try:
        _send(p, "**Suggestion:** drop it [possible issue, importance: 7]", edit_type="deletion")
        first = p.mr.discussions.create.call_args.args[0]
        expected = d.body_fingerprint(
            "a.py", 10,
            "**Suggestion:** drop it [possible issue, importance: 7]")
        assert f"<!-- pr-agent-dedup: {expected} -->" in first["body"]
    finally:
        gs.stop()


def test_gitlab_marker_survives_when_body_clipped():
    p = _gl_provider([])
    p.max_comment_chars = 60
    gs = _flag_on_gitlab()
    try:
        _send(p, "x" * 500)
        posted = p.mr.discussions.create.call_args.args[0]["body"]
        assert "<!-- pr-agent-dedup:" in posted
        assert len(posted) <= 60
    finally:
        gs.stop()


def test_github_fallback_republish_marks_and_does_not_filter():
    # A fallback re-publish (disable_fallback=True) of an unmarked, "fixed"
    # comment must still receive a marker and must not be filtered out, even if
    # its fingerprint is already in the store, so it dedups on later runs.
    p = _gh_provider([])
    gs = _patch_flag(True)
    try:
        store = d.get_inline_comment_store(p)
        body = "fixed comment with no code block"
        store.add(d.body_fingerprint("a.py", None, body))  # pretend already seen
        p.publish_inline_comments(
            [{"path": "a.py", "line": 10, "body": body}], disable_fallback=True)
    finally:
        gs.stop()
    published = p.pr.create_review.call_args.kwargs["comments"]
    assert len(published) == 1
    assert "<!-- pr-agent-dedup:" in published[0]["body"]


def test_github_truncated_fallback_keeps_the_original_dedup_markers():
    # The 422 fallback truncates a suggestion at its code fence; the dedup markers
    # appended after the block must survive so the next run still recognises the
    # full suggestion instead of posting a one-line duplicate on every run.
    original = "**Suggestion:** use the helper\n```suggestion\nx = 1\n```"
    body_fp = d.body_fingerprint("a.py", 1, original)
    code_fp = d.code_fingerprint("a.py", 1, original)
    marked = d.body_with_markers(original, body_fp, code_fp)
    provider = GithubProvider.__new__(GithubProvider)

    fixed = provider._try_fix_invalid_inline_comments([{"path": "a.py", "line": 1, "body": marked}])

    assert len(fixed) == 1
    assert "```suggestion" not in fixed[0]["body"]
    assert "x = 1" not in fixed[0]["body"]
    fps = d.marker_fingerprints(fixed[0]["body"])
    assert body_fp in fps
    assert code_fp in fps


def test_github_truncated_fallback_comment_suppresses_the_next_run():
    # Simulate the next run scanning a posted one-liner: the preserved markers
    # must make the store treat the full original suggestion as already posted.
    original = "**Suggestion:** use the helper\n```suggestion\nx = 1\n```"
    body_fp = d.body_fingerprint("a.py", 1, original)
    code_fp = d.code_fingerprint("a.py", 1, original)
    marked = d.body_with_markers(original, body_fp, code_fp)
    provider = GithubProvider.__new__(GithubProvider)
    fixed = provider._try_fix_invalid_inline_comments([{"path": "a.py", "line": 1, "body": marked}])[0]

    store = d.InlineCommentStore(_gh_provider([]))
    store.add_body(fixed["body"])  # scan of the existing comment on the next run
    assert store.seen(body_fp)
    assert store.seen(code_fp)


def test_github_422_fallback_records_embedded_fingerprints():
    verified_orig = (
        "**Suggestion:** keep valid\n```suggestion\ny = 2\n```\n"
        "<!-- pr-agent-key-issue-location: 0123456789ab -->"
    )
    verified_body_fp = d.body_fingerprint("a.py", None, verified_orig)
    verified_code_fp = d.code_fingerprint("a.py", None, verified_orig)

    invalid_orig = (
        "**Suggestion:** use the helper\n```suggestion\nx = 1\n```\n"
        + ("extra context " * 12)
    )
    invalid_body_fp = d.body_fingerprint("a.py", None, invalid_orig)
    invalid_code_fp = d.code_fingerprint("a.py", None, invalid_orig)

    p = _gh_provider([])
    p.pr.create_review.side_effect = [GithubException(422, {"message": "invalid"}), None, None]
    p._verify_code_comments = lambda comments: (
        [comments[0]],
        [(comments[1], Exception("422"))],
    )

    gs = patch("pr_agent.git_providers.github_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    m.return_value.github = SimpleNamespace(try_fix_invalid_inline_comments=True)
    try:
        assert p.publish_inline_comments([
            {"path": "a.py", "line": 2, "body": verified_orig},
            {"path": "a.py", "line": 1, "body": invalid_orig},
        ]) is True
        same_run_store = d.get_inline_comment_store(p)
        assert same_run_store.seen(verified_body_fp)
        assert same_run_store.seen(verified_code_fp)
        assert same_run_store.seen(invalid_body_fp)
        assert same_run_store.seen(invalid_code_fp)
    finally:
        gs.stop()

    fixed_body = p.pr.create_review.call_args_list[2].kwargs["comments"][0]["body"]
    repaired_body_fp = d.body_fingerprint("a.py", None, fixed_body)
    assert repaired_body_fp != invalid_body_fp
    assert not same_run_store.seen(repaired_body_fp)


def test_github_422_fallback_repaired_key_issue_is_not_double_marked():
    marked_finding = d.key_issue_body_with_markers(
        "**Possible Issue**\n\nLock is not released.\n\n```suggestion\nrelease()\n```",
        "111111111111",
        "aaaaaaaaaaaa",
    )
    p = _gh_provider([])
    p.pr.create_review.side_effect = [GithubException(422, {"message": "invalid"}), None]
    p._verify_code_comments = lambda comments: ([], [(comments[0], Exception("422"))])

    gs = patch("pr_agent.git_providers.github_provider.get_settings")
    m = gs.start()
    m.return_value.get.side_effect = _flag_side_effect(True)
    m.return_value.github = SimpleNamespace(try_fix_invalid_inline_comments=True)
    try:
        assert p.publish_inline_comments([{
            "path": "a.py",
            "start_line": 2,
            "start_side": "RIGHT",
            "line": 3,
            "body": marked_finding,
            "_dedup_key_issue": True,
        }]) is True
    finally:
        gs.stop()

    repaired = p.pr.create_review.call_args_list[1].kwargs["comments"][0]
    assert "_dedup_key_issue" not in repaired
    assert "```text fix\nrelease()\n```" in repaired["body"]
    assert repaired["body"].count("pr-agent-dedup:") == 1
    assert "<!-- pr-agent-key-issue-location: aaaaaaaaaaaa -->" in repaired["body"]


def test_code_fingerprint_is_case_sensitive():
    fp_lower = d.code_fingerprint("f.py", 1, "x\n```suggestion\nuserId = 1\n```")
    fp_upper = d.code_fingerprint("f.py", 1, "x\n```suggestion\nUSERID = 1\n```")
    assert fp_lower != fp_upper


def test_fingerprints_are_marker_invariant():
    plain = "**Suggestion:** fix it\n```suggestion\na = 1\n```"
    marked = plain + "\n\n" + d.build_markers(
        d.body_fingerprint("f.py", 1, plain), d.code_fingerprint("f.py", 1, plain))
    assert d.body_fingerprint("f.py", 1, plain) == d.body_fingerprint("f.py", 1, marked)
    assert d.code_fingerprint("f.py", 1, plain) == d.code_fingerprint("f.py", 1, marked)


def test_has_marker_requires_wellformed_marker():
    assert d.has_marker("body\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->")
    assert not d.has_marker("a comment that merely mentions <!-- pr-agent-dedup: in prose")
    assert not d.has_marker("no marker at all")


def test_is_agent_inline_comment_accepts_the_agents_own_bodies():
    assert d.is_agent_inline_comment(
        "**Suggestion:** Rename this [best practice, importance: 5]\n```suggestion\nx = 1\n```")
    assert d.is_agent_inline_comment("\n  **suggestion:** case and leading whitespace are ignored")
    assert d.is_agent_inline_comment("**Possible Issue**\n\nx\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->")


def test_is_agent_inline_comment_rejects_hand_written_bodies():
    assert not d.is_agent_inline_comment("Please rename this variable before we merge.")
    assert not d.is_agent_inline_comment("Here is my **Suggestion:** rename it")
    assert not d.is_agent_inline_comment("")
    assert not d.is_agent_inline_comment(None)


def test_marker_fingerprints_collects_every_marker():
    body = ("x\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->"
            "\n<!-- pr-agent-dedup-code: b1b2c3d4e5f6 -->"
            "\n<!-- pr-agent-key-issue-location: c1b2c3d4e5f6 -->")
    assert d.marker_fingerprints(body) == {
        "a1b2c3d4e5f6", "b1b2c3d4e5f6", "c1b2c3d4e5f6"}
    assert d.marker_fingerprints("") == set()
    assert d.marker_fingerprints(None) == set()


def test_release_frees_a_fingerprint_the_store_had_already_loaded():
    store = d.InlineCommentStore(MagicMock())
    with patch.object(d, "iter_existing_inline_comment_bodies",
                      return_value=["x\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->"]):
        assert store.seen("a1b2c3d4e5f6")
        store.release({"a1b2c3d4e5f6"})
        assert not store.seen("a1b2c3d4e5f6")


def test_release_before_the_load_survives_it():
    # The sweep can run before anything reads the store; the scan must not
    # re-suppress a fingerprint whose thread it just resolved.
    store = d.InlineCommentStore(MagicMock())
    store.release({"a1b2c3d4e5f6"})
    with patch.object(d, "iter_existing_inline_comment_bodies",
                      return_value=["x\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->"]):
        assert not store.seen("a1b2c3d4e5f6")


def test_release_leaves_every_other_thread_suppressive():
    store = d.InlineCommentStore(MagicMock())
    with patch.object(d, "iter_existing_inline_comment_bodies", return_value=[
            "x\n\n<!-- pr-agent-dedup: a1b2c3d4e5f6 -->",
            "y\n\n<!-- pr-agent-dedup: d1b2c3d4e5f6 -->"]):
        store.release({"a1b2c3d4e5f6"})
        assert not store.seen("a1b2c3d4e5f6")
        assert store.seen("d1b2c3d4e5f6")
