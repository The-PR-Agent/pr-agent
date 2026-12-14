"""Unit tests for ``pr_agent.servers.utils.DefaultDictWithTimeout`` and a few
helper functions in ``pr_agent.servers.github_app``.

These tests intentionally avoid network, external credentials, and real sleeps.
Time-dependent behavior is exercised by monkeypatching ``time.monotonic`` on the
``pr_agent.servers.utils`` module.
"""

import asyncio
from types import SimpleNamespace

import pytest

from pr_agent.algo.git_patch_processing import extract_hunk_lines_from_patch
from pr_agent.algo.utils import update_settings_from_args
from pr_agent.servers import github_app
from pr_agent.servers import utils as servers_utils
from pr_agent.servers.utils import DefaultDictWithTimeout

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _snapshot_ask_diff_hunk(settings):
    """Snapshot the ``ask_diff_hunk`` setting.

    Returns ``(sentinel, original)`` where ``original is sentinel`` indicates
    the key was absent prior to the snapshot.  The sentinel is a fresh object
    so callers can distinguish "absent" from "present-as-None".
    """
    sentinel = object()
    original = settings.get("ask_diff_hunk", sentinel)
    return sentinel, original


def _restore_ask_diff_hunk(settings, original, sentinel):
    """Restore ``ask_diff_hunk`` to the state captured by ``_snapshot_ask_diff_hunk``.

    When the baseline was absent (``original is sentinel``), the key is truly
    removed via ``unset(force=True)`` rather than being set to ``None`` —
    Dynaconf's ``LazySettings`` does not support ``del settings[key]``.
    """
    if original is sentinel:
        settings.unset("ask_diff_hunk", force=True)
    else:
        settings.set("ask_diff_hunk", original)


# ---------------------------------------------------------------------------
# DefaultDictWithTimeout
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_clock(monkeypatch):
    """Replace ``time.monotonic`` in pr_agent.servers.utils with a controllable clock."""
    state = {"t": 1_000_000.0}
    monkeypatch.setattr(servers_utils.time, "monotonic", lambda: state["t"])
    return state


def _key_times(d):
    # Access the name-mangled private attribute used for testing internals.
    return d._DefaultDictWithTimeout__key_times


class TestDefaultDictWithTimeout:
    def test_update_key_time_on_get_true_refreshes_access_time(self, fake_clock):
        # Use a large refresh_interval to keep __refresh from interfering.
        d = DefaultDictWithTimeout(
            lambda: 0, ttl=1000, refresh_interval=1000, update_key_time_on_get=True
        )
        d["a"] = 1
        t_set = fake_clock["t"]
        assert _key_times(d)["a"] == t_set

        fake_clock["t"] += 7.5
        _ = d["a"]
        assert _key_times(d)["a"] == t_set + 7.5

    def test_update_key_time_on_get_false_keeps_original_time(self, fake_clock):
        d = DefaultDictWithTimeout(
            lambda: 0, ttl=1000, refresh_interval=1000, update_key_time_on_get=False
        )
        d["a"] = 1
        original = _key_times(d)["a"]

        fake_clock["t"] += 7.5
        _ = d["a"]
        assert _key_times(d)["a"] == original

    def test_setitem_always_updates_key_time(self, fake_clock):
        d = DefaultDictWithTimeout(
            lambda: 0, ttl=1000, refresh_interval=1000, update_key_time_on_get=False
        )
        d["a"] = 1
        first = _key_times(d)["a"]
        fake_clock["t"] += 3
        d["a"] = 2
        assert _key_times(d)["a"] == first + 3

    def test_expires_keys_older_than_ttl_when_refresh_runs(self, fake_clock):
        # ttl < refresh_interval so we can advance past both: the throttle
        # permits __refresh to run, and the stale keys are then evicted.
        d = DefaultDictWithTimeout(
            lambda: 0, ttl=2, refresh_interval=5, update_key_time_on_get=False
        )
        d["a"] = 1
        d["b"] = 2

        # Advance past both the TTL and the refresh interval so the throttled
        # cleanup branch runs on the next access.
        fake_clock["t"] += 10

        # Touching a different (new) key triggers __refresh which should
        # purge stale entries.  defaultdict.__missing__ will route through our
        # __setitem__ for the brand-new key, so it gets a fresh timestamp.
        _ = d["fresh"]

        assert "a" not in d
        assert "b" not in d
        assert "fresh" in d
        assert "a" not in _key_times(d)
        assert "b" not in _key_times(d)

    def test_no_ttl_means_no_expiration(self, fake_clock):
        d = DefaultDictWithTimeout(lambda: 0, ttl=None, refresh_interval=1)
        d["a"] = 1
        fake_clock["t"] += 10_000
        _ = d["a"]
        assert d["a"] == 1
        assert "a" in _key_times(d)

    def test_delitem_removes_key_time(self, fake_clock):
        d = DefaultDictWithTimeout(lambda: 0, ttl=10, refresh_interval=1000)
        d["a"] = 1
        del d["a"]
        assert "a" not in d
        assert "a" not in _key_times(d)

    def test_refresh_runs_after_long_idle_period(self, fake_clock):
        d = DefaultDictWithTimeout(
            lambda: 0, ttl=2, refresh_interval=5, update_key_time_on_get=False
        )
        d["a"] = 1
        # Idle well past both the TTL and the refresh interval.  Accessing any
        # key must trigger __refresh and expire stale entries, even after a
        # long quiet period.
        fake_clock["t"] += 100
        _ = d["fresh"]
        assert "a" not in d

    def test_setdefault_registers_key_time(self, fake_clock):
        d = DefaultDictWithTimeout(ttl=10, refresh_interval=1000)
        assert d.setdefault("a", 0) == 0
        assert _key_times(d)["a"] == fake_clock["t"]

    def test_setdefault_returns_existing_value_without_replacing_it(self, fake_clock):
        d = DefaultDictWithTimeout(ttl=1000, refresh_interval=1000)
        d["a"] = 5
        assert d.setdefault("a", 0) == 5
        assert d["a"] == 5

    def test_setdefault_inserts_default_rather_than_factory_value(self, fake_clock):
        d = DefaultDictWithTimeout(int, ttl=1000, refresh_interval=1000)
        assert d.setdefault("a", 7) == 7
        assert d["a"] == 7

    def test_setdefault_on_expired_key_returns_default(self, fake_clock):
        d = DefaultDictWithTimeout(
            ttl=2, refresh_interval=5, update_key_time_on_get=False
        )
        d["a"] = 5
        fake_clock["t"] += 10
        assert d.setdefault("a", 0) == 0
        assert d["a"] == 0

    def test_failed_lookup_leaves_no_stale_key_time(self, fake_clock):
        d = DefaultDictWithTimeout(ttl=1000, refresh_interval=1000)
        with pytest.raises(KeyError):
            _ = d["missing"]
        assert "missing" not in _key_times(d)

    def test_delitem_tolerates_key_absent_from_the_dict(self, fake_clock):
        d = DefaultDictWithTimeout(ttl=1000, refresh_interval=1000)
        _key_times(d)["ghost"] = fake_clock["t"]
        del d["ghost"]
        assert "ghost" not in _key_times(d)

    def test_expiring_one_key_does_not_break_lookups_of_another(self, fake_clock):
        d = DefaultDictWithTimeout(ttl=2, refresh_interval=5)
        d.setdefault("a", 0)
        d["a"] += 1
        fake_clock["t"] += 10
        d.setdefault("b", 0)
        d["b"] += 1
        with pytest.raises(KeyError):
            _ = d["a"]
        fake_clock["t"] += 10
        assert d.setdefault("b", 0) == 0


# ---------------------------------------------------------------------------
# handle_line_comments
# ---------------------------------------------------------------------------


class TestHandleLineComments:
    @pytest.fixture(autouse=True)
    def restore_ask_diff_hunk_after_each_test(self):
        from pr_agent.config_loader import get_settings

        settings = get_settings()
        sentinel, original = _snapshot_ask_diff_hunk(settings)
        try:
            yield
        finally:
            _restore_ask_diff_hunk(settings, original, sentinel)

    def _payload(self, **overrides):
        comment = {
            "start_line": 10,
            "line": 14,
            "diff_hunk": "@@ -1,3 +1,4 @@\n+new line",
            "path": "src/file.py",
            "side": "RIGHT",
            "id": 987654,
        }
        comment.update(overrides)
        return {"comment": comment}

    def test_returns_empty_string_for_empty_body(self):
        assert github_app.handle_line_comments({}, "") == ""

    @pytest.mark.parametrize("command", ["/ask", "/ask_question", "/ASK", "/ask_line", "/ASK_LINE"])
    def test_converts_ask_to_ask_line_with_metadata(self, command):
        body = self._payload()
        result = github_app.handle_line_comments(body, f"{command} Why this change?")
        # handle_line_comments returns an argv list (not a shell-style string)
        # so attacker-controlled fields cannot inject extra CLI arguments via
        # shlex.quote() being defeated downstream.
        assert isinstance(result, list)
        assert result[0] == "/ask_line"
        assert "--line_start=10" in result
        assert "--line_end=14" in result
        assert "--side=RIGHT" in result
        assert "--file_name=src/file.py" in result
        assert "--comment_id=987654" in result
        assert result[-1] == "Why this change?"

    @pytest.mark.parametrize(
        "path", ["on", "false", "null", "123", "2026-11-09", "[one, two]", '"on"', "'null'", "docs/notes-", "build "]
    )
    def test_ask_line_preserves_literal_filenames(self, monkeypatch, path):
        values = {}
        monkeypatch.setattr(
            "pr_agent.algo.utils.get_settings",
            lambda: SimpleNamespace(as_dict=lambda: {}, set=lambda key, value: values.__setitem__(key, value)),
        )
        patch = "@@ -1 +1 @@\n-old\n+new"
        command = github_app.handle_line_comments(
            self._payload(path=path, start_line=1, line=1, diff_hunk=patch), "/ask Why?"
        )
        update_settings_from_args(command[1:-1])

        assert values["FILE_NAME"] == path
        hunk, selected = extract_hunk_lines_from_patch(patch, values["FILE_NAME"], 1, 1, "RIGHT")
        assert "## File:" in hunk
        assert "+new" in selected

    def test_only_strips_the_leading_ask_command(self):
        # The question is about the /ask command itself, so the inner occurrence
        # must survive. gitlab_webhook.handle_ask_line() already guarantees this.
        body = self._payload()
        result = github_app.handle_line_comments(body, "/ask explain why /ask appears in the source")
        assert result[-1] == "explain why /ask appears in the source"

    def test_question_mentioning_ask_line_survives(self):
        body = self._payload()
        result = github_app.handle_line_comments(body, "/ask how do I call /ask_line from /ask?")
        assert result[-1] == "how do I call /ask_line from /ask?"

    def test_question_containing_hash_is_untouched(self):
        body = self._payload()
        result = github_app.handle_line_comments(body, "/ask does #42 cover this?")
        assert result[-1] == "does #42 cover this?"

    def test_surrounding_whitespace_is_trimmed(self):
        body = self._payload()
        result = github_app.handle_line_comments(body, "  /ask   padded question  ")
        assert result[-1] == "padded question"

    def test_command_without_question_adds_no_trailing_argv(self):
        body = self._payload()
        result = github_app.handle_line_comments(body, "/ask")
        assert result[0] == "/ask_line"
        assert not any(arg == "" for arg in result)

    def test_missing_start_line_falls_back_to_line(self):
        body = self._payload(start_line=None)
        result = github_app.handle_line_comments(body, "/ask anything")
        assert isinstance(result, list)
        assert "--line_start=14" in result
        assert "--line_end=14" in result

    @pytest.mark.parametrize(
        ("start_line", "start_side", "line", "side", "expected_selected"),
        [
            (49, "LEFT", 12, "RIGHT", "-old_a\n-old_b\n+new_a\n+new_b"),
            (11, "RIGHT", 50, "LEFT", "+new_a\n mid\n-old_b"),
            (11, "RIGHT", 12, "RIGHT", "-old_a\n-old_b\n+new_a\n+new_b"),
        ],
    )
    def test_cross_side_and_same_side_ranges_select_expected_diff_lines(
        self, start_line, start_side, line, side, expected_selected
    ):
        if start_side == "RIGHT" and side == "LEFT":
            patch = "@@ -48,4 +10,4 @@\n ctx\n+new_a\n mid\n-old_b\n ctx2"
        else:
            patch = "@@ -48,4 +10,4 @@\n ctx\n-old_a\n-old_b\n+new_a\n+new_b\n ctx2"
        body = self._payload(
            start_line=start_line, start_side=start_side, line=line, side=side, diff_hunk=patch
        )
        result = github_app.handle_line_comments(body, "/ask why?")
        assert f"--line_start={start_line}" in result
        assert f"--line_end={line}" in result
        assert f"--side={side}" in result
        if start_side != side:
            assert f"--start_side={start_side}" in result
        else:
            assert not any(arg.startswith("--start_side=") for arg in result)

        hunk, selected = extract_hunk_lines_from_patch(
            patch, "src/file.py", start_line, line, side, start_side=start_side
        )
        assert "@@ -48,4 +10,4 @@" in hunk
        assert selected == expected_selected

    def test_sets_ask_diff_hunk_in_settings(self):
        from pr_agent.config_loader import get_settings

        settings = get_settings()
        body = self._payload(diff_hunk="DIFF_HUNK_SENTINEL")
        github_app.handle_line_comments(body, "/ask hi")
        assert settings.get("ask_diff_hunk") == "DIFF_HUNK_SENTINEL"

    def test_restore_ask_diff_hunk_missing_baseline_truly_absent(self):
        """The cleanup helper must leave ``ask_diff_hunk`` truly absent (not
        present-as-None) when the key did not exist before the test."""
        from pr_agent.config_loader import get_settings

        settings = get_settings()
        # Snapshot the pre-existing outer state so we don't leak our forced
        # absence to other tests.
        outer_sentinel, outer_original = _snapshot_ask_diff_hunk(settings)
        try:
            # Force a known-absent baseline regardless of leaks from elsewhere.
            settings.unset("ask_diff_hunk", force=True)

            sentinel, original = _snapshot_ask_diff_hunk(settings)
            assert original is sentinel

            # Simulate the test body mutating the setting.
            settings.set("ask_diff_hunk", "HUNK")
            assert settings.get("ask_diff_hunk") == "HUNK"

            _restore_ask_diff_hunk(settings, original, sentinel)

            # Key must be absent, not merely None.
            probe = object()
            assert settings.get("ask_diff_hunk", probe) is probe
            assert "ask_diff_hunk" not in settings
        finally:
            _restore_ask_diff_hunk(settings, outer_original, outer_sentinel)

    def test_restore_ask_diff_hunk_existing_value_is_restored(self):
        """If a non-None baseline value existed, the helper restores it."""
        from pr_agent.config_loader import get_settings

        settings = get_settings()
        outer_sentinel, outer_original = _snapshot_ask_diff_hunk(settings)
        try:
            settings.set("ask_diff_hunk", "BASELINE")

            sentinel, original = _snapshot_ask_diff_hunk(settings)
            assert original == "BASELINE"

            settings.set("ask_diff_hunk", "MUTATED")
            _restore_ask_diff_hunk(settings, original, sentinel)

            assert settings.get("ask_diff_hunk") == "BASELINE"
        finally:
            _restore_ask_diff_hunk(settings, outer_original, outer_sentinel)

    def test_restore_ask_diff_hunk_existing_none_baseline_is_preserved(self):
        """If the baseline value was explicitly ``None``, the helper restores
        ``None`` rather than removing the key."""
        from pr_agent.config_loader import get_settings

        settings = get_settings()
        outer_sentinel, outer_original = _snapshot_ask_diff_hunk(settings)
        try:
            settings.set("ask_diff_hunk", None)
            # Sanity: key is present with value None.
            assert "ask_diff_hunk" in settings
            assert settings.get("ask_diff_hunk") is None

            sentinel, original = _snapshot_ask_diff_hunk(settings)
            assert original is None
            assert original is not sentinel

            settings.set("ask_diff_hunk", "MUTATED")
            _restore_ask_diff_hunk(settings, original, sentinel)

            assert settings.get("ask_diff_hunk") is None
        finally:
            _restore_ask_diff_hunk(settings, outer_original, outer_sentinel)

    def test_outdated_comment_falls_back_to_original_line(self):
        body = self._payload(start_line=None, line=None, original_start_line=5, original_line=7)
        result = github_app.handle_line_comments(body, "/ask Is this still relevant?")
        assert "--line_start=5" in result
        assert "--line_end=7" in result

    def test_outdated_comment_single_line_falls_back_to_original(self):
        body = self._payload(start_line=None, line=None, original_start_line=None, original_line=7)
        result = github_app.handle_line_comments(body, "/ask question")
        assert "--line_start=7" in result
        assert "--line_end=7" in result

    def test_non_ask_comment_returned_unchanged(self):
        body = self._payload()
        result = github_app.handle_line_comments(body, "just a comment")
        assert result == "just a comment"


# ---------------------------------------------------------------------------
# _check_pull_request_event
# ---------------------------------------------------------------------------


class TestCheckPullRequestEvent:
    def _pr(self, **overrides):
        pr = {
            "url": "https://api.github.com/repos/o/r/pulls/1",
            "state": "open",
            "draft": False,
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-02T00:00:00Z",
        }
        pr.update(overrides)
        return pr

    def test_accepts_valid_open_non_draft_pr(self):
        body = {"pull_request": self._pr()}
        log_context = {}
        pr, api_url = github_app._check_pull_request_event("opened", body, log_context)
        assert pr is body["pull_request"]
        assert api_url == "https://api.github.com/repos/o/r/pulls/1"
        assert log_context["api_url"] == api_url

    def test_rejects_missing_pull_request(self):
        assert github_app._check_pull_request_event("opened", {}, {}) == ({}, "")

    def test_rejects_missing_url(self):
        body = {"pull_request": self._pr(url=None)}
        assert github_app._check_pull_request_event("opened", body, {}) == ({}, "")

    def test_rejects_closed_pr(self):
        body = {"pull_request": self._pr(state="closed")}
        assert github_app._check_pull_request_event("opened", body, {}) == ({}, "")

    def test_rejects_synchronize_when_created_equals_updated(self):
        body = {
            "pull_request": self._pr(
                created_at="2024-01-01T00:00:00Z", updated_at="2024-01-01T00:00:00Z"
            )
        }
        assert (
            github_app._check_pull_request_event("synchronize", body, {}) == ({}, "")
        )

    def test_accepts_synchronize_when_timestamps_differ(self):
        body = {"pull_request": self._pr()}
        pr, api_url = github_app._check_pull_request_event("synchronize", body, {})
        assert api_url.endswith("/pulls/1")
        assert pr["state"] == "open"


# ---------------------------------------------------------------------------
# handle_push_trigger_for_new_commits dedupe behavior
# ---------------------------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def push_trigger_env(monkeypatch):
    """Set up minimal mocks so handle_push_trigger_for_new_commits can run."""
    monkeypatch.setattr(servers_utils, "_push_trigger_states_by_ttl", {})
    monkeypatch.setattr(servers_utils, "_active_push_trigger_states", {})

    settings = SimpleNamespace(
        github_app=SimpleNamespace(
            handle_push_trigger=True,
            push_trigger_ignore_merge_commits=False,
            push_trigger_ignore_bot_commits=True,
            push_trigger_pending_tasks_backlog=False,
            push_trigger_pending_tasks_ttl=300,
        )
    )
    monkeypatch.setattr(github_app, "get_settings", lambda: settings)
    monkeypatch.setattr(github_app, "apply_repo_settings", lambda api_url: None)

    eligible_provider = SimpleNamespace(
        verify_eligibility=lambda *a, **kw: github_app.Eligibility.ELIGIBLE
    )
    monkeypatch.setattr(github_app, "get_identity_provider", lambda: eligible_provider)

    calls = {"count": 0}

    async def fake_perform(*args, **kwargs):
        calls["count"] += 1

    monkeypatch.setattr(github_app, "_perform_auto_commands_github", fake_perform)
    yield calls


def _push_body():
    return {
        "pull_request": {
            "url": "https://api.github.com/repos/o/r/pulls/42",
            "state": "open",
            "draft": False,
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-02T00:00:00Z",
            "merge_commit_sha": "merge-sha",
        },
        "before": "sha-before",
        "after": "sha-after",
        "sender": {"type": "User"},
    }


class TestPushTriggerDedupe:
    def test_skips_bot_commit_when_configured(self, push_trigger_env):
        body = _push_body()
        body["sender"]["type"] = "Bot"

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "dependabot[bot]", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 0

    def test_processes_bot_commit_when_not_configured(self, push_trigger_env):
        body = _push_body()
        body["sender"]["type"] = "Bot"
        github_app.get_settings().github_app.push_trigger_ignore_bot_commits = False

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "dependabot[bot]", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1

    def test_first_event_runs_perform_and_decrements_counter(self, push_trigger_env):
        body = _push_body()
        api_url = body["pull_request"]["url"]

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1
        # Counter incremented then decremented back to 0.
        state = servers_utils._get_push_trigger_state(api_url, 300)
        assert state.active_tasks == 0

    def test_skips_when_before_equals_after(self, push_trigger_env):
        body = _push_body()
        body["before"] = body["after"]

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 0

    @staticmethod
    def _provider_with_base_branch_merges(monkeypatch, *merges):
        """apply_repo_settings returns the provider it loaded; it tells which (head, previous head) pairs
        only merge the base branch, and records what it was asked."""
        provider = SimpleNamespace(looked_up=[])

        def is_base_branch_merge(sha, previous_head):
            provider.looked_up.append((sha, previous_head))
            return (sha, previous_head) in merges

        provider.is_base_branch_merge = is_base_branch_merge
        monkeypatch.setattr(github_app, "apply_repo_settings", lambda api_url: provider)
        return provider

    def test_skips_merge_commit_when_configured(self, push_trigger_env, monkeypatch):
        # "Update branch" pushes a merge of the base branch onto the previous head. The event's
        # merge_commit_sha is GitHub's test merge of that head into the base, so it is not the pushed commit.
        body = _push_body()
        provider = self._provider_with_base_branch_merges(monkeypatch, (body["after"], body["before"]))
        assert body["after"] != body["pull_request"]["merge_commit_sha"]
        settings = github_app.get_settings()
        settings.github_app.push_trigger_ignore_merge_commits = True

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 0
        assert provider.looked_up == [("sha-after", "sha-before")]

    def test_processes_push_that_is_not_a_base_branch_merge(self, push_trigger_env, monkeypatch):
        # Such as a merge pushed after a new commit, or a merge of another branch.
        body = _push_body()
        provider = self._provider_with_base_branch_merges(monkeypatch, (body["after"], "older-head"))
        github_app.get_settings().github_app.push_trigger_ignore_merge_commits = True

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1
        assert provider.looked_up == [("sha-after", "sha-before")]

    def test_processes_push_without_before(self, push_trigger_env, monkeypatch):
        body = _push_body()
        del body["before"]
        provider = self._provider_with_base_branch_merges(monkeypatch, (body["after"], None))
        github_app.get_settings().github_app.push_trigger_ignore_merge_commits = True

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1
        assert provider.looked_up == []

    def test_processes_push_when_merge_commit_lookup_fails(self, push_trigger_env, monkeypatch):
        def unreadable(sha, previous_head):
            raise RuntimeError("commit unavailable")

        provider = SimpleNamespace(is_base_branch_merge=unreadable)
        monkeypatch.setattr(github_app, "apply_repo_settings", lambda api_url: provider)
        github_app.get_settings().github_app.push_trigger_ignore_merge_commits = True

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                _push_body(), "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1

    @pytest.mark.parametrize("ignore", [False, "false", "off"])
    def test_processes_bot_commit_when_ignore_is_disabled(self, push_trigger_env, ignore):
        github_app.get_settings().github_app.push_trigger_ignore_bot_commits = ignore
        body = _push_body()
        body["sender"]["type"] = "Bot"

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "dependabot[bot]", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1

    @pytest.mark.parametrize("ignore", [False, "false", "off"])
    def test_processes_merge_commit_when_ignore_is_disabled(self, push_trigger_env, monkeypatch, ignore):
        github_app.get_settings().github_app.push_trigger_ignore_merge_commits = ignore
        body = _push_body()
        self._provider_with_base_branch_merges(monkeypatch, (body["after"], body["before"]))

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 1

    @pytest.mark.parametrize("disabled", [False, "false", "0", "off"])
    def test_skips_when_handle_push_trigger_disabled(self, push_trigger_env, disabled):
        github_app.get_settings().github_app.handle_push_trigger = disabled

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                _push_body(), "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 0

    def test_discards_when_max_active_tasks_reached(self, push_trigger_env):
        body = _push_body()
        api_url = body["pull_request"]["url"]
        # Simulate an already-running task with backlog disabled (max=1).
        state = servers_utils._get_push_trigger_state(api_url, 300)
        state.active_tasks = 1

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        # Third path: counter is left untouched, perform never runs.
        assert push_trigger_env["count"] == 0
        assert state.active_tasks == 1

    def test_cancelled_backlog_waiter_releases_dedupe_slot(self, push_trigger_env, monkeypatch):
        settings = github_app.get_settings()
        settings.github_app.push_trigger_pending_tasks_backlog = True
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def fake_perform(*args, **kwargs):
            push_trigger_env["count"] += 1
            if push_trigger_env["count"] == 1:
                first_started.set()
                await release_first.wait()

        monkeypatch.setattr(github_app, "_perform_auto_commands_github", fake_perform)

        async def exercise_cancelled_waiter():
            body = _push_body()
            api_url = body["pull_request"]["url"]
            first = asyncio.create_task(
                github_app.handle_push_trigger_for_new_commits(
                    body, "push", "alice", "1", "synchronize", {}, agent=None
                )
            )
            await asyncio.wait_for(first_started.wait(), timeout=1)

            second = asyncio.create_task(
                github_app.handle_push_trigger_for_new_commits(
                    body, "push", "alice", "1", "synchronize", {}, agent=None
                )
            )
            state = servers_utils._get_push_trigger_state(api_url, 300)
            # The handler loads the repo settings in a worker thread before it reserves a slot.
            for _ in range(100):
                if state.active_tasks == 2:
                    break
                await asyncio.sleep(0.01)
            assert state.active_tasks == 2

            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second

            try:
                # Cancelling the waiting task must return its reserved slot.
                assert state.active_tasks == 1
            finally:
                release_first.set()
                await first

            assert state.active_tasks == 0
            await asyncio.wait_for(
                github_app.handle_push_trigger_for_new_commits(
                    body, "push", "alice", "1", "synchronize", {}, agent=None
                ),
                timeout=1,
            )
            assert push_trigger_env["count"] == 2

        asyncio.run(exercise_cancelled_waiter())

    def test_invalid_pr_event_short_circuits(self, push_trigger_env):
        body = _push_body()
        body["pull_request"]["state"] = "closed"

        asyncio.run(
            github_app.handle_push_trigger_for_new_commits(
                body, "push", "alice", "1", "synchronize", {}, agent=None
            )
        )

        assert push_trigger_env["count"] == 0


# ---------------------------------------------------------------------------
# _reformat_quote_ask_command
# ---------------------------------------------------------------------------


def test_reformat_quote_ask_moves_command_to_front_and_keeps_the_tail():
    # A mobile image-quote reply with a second /ask must not drop the tail:
    # the previous split('/ask') truncation lost everything past the second
    # occurrence before dispatching the command.
    original = "> ![image](screenshot.png)\n> /ask what does this do? Also /ask the tail"
    result = github_app._reformat_quote_ask_command(original)

    assert result is not None
    assert result.startswith("/ask ")
    assert "the tail" in result
    assert "![image]" in result


def test_reformat_quote_ask_returns_none_for_non_quote_reply():
    assert github_app._reformat_quote_ask_command("just a normal comment") is None
    assert github_app._reformat_quote_ask_command("> ![image](a.png)\n> no command here") is None
