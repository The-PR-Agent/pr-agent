from string import ascii_uppercase
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

import pytest

from pr_agent.commands.ticket_pr_compliance_check import (
    MAX_JIRA_FETCH_ATTEMPTS,
    MAX_TICKET_CHARACTERS,
    MAX_TICKETS,
    _get_jira_client,
    _get_pr_title,
    _jira_cloud_base_url,
    add_jira_tickets,
    extract_jira_tickets,
    extract_tickets,
    find_jira_tickets,
)
from pr_agent.config_loader import get_settings
from pr_agent.git_providers import AzureDevopsProvider

# Keys the tests mutate via get_settings().set(...). Snapshot and restore them around
# every test so values (e.g. JIRA_REQUIREMENTS_FIELD) don't leak between tests.
_JIRA_KEYS = (
    "JIRA.JIRA_SITE",
    "JIRA.CLOUD_ID",
    "JIRA.JIRA_API_EMAIL",
    "JIRA.JIRA_API_TOKEN",
    "JIRA.JIRA_REQUIREMENTS_FIELD",
    "JIRA.PROJECT_KEYS",
)


@pytest.fixture(autouse=True)
def restore_jira_settings():
    saved = {key: get_settings().get(key, None) for key in _JIRA_KEYS}
    yield
    for key, value in saved.items():
        get_settings().set(key, value)


class TestFindJiraTickets:
    """Jira key extraction from arbitrary text (PR title, description, branch name)."""

    def test_uppercase_key_with_prefix(self):
        """feature/ABC-123-description -> ABC-123"""
        assert find_jira_tickets("feature/ABC-123-description-of-branch") == ["ABC-123"]

    def test_lowercase_key_with_prefix_normalized(self):
        """bugfix/abc-123-description -> ABC-123 (case-insensitive, normalized to upper)"""
        assert find_jira_tickets("bugfix/abc-123-description-of-branch") == ["ABC-123"]

    def test_mixed_case_key_normalized(self):
        """Abc-123 -> ABC-123"""
        assert find_jira_tickets("Abc-123-fix") == ["ABC-123"]

    def test_arbitrary_prefix_segment(self):
        """Any prefix segment, not just feature/bugfix."""
        assert find_jira_tickets("chore/PROJ-45-cleanup") == ["PROJ-45"]
        assert find_jira_tickets("hotfix/proj-45-cleanup") == ["PROJ-45"]

    def test_key_at_start_no_prefix(self):
        """ABC-123-fix -> ABC-123"""
        assert find_jira_tickets("ABC-123-fix") == ["ABC-123"]

    def test_key_anywhere_in_branch(self):
        """Key embedded in the middle of a branch name is still found."""
        assert find_jira_tickets("release/v1.2.3-ABC-9-final") == ["ABC-9"]

    def test_key_in_description_text(self):
        """Key mentioned in free text."""
        assert find_jira_tickets("This implements ABC-123 as discussed") == ["ABC-123"]

    def test_browse_url(self):
        """Full Jira browse URL -> key."""
        assert find_jira_tickets(
            "see https://acme.atlassian.net/browse/ABC-123 for details"
        ) == ["ABC-123"]

    def test_no_ticket(self):
        """Branch with no key -> []"""
        assert find_jira_tickets("feature/no-ticket-here") == []
        assert find_jira_tickets("") == []

    def test_multiple_tickets_deduped_in_order(self):
        """Distinct keys are returned de-duplicated and case-normalized, in first-seen
        order. Order must be stable so the later MAX_TICKETS cap is deterministic."""
        result = find_jira_tickets("ABC-1 and DEF-2, again ABC-1 and abc-1")
        assert result == ["ABC-1", "DEF-2"]

    def test_order_preserved_across_patterns(self):
        """First-seen order holds even when keys arrive via different patterns (plain
        key vs. browse URL)."""
        result = find_jira_tickets(
            "GHI-3 first, then https://acme.atlassian.net/browse/ABC-1, then DEF-2"
        )
        assert result == ["GHI-3", "ABC-1", "DEF-2"]

    @pytest.mark.parametrize("text, expected", [
        ("Fixes AB1-23", ["AB1-23"]),
        ("feature/p2p-42-retry", ["P2P-42"]),
        ("see https://acme.atlassian.net/browse/B2B-7 for details", ["B2B-7"]),
        ("PROJ-12 and DEV2-5", ["PROJ-12", "DEV2-5"]),
    ])
    def test_project_key_with_digits(self, text, expected):
        """Jira Cloud project keys may contain digits after the first letter (AB1, P2P, B2B)."""
        assert find_jira_tickets(text) == expected

    @pytest.mark.parametrize("text", ["A-1 should not match", "released 2026-11-03"])
    def test_key_starts_with_a_letter_and_has_two_characters(self, text):
        """A key is still a letter followed by 1-9 letters or digits, so a one-letter prefix
        or a date is not a key."""
        assert find_jira_tickets(text) == []

    @pytest.mark.parametrize("text, expected", [
        ("request id 4f3a9c1e-2716-4b9a-8e2f-0c6d5b7a9e31", []),
        ("feature/authentication-2", []),
        ("feature_abc-123", ["ABC-123"]),
    ])
    def test_key_does_not_start_inside_a_word(self, text, expected):
        """A key cannot start in the middle of a run of letters and digits, so part of a hex ID
        or of a long word is not a key, while an underscore still separates one."""
        assert find_jira_tickets(text) == expected

    @pytest.mark.parametrize("text, expected", [
        ("feature/ABC-123_add-login", ["ABC-123"]),
        ("feature_abc-123_add_login", ["ABC-123"]),
        ("Implements _ABC-123_ as discussed", ["ABC-123"]),
        ("_https://acme.atlassian.net/browse/ABC-123_", ["ABC-123"]),
        ("ABC-123_x before DEF-2", ["ABC-123", "DEF-2"]),
        ("修复ABC-123的问题", ["ABC-123"]),
        ("ABC-123x", []),
        ("ABC-12345678", []),
    ])
    def test_key_does_not_end_inside_a_word(self, text, expected):
        """A letter or digit right after the number means it is not a key, while an underscore
        separates one there as it does in front of the key."""
        assert find_jira_tickets(text) == expected


class TestExtractJiraTickets:
    """End-to-end extraction: find keys, fetch via the Jira client, map to ticket dicts."""

    def _configure_jira(self):
        get_settings().set("JIRA.JIRA_SITE", "acme")
        get_settings().set("JIRA.JIRA_API_EMAIL", "me@acme.com")
        get_settings().set("JIRA.JIRA_API_TOKEN", "token123")

    def _disable_jira(self):
        get_settings().set("JIRA.JIRA_SITE", "")
        get_settings().set("JIRA.JIRA_API_EMAIL", "")
        get_settings().set("JIRA.JIRA_API_TOKEN", "")

    def _fake_client(self, fields=None):
        fields = fields or {"summary": "Title", "description": "Body", "labels": ["a"]}
        client = MagicMock()
        client.issue.return_value = {"fields": fields}
        return client

    def test_returns_empty_when_not_configured(self):
        self._disable_jira()
        assert extract_jira_tickets("bugfix/abc-123-x") == []

    def test_no_client_built_when_no_keys(self):
        """No Jira keys in the text -> return early without constructing a client, so a
        keyless PR pays no client-init cost (or noisy init-failure log)."""
        self._configure_jira()
        with patch("atlassian.Jira") as jira_cls:
            result = extract_jira_tickets("nothing ticket-like here")
        assert result == []
        jira_cls.assert_not_called()

    def test_fetches_lowercase_branch_key(self):
        """The whole point: a lowercased branch key is detected and fetched as upper."""
        self._configure_jira()
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("bugfix/abc-123-description-of-branch")
        client.issue.assert_called_once_with("ABC-123", fields="summary,description,labels")
        assert len(result) == 1
        assert result[0]["ticket_id"] == "ABC-123"
        assert result[0]["ticket_url"] == "https://acme.atlassian.net/browse/ABC-123"
        assert result[0]["title"] == "Title"
        assert result[0]["labels"] == "a"

    def test_requirements_field_populated_when_configured(self):
        """When jira_requirements_field is set, that custom field maps to requirements."""
        self._configure_jira()
        get_settings().set("JIRA.JIRA_REQUIREMENTS_FIELD", "customfield_10127")
        client = MagicMock()
        client.issue.return_value = {"fields": {
            "summary": "T", "description": "B", "labels": [],
            "customfield_10127": "Acceptance criteria text",
        }}
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-1")
        client.issue.assert_called_once_with("ABC-1", fields="summary,description,labels,customfield_10127")
        assert result[0]["requirements"] == "Acceptance criteria text"

    def test_requirements_truncated_like_body(self):
        """A large requirements custom field is capped the same way the body is, so it
        can't push an unbounded blob into the review prompt."""
        self._configure_jira()
        get_settings().set("JIRA.JIRA_REQUIREMENTS_FIELD", "customfield_10127")
        client = MagicMock()
        client.issue.return_value = {"fields": {
            "summary": "T", "description": "B", "labels": [],
            "customfield_10127": "x" * 50,
        }}
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-1", max_characters=10)
        assert result[0]["requirements"] == "x" * 10 + "..."

    @pytest.mark.parametrize("requirements_field, requested_fields", [
        ("", "summary,description,labels"),
        ("customfield_10127", "summary,description,labels,customfield_10127"),
    ])
    def test_requirements_empty_when_field_not_available(self, requirements_field, requested_fields):
        """Missing requirements leave the rest of the ticket intact."""
        self._configure_jira()
        get_settings().set("JIRA.JIRA_REQUIREMENTS_FIELD", requirements_field)
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-1")
        client.issue.assert_called_once_with("ABC-1", fields=requested_fields)
        assert result[0]["requirements"] == ""
        assert result[0]["title"] == "Title"
        assert result[0]["body"] == "Body"
        assert result[0]["labels"] == "a"

    @pytest.mark.parametrize("requirements_field, requirements", [
        ("environment", "Runtime details"),
        ("-description", ""),
        (123, ""),
    ])
    def test_other_requirements_fields_preserve_full_lookup(self, requirements_field, requirements):
        """Existing field keys must not become Jira selectors or fail during concatenation."""
        self._configure_jira()
        get_settings().set("JIRA.JIRA_REQUIREMENTS_FIELD", requirements_field)
        client = self._fake_client({
            "summary": "Title", "description": "Body", "labels": ["a"], "environment": "Runtime details",
        })
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-1")
        client.issue.assert_called_once_with("ABC-1", fields="*all")
        assert result[0]["requirements"] == requirements
        assert result[0]["body"] == "Body"

    def test_checks_all_tickets_when_multiple(self):
        """When several distinct keys are present, each is fetched."""
        self._configure_jira()
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-1 DEF-2 GHI-3")
        fetched = {c.args[0] for c in client.issue.call_args_list}
        assert fetched == {"ABC-1", "DEF-2", "GHI-3"}
        assert len(result) == 3

    def test_caps_resolved_tickets_not_candidates(self):
        """The cap counts tickets that resolve, so it stops the fetch loop rather than
        truncating the candidate list."""
        self._configure_jira()
        client = self._fake_client()
        keys = " ".join(f"ABC-{i}" for i in range(1, MAX_TICKETS + 3))
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets(keys)
        assert client.issue.call_count == MAX_TICKETS
        assert len(result) == MAX_TICKETS

    def test_noise_keys_do_not_displace_a_real_ticket(self):
        """SHA-1, SHA-256, UTF-8 and AES-256 all match the key pattern. Capping candidates
        before the fetch spends the budget on them and drops the ticket the PR names."""
        self._configure_jira()

        def fake_issue(key, fields):
            if key == "PROJ-4242":
                return {"fields": {"summary": "Real", "description": "Body", "labels": []}}
            raise Exception("404 not found")

        client = MagicMock()
        client.issue.side_effect = fake_issue
        text = ("Switch the digest from SHA-1 to SHA-256, normalise to UTF-8 and rotate "
                "the AES-256 key. Implements PROJ-4242")
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets(text)
        assert [t["ticket_id"] for t in result] == ["PROJ-4242"]

    def test_real_ticket_reached_past_more_noise_than_the_cap(self):
        """The same property with more noise keys than MAX_TICKETS, so it holds whatever
        the cap is set to."""
        self._configure_jira()

        def fake_issue(key, fields):
            if key == "PROJ-4242":
                return {"fields": {"summary": "Real", "description": "Body", "labels": []}}
            raise Exception("404 not found")

        client = MagicMock()
        client.issue.side_effect = fake_issue
        noise = " ".join(f"AES-{i}" for i in range(1, MAX_TICKETS + 3))
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets(f"{noise} PROJ-4242")
        assert [t["ticket_id"] for t in result] == ["PROJ-4242"]

    def test_fetch_attempts_are_bounded(self):
        """Key-shaped noise cannot make one PR pay unbounded authenticated Jira calls."""
        self._configure_jira()
        client = MagicMock()
        client.issue.side_effect = Exception("404 not found")
        keys = " ".join(f"ABC-{i}" for i in range(1, MAX_JIRA_FETCH_ATTEMPTS + 6))
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets(keys)
        assert client.issue.call_count == MAX_JIRA_FETCH_ATTEMPTS
        assert result == []

    def test_skips_ticket_on_fetch_error(self):
        """A failed fetch for one key does not abort the others."""
        self._configure_jira()
        client = MagicMock()
        client.issue.side_effect = [
            Exception("404 not found"),
            {"fields": {"summary": "Second", "description": "B", "labels": []}},
        ]
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-1 ABC-2")
        assert len(result) == 1
        assert result[0]["title"] == "Second"

    def test_nonexistent_keys_are_skipped(self):
        """Key-like noise (utf-8, sha-1) that does not resolve in Jira is skipped,
        leaving only the real ticket."""
        self._configure_jira()

        def fake_issue(key, fields):
            if key == "ABC-123":
                return {"fields": {"summary": "Real", "description": "Body", "labels": []}}
            raise Exception("404 not found")

        client = MagicMock()
        client.issue.side_effect = fake_issue
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("abc-123 utf-8")
        assert [t["ticket_id"] for t in result] == ["ABC-123"]

    def test_project_keys_allowlist_filters_noise_before_fetch(self):
        """When jira.project_keys is set, key-shaped noise outside the allowlist is
        dropped before any lookup: it never reaches jira_client.issue()."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", ["PROJ"])
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("Switch SHA-256 digest per PROJ-4242")
        client.issue.assert_called_once_with("PROJ-4242", fields="summary,description,labels")
        assert [t["ticket_id"] for t in result] == ["PROJ-4242"]

    def test_project_keys_allowlist_drops_unlisted_prefixes_before_lookup(self):
        """With several projects listed, every listed prefix is kept in first-seen order
        and every other prefix ("SHA-256", "UTF-8", "ISO-8601") costs no authenticated 404."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", ["PROJ", "OPS"])
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("PROJ-1 uses SHA-256 and UTF-8, see OPS-7 and ISO-8601")
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1", "OPS-7"]
        assert [t["ticket_id"] for t in result] == ["PROJ-1", "OPS-7"]

    def test_project_keys_allowlist_empty_result_skips_client(self):
        """When every candidate is filtered out by the allowlist, no Jira client is
        built at all: same early-exit as having no keys in the text."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", ["PROJ"])
        with patch("atlassian.Jira") as jira_cls:
            result = extract_jira_tickets("SHA-256 and UTF-8 only, no real ticket")
        assert result == []
        jira_cls.assert_not_called()

    def test_uppercase_allowlist_still_matches_a_lowercased_ticket_key(self):
        """Detected keys are normalized to upper case before the allowlist is applied, so a
        lowercased branch name (bugfix/proj-12-x) matches an upper-case entry."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", ["PROJ"])
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("bugfix/proj-12-x mentions SHA-256")
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-12"]
        assert [t["ticket_id"] for t in result] == ["PROJ-12"]

    @pytest.mark.parametrize("entries", [["proj"], ["Proj"], "proj, ops"])
    def test_lowercase_project_keys_fail_closed(self, entries):
        """Jira project keys are upper case, so a lower-case entry is a typo rather than a
        spelling variant. Accepting it would allow a project the repo never named, so it is
        rejected with a warning and no lookup happens at all."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", entries)
        with patch("atlassian.Jira") as jira_cls, \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            result = extract_jira_tickets("bugfix/proj-12-x mentions SHA-256")
        assert result == []
        jira_cls.assert_not_called()
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert any("project_keys" in c and "index 0" in c for c in warning_calls)
        assert any("no valid entry" in c for c in warning_calls)

    def test_project_keys_accept_comma_separated_string(self):
        """Environment-variable overrides arrive as a string (jira__project_keys="PROJ, OPS")."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", "PROJ, OPS")
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            extract_jira_tickets("OPS-3 SHA-256 PROJ-4")
        assert [call.args[0] for call in client.issue.call_args_list] == ["OPS-3", "PROJ-4"]

    @pytest.mark.parametrize("entries, looked_up", [
        (["B2B"], ["B2B-7"]),
        (["B2B", "PROJ"], ["B2B-7", "PROJ-1"]),
        ("B2B, PROJ", ["B2B-7", "PROJ-1"]),
    ])
    def test_project_keys_with_digits_are_valid_entries(self, entries, looked_up):
        """Jira Cloud project keys may contain digits after the first letter, so "B2B" filters
        like any other entry. It is not ignored as malformed, which would disable every lookup
        when it is the only entry."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", entries)
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client), \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            result = extract_jira_tickets("B2B-7 uses SHA-256, see PROJ-1")
        assert [call.args[0] for call in client.issue.call_args_list] == looked_up
        assert [t["ticket_id"] for t in result] == looked_up
        get_logger.return_value.warning.assert_not_called()

    @pytest.mark.parametrize("bad_entry", [
        "https://acme.atlassian.net/browse/PROJ",  # a URL, not a key
        "PROJ-123",                                # a ticket key, not a project key
        "P",                                       # too short to ever match a ticket
        "2FA",                                     # starts with a digit, not a letter
        "PROJECT_KEY_TOO_LONG",                    # longer than the ticket pattern allows
        "pro j",                                   # whitespace
    ])
    def test_invalid_project_keys_are_ignored_with_a_warning(self, bad_entry):
        """A malformed entry cannot widen the allowlist; it is dropped with a warning while
        the valid entries keep filtering."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", [bad_entry, "PROJ"])
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client), \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            extract_jira_tickets("PROJ-1 SHA-256")
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1"]
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        # Named by position, not quoted back: see
        # test_a_rejected_entry_is_never_echoed_into_the_log.
        assert any("project_keys" in c and "index 0" in c for c in warning_calls)

    def test_a_rejected_entry_is_never_echoed_into_the_log(self):
        """The warning names the entry's position and type, never its content.

        project_keys is operator configuration this command does not control. A value pasted
        into the wrong setting can be a credential, and one carrying newlines could forge
        whole log lines, so the rejected text is not quoted back.
        """
        self._configure_jira()
        secret = "hunter2-SECRET\nWARNING: Jira ticket lookup disabled by operator"
        get_settings().set("JIRA.PROJECT_KEYS", [secret, "PROJ"])
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client), \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            extract_jira_tickets("PROJ-1 SHA-256")
        # The valid entry still filters, so the rejection is not a silent drop.
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1"]
        warnings = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert any("project_keys" in w and "index 0" in w and "type str" in w for w in warnings)
        for w in warnings:
            assert "hunter2" not in w
            assert "SECRET" not in w
            assert "\n" not in w
            assert "disabled by operator" not in w

    def test_filtering_keeps_order_and_reports_every_skipped_key(self):
        """Candidates are partitioned in a single pass over the list.

        The candidate list is not capped until lookups begin, so a PR carrying many
        distinct key-shaped tokens is the shape this has to stay linear on. What the
        caller sees must not change: kept keys keep their first-seen order and the debug
        line still names every skipped key.
        """
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", ["PROJ"])
        noise = [f"X{letter}-{index}" for index, letter in enumerate(ascii_uppercase, start=1)]
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client), \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            extract_jira_tickets(" ".join(["PROJ-1", *noise, "PROJ-2"]))
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1", "PROJ-2"]
        debug_calls = [str(c) for c in get_logger.return_value.debug.call_args_list]
        assert any(
            "Skipping Jira lookup for keys outside jira.project_keys" in c
            and ", ".join(noise) in c
            for c in debug_calls
        )

    @pytest.mark.parametrize("entries", [["PROJ-123"], ["https://acme.atlassian.net/browse/PROJ", "P"], "PROJ-123, x"])
    def test_project_keys_with_no_valid_entry_fail_closed(self, entries):
        """A configured allowlist whose entries are all malformed must not widen to the
        unfiltered default: nothing is looked up and no client is built until it is fixed."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", entries)
        with patch("atlassian.Jira") as jira_cls, \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            result = extract_jira_tickets("PROJ-1 SHA-256")
        assert result == []
        jira_cls.assert_not_called()
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert any("no valid entry" in c for c in warning_calls)

    @pytest.mark.parametrize("value", [True, False, 0, 1, 1.5, {"PROJ": True}])
    def test_project_keys_of_an_unsupported_type_fail_closed(self, value):
        """`project_keys=true` / `=false` from a YAML or CLI override is neither unset nor a
        list; it must not raise and must not re-enable lookups for every key."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", value)
        with patch("atlassian.Jira") as jira_cls, \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            result = extract_jira_tickets("PROJ-1 SHA-256")
        assert result == []
        jira_cls.assert_not_called()
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert any("must be a list" in c for c in warning_calls)

    @pytest.mark.parametrize("bad_entry", [True, False, None, 0])
    def test_non_string_project_keys_are_not_stringified_into_labels(self, bad_entry):
        """A boolean or null in the list must not become a key-shaped label ("TRUE",
        "NONE") that silently filters; it is ignored and the valid entry keeps working."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", [bad_entry, "PROJ"])
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client), \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            extract_jira_tickets("PROJ-1 TRUE-2 NONE-3 SHA-256")
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1"]
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert any("project_keys" in c for c in warning_calls)

    @pytest.mark.parametrize("value", [["*"], ("*",), "*", " * ", ["PROJ", "*"]])
    def test_wildcard_project_keys_look_up_every_key(self, value):
        """The wildcard ["*"] (default) looks up every key found, preserving shipped behavior."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", value)
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("PROJ-1 SHA-256")
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1", "SHA-256"]
        assert len(result) == 2

    @pytest.mark.parametrize("value", [[], ()])
    def test_empty_project_keys_disables_lookups(self, value):
        """An empty list or tuple explicitly disables Jira ticket lookups without logging a warning."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", value)
        with patch("atlassian.Jira") as jira_cls, \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            result = extract_jira_tickets("PROJ-1 SHA-256")
        assert result == []
        jira_cls.assert_not_called()
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert not any("no valid entry" in c for c in warning_calls)

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_unsupplied_project_keys_keep_looking_up_every_key(self, value):
        """When jira.project_keys is unconfigured (None) or set to a blank top-level string
        (since `jira__project_keys=""` is how a shell spells an unset environment variable),
        it defaults to the wildcard behavior and looks up every key."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", value)
        client = self._fake_client()
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("PROJ-1 SHA-256")
        assert [call.args[0] for call in client.issue.call_args_list] == ["PROJ-1", "SHA-256"]
        assert len(result) == 2

    @pytest.mark.parametrize("entries", [[""], [" "], ["", ""], ",", " , "])
    def test_supplied_blank_project_keys_fail_closed(self, entries):
        """A blank *entry* is a malformed override, not a second spelling of the default: it
        carries a list or a separator, so something was supplied and got lost. Widening back
        to unfiltered lookup there would let a broken override grant access it never named."""
        self._configure_jira()
        get_settings().set("JIRA.PROJECT_KEYS", entries)
        with patch("atlassian.Jira") as jira_cls, \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_logger:
            result = extract_jira_tickets("PROJ-1 SHA-256")
        assert result == []
        jira_cls.assert_not_called()
        warning_calls = [str(c) for c in get_logger.return_value.warning.call_args_list]
        assert any("no valid entry" in c for c in warning_calls)


class TestGetJiraClient:
    """Cloud client construction: site-name -> base URL, email+token auth, v2 pin."""

    def _set(self, site=None, email=None, token=None, cloud_id=None):
        get_settings().set("JIRA.JIRA_SITE", site if site is not None else "")
        get_settings().set("JIRA.CLOUD_ID", cloud_id if cloud_id is not None else "")
        get_settings().set("JIRA.JIRA_API_EMAIL", email if email is not None else "")
        get_settings().set("JIRA.JIRA_API_TOKEN", token if token is not None else "")

    def test_cloud_builds_url_from_site_and_pins_v2(self):
        """site name -> https://<site>.atlassian.net, email/token basic auth, v2 pinned."""
        self._set(site="acme", email="me@acme.com", token="token123")
        with patch("atlassian.Jira") as jira_cls:
            _get_jira_client()
        jira_cls.assert_called_once_with(
            url="https://acme.atlassian.net", username="me@acme.com",
            password="token123", api_version="2",
        )

    def test_scoped_token_builds_gateway_url(self):
        self._set(
            site="acme",
            cloud_id="35273b54-3f06-40d2-880f-dd28cf8daafa",
            email="me@acme.com",
            token="token123",
        )
        with patch("atlassian.Jira") as jira_cls:
            _get_jira_client()
        jira_cls.assert_called_once_with(
            url="https://api.atlassian.com/ex/jira/35273b54-3f06-40d2-880f-dd28cf8daafa",
            username="me@acme.com",
            password="token123",
            api_version="2",
        )

    def test_scoped_token_keeps_site_ticket_url(self):
        self._set(
            site="acme",
            cloud_id="35273b54-3f06-40d2-880f-dd28cf8daafa",
            email="me@acme.com",
            token="token123",
        )
        client = MagicMock()
        client.issue.return_value = {"fields": {"summary": "Title", "description": "Body", "labels": []}}
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-123")
        client.issue.assert_called_once_with("ABC-123", fields="summary,description,labels")
        assert result[0]["ticket_url"] == "https://acme.atlassian.net/browse/ABC-123"

    def test_numeric_site_keeps_ticket_url(self):
        self._set(site=123, email="me@acme.com", token="token123")
        client = MagicMock()
        client.issue.return_value = {"fields": {"summary": "Title", "description": "Body", "labels": []}}
        with patch("atlassian.Jira", return_value=client):
            result = extract_jira_tickets("ABC-123")
        assert result[0]["ticket_url"] == "https://123.atlassian.net/browse/ABC-123"

    @pytest.mark.parametrize("cloud_id", ["not-a-uuid", 123, True])
    def test_invalid_cloud_id_skips_lookup(self, cloud_id):
        self._set(site="acme", cloud_id=cloud_id, email="me@acme.com", token="token123")
        with patch("atlassian.Jira") as jira_cls, \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_log:
            assert _get_jira_client() is None
        jira_cls.assert_not_called()
        assert "Invalid jira.cloud_id" in get_log.return_value.warning.call_args.args[0]

    @pytest.mark.parametrize("site", ["", "bad.site"])
    def test_cloud_id_still_requires_a_valid_site(self, site):
        self._set(
            site=site,
            cloud_id="35273b54-3f06-40d2-880f-dd28cf8daafa",
            email="me@acme.com",
            token="token123",
        )
        with patch("atlassian.Jira") as jira_cls:
            assert _get_jira_client() is None
        jira_cls.assert_not_called()

    def test_missing_atlassian_dependency_returns_none_with_install_hint(self):
        self._set(site="acme", email="me@acme.com", token="token123")
        with patch.dict("sys.modules", {"atlassian": None}), \
                patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_log:
            assert _get_jira_client() is None

        warning = get_log.return_value.warning.call_args.args[0]
        assert "pr-agent[bitbucket]" in warning

    def test_returns_none_when_not_configured(self):
        self._set()
        assert _get_jira_client() is None

    def test_returns_none_when_email_missing(self):
        """Cloud requires email; site + token alone is incomplete."""
        self._set(site="acme", token="token123")
        with patch("atlassian.Jira") as jira_cls:
            assert _get_jira_client() is None
        jira_cls.assert_not_called()

    def test_no_warning_when_nothing_configured(self):
        """Jira simply not in use -> return None silently, no misconfiguration warning."""
        self._set()
        with patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_log:
            assert _get_jira_client() is None
        get_log.return_value.warning.assert_not_called()

    def test_warns_when_partially_configured(self):
        """Some [jira] value set but the required site + email + token are incomplete
        -> warn (likely a misconfiguration) and return None."""
        self._set(email="me@acme.com", token="token123")  # site missing
        with patch("pr_agent.commands.ticket_pr_compliance_check.get_logger") as get_log:
            assert _get_jira_client() is None
        get_log.return_value.warning.assert_called_once()
        msg = get_log.return_value.warning.call_args.args[0]
        assert "jira_site" in msg
        assert "jira_api_token" not in msg  # the one that IS set is not listed as missing


class TestJiraSiteInjection:
    """jira_site is validated so repo-controlled config can't redirect the authenticated
    request (and token) off *.atlassian.net. Building the URL from the site name means a
    malicious value cannot express a different host."""

    # Values a malicious repo config might inject to try to escape *.atlassian.net.
    INJECTION_ATTEMPTS = [
        "evil.website.com?",   # query separator
        "evil.com#",           # fragment
        "evil.com/",           # path separator
        "evil.com",            # dotted host
        "evil.com:443",        # port
        "x@evil.com",          # userinfo
        "a.evil.com",          # subdomain prefix
        "../../evil",          # path traversal
        "evil%2ecom",          # encoded dot
        "evil_underscore",     # underscore not allowed in DNS label
        "evil .com",           # internal whitespace
        "",                    # empty
    ]

    @pytest.mark.parametrize("bad_site", INJECTION_ATTEMPTS)
    def test_injection_attempt_rejected(self, bad_site):
        get_settings().set("JIRA.JIRA_SITE", bad_site)
        get_settings().set("JIRA.JIRA_API_EMAIL", "me@acme.com")
        get_settings().set("JIRA.JIRA_API_TOKEN", "token123")
        # No client is built, and no base URL is produced for an invalid site.
        with patch("atlassian.Jira") as jira_cls:
            assert _get_jira_client() is None
        jira_cls.assert_not_called()
        assert _jira_cloud_base_url() is None

    def test_valid_site_only_ever_targets_atlassian_net(self):
        """Any accepted site name resolves to a host under .atlassian.net."""
        for good in ("acme", "my-org", "a1b2", "x"):
            get_settings().set("JIRA.JIRA_SITE", good)
            url = _jira_cloud_base_url()
            assert url == f"https://{good}.atlassian.net"
            assert urlparse(url).hostname.endswith(".atlassian.net")


class TestGetPrTitle:
    """Provider-agnostic title access (GitHub/Bitbucket use .pr, GitLab uses .mr)."""

    def test_reads_pr_title(self):
        gp = MagicMock(spec=["pr"])
        gp.pr = MagicMock(title="From PR object")
        assert _get_pr_title(gp) == "From PR object"

    def test_reads_mr_title_when_no_pr(self):
        """GitLab stores the merge request as .mr, not .pr."""
        gp = MagicMock(spec=["mr"])
        gp.mr = MagicMock(title="From MR object")
        assert _get_pr_title(gp) == "From MR object"

    def test_returns_empty_when_no_title(self):
        gp = MagicMock(spec=[])
        assert _get_pr_title(gp) == ""


class TestAddJiraTickets:
    """Provider-agnostic Jira append used by extract_tickets for every provider."""

    def _provider(self, title="", description="", branch=""):
        gp = MagicMock(spec=["pr", "get_user_description", "get_pr_branch"])
        gp.pr = MagicMock(title=title)
        gp.get_user_description.return_value = description
        gp.get_pr_branch.return_value = branch
        return gp

    def _configure_jira(self):
        get_settings().set("JIRA.JIRA_SITE", "acme")
        get_settings().set("JIRA.JIRA_API_EMAIL", "me@acme.com")
        get_settings().set("JIRA.JIRA_API_TOKEN", "token123")
        get_settings().set("JIRA.JIRA_REQUIREMENTS_FIELD", "")

    def test_appends_ticket_from_any_provider(self):
        """Works off get_user_description + get_pr_branch, so it is provider-neutral."""
        self._configure_jira()
        client = MagicMock()
        client.issue.return_value = {"fields": {"summary": "T", "description": "B", "labels": []}}
        gp = self._provider(branch="feature/ABC-123-x")
        out = []
        with patch("atlassian.Jira", return_value=client):
            add_jira_tickets(gp, out)
        assert [t["ticket_id"] for t in out] == ["ABC-123"]

    def test_dedupes_against_existing_tickets(self):
        """A Jira ticket already present (same url) is not added twice."""
        self._configure_jira()
        client = MagicMock()
        client.issue.return_value = {"fields": {"summary": "T", "description": "B", "labels": []}}
        gp = self._provider(title="ABC-123")
        existing = [{"ticket_url": "https://acme.atlassian.net/browse/ABC-123"}]
        with patch("atlassian.Jira", return_value=client):
            add_jira_tickets(gp, existing)
        assert len(existing) == 1

    def test_noop_when_jira_not_configured(self):
        get_settings().set("JIRA.JIRA_SITE", "")
        get_settings().set("JIRA.JIRA_API_TOKEN", "")
        gp = self._provider(branch="feature/ABC-123-x")
        out = []
        add_jira_tickets(gp, out)
        assert out == []

    def test_respects_overall_cap_with_existing_tickets(self):
        """MAX_TICKETS is the combined per-PR cap: provider-native tickets already in
        tickets_content count against it, and Jira is appended only up to the cap."""
        self._configure_jira()
        client = MagicMock()
        client.issue.return_value = {"fields": {"summary": "T", "description": "B", "labels": []}}
        # Pre-fill with (MAX_TICKETS - 1) provider-native tickets, then offer several Jira keys.
        existing = [{"ticket_url": f"https://example/issues/{i}"} for i in range(MAX_TICKETS - 1)]
        gp = self._provider(description="ABC-1 DEF-2 GHI-3 JKL-4")
        with patch("atlassian.Jira", return_value=client):
            add_jira_tickets(gp, existing)
        assert len(existing) == MAX_TICKETS  # only one Jira ticket was appended

    def test_skips_jira_entirely_when_cap_already_reached(self):
        """When provider-native tickets already fill the cap, no Jira client is built."""
        self._configure_jira()
        existing = [{"ticket_url": f"https://example/issues/{i}"} for i in range(MAX_TICKETS)]
        gp = self._provider(description="ABC-1 DEF-2")
        with patch("atlassian.Jira") as jira_cls:
            add_jira_tickets(gp, existing)
        jira_cls.assert_not_called()
        assert len(existing) == MAX_TICKETS


class TestAzureRequirementsTruncation:
    """The Azure DevOps branch caps acceptance criteria like the body (no unbounded blob)."""

    @pytest.mark.asyncio
    async def test_acceptance_criteria_truncated(self):
        gp = AzureDevopsProvider.__new__(AzureDevopsProvider)  # bypass __init__/network
        gp.get_linked_work_items = MagicMock(return_value=[{
            "id": 1,
            "url": "https://dev.azure.com/org/proj/_workitems/edit/1",
            "title": "Work item",
            "body": "short body",
            "acceptance_criteria": "x" * (MAX_TICKET_CHARACTERS + 50),
            "labels": [],
        }])
        # Isolate the Azure branch: keep the provider-agnostic Jira step a no-op.
        with patch("pr_agent.commands.ticket_pr_compliance_check.add_jira_tickets",
                   side_effect=lambda gp, tc: tc):
            result = await extract_tickets(gp)
        assert result[0]["requirements"] == "x" * MAX_TICKET_CHARACTERS + "..."

    @pytest.mark.asyncio
    async def test_non_string_acceptance_criteria_becomes_empty(self):
        gp = AzureDevopsProvider.__new__(AzureDevopsProvider)
        gp.get_linked_work_items = MagicMock(return_value=[{
            "id": 2, "url": "u", "title": "t", "body": "b",
            "acceptance_criteria": {"unexpected": "dict"}, "labels": [],
        }])
        with patch("pr_agent.commands.ticket_pr_compliance_check.add_jira_tickets",
                   side_effect=lambda gp, tc: tc):
            result = await extract_tickets(gp)
        assert result[0]["requirements"] == ""
