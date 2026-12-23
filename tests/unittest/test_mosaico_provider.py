"""Tests for DiffInputProvider + provider_registration: drive /review and /improve
end-to-end through DiffInputProvider with a mocked LLM, assert non-empty captured
artifact, no un-stubbed provider method raises, and the incremental path never fires.

asyncio_mode=auto."""
import pytest

from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.mosaico.diff_provider import DiffInputProvider, parse_unified_diff

TWO_FILE_DIFF = """diff --git a/added.py b/added.py
new file mode 100644
index 0000000..e69de29
--- /dev/null
+++ b/added.py
@@ -0,0 +1,3 @@
+def hello():
+    return "world"
+
diff --git a/existing.py b/existing.py
index 1111111..2222222 100644
--- a/existing.py
+++ b/existing.py
@@ -1,4 +1,4 @@
 import os
-x = 1
+x = 2
 y = 3
"""


class TestParseUnifiedDiff:
    def test_two_file_blob(self):
        files = parse_unified_diff(TWO_FILE_DIFF)
        assert len(files) == 2

        added, existing = files[0], files[1]
        assert added.filename == "added.py"
        assert added.edit_type == EDIT_TYPE.ADDED
        assert (added.num_plus_lines, added.num_minus_lines) == (3, 0)
        assert "def hello():" in added.patch
        assert added.patch.startswith("@@")

        assert existing.filename == "existing.py"
        assert existing.edit_type == EDIT_TYPE.MODIFIED
        assert (existing.num_plus_lines, existing.num_minus_lines) == (1, 1)
        assert existing.patch.startswith("@@")
        assert "-x = 1" in existing.patch
        assert "+x = 2" in existing.patch
        for diff_file in files:
            assert "diff --git" not in diff_file.patch
            assert "--- " not in diff_file.patch
            assert "+++ " not in diff_file.patch

    def test_crlf_input_stores_hunk_only_patch(self):
        files = parse_unified_diff(TWO_FILE_DIFF.replace("\n", "\r\n"))

        assert len(files) == 2
        assert all(diff_file.patch.startswith("@@") for diff_file in files)
        assert all("\r\n" in diff_file.patch for diff_file in files)
        assert all("diff --git" not in diff_file.patch for diff_file in files)

    def test_head_base_reconstruction(self):
        files = parse_unified_diff(TWO_FILE_DIFF)
        existing = files[1]
        # head has the new line, base has the old
        assert "x = 2" in existing.head_file
        assert "x = 1" in existing.base_file
        assert existing.head_file_is_complete is False
        # context lines preserved in both
        assert "import os" in existing.head_file
        assert "import os" in existing.base_file

    def test_no_header_returns_empty(self):
        assert parse_unified_diff("just some text, no diff") == []
        assert parse_unified_diff("") == []
        assert parse_unified_diff(None) == []

    def test_rename_detected(self):
        rename_diff = (
            "diff --git a/old.py b/new.py\n"
            "similarity index 100%\n"
            "rename from old.py\n"
            "rename to new.py\n"
        )
        files = parse_unified_diff(rename_diff)
        assert len(files) == 1
        assert files[0].edit_type == EDIT_TYPE.RENAMED
        assert files[0].filename == "new.py"
        assert files[0].old_filename == "old.py"
        assert files[0].patch == ""
        assert (files[0].num_plus_lines, files[0].num_minus_lines) == (0, 0)

    def test_line_counts(self):
        diff = (
            "diff --git a/deleted.py b/deleted.py\n"
            "deleted file mode 100644\n"
            "index 4444444..0000000\n"
            "--- a/deleted.py\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-first\n"
            "--second\n"
            "\\ No newline at end of file\n"
            "diff --git a/multi_hunk.py b/multi_hunk.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/multi_hunk.py\n"
            "+++ b/multi_hunk.py\n"
            "@@ -1,3 +1,4 @@\n"
            " context\n"
            "-removed_one\n"
            "+added_one\n"
            "+++added_with_plus_prefix\n"
            " tail\n"
            "@@ -10,2 +11,1 @@\n"
            "---removed_with_minus_prefix\n"
            " end\n"
            "\\ No newline at end of file\n"
            "diff --git a/empty.py b/empty.py\n"
            "new file mode 100644\n"
            "index 0000000..e69de29\n"
        )
        files = parse_unified_diff(diff)
        assert len(files) == 3

        deleted, multi_hunk, empty = files
        assert deleted.edit_type == EDIT_TYPE.DELETED
        assert (deleted.num_plus_lines, deleted.num_minus_lines) == (0, 2)

        assert multi_hunk.edit_type == EDIT_TYPE.MODIFIED
        assert (multi_hunk.num_plus_lines, multi_hunk.num_minus_lines) == (2, 2)

        assert empty.edit_type == EDIT_TYPE.ADDED
        assert (empty.num_plus_lines, empty.num_minus_lines) == (0, 0)

    def test_git_quoted_paths_are_decoded(self):
        # `git diff --cached -M -U0` output with core.quotePath on
        diff = "\n".join([
            'diff --git "a/back\\\\slash.txt" "b/back\\\\slash.txt"',
            "index 726b5e2..41bf49a 100644",
            '--- "a/back\\\\slash.txt"',
            '+++ "b/back\\\\slash.txt"',
            "@@ -1 +1 @@",
            "-old",
            "+new",
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"',
            "index 726b5e2..41bf49a 100644",
            '--- "a/caf\\303\\251.txt"',
            '+++ "b/caf\\303\\251.txt"',
            "@@ -1 +1 @@",
            "-old",
            "+new",
            'diff --git "a/na\\303\\257ve.txt" "b/cr\\303\\250me.txt"',
            "similarity index 100%",
            'rename from "na\\303\\257ve.txt"',
            'rename to "cr\\303\\250me.txt"',
            "diff --git a/foo bar.txt b/foo bar.txt",
            "index 726b5e2..41bf49a 100644",
            "--- a/foo bar.txt\t",
            "+++ b/foo bar.txt\t",
            "@@ -1 +1 @@",
            "-old",
            "+new",
            'diff --git "a/quo\\"te.txt" "b/quo\\"te.txt"',
            "index 726b5e2..41bf49a 100644",
            '--- "a/quo\\"te.txt"',
            '+++ "b/quo\\"te.txt"',
            "@@ -1 +1 @@",
            "-old",
            "+new",
            "diff --git a/plain.txt b/ren me2.txt",
            "similarity index 100%",
            "rename from plain.txt",
            "rename to ren me2.txt",
            'diff --git "a/tab\\there.txt" "b/tab\\there.txt"',
            "index 726b5e2..41bf49a 100644",
            '--- "a/tab\\there.txt"',
            '+++ "b/tab\\there.txt"',
            "@@ -1 +1 @@",
            "-old",
            "+new",
            'diff --git a/ren me.txt "b/x y\\"z.txt"',
            "similarity index 100%",
            "rename from ren me.txt",
            'rename to "x y\\"z.txt"',
        ]) + "\n"

        files = parse_unified_diff(diff)

        assert [(f.filename, f.old_filename) for f in files] == [
            ("back\\slash.txt", None),
            ("café.txt", None),
            ("crème.txt", "naïve.txt"),
            ("foo bar.txt", None),
            ('quo"te.txt', None),
            ("ren me2.txt", "plain.txt"),
            ("tab\there.txt", None),
            ('x y"z.txt', "ren me.txt"),
        ]
        assert all("+new" in f.patch for f in files if f.edit_type == EDIT_TYPE.MODIFIED)

    def test_paths_with_spaces_are_read_from_file_headers(self):
        diff = (
            "diff --git a/src/a b/file.py b/src/a b/file.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/src/a b/file.py\n"
            "+++ b/src/a b/file.py\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
        )

        files = parse_unified_diff(diff)

        assert len(files) == 1
        assert files[0].filename == "src/a b/file.py"
        assert files[0].old_filename is None
        assert "-old" in files[0].patch
        assert "+new" in files[0].patch

    @staticmethod
    def _orders_and_billing_diff(old: str = "", new: str = "") -> str:
        """A two-file diff whose paths carry the given prefixes; git quotes only the non-ASCII name."""
        orders = "a_\\350\\256\\242\\345\\215\\225.py"
        return (
            f'diff --git "{old}{orders}" "{new}{orders}"\n'
            "index c0047a8..9c7164b 100644\n"
            f'--- "{old}{orders}"\n'
            f'+++ "{new}{orders}"\n'
            "@@ -18,3 +18,3 @@ item_17 = 17\n"
            " item_18 = 18\n"
            "-limit = 30\n"
            "+limit = 50\n"
            " item_1 = 1\n"
            "@@ -39,3 +39,2 @@ item_17 = 17\n"
            " item_18 = 18\n"
            "-legacy_fee = 12\n"
            " item_1 = 1\n"
            f"diff --git {old}billing.py {new}billing.py\n"
            "index 1f3be5c..1ae1351 100644\n"
            f"--- {old}billing.py\n"
            f"+++ {new}billing.py\n"
            "@@ -1 +1 @@\n"
            "-tax_rate = 0.06\n"
            "+tax_rate = 0.07\n"
        )

    def _assert_orders_and_billing_are_separate(self, files):
        assert [f.filename for f in files] == ["a_订单.py", "billing.py"]
        orders, billing = files
        assert "billing.py" not in orders.patch
        assert "tax_rate" not in orders.patch
        assert "tax_rate" not in orders.head_file
        assert billing.patch == "@@ -1 +1 @@\n-tax_rate = 0.06\n+tax_rate = 0.07\n"
        assert billing.head_file == "tax_rate = 0.07\n"
        assert billing.base_file == "tax_rate = 0.06\n"

    @pytest.mark.parametrize(
        "old, new", [("", ""), ("a/", "b/"), ("i/", "w/"), ("c/", "w/"), ("c/", "i/"), ("b/", "a/")]
    )
    def test_files_stay_separate_whatever_the_path_prefixes(self, old, new):
        files = parse_unified_diff(self._orders_and_billing_diff(old, new))

        self._assert_orders_and_billing_are_separate(files)

    def test_no_prefix_paths_keep_an_a_folder_and_spaces(self):
        diff = (
            "diff --git a/config.py a/config.py\n"
            "--- a/config.py\n"
            "+++ a/config.py\n"
            "@@ -1 +1 @@\n"
            "-debug = True\n"
            "+debug = False\n"
            "diff --git docs/a b/guide.md docs/a b/guide.md\n"
            "--- docs/a b/guide.md\t\n"
            "+++ docs/a b/guide.md\t\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
            "diff --git release notes.md release notes.md\n"
            "--- release notes.md\t\n"
            "+++ release notes.md\t\n"
            "@@ -1 +1 @@\n"
            "-v1\n"
            "+v2\n"
        )

        files = parse_unified_diff(diff)

        assert [f.filename for f in files] == ["a/config.py", "docs/a b/guide.md", "release notes.md"]
        assert [f.patch.splitlines()[-1] for f in files] == ["+debug = False", "+new", "+v2"]
        assert all(f.old_filename is None for f in files)

    def test_no_prefix_rename_is_named_from_rename_lines(self):
        diff = (
            "diff --git old name.py new name.py\n"
            "similarity index 100%\n"
            "rename from old name.py\n"
            "rename to new name.py\n"
        )

        files = parse_unified_diff(diff)

        assert [(f.filename, f.old_filename, f.edit_type) for f in files] == [
            ("new name.py", "old name.py", EDIT_TYPE.RENAMED)
        ]

    @pytest.mark.parametrize("old, new", [("c/old.py", "w/new.py"), ("old.py", "new.py")])
    def test_edited_rename_into_folders_that_look_like_mnemonic_prefixes(self, old, new):
        # With --no-prefix the c/ and w/ are real folders; with diff.mnemonicPrefix they are
        # prefixes. The header and ---/+++ lines read the same; only the rename lines differ.
        diff = (
            "diff --git c/old.py w/new.py\n"
            "similarity index 80%\n"
            f"rename from {old}\n"
            f"rename to {new}\n"
            "index 1111111..2222222 100644\n"
            "--- c/old.py\n"
            "+++ w/new.py\n"
            "@@ -1,2 +1,2 @@\n"
            " keep = 1\n"
            "-rate = 1\n"
            "+rate = 2\n"
        )

        files = parse_unified_diff(diff)

        assert [(f.filename, f.old_filename, f.edit_type) for f in files] == [(new, old, EDIT_TYPE.RENAMED)]
        assert files[0].patch.splitlines()[-1] == "+rate = 2"

    def test_deletion_only_hunk_of_a_no_prefix_diff_is_omitted(self):
        from pr_agent.algo.git_patch_processing import omit_deletion_hunks, split_diff_lines

        orders = parse_unified_diff(self._orders_and_billing_diff())[0]
        kept = omit_deletion_hunks(split_diff_lines(orders.patch))

        assert "+limit = 50" in kept
        assert "legacy_fee" not in kept


class TestProviderRegistration:
    def test_registry_has_mosaico_diff_and_originals_intact(self):
        import pr_agent.mosaico.provider_registration  # noqa: F401 (registers mosaico_diff)
        from pr_agent.git_providers import _GIT_PROVIDERS
        assert _GIT_PROVIDERS.get("mosaico_diff") is DiffInputProvider
        # original keys intact
        for key in ("github", "gitlab", "bitbucket", "azure", "local", "gerrit", "gitea"):
            assert key in _GIT_PROVIDERS

    def test_importing_the_registration_again_is_a_no_op(self):
        import importlib

        import pr_agent.mosaico.provider_registration as registration
        from pr_agent.git_providers import _GIT_PROVIDERS

        importlib.reload(registration)

        assert _GIT_PROVIDERS["mosaico_diff"] is DiffInputProvider

    def test_a_foreign_mosaico_diff_provider_is_not_replaced_silently(self):
        """Where setdefault kept a foreign class quietly, register_git_provider raises at import,
        so the MOSAICO server cannot come up on a provider it did not register."""
        import importlib

        import pr_agent.mosaico.provider_registration as registration
        from pr_agent.git_providers import _GIT_PROVIDERS

        class ForeignProvider(DiffInputProvider):
            pass

        original = _GIT_PROVIDERS["mosaico_diff"]
        _GIT_PROVIDERS["mosaico_diff"] = ForeignProvider
        try:
            with pytest.raises(ValueError, match="already registered"):
                importlib.reload(registration)
            assert _GIT_PROVIDERS["mosaico_diff"] is ForeignProvider
        finally:
            _GIT_PROVIDERS["mosaico_diff"] = original


class TestDiffInputProviderBasics:
    def test_instantiable_and_is_supported_false(self, mosaico_input):
        p = DiffInputProvider("pr_url_unused")
        assert p.is_supported("gfm_markdown") is False
        assert p.is_supported("anything") is False

    def test_input_methods(self, mosaico_input):
        p = DiffInputProvider()
        assert [f.filename for f in p.get_diff_files()] == ["added.py", "existing.py"]
        assert p.get_files() == ["added.py", "existing.py"]
        assert p.get_languages() == {"Python": 100}
        assert p.get_pr_description_full() == ""
        assert p.pr.title == "test PR"
        assert p.pr.diff_files == p.get_diff_files()

    def test_filtered_metadata_preserves_supplied_patches(self, mosaico_input, monkeypatch):
        p = DiffInputProvider()
        p.diff_files.extend(FilePatchInfo("old", "new", "patch", name)
                            for name in ("yarn.lock", "generated/uv.lock"))
        original = p.diff_files
        original_elements = list(original)
        contents = [(f.filename, f.base_file, f.head_file, f.patch) for f in original]
        monkeypatch.setitem(global_settings.ignore, "glob", ["generated/**"])
        monkeypatch.setitem(global_settings.ignore, "regex", [])
        monkeypatch.setitem(global_settings.config, "ignore_language_framework", [])

        assert p.get_diff_files() is original
        assert p.pr.diff_files is original
        assert p.get_filtered_diff_file_names() == ["yarn.lock"]
        assert p.get_diff_files() is original
        assert p.get_filtered_diff_file_names() == ["yarn.lock"]
        monkeypatch.setitem(global_settings.ignore, "glob", [])
        monkeypatch.setitem(global_settings.ignore, "regex", ["["])
        assert p.get_diff_files() is original
        assert p.get_filtered_diff_file_names() == []
        monkeypatch.setitem(global_settings.ignore, "regex", [])
        monkeypatch.setitem(global_settings.ignore, "glob", ["*.lock"])
        assert p.get_diff_files() is original
        assert p.get_filtered_diff_file_names() == []

        monkeypatch.setitem(global_settings.ignore, "glob", [])
        monkeypatch.setitem(global_settings.config, "ignore_language_framework", [42])
        assert p.get_diff_files() is original
        assert p.get_filtered_diff_file_names() == []

        assert p.pr.diff_files is original
        assert p.get_files() == [row[0] for row in contents]
        assert all(actual is expected for actual, expected in zip(original, original_elements, strict=True))
        assert [(f.filename, f.base_file, f.head_file, f.patch) for f in original] == contents


_SENTINEL = object()


def _snapshot_mosaico_input():
    """Capture MOSAICO.INPUT state precisely: whether the MOSAICO key existed, whether
    its INPUT child existed, and the prior value. Returned tuple feeds _restore_mosaico_input."""
    mosaico_existed = "MOSAICO" in global_settings
    input_value = global_settings.get("MOSAICO.INPUT", _SENTINEL)
    return mosaico_existed, input_value


def _restore_mosaico_input(snapshot):
    """Leave global_settings EXACTLY as found: if MOSAICO did not exist, remove it; if
    MOSAICO existed but INPUT did not, drop only INPUT; otherwise restore the prior value."""
    mosaico_existed, input_value = snapshot
    if not mosaico_existed:
        global_settings.unset("MOSAICO")
        return
    if input_value is _SENTINEL:
        box = global_settings.get("MOSAICO")
        if box is not None and hasattr(box, "pop"):
            box.pop("INPUT", None)
    else:
        global_settings.set("MOSAICO.INPUT", input_value)


@pytest.fixture
def mosaico_input():
    """Set MOSAICO.INPUT on global_settings (no context active) and restore exactly after."""
    files = parse_unified_diff(TWO_FILE_DIFF)
    snapshot = _snapshot_mosaico_input()
    global_settings.set("MOSAICO.INPUT", {
        "files": files,
        "languages": {"Python": 100},
        "title": "test PR",
    })
    yield files
    _restore_mosaico_input(snapshot)


# ---------------------------------------------------------------------------
# Drive /review and /improve end-to-end through DiffInputProvider.
# ---------------------------------------------------------------------------

_INCREMENTAL_ONLY_METHODS = (
    "get_incremental_commits", "unreviewed_files_map", "previous_review", "auto_approve",
)


class _SpyProvider(DiffInputProvider):
    """Traps access to incremental-only attributes to prove they are never used."""
    incremental_access = None

    def __getattribute__(self, name):
        if name in _INCREMENTAL_ONLY_METHODS:
            # record the access on the class-level list; resolution still proceeds normally
            # (these attrs are not defined on DiffInputProvider, so an actual access would
            # AttributeError on its own — the recording just makes the violation explicit).
            lst = type(self).incremental_access
            if lst is not None:
                lst.append(name)
        return super().__getattribute__(name)


CANNED_REVIEW_YAML = """\
review:
  estimated_effort_to_review_[1-5]: '2'
  score: '85'
  relevant_tests: 'No'
  key_issues_to_review:
    - relevant_file: existing.py
      issue_header: 'Possible Bug'
      issue_content: 'x changed from 1 to 2'
      start_line: 1
      end_line: 1
  security_concerns: 'No'
"""


def _setup_request_settings(verb_provider_input):
    """Mimic the per-request isolation the executor will do: deepcopy global_settings
    into the (module-global, since no context) settings, set GIT_PROVIDER + MOSAICO.INPUT
    + publish_output=False."""
    s = get_settings()
    s.set("CONFIG.GIT_PROVIDER", "mosaico_diff")
    s.set("CONFIG.PUBLISH_OUTPUT", False)
    s.set("MOSAICO.INPUT", verb_provider_input)
    # clear any stale capture (Dynaconf merges dict assignment; blank the artifact explicitly)
    s.data = {"artifact": ""}


@pytest.fixture
def isolated_settings():
    """Snapshot/restore the settings keys these tests mutate, leaving global_settings
    exactly as found (incl. MOSAICO.INPUT present/absent state)."""
    keys = ["CONFIG.GIT_PROVIDER", "CONFIG.PUBLISH_OUTPUT"]
    sentinel = object()
    before = {k: global_settings.get(k, sentinel) for k in keys}
    mosaico_snapshot = _snapshot_mosaico_input()
    data_before = global_settings.get("data", sentinel)
    yield
    for k, v in before.items():
        if v is not sentinel:
            global_settings.set(k, v)
    _restore_mosaico_input(mosaico_snapshot)
    # restore data (Dynaconf merges dict assignment; blank the artifact when absent before)
    if data_before is sentinel:
        global_settings.data = {"artifact": ""}
    else:
        global_settings.data = data_before


async def _run_command_via_spy(monkeypatch, isolated_settings, verb, canned_yaml, second_yaml=""):
    """Patch the provider registry to a spy subclass, mock the LLM, run the command with
    publish_output=False, and return (captured_artifact, incremental_accessed_list)."""
    import pr_agent.algo.ai_handlers.litellm_ai_handler as litellm_mod
    from pr_agent.git_providers import _GIT_PROVIDERS

    files = parse_unified_diff(TWO_FILE_DIFF)
    provider_input = {"files": files, "languages": {"Python": 100}, "title": "spike PR"}
    _setup_request_settings(provider_input)

    incremental_access = []
    _SpyProvider.incremental_access = incremental_access
    monkeypatch.setitem(_GIT_PROVIDERS, "mosaico_diff", _SpyProvider)

    # The first LLM call is the command's main prediction (return the canned YAML).
    # Subsequent calls (e.g. /improve's self-reflection scoring) get an empty string,
    # which makes the command fall back to its default suggestion score (passes threshold).
    call_count = {"n": 0}

    async def fake_chat_completion(self, model, system, user, temperature=0.2, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return canned_yaml, "stop"
        return second_yaml, "stop"

    monkeypatch.setattr(litellm_mod.LiteLLMAIHandler, "chat_completion", fake_chat_completion)

    from pr_agent.agent.pr_agent import PRAgent
    ok = await PRAgent().handle_request("mosaico://supplied-diff", ["/" + verb])

    artifact = (get_settings().get("data", {}) or {}).get("artifact", "")
    _SpyProvider.incremental_access = None
    return ok, artifact, incremental_access


class TestSpikeEndToEnd:
    @pytest.mark.asyncio
    async def test_review_end_to_end(self, monkeypatch, isolated_settings):
        ok, artifact, incremental = await _run_command_via_spy(
            monkeypatch, isolated_settings, "review", CANNED_REVIEW_YAML)
        assert ok is True, "review handle_request returned False (swallowed exception)"
        assert artifact, "review produced empty artifact"
        assert incremental == [], f"incremental-only methods were accessed: {incremental}"

    @pytest.mark.asyncio
    async def test_improve_end_to_end(self, monkeypatch, isolated_settings):
        # /improve runs /review, so it answers from the review prompt.
        ok, artifact, incremental = await _run_command_via_spy(
            monkeypatch, isolated_settings, "improve", CANNED_REVIEW_YAML)
        assert ok is True, "improve handle_request returned False (swallowed exception)"
        assert artifact, "improve produced empty artifact"
        assert incremental == [], f"incremental-only methods were accessed: {incremental}"


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85", "\f", "\v", "\x1c", "\r"])
def test_supplied_diff_preserves_non_lf_characters_inside_source_lines(separator):
    patch = ("diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n"
             "@@ -1 +1 @@\n" + f"-old{separator}continued\n+new{separator}continued\n")

    files = parse_unified_diff(patch)

    assert len(files) == 1
    assert files[0].base_file == f"old{separator}continued\n"
    assert files[0].head_file == f"new{separator}continued\n"
