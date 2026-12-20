import pytest

from pr_agent.algo.git_patch_processing import check_if_hunk_lines_matches_to_file, extend_patch
from pr_agent.config_loader import get_settings


def test_matching_context_indentation_is_valid():
    original_lines = ["if ready:", "    publish()"]
    patch_lines = ["@@ -2,1 +2,1 @@", "     publish()"]

    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 2) is True


def test_mismatched_context_indentation_is_invalid():
    original_lines = ["if ready:", "    publish()"]
    patch_lines = ["@@ -2,1 +2,1 @@", " publish()"]

    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 2) is False


def test_mismatched_context_indentation_is_invalid_with_line_endings():
    original_lines = [" value\n"]
    patch_lines = ["@@ -1,1 +1,1 @@\n", " value\n"]

    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 1) is False


@pytest.mark.parametrize("allow_dynamic_context", [False, True])
def test_extend_patch_skips_incompatible_revision_context(monkeypatch, allow_dynamic_context):
    monkeypatch.setitem(get_settings(use_context=False).config, "allow_dynamic_context", allow_dynamic_context)
    target_branch = (
        "if enabled:\n"
        "    prepare()\n"
        "    load()\n"
        "check()\n"
        "setup()\n"
        "version = 1\n"
        "if ready:\n"
        "    stage()\n"
        "    save()\n"
        "    publish()\n"
    )
    feature_branch = (
        "if enabled:\n"
        "    prepare()\n"
        "load()\n"
        "check()\n"
        "setup()\n"
        "version = 2\n"
        "if ready:\n"
        "    stage()\n"
        "    save()\n"
        "publish()\n"
    )
    patch = (
        "@@ -3,7 +3,7 @@ if enabled:\n"
        " load()\n"
        " check()\n"
        " setup()\n"
        "-version = 1\n"
        "+version = 2\n"
        " if ready:\n"
        "     stage()\n"
        "     save()\n"
    )

    extended = extend_patch(target_branch, patch, patch_extra_lines_before=5,
                            patch_extra_lines_after=1, filename="demo.py",
                            new_file_str=feature_branch)

    assert "publish()" not in extended
    assert "+version = 2" in extended


@pytest.mark.parametrize("allow_dynamic_context", [False, True])
def test_extend_patch_applies_verified_revision_context(monkeypatch, allow_dynamic_context):
    monkeypatch.setitem(get_settings(use_context=False).config, "allow_dynamic_context", allow_dynamic_context)
    feature_branch = (
        "if enabled:\n"
        "    prepare()\n"
        "load()\n"
        "check()\n"
        "setup()\n"
        "version = 2\n"
        "if ready:\n"
        "    stage()\n"
        "    save()\n"
        "publish()\n"
    )
    patch = (
        "@@ -3,7 +3,7 @@ if enabled:\n"
        " load()\n"
        " check()\n"
        " setup()\n"
        "-version = 1\n"
        "+version = 2\n"
        " if ready:\n"
        "     stage()\n"
        "     save()\n"
    )

    extended = extend_patch(feature_branch, patch, patch_extra_lines_before=5,
                            patch_extra_lines_after=1, filename="demo.py",
                            new_file_str=feature_branch)

    assert "\n publish()" in extended
    assert "\n     publish()" not in extended
