from types import SimpleNamespace

import pytest

from pr_agent.commands import pr_help_docs
from pr_agent.commands.pr_help_docs import PRHelpDocs
from pr_agent.config_loader import get_settings
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

SETTING = "pr_help_docs.supported_doc_exts"


def _build(monkeypatch, value):
    snapshot = snapshot_settings([SETTING])
    get_settings().set(SETTING, value)
    monkeypatch.setattr(
        pr_help_docs, "get_git_provider_with_context", lambda _url: SimpleNamespace(get_git_repo_url=lambda _url: "u")
    )
    monkeypatch.setattr(pr_help_docs, "TokenHandler", lambda *args, **kwargs: None)
    try:
        return PRHelpDocs("https://github.com/org/repo/pull/1", ai_handler=lambda: None, args=["question"])
    finally:
        restore_settings(snapshot)


@pytest.mark.parametrize(
    "value, expected",
    [
        ([".md", ".rst"], [".md", ".rst"]),
        (".md", [".md"]),
        (".md, .rst", [".md", ".rst"]),
        ("md", ["md"]),
    ],
)
def test_supported_doc_exts_accepts_list_or_string(monkeypatch, value, expected):
    command = _build(monkeypatch, value)

    assert command.question == "question"
    assert command.supported_doc_exts == expected


def test_string_supported_doc_exts_matches_markdown_files(monkeypatch, tmp_path):
    (tmp_path / "guide.md").write_text("guide", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("notes", encoding="utf-8")
    (tmp_path / "solver.m").write_text("matlab", encoding="utf-8")
    command = _build(monkeypatch, ".md")

    matches = command._find_all_document_files_matching_exts(str(tmp_path))

    assert [p.rsplit("/", 1)[-1] for p in matches] == ["guide.md"]
