"""Regression tests for Agent Skills context in top-level /ask."""

from types import SimpleNamespace

import pytest
from jinja2 import Environment, StrictUndefined

from pr_agent.commands import pr_questions
from pr_agent.config_loader import get_settings
from tests.unittest._settings_helpers import restore_settings, snapshot_settings


class _FakeProvider:
    def __init__(self):
        self.pr = SimpleNamespace(title="Skills context question")

    def get_languages(self):
        return ["Python"]

    def get_files(self):
        return ["src/example.py"]

    def get_pr_branch(self):
        return "feature/skills"

    def get_pr_description(self):
        return "Add a small change."

    def get_commit_messages(self):
        return "Add a small change"

    def supports_threaded_pr_questions(self):
        return False


class _FakeAIHandler:
    main_pr_language = None


def _build_pr_questions(monkeypatch):
    provider = _FakeProvider()
    monkeypatch.setattr(pr_questions, "get_git_provider_for_command", lambda _url: provider)
    monkeypatch.setattr(pr_questions, "get_main_pr_language", lambda _languages, _files: "Python")
    monkeypatch.setattr(pr_questions, "get_skills_context", lambda: "### Skill: security-review", raising=False)
    return pr_questions.PRQuestions(
        "https://github.com/example/repo/pull/1",
        args=["Does this follow the security policy?"],
        ai_handler=_FakeAIHandler,
    )


def test_top_level_ask_injects_skills_when_enabled(monkeypatch):
    settings = get_settings()
    saved = snapshot_settings(("skills.enabled",))
    try:
        settings.set("skills.enabled", True)
        command = _build_pr_questions(monkeypatch)
    finally:
        restore_settings(saved)

    assert command.vars["skills_context"] == "### Skill: security-review"


def test_top_level_ask_does_not_load_skills_when_disabled(monkeypatch):
    settings = get_settings()
    saved = snapshot_settings(("skills.enabled",))
    calls = []
    try:
        settings.set("skills.enabled", False)
        # Construct directly: _build_pr_questions would overwrite the spy with its own stub.
        provider = _FakeProvider()
        monkeypatch.setattr(pr_questions, "get_git_provider_for_command", lambda _url: provider)
        monkeypatch.setattr(pr_questions, "get_main_pr_language", lambda _languages, _files: "Python")
        monkeypatch.setattr(
            pr_questions,
            "get_skills_context",
            lambda: calls.append("loaded") or "### Skill: should-not-load",
            raising=False,
        )
        command = pr_questions.PRQuestions(
            "https://github.com/example/repo/pull/1",
            args=["Does this follow the security policy?"],
            ai_handler=_FakeAIHandler,
        )
    finally:
        restore_settings(saved)

    assert command.vars["skills_context"] == ""
    assert calls == []


@pytest.mark.parametrize(("skills", "present"), [
    ("### Skill: security-review\nRequire an authentication check.", True), ("", False)])
def test_top_level_ask_prompt_renders_skills_block_only_when_present(skills, present):
    prompt = Environment(undefined=StrictUndefined, autoescape=True).from_string(
        get_settings().pr_questions_prompt.system
    ).render({"skills_context": skills, "extra_instructions": ""})

    assert ("Organizational standards and skills" in prompt) is present
    assert ("Require an authentication check." in prompt) is present
