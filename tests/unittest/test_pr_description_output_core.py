"""Focused unit tests for /describe output behavior.

These tests target stable helper seams on ``PRDescription`` and the
``process_description`` helper. They avoid LLM/network calls by bypassing
``__init__`` and providing minimal in-memory state.

Coverage:
* ``_prepare_data`` key reordering, diagram sanitization removal, and
  ``add_original_user_description`` injection.
* ``_prepare_labels`` list/string parsing, fallback-to-type behavior, and
  ``labels_minimal_to_labels_dict`` re-casing.
* ``_prepare_pr_answer_with_markers`` HTML-comment guards, generated-by
  header injection, list-type joining, and the diagram marker dual-format.
* ``_prepare_pr_answer`` non-gfm vs gfm branching, ``enable_pr_type``
  toggling, ``get_labels`` removal, and description bullet formatting.
* ``process_pr_files_prediction`` gfm-only table rendering.
* Round-trip: ``process_description`` recovers files from a rendered
  walkthrough produced by ``process_pr_files_prediction``.
"""

import html
import re
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from jinja2 import Environment, StrictUndefined, select_autoescape

from pr_agent.algo.comment_identity import MR_TYPE_DOCUMENT_MARKER, MR_TYPE_HEADING_MARKER, PRDescriptionHeader
from pr_agent.algo.pr_processing import add_ai_metadata_to_diff_files
from pr_agent.algo.types import FilePatchInfo
from pr_agent.algo.utils import process_description
from pr_agent.commands.pr_description import PRDescription, sanitize_diagram
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.github_provider import GithubProvider
from pr_agent.git_providers.gitlab_provider import GitLabProvider
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

KEYS_FIX = ["filename:", "language:", "changes_summary:", "changes_title:", "description:", "title:"]
MR_TYPE_TOKEN = "0" * 24


def _make_instance(prediction_yaml: str = "") -> PRDescription:
    """Construct a ``PRDescription`` instance without running ``__init__``."""
    with patch.object(PRDescription, "__init__", lambda self, *a, **kw: None):
        obj = PRDescription.__new__(PRDescription)
    obj.prediction = prediction_yaml
    obj.keys_fix = KEYS_FIX
    obj.user_description = ""
    obj.vars = {}
    obj.data = {}
    obj.pr_id = "1"
    obj.file_label_dict = {}
    obj.COLLAPSIBLE_FILE_LIST_THRESHOLD = 8
    return obj


@pytest.mark.parametrize("provider_class,heading", [(GithubProvider, "PR Type"), (GitLabProvider, "MR Type")])
@pytest.mark.parametrize("enable_type", [True, False])
def test_describe_type_uses_the_actual_provider(monkeypatch, provider_class, heading, enable_type):
    monkeypatch.setitem(get_settings().config, "response_language", "en-US")
    monkeypatch.setitem(get_settings().pr_description, "enable_pr_type", enable_type)
    command = _make_instance()
    provider = provider_class.__new__(provider_class)
    command.git_provider = provider
    command.vars = {"title": "Title"}
    command.data = {"User Description": "Original notes.", "type": ["Enhancement"], "description": "Summary."}

    _, body, _ = command._prepare_pr_answer()

    assert (f"### **{heading}**" in body) is enable_type
    assert MR_TYPE_HEADING_MARKER not in body
    body = command._mark_stored_mr_type(body)
    assert (MR_TYPE_HEADING_MARKER in body) is (enable_type and provider_class is GitLabProvider)
    body = body.replace("\n\n\n___", "\n\nMore author notes.\n\n___", 1)
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: "<!-- pr-agent-generated -->\n" + body)
    assert provider.get_user_description() == "Original notes.\n\nMore author notes."


@pytest.mark.parametrize("generated", [False, True])
def test_gitlab_does_not_treat_author_mr_heading_as_generated(monkeypatch, generated):
    provider = GitLabProvider.__new__(GitLabProvider)
    original = "Intro.\n\n### **MR Type**\n\nAuthor context."
    if generated:
        body = (
            f"<!-- pr-agent-generated -->\n### **User description**\n{original}"
            "\n\n___\n\n### **PR Type**\nEnhancement."
        )
    else:
        body = original
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize("compact", [False, True])
def test_gitlab_keeps_notes_above_a_generated_type_only_description(monkeypatch, compact):
    provider = GitLabProvider.__new__(GitLabProvider)
    body = (
        f"Added notes.\n\n<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    )
    if compact:
        body = body.replace("<!-- ", "<!--").replace(" -->", "-->")
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == "Added notes."


@pytest.mark.parametrize("compact", [False, True])
def test_gitlab_preserves_a_fenced_copy_of_the_selected_type_declaration(monkeypatch, compact):
    provider = GitLabProvider.__new__(GitLabProvider)
    marker = f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->"
    original = f"Intro.\n\n```text\n{marker}\n```\n\nKeep this note."
    heading_marker = (f"<!-- mr-type:{MR_TYPE_TOKEN[:8]} -->" if compact
                      else f"{MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->")
    body = f"{original}\n\n{marker}\n### **MR Type** {heading_marker}\nEnhancement."
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_gitlab_ignores_indented_copies_of_the_type_declaration(monkeypatch, indent):
    provider = GitLabProvider.__new__(GitLabProvider)
    marker = f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->"
    example = "\n".join(indent + line for line in marker.splitlines())
    heading = f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->"
    body = f"Intro.\n\n{marker}\n\n{example}\n\nKeep this note.\n\n{heading}\nEnhancement."
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == f"Intro.\n\n\n{example}\n\nKeep this note."


def test_gitlab_preserves_setext_heading_across_selected_type_preamble(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    body = (
        f"Release validation\n<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"---\n\n___\n\n### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == "Release validation\n---"


@pytest.mark.parametrize("cut_in_heading", [-8, -1, 0, 12, len(MR_TYPE_HEADING_MARKER) + len("### **MR Type** ")])
@pytest.mark.parametrize("indent", ["", "   "])
def test_gitlab_capping_at_the_type_heading_preserves_author_notes(monkeypatch, cut_in_heading, indent):
    provider = GitLabProvider.__new__(GitLabProvider)
    original = "Intro.\n\n___\n\nAuthor context."
    body = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **User description**\n{original}\n\n\n___\n\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\n" + "long description " * 30
    )
    limit = body.index("### **MR Type**") + cut_in_heading + len(" ... (description truncated due to length limit)")

    capped = provider.limit_description_characters(body, limit)
    lines = capped.split("\n")
    lines[-1] = indent + lines[-1]
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: "\n".join(lines))

    assert len(capped) <= limit
    assert provider.get_user_description() == original


def test_gitlab_ignores_a_marked_mr_heading_copied_from_another_body(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    original = f"Example.\n\n### **MR Type** {MR_TYPE_HEADING_MARKER}{'1' * 24} -->\n\nMore notes."
    body = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **User description**\n{original}\n\n___\n\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


def test_gitlab_keeps_type_only_example_inside_notes_when_its_own_type_is_disabled(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    original = (
        f"Example:\n\n<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nOld type.\n\nKeep these notes."
    )
    body = (
        f"<!-- pr-agent-generated -->\n### **User description**\n{original}"
        "\n\n___\n\n### **Description**\nNew."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize("separator", ["___", "---", "***"])
@pytest.mark.parametrize("author", ["", "Keep this note.\n\n___"])
def test_gitlab_removed_author_heading_does_not_turn_generated_divider_into_notes(monkeypatch, separator, author):
    provider = GitLabProvider.__new__(GitLabProvider)
    body = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"{author}\n\n{separator}\n\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == author


@pytest.mark.parametrize(("heading", "author"), [
    ("### **User description**\n", "First note.\n\n___\n\nSecond note."),
    ("### **User description**\n", "Keep this divider.\n\n___"),
    ("", "Rollout checklist\n---"),
])
def test_gitlab_preserves_manual_notes_above_the_generated_document(monkeypatch, heading, author):
    provider = GitLabProvider.__new__(GitLabProvider)
    body = (
        f"{heading}{author}\n\n<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == author


def test_gitlab_preserves_notes_after_a_copied_type_only_description(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    other_token = "1" * 24
    pasted = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{other_token} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{other_token} -->\nOld type."
    )
    current = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nCurrent type."
    )
    original = f"{pasted}\n\nNotes after the example."
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: f"{original}\n\n{current}")

    assert provider.get_user_description() == original


@pytest.mark.parametrize("enable_pr_type", [False, True])
@pytest.mark.parametrize("pasted_type", [False, True])
@pytest.mark.parametrize("pasted_author", ["", "### **User description**\nPasted notes.\n\n___\n\n"])
def test_gitlab_manual_author_heading_keeps_a_pasted_generated_block(
    monkeypatch, enable_pr_type, pasted_type, pasted_author,
):
    provider = GitLabProvider.__new__(GitLabProvider)
    other_token = "1" * 24
    pasted_intro = f"{MR_TYPE_DOCUMENT_MARKER}{other_token} -->\n" if pasted_type else ""
    pasted_section = (
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{other_token} -->\nOld type."
        if pasted_type else "### **Description**\nOld summary."
    )
    original = (
        f"Example:\n\n<!-- pr-agent-generated -->\n{pasted_intro}{pasted_author}{pasted_section}"
        "\n\nKeep these notes."
    )
    generated = "<!-- pr-agent-generated -->\n### **Description**\nCurrent summary."
    if enable_pr_type:
        generated = (
            f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
            f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nCurrent type."
        )
    body = f"### **User description**\n{original}\n\n{generated}"
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize("type_heading", [False, True])
def test_gitlab_manual_author_heading_keeps_notes_after_the_document_marker(monkeypatch, type_heading):
    provider = GitLabProvider.__new__(GitLabProvider)
    body = (
        f"### **User description**\nFirst note.\n\n<!-- pr-agent-generated -->\n"
        f"{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n\nSecond note.\n\n"
    )
    if type_heading:
        body += f"___\n\n### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    else:
        body += "### **Description**\nSummary."
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == "First note.\n\nSecond note."


def test_gitlab_manual_author_heading_keeps_the_existing_author_section(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    body = (
        f"### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n"
        f"{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n### **User description**\nOriginal author text.\n\n___\n\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == "New note.\n\nOriginal author text."


@pytest.mark.parametrize("author", [
    "Original note.",
    "First note.\n\n___\n\nSecond note with some___identifier.",
    "First note.\n\n### Diagram Walkthrough notes\nAuthor-owned notes.",
    "First note.\n\n### Diagram Walkthrough\nAuthor-owned notes.",
    "First note.\n\n### Diagram Walkthrough\n```mermaid```\nAuthor-owned notes.",
    "First note.\n\n### Diagram Walkthrough\n```mermaid\ngraph LR\nX-->Y\n```\nAuthor-owned notes.",
])
@pytest.mark.parametrize("fence", ["```mermaid", '```mermaid title="Flow"', "````mermaid"])
def test_gitlab_manual_author_heading_does_not_take_diagram_as_an_author_note(monkeypatch, author, fence):
    provider = GitLabProvider.__new__(GitLabProvider)
    closing_fence = fence.partition("mermaid")[0]
    body = (
        "### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n"
        f"### **User description**\n{author}\n\n___\n\n"
        f"### Diagram Walkthrough\n\n{fence}\ngraph TD\nA-->B\n{closing_fence}"
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == f"New note.\n\n{author}"


@pytest.mark.parametrize("between_diagrams", ["", "    ___\n\n", "\t___\n\n"])
@pytest.mark.parametrize("divider_gap", ["\n", "\n\n"])
def test_gitlab_uses_the_divider_to_find_the_generated_diagram(monkeypatch, between_diagrams, divider_gap):
    provider = GitLabProvider.__new__(GitLabProvider)
    diagram = "### Diagram Walkthrough\n\n```mermaid\ngraph TD\nA-->B\n```"
    body = (
        "### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n"
        f"### **User description**\nOriginal note.{divider_gap}___\n\n{diagram}\n\n"
        f"{between_diagrams}{diagram.replace('A-->B', 'C-->D')}"
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == "New note.\n\nOriginal note."


def test_gitlab_uses_the_diagram_when_both_walkthroughs_are_generated(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    file_list = "<details open> <summary><h3> File Walkthrough</h3></summary>\n</details>"
    original = f"First note.\n\n___\n\n{file_list}\n\nKeep this note."
    generated = f"### Diagram Walkthrough\n\n```mermaid\ngraph TD\nA-->B\n```\n\n{file_list}"
    body = (
        "### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n"
        f"### **User description**\n{original}\n\n___\n\n{generated}"
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == f"New note.\n\n{original}"


@pytest.mark.parametrize("trailing", [False, True])
def test_gitlab_prefers_the_generated_file_walkthrough_over_an_unmarked_diagram(monkeypatch, trailing):
    provider = GitLabProvider.__new__(GitLabProvider)
    diagram = "### Diagram Walkthrough\n\n```mermaid\ngraph TD\nA-->B\n```"
    original = "Original note." if trailing else f"Original note.\n\n{diagram}\n\nKeep this note."
    file_list = "<details open> <summary><h3> File Walkthrough</h3></summary>\n</details>"
    body = (
        "### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n"
        f"### **User description**\n{original}\n\n___\n\n{file_list}"
    )
    if trailing:
        body += f"\n\n___\n\n{diagram}"
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == f"New note.\n\n{original}"


@pytest.mark.parametrize("diagram_first", [False, True])
def test_gitlab_prefers_a_walkthrough_immediately_after_the_preamble(monkeypatch, diagram_first):
    provider = GitLabProvider.__new__(GitLabProvider)
    diagram = "### Diagram Walkthrough\n\n```mermaid\ngraph TD\nA-->B\n```"
    files = "<details open> <summary><h3> File Walkthrough</h3></summary>\n</details>"
    generated, example = (diagram, files) if diagram_first else (files, diagram)
    body = f"### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n{generated}\n\n___\n\n{example}"
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == "New note."


def test_gitlab_manual_author_heading_keeps_notes_above_the_file_walkthrough(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    original = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nOld type.\n\nKeep these notes."
    )
    generated = "<!-- pr-agent-generated -->\n<details open> <summary><h3> File Walkthrough</h3></summary>\n</details>"
    body = f"### **User description**\n{original}\n\n{generated}"
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize("walkthrough", [
    "### Diagram Walkthrough\n\n```mermaid\ngraph TD\nA-->B\n```",
    "<details open> <summary><h3> File Walkthrough</h3></summary>\n</details>",
])
def test_gitlab_manual_author_heading_preserves_pasted_walkthroughs(monkeypatch, walkthrough):
    provider = GitLabProvider.__new__(GitLabProvider)
    original = (
        "<!-- pr-agent-generated -->\n### **User description**\nPasted original note.\n\n___\n\n"
        f"{walkthrough}\n\nMore new notes."
    )
    generated = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nCurrent type."
    )
    body = f"### **User description**\n{original}\n\n{generated}"
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize(("stored_type", "copied_marker"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("walkthrough", [
    "### Diagram Walkthrough\n\n```mermaid\ngraph TD\nA-->B\n```",
    "<details open> <summary><h3> File Walkthrough</h3></summary>\n</details>",
])
def test_gitlab_manual_author_heading_keeps_inner_notes_with_a_copied_walkthrough(
    monkeypatch, stored_type, copied_marker, walkthrough,
):
    provider = GitLabProvider.__new__(GitLabProvider)
    quote = "\n\n<!-- pr-agent-generated -->" if copied_marker else ""
    original = f"Original note.\n\n{walkthrough}{quote}\n\nAdditional note."
    document = (
        f"{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n" if stored_type else ""
    )
    generated = (f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nCurrent type."
                 if stored_type else "### **Description**\nSummary.")
    body = (
        "### **User description**\nNew note.\n\n<!-- pr-agent-generated -->\n"
        f"{document}### **User description**\n{original}\n\n___\n\n{generated}"
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == f"New note.\n\n{original}"


@pytest.mark.parametrize("pasted_section", ["### **Description**\nCopied summary.", ""])
def test_gitlab_manual_author_heading_keeps_pasted_description_after_its_type_was_deleted(monkeypatch, pasted_section):
    provider = GitLabProvider.__new__(GitLabProvider)
    old_token = "1" * 24
    original = (
        "First note.\n\n___\n\nSecond note.\n\n<!-- pr-agent-generated -->\n"
        f"{MR_TYPE_DOCUMENT_MARKER}{old_token} -->\n{pasted_section}\n\nMore author notes."
    )
    generated = (
        f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nCurrent type."
    )
    body = f"### **User description**\n{original}\n\n{generated}"
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == original


@pytest.mark.parametrize("compact", [False, True])
def test_gitlab_manual_author_heading_keeps_the_declaration_with_a_matching_type(monkeypatch, compact):
    provider = GitLabProvider.__new__(GitLabProvider)
    earlier_notes = "First note.\n\n___\n\nSecond note."
    copied_marker = f"<!-- pr-agent-generated -->\n{MR_TYPE_DOCUMENT_MARKER}{'1' * 24} -->"
    heading = (f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->" if not compact
               else f"### **MR Type** <!-- mr-type:{MR_TYPE_TOKEN[:8]} -->")
    body = (
        f"### **User description**\n{earlier_notes}\n\n<!-- pr-agent-generated -->\n"
        f"{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n{copied_marker}\n{heading}\nCurrent type."
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == f"{earlier_notes}\n\n{copied_marker}"


def test_gitlab_manual_author_heading_ignores_trailing_unpaired_generated_marker(monkeypatch):
    provider = GitLabProvider.__new__(GitLabProvider)
    notes = "First note.\n\n___\n\nSecond note."
    body = (
        f"### **User description**\n{notes}\n\n<!-- pr-agent-generated -->\n"
        f"{MR_TYPE_DOCUMENT_MARKER}{MR_TYPE_TOKEN} -->\n"
        f"### **MR Type** {MR_TYPE_HEADING_MARKER}{MR_TYPE_TOKEN} -->\nEnhancement.\n\n"
        "<!-- pr-agent-generated -->"
    )
    monkeypatch.setattr(provider, "get_pr_description_full", lambda: body)

    assert provider.get_user_description() == notes


def _settings(
    *,
    add_original_user_description: bool = False,
    publish_description_as_comment: bool = False,
    publish_labels: bool = False,
    enable_pr_type: bool = True,
    enable_pr_description: bool = True,
    generate_ai_title: bool = True,
    include_generated_by_header: bool = False,
    enable_semantic_files_types: bool = True,
    collapsible_file_list: str = "adaptive",
    file_table_collapsible_open_by_default: bool = False,
) -> MagicMock:
    """Build a settings mock with all PR-description knobs the SUT reads."""
    settings = MagicMock()
    pd = settings.pr_description
    pd.add_original_user_description = add_original_user_description
    pd.publish_description_as_comment = publish_description_as_comment
    pd.publish_labels = publish_labels
    pd.enable_pr_type = enable_pr_type
    pd.generate_ai_title = generate_ai_title
    pd.include_generated_by_header = include_generated_by_header
    pd.enable_semantic_files_types = enable_semantic_files_types
    pd.collapsible_file_list = collapsible_file_list
    pd.get.side_effect = lambda key, default=None: {
        "file_table_collapsible_open_by_default": file_table_collapsible_open_by_default,
        "enable_pr_description": enable_pr_description,
    }.get(key, default)
    return settings


# ---------------------------------------------------------------------------
# _prepare_data
# ---------------------------------------------------------------------------
class TestPrepareData:
    @pytest.mark.parametrize(
        ("prediction", "field", "value"),
        [
            ({"type": ["Unknown"], "title": "A title"}, "type.0", "Unknown"),
            ({"type": [None], "title": "A title"}, "type.0", None),
            ({"type": [" ", None], "title": "A title"}, "type.0", ""),
            ({"type": ["Unknown"], "labels": [None], "title": "A title"}, "type.0", "Unknown"),
            ({"type": ["Bug fix"]}, "title", None),
            (
                {"type": ["Bug fix"], "title": "A title", "pr_files": [{"filename": "app.py", "label": "bug fix"}]},
                "pr_files.0.changes_title",
                None,
            ),
        ],
    )
    @patch("pr_agent.commands.pr_description.get_logger")
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_invalid_output_warns_once_without_changing_parsed_data(
        self, mock_get_settings, mock_get_logger, prediction, field, value,
    ):
        mock_get_settings.return_value = _settings()
        obj = _make_instance(yaml.dump(prediction))

        obj._prepare_data()

        assert obj.data == prediction
        mock_get_logger.return_value.warning.assert_called_once_with(
            "Description output failed schema validation",
            artifact={"field": field, "value": value},
        )

    @patch("pr_agent.commands.pr_description.get_logger")
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_valid_output_does_not_warn(self, mock_get_settings, mock_get_logger):
        mock_get_settings.return_value = _settings()
        obj = _make_instance(yaml.dump({
            "type": ["Bug fix"],
            "title": "Fix a runtime failure",
            "description": "Preserve the original error.",
        }))

        obj._prepare_data()

        mock_get_logger.return_value.warning.assert_not_called()

    @pytest.mark.asyncio
    @patch("pr_agent.commands.pr_description.get_logger")
    @patch("pr_agent.commands.pr_description.get_settings")
    async def test_extended_description_can_contain_more_than_twenty_files(
        self, mock_get_settings, mock_get_logger,
    ):
        mock_get_settings.return_value = _settings()
        obj = _make_instance(yaml.dump({
            "type": ["Bug fix"],
            "title": "Describe all changed files",
            "pr_files": [{"filename": "shown.py", "changes_title": "Shown", "label": "bug fix"}],
        }))
        obj.git_provider = MagicMock()
        obj.git_provider.get_diff_files.return_value = [
            SimpleNamespace(filename="shown.py"),
            *(SimpleNamespace(filename=f"remaining_{index}.py") for index in range(20)),
        ]

        obj.prediction = await obj.extend_uncovered_files(obj.prediction)
        obj._prepare_data()

        assert len(obj.data["pr_files"]) == 21
        mock_get_logger.return_value.warning.assert_not_called()

    @patch("pr_agent.commands.pr_description.get_logger")
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_assembled_description_still_checks_files_beyond_twenty(
        self, mock_get_settings, mock_get_logger,
    ):
        mock_get_settings.return_value = _settings()
        files = [
            {"filename": f"file_{index}.py", "changes_title": "Change", "label": "bug fix"}
            for index in range(20)
        ]
        files.append({"filename": "invalid.py", "label": "bug fix"})
        obj = _make_instance(yaml.dump({"type": ["Bug fix"], "title": "Title", "pr_files": files}))

        obj._prepare_data()

        assert len(obj.data["pr_files"]) == 21
        mock_get_logger.return_value.warning.assert_called_once_with(
            "Description output failed schema validation",
            artifact={"field": "pr_files.20.changes_title", "value": None},
        )

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_keys_are_reordered_in_canonical_sequence(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = _make_instance(yaml.dump({
            "pr_files": [],
            "description": "desc",
            "labels": ["bug"],
            "type": "Bug fix",
            "title": "AI title",
        }))

        obj._prepare_data()

        # Order matters: title, type, labels, description, pr_files
        assert list(obj.data.keys()) == ["title", "type", "labels", "description", "pr_files"]

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_empty_diagram_key_is_dropped(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = _make_instance(yaml.dump({
            "title": "t",
            "description": "d",
            "changes_diagram": "graph LR\nA --> B",  # no mermaid fence -> sanitized to ''
        }))

        obj._prepare_data()

        assert "changes_diagram" not in obj.data

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_user_description_is_injected_when_enabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(add_original_user_description=True)
        obj = _make_instance(yaml.dump({"title": "t", "description": "d"}))
        obj.user_description = "Original body from user"

        obj._prepare_data()

        assert obj.data["User Description"] == "Original body from user"

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_user_description_is_skipped_when_published_as_comment(self, mock_get_settings):
        mock_get_settings.return_value = _settings(
            add_original_user_description=True, publish_description_as_comment=True
        )
        obj = _make_instance(yaml.dump({"title": "t", "description": "d"}))
        obj.user_description = "Original body from user"

        obj._prepare_data()

        assert "User Description" not in obj.data


# ---------------------------------------------------------------------------
# _prepare_labels
# ---------------------------------------------------------------------------
class TestPrepareLabels:
    @pytest.fixture(autouse=True)
    def configured_labels(self):
        snapshot = snapshot_settings(("config.enable_custom_labels", "custom_labels"))
        get_settings().set("config.enable_custom_labels", True)
        get_settings().set("custom_labels", {label: label for label in ("bug", "perf", "docs", "Refactor")})
        yield
        restore_settings(snapshot)

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_labels_list_is_returned_stripped(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = _make_instance()
        obj.data = {"labels": ["  bug ", "perf"]}
        obj.variables = {}

        assert obj._prepare_labels() == ["bug", "perf"]

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_labels_comma_string_is_split(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = _make_instance()
        obj.data = {"labels": "bug, perf , docs"}
        obj.variables = {}

        assert obj._prepare_labels() == ["bug", "perf", "docs"]

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_falls_back_to_type_only_when_publish_labels_enabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(publish_labels=True)
        obj = _make_instance()
        obj.data = {"type": "Bug fix, Refactor"}
        obj.variables = {}

        assert obj._prepare_labels() == ["Bug fix", "Refactor"]

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_does_not_fall_back_to_type_when_publish_labels_disabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(publish_labels=False)
        obj = _make_instance()
        obj.data = {"type": "Bug fix"}
        obj.variables = {}

        assert obj._prepare_labels() == []

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_labels_minimal_dict_remaps_case(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = _make_instance()
        obj.data = {"labels": ["bug fix", "perf"]}
        obj.variables = {"labels_minimal_to_labels_dict": {"bug fix": "Bug Fix"}}

        assert obj._prepare_labels() == ["Bug Fix", "perf"]


# ---------------------------------------------------------------------------
# _prepare_pr_answer_with_markers
# ---------------------------------------------------------------------------
class TestPrepareAnswerWithMarkers:
    def _obj_with_user_description(self, user_description: str, data: dict) -> PRDescription:
        obj = _make_instance()
        obj.vars = {"title": "Original title"}
        obj.user_description = user_description
        obj.data = data
        obj.git_provider = MagicMock()
        obj.git_provider.get_pr_head_sha.return_value = "deadbeef"
        return obj

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_html_comment_guard_prevents_type_replacement(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        body_in = "<!-- pr_agent:type -->\npr_agent:type stays raw"
        obj = self._obj_with_user_description(body_in, {"title": "AI", "type": "Bug fix"})

        _, body = obj._prepare_pr_answer_with_markers()

        # Guard present -> the plain marker is NOT replaced.
        assert "pr_agent:type stays raw" in body
        assert "Bug fix" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_plain_summary_marker_is_replaced(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj_with_user_description(
            "Intro\npr_agent:summary\nOutro",
            {"title": "AI", "description": "Adds caching layer."},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert "Adds caching layer." in body
        assert "pr_agent:summary" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_summary_marker_is_removed_when_description_disabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(enable_pr_description=False)
        obj = self._obj_with_user_description(
            "Intro\npr_agent:summary\nOutro",
            {"title": "AI", "description": "Adds caching layer."},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert "Adds caching layer." not in body
        assert "pr_agent:summary" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_html_comment_summary_marker_is_removed_when_description_disabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(enable_pr_description=False)
        obj = self._obj_with_user_description(
            "Intro\n<!-- pr_agent:summary -->\nOutro",
            {"title": "AI", "description": "Adds caching layer."},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert "Adds caching layer." not in body
        assert "pr_agent:summary" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_generated_by_header_prefixes_replacements(self, mock_get_settings):
        mock_get_settings.return_value = _settings(include_generated_by_header=True)
        obj = self._obj_with_user_description(
            "pr_agent:type\npr_agent:summary",
            {"title": "AI", "type": "Bug fix", "description": "Fix bug."},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert "### 🤖 Generated by PR Agent at deadbeef" in body
        # Header appears for both replaced markers.
        assert body.count("### 🤖 Generated by PR Agent at deadbeef") == 2

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_generated_header_without_head_sha(self, mock_get_settings):
        mock_get_settings.return_value = _settings(include_generated_by_header=True)
        obj = self._obj_with_user_description(
            "pr_agent:summary", {"title": "AI", "description": "Fix bug."}
        )
        obj.git_provider.get_pr_head_sha.return_value = ""

        _, body = obj._prepare_pr_answer_with_markers()

        assert "### 🤖 Generated by PR Agent\n\n" in body
        assert "Generated by PR Agent at" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_generated_header_uses_configured_bot_display_name(self, mock_get_settings, monkeypatch):
        from pr_agent.config_loader import get_settings as real_get_settings

        monkeypatch.setitem(real_get_settings().config, "bot_display_name", "Acme Bot")
        mock_get_settings.return_value = _settings(include_generated_by_header=True)
        obj = self._obj_with_user_description(
            "pr_agent:summary", {"title": "AI", "description": "Fix bug."}
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert "### 🤖 Generated by Acme Bot at deadbeef" in body
        assert "PR Agent" not in body
        assert "PR-Agent" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_list_type_is_joined_with_comma(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj_with_user_description(
            "pr_agent:type",
            {"title": "AI", "type": ["Bug fix", "Refactor"]},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert "Bug fix, Refactor" in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_diagram_marker_replaces_both_plain_and_html_comment(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        diagram = "\n```mermaid\ngraph LR\nA --> B\n```"
        obj = self._obj_with_user_description(
            "First: pr_agent:diagram\nSecond: <!-- pr_agent:diagram -->",
            {"title": "AI", "changes_diagram": diagram},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        # Both forms are substituted with the diagram.
        assert body.count("```mermaid") == 2
        assert "<!-- pr_agent:diagram -->" not in body
        assert "pr_agent:diagram" not in body.replace("```mermaid", "")

    @pytest.mark.parametrize("marker", ["pr_agent:diagram", "<!-- pr_agent:diagram -->"])
    @pytest.mark.parametrize("label", [r"C:\Users\demo", r"\d+", r"literal\ntext"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_diagram_marker_preserves_backslashes(self, mock_get_settings, label, marker):
        mock_get_settings.return_value = _settings()
        diagram = sanitize_diagram(f'```mermaid\nflowchart LR\nA["{label}"] --> B\n```')
        obj = self._obj_with_user_description(
            f"Before\n{marker}\nAfter",
            {"title": "AI", "changes_diagram": diagram},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert body == f"Before\n{diagram}\nAfter"

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_empty_diagram_leaves_marker_unchanged(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        original_body = "Before\npr_agent:diagram\nAfter"
        obj = self._obj_with_user_description(
            original_body,
            {"title": "AI", "changes_diagram": ""},
        )

        _, body = obj._prepare_pr_answer_with_markers()

        assert body == original_body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_title_falls_back_when_generate_ai_title_disabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(generate_ai_title=False)
        obj = self._obj_with_user_description(
            "pr_agent:summary",
            {"title": "AI Title", "description": "x"},
        )

        title, _ = obj._prepare_pr_answer_with_markers()

        assert title == "Original title"


# ---------------------------------------------------------------------------
# _prepare_pr_answer (non-marker rendering path)
# ---------------------------------------------------------------------------
class TestPrepareAnswer:
    def _obj(self, data: dict, *, gfm: bool = True) -> PRDescription:
        obj = _make_instance()
        obj.vars = {"title": "Original title"}
        obj.data = data
        obj.file_label_dict = {}
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.side_effect = lambda cap: {
            "gfm_markdown": gfm,
            "get_labels": False,
        }.get(cap, False)
        obj.git_provider.get_diff_files.return_value = []
        obj.git_provider.get_line_link.return_value = ""
        return obj

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_labels_removed_when_provider_supports_get_labels(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj({"title": "t", "labels": ["bug"], "description": "d"})
        obj.git_provider.is_supported.side_effect = lambda cap: cap in {"gfm_markdown", "get_labels"}

        _, body, _ = obj._prepare_pr_answer()

        # The Labels section is suppressed for providers with native label support.
        assert "Labels" not in body
        assert "bug" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_type_section_removed_when_disabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(enable_pr_type=False)
        obj = self._obj({"title": "t", "type": "Bug fix", "description": "d"})

        _, body, _ = obj._prepare_pr_answer()

        assert "PR Type" not in body
        assert "Bug fix" not in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_description_section_removed_when_disabled(self, mock_get_settings):
        mock_get_settings.return_value = _settings(enable_pr_description=False)
        obj = self._obj({"title": "t", "type": "Bug fix", "description": "AI summary"})

        _, body, _ = obj._prepare_pr_answer()

        assert "AI summary" not in body
        # The other sections are untouched.
        assert "Bug fix" in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_diagram_and_walkthrough_survive_a_disabled_description(self, mock_get_settings):
        """#2516: the point of the flag is to keep the diagram and the file walkthrough."""
        mock_get_settings.return_value = _settings(enable_pr_description=False, enable_pr_type=False)
        diagram = "\n```mermaid\ngraph LR\nA --> B\n```"
        obj = self._obj({
            "title": "t",
            "description": "AI summary",
            "changes_diagram": diagram,
            "pr_files": [{"filename": "app.py", "changes_title": "c", "label": "enhancement"}],
        })

        _, body, walkthrough = obj._prepare_pr_answer()

        assert "AI summary" not in body
        assert f"### {PRDescriptionHeader.DIAGRAM_WALKTHROUGH.value}" in body
        assert "```mermaid" in body
        assert PRDescriptionHeader.FILE_WALKTHROUGH.value in walkthrough
        # No section separator is left dangling once the description is gone.
        assert not body.rstrip().endswith("___")

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_description_kept_by_default(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj({"title": "t", "description": "AI summary"})

        _, body, _ = obj._prepare_pr_answer()

        assert "AI summary" in body

    @pytest.mark.parametrize(
        ("description_fields", "expected_description"),
        [
            ({}, None),
            ({"description": None}, ""),
            ({"description": ""}, ""),
            ({"description": "Intro\n- one\n- two"}, "Intro\n\n- one\n\n- two"),
        ],
        ids=["missing", "null", "empty", "bullets"],
    )
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_optional_description_preserves_other_sections(
        self, mock_get_settings, description_fields, expected_description,
    ):
        mock_get_settings.return_value = _settings(add_original_user_description=True)
        obj = self._obj({})
        obj.prediction = yaml.safe_dump({"title": "AI title", "type": ["Bug fix"], **description_fields})
        obj.user_description = "User notes\n- preserve original spacing"

        obj._prepare_data()
        assert obj._validate_description_schema(obj.data)
        title, body, walkthrough = obj._prepare_pr_answer()

        assert title == "AI title"
        assert f"### **User description**\n{obj.user_description}\n" in body
        assert "### **PR Type**\nBug fix\n" in body
        assert walkthrough == ""
        if expected_description is None:
            assert "### **Description**" not in body
        else:
            assert body.endswith(f"### **Description**\n{expected_description}\n")

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_description_list_value_is_joined_and_bullets_spaced(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj({
            "title": "t",
            "description": "Intro\n- one\n- two",
        })

        _, body, _ = obj._prepare_pr_answer()

        # Bullet readability: single newline before "-" becomes double newline.
        assert "Intro\n\n- one\n\n- two" in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_diagram_section_uses_header_enum(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        diagram = "\n```mermaid\ngraph LR\nA --> B\n```"
        obj = self._obj({"title": "t", "description": "d", "changes_diagram": diagram})

        _, body, _ = obj._prepare_pr_answer()

        assert f"### {PRDescriptionHeader.DIAGRAM_WALKTHROUGH.value}" in body
        assert "```mermaid" in body

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_title_uses_vars_title_when_data_has_no_title(self, mock_get_settings):
        mock_get_settings.return_value = _settings(generate_ai_title=False)
        obj = self._obj({"description": "d"})

        title, _, _ = obj._prepare_pr_answer()

        assert title == "Original title"


# ---------------------------------------------------------------------------
# process_pr_files_prediction (gfm vs non-gfm)
# ---------------------------------------------------------------------------
class TestProcessPRFilesPrediction:
    def _obj(self, *, gfm: bool, diff_files=None) -> PRDescription:
        obj = _make_instance()
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.side_effect = lambda cap: cap == "gfm_markdown" and gfm
        obj.git_provider.get_diff_files.return_value = diff_files or []
        obj.git_provider.get_line_link.return_value = "https://example/blob/main/src/app.py#L1"
        return obj

    @pytest.mark.parametrize("description", ["", "Adds a bounded cache."])
    @pytest.mark.parametrize("title", ["Add cache", " ".join(f"word{i}" for i in range(20))])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_short_title_uses_phrasing_content(self, mock_get_settings, description, title):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = self._obj(gfm=True)

        body = obj.process_pr_files_prediction("", {"backend": [("src/app.py", title, description)]})

        assert "<dd>" not in body
        title_match = re.search(r"<strong>app\.py</strong><br><span>(.*?)</span>", body, re.DOTALL)
        assert title_match is not None
        title_html = title_match.group(1)
        assert re.sub(r"<[^>]+>|&nbsp;", "", title_html).strip() == title
        if len(title) > 70:
            assert "</code><br><code>" in title_html
        if description:
            assert body[title_match.end():].startswith("</summary>")
        else:
            assert body[title_match.end():].startswith("</td>")

    @pytest.mark.parametrize("collapsible", [True, False, "adaptive"])
    @pytest.mark.parametrize("groups", [{}, {"backend": [("app.py", "Update app", "Summary")],
                                          "documentation": [("README.md", "Update docs", "Summary")]}])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_walkthrough_table_closes_without_extra_row(self, mock_get_settings, collapsible, groups):
        mock_get_settings.return_value = _settings(collapsible_file_list=collapsible)
        obj = self._obj(gfm=True)

        body = obj.process_pr_files_prediction("", groups)

        assert body.endswith("</tbody></table>")
        assert body.count("<tr>") == body.count("</tr>")

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_non_gfm_provider_skips_table_rendering(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj(gfm=False)
        value = {"backend": [("src/app.py", "Add cache", "Adds a bounded cache.")]}

        body = obj.process_pr_files_prediction("PRE", value)

        assert body == "PRE"
        obj.git_provider.get_diff_files.assert_not_called()

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_gfm_provider_reuses_diff_files_across_semantic_groups(self, mock_get_settings):
        mock_get_settings.return_value = _settings()
        obj = self._obj(gfm=True, diff_files=[
            FilePatchInfo("", "", "", "README.md", num_plus_lines=1, num_minus_lines=0),
            FilePatchInfo("", "", "", "src/app.py", num_plus_lines=5, num_minus_lines=2),
        ])
        value = {
            "backend": [("src/app.py", "Add cache", "Adds a bounded cache.")],
            "documentation": [("README.md", "Document cache", "Explains cache behavior.")],
        }

        body = obj.process_pr_files_prediction("", value)

        assert body.startswith("<table>")
        assert body.rstrip().endswith("</table>")
        assert "<strong>Backend</strong>" in body
        assert "<strong>app.py</strong>" in body
        app_body, readme_body = body.split("<strong>README.md</strong>", 1)
        assert "+5/-2" in app_body
        assert "+1/-0" in readme_body
        obj.git_provider.get_diff_files.assert_called_once_with()

    @pytest.mark.parametrize("value", [{}, {"backend": []}])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_empty_file_groups_do_not_fetch_diffs(self, mock_get_settings, value):
        mock_get_settings.return_value = _settings()
        obj = self._obj(gfm=True)

        body = obj.process_pr_files_prediction("", value)

        assert body.startswith("<table>")
        assert body.rstrip().endswith("</table>")
        obj.git_provider.get_diff_files.assert_not_called()

    @pytest.mark.parametrize(
        ("plus", "minus", "expected_stats"), [(5, 2, "+5/-2"), (0, 0, "[link]"), (10**12, 0, "[link]")],
    )
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_normalized_match_and_missing_file_stats(self, mock_get_settings, plus, minus, expected_stats):
        mock_get_settings.return_value = _settings()
        obj = self._obj(gfm=True, diff_files=[
            FilePatchInfo("", "", "", "/SRC/APP.py/", num_plus_lines=plus, num_minus_lines=minus),
        ])
        value = {"backend": [("src/App.py", "", ""), ("missing.py", "", "")]}

        body = obj.process_pr_files_prediction("", value)

        app_body, missing_body = body.split("<strong>missing.py</strong>", 1)
        assert expected_stats in app_body
        assert '<a href=""></a>' in missing_body
        obj.git_provider.get_diff_files.assert_called_once_with()

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_exact_diff_path_wins_over_case_insensitive_collision(self, mock_get_settings):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = self._obj(gfm=True, diff_files=[
            FilePatchInfo("", "", "", "src/app.py", num_plus_lines=1, num_minus_lines=0),
            FilePatchInfo("", "", "", "src/App.py", num_plus_lines=7, num_minus_lines=3),
        ])

        body = obj.process_pr_files_prediction("", {
            "backend": [("src/App.py", "Update", "- Details")],
        })

        assert "+7/-3" in body
        assert "+1/-0" not in body
        obj.git_provider.get_line_link.assert_called_once_with("src/App.py", relevant_line_start=-1)

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_adaptive_collapsible_triggers_above_threshold(self, mock_get_settings):
        mock_get_settings.return_value = _settings(collapsible_file_list="adaptive")
        obj = self._obj(gfm=True)
        obj.COLLAPSIBLE_FILE_LIST_THRESHOLD = 1  # force collapsible behavior with 2 files
        value = {
            "backend": [
                ("a.py", "t1", "s1"),
                ("b.py", "t2", "s2"),
            ]
        }

        body = obj.process_pr_files_prediction("", value)

        assert "<details><summary>2 files</summary>" in body
        obj.git_provider.get_diff_files.assert_called_once_with()

    def test_rendered_href_preserves_reserved_filename_from_gitlab_provider(self):
        filename = "src/a#b?c&d space-☃.py"
        provider = GitLabProvider.__new__(GitLabProvider)
        provider.gl = SimpleNamespace(url="https://gitlab.example")
        provider.id_project = "owner/repo"
        provider.mr = SimpleNamespace(
            web_url="https://gitlab.example/owner/repo/-/merge_requests/7",
            source_branch="feature/test",
        )
        link = provider.get_line_link(filename, -1)
        obj = _make_instance()

        row = obj.add_file_data("", "+1/-0", "", filename, "<strong>a.py</strong>", link, "")

        rendered_link = re.search(r'href="([^"]+)"', row).group(1)
        assert html.unescape(rendered_link) == link
        assert unquote(urlsplit(html.unescape(rendered_link)).path).endswith(f"/{filename}")

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_normalized_diff_match_uses_real_path_for_gitlab_link(self, mock_get_settings):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        provider = GitLabProvider.__new__(GitLabProvider)
        provider.gl = SimpleNamespace(url="https://gitlab.example")
        provider.id_project = "owner/repo"
        provider.mr = SimpleNamespace(
            web_url="https://gitlab.example/owner/repo/-/merge_requests/7",
            source_branch="feature/test",
        )
        real_filename = "src/a#b&c.py"
        predicted_filename = f"/{real_filename}/"
        obj = self._obj(gfm=True, diff_files=[
            FilePatchInfo("", "", "", real_filename, num_plus_lines=2, num_minus_lines=1),
        ])
        obj.git_provider.get_line_link.side_effect = provider.get_line_link

        body = obj.process_pr_files_prediction("", {
            "backend": [(predicted_filename, "Update", "- Details")],
        })

        link = html.unescape(re.search(r'href="([^"]+)"', body).group(1))
        assert link == provider.get_line_link(real_filename, -1)
        assert "/src/a%23b%26c.py?" in link
        assert "+2/-1" in body
        obj.git_provider.get_line_link.assert_called_once_with(real_filename, relevant_line_start=-1)

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_normalized_diff_match_uses_real_path_for_github_anchor(self, mock_get_settings):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        provider = GithubProvider.__new__(GithubProvider)
        provider.base_url_html = "https://github.com"
        provider.repo = "owner/repo"
        provider.pr_num = 7
        real_filename = "src/App.py"
        obj = self._obj(gfm=True, diff_files=[FilePatchInfo("", "", "", real_filename)])
        obj.git_provider.get_line_link.side_effect = provider.get_line_link

        body = obj.process_pr_files_prediction("", {
            "backend": [("/src/app.py/", "Update", "- Details")],
        })

        link = html.unescape(re.search(r'href="([^"]+)"', body).group(1))
        assert link == provider.get_line_link(real_filename, -1)
        obj.git_provider.get_line_link.assert_called_once_with(real_filename, relevant_line_start=-1)


# ---------------------------------------------------------------------------
# Round-trip: process_description recovers structured files from rendering
# ---------------------------------------------------------------------------
class TestRoundTripWithProcessDescription:
    @pytest.mark.parametrize("variant", ["src/a.py ", " src/a.py"])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("mode", ["current", "legacy", "missing"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_metadata_preserves_exact_filename_identity(self, mock_get_settings, variant, reverse, mode):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        names = ["src/a.py", variant]
        if reverse:
            names.reverse()
        diff_files = [FilePatchInfo("", "", "", name) for name in names]
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = diff_files
        obj.git_provider.get_line_link.return_value = "https://example.test/file"
        obj.git_provider.get_verdict_diff_files.return_value = [SimpleNamespace(filename=name) for name in names]
        rows = [(name, title, "- Details") for name, title in [
            ("src/a.py", "Plain file"), (variant, "Whitespace file")
        ] if mode == "current" or name == variant]
        if reverse:
            rows.reverse()
        table = obj.process_pr_files_prediction("", {"backend": rows})
        if mode == "legacy":
            table = table.replace("<!-- pr-agent:file-walkthrough-escaped -->\n", "")
        description = (
            f"<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>"
            f"{table}</details>"
        )

        _, metadata = process_description(description)
        add_ai_metadata_to_diff_files(obj.git_provider, metadata)

        by_name = {file.filename: file.ai_file_summary for file in diff_files}
        if mode == "legacy":
            assert len(metadata) == 1
            assert metadata[0]["full_file_name"] == "src/a.py"
            assert metadata[0]["_legacy_filename"] is True
            assert all(value is None for value in by_name.values())
        else:
            assert by_name[variant]["short_summary"] == "Whitespace file"
            if mode == "current":
                assert by_name["src/a.py"]["short_summary"] == "Plain file"
            else:
                assert by_name["src/a.py"] is None

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("mode", [
        "legacy-only", "mixed", "duplicate-current", "duplicate-current-with-legacy", "duplicate-legacy", "mismatch",
    ])
    def test_metadata_rejects_ambiguous_or_unmatched_rows(self, reverse, mode):
        current = {"full_file_name": "src/a.py", "long_summary": "Current"}
        legacy = {"full_file_name": "src/a.py", "long_summary": "Legacy", "_legacy_filename": True}
        rows, expected = {
            "legacy-only": ([legacy], legacy),
            "mixed": ([legacy, current], current),
            "duplicate-current": ([current, {**current, "long_summary": "Other"}], None),
            "duplicate-current-with-legacy": ([current, {**current, "long_summary": "Other"}, legacy], None),
            "duplicate-legacy": ([legacy, {**legacy, "long_summary": "Other"}], None),
            "mismatch": ([{**current, "full_file_name": "src/a.py "}], None),
        }[mode]
        if reverse:
            rows.reverse()
        actual = FilePatchInfo("", "", "", "src/a.py")
        provider = MagicMock()
        provider.get_diff_files.return_value = [actual]
        provider.get_verdict_diff_files.return_value = [SimpleNamespace(filename=actual.filename)]

        add_ai_metadata_to_diff_files(provider, rows)

        assert actual.ai_file_summary is expected

    @pytest.mark.parametrize("case", ["duplicate", "unverified", "missing", "empty"])
    @patch("pr_agent.algo.pr_processing.get_logger")
    def test_rejected_metadata_clears_cached_summary(self, mock_logger, case):
        actual = FilePatchInfo("", "", "", "src/a.py")
        provider = MagicMock()
        provider.get_diff_files.return_value = [actual]
        provider.get_verdict_diff_files.return_value = None
        current = {"full_file_name": actual.filename, "long_summary": "Current"}
        add_ai_metadata_to_diff_files(provider, [current])
        assert actual.ai_file_summary is current

        rows = {
            "duplicate": [current, {**current, "long_summary": "Other"}],
            "unverified": [{**current, "_legacy_filename": True}],
            "missing": [{**current, "full_file_name": "src/b.py"}],
            "empty": [],
        }[case]

        add_ai_metadata_to_diff_files(provider, rows)

        assert actual.ai_file_summary is None
        mock_logger.return_value.error.assert_not_called()
        if rows:
            mock_logger.return_value.info.assert_called_once_with(
                "No unambiguous AI metadata matched the current diff."
            )

    @pytest.mark.parametrize("shape", ["github", "gitlab"])
    @pytest.mark.parametrize("case", ["unique", "collision", "rename", "missing-origin"])
    def test_legacy_metadata_checks_complete_diff_inventory(self, shape, case):
        actual = FilePatchInfo("", "", "", "src/a.py")

        def entry(path, previous=None, renamed=False):
            if shape == "github":
                return SimpleNamespace(filename=path, previous_filename=previous,
                                       status="renamed" if renamed else "modified")
            return {"new_path": path, "old_path": previous, "renamed_file": renamed}

        entries = [entry(actual.filename, actual.filename)]
        if case == "collision":
            entries.append(entry("src/a.py ", "src/a.py "))
        elif case == "rename":
            entries.append(entry("src/b.py", "src/a.py ", renamed=True))
        elif case == "missing-origin":
            entries.append(entry("src/b.py", renamed=True))

        provider = MagicMock()
        provider.get_diff_files.return_value = [actual]
        provider.get_verdict_diff_files.return_value = entries
        legacy = {"full_file_name": actual.filename, "_legacy_filename": True, "long_summary": "Legacy"}

        add_ai_metadata_to_diff_files(provider, [legacy])

        assert actual.ai_file_summary is (legacy if case == "unique" else None)
        provider.get_verdict_diff_files.assert_called_once_with()
        provider.get_pr_file_paths.assert_not_called()

    def test_legacy_collision_does_not_reject_unrelated_summary(self):
        paths = ["src/a.py", "src/a.py ", "src/b.py"]
        files = [FilePatchInfo("", "", "", path) for path in paths]
        provider = MagicMock()
        provider.get_diff_files.return_value = files
        provider.get_verdict_diff_files.return_value = [SimpleNamespace(filename=path) for path in paths]
        legacy_a, legacy_b = [
            {"full_file_name": path, "_legacy_filename": True, "long_summary": path}
            for path in ("src/a.py", "src/b.py")
        ]

        add_ai_metadata_to_diff_files(provider, [legacy_a, legacy_b])

        assert [file.ai_file_summary for file in files] == [None, None, legacy_b]

    def test_legacy_metadata_requires_exact_path_in_full_pr_listing(self):
        actual = FilePatchInfo("", "", "", "src/a.py")
        provider = MagicMock()
        provider.get_diff_files.return_value = [actual]
        provider.get_verdict_diff_files.return_value = [SimpleNamespace(filename="src/a.py ")]
        legacy = {"full_file_name": actual.filename, "_legacy_filename": True}

        add_ai_metadata_to_diff_files(provider, [legacy])

        assert actual.ai_file_summary is None

    @pytest.mark.parametrize("inventory", [None, ["src/a.py"], [SimpleNamespace(filename="src/a.py"), {}]])
    def test_unverified_inventory_does_not_block_current_metadata(self, inventory):
        legacy_file = FilePatchInfo("", "", "", "src/a.py")
        current_file = FilePatchInfo("", "", "", "src/b.py")
        provider = MagicMock()
        provider.get_diff_files.return_value = [legacy_file, current_file]
        provider.get_verdict_diff_files.return_value = inventory
        provider.get_pr_file_paths.return_value = [legacy_file.filename, current_file.filename]
        legacy = {"full_file_name": legacy_file.filename, "_legacy_filename": True}
        current = {"full_file_name": current_file.filename, "long_summary": "Current"}

        add_ai_metadata_to_diff_files(provider, [legacy, current])

        assert legacy_file.ai_file_summary is None
        assert current_file.ai_file_summary is current
        provider.get_pr_file_paths.assert_not_called()

    def test_unavailable_full_pr_paths_do_not_block_current_metadata(self):
        legacy_file = FilePatchInfo("", "", "", "src/a.py")
        current_file = FilePatchInfo("", "", "", "src/b.py")
        provider = MagicMock()
        provider.get_diff_files.return_value = [legacy_file, current_file]
        provider.get_verdict_diff_files.side_effect = RuntimeError("Unavailable")
        legacy = {"full_file_name": legacy_file.filename, "_legacy_filename": True}
        current = {"full_file_name": current_file.filename, "long_summary": "Current"}

        add_ai_metadata_to_diff_files(provider, [legacy, current])

        assert legacy_file.ai_file_summary is None
        assert current_file.ai_file_summary is current

        provider.get_verdict_diff_files.reset_mock()
        add_ai_metadata_to_diff_files(provider, [current])
        provider.get_verdict_diff_files.assert_not_called()
        provider.get_pr_file_paths.assert_not_called()

    @pytest.mark.parametrize("predicted", ["/src/app.py/", "src/APP.py"], ids=["slashes", "case"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_normalized_diff_path_readback_attaches_ai_metadata(self, mock_get_settings, predicted):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        actual = FilePatchInfo("", "", "", "src/app.py")
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = [actual]
        obj.git_provider.get_line_link.return_value = "https://example.test/src/app.py"
        table = obj.process_pr_files_prediction("", {"backend": [(predicted, "Update", "- Details")]})
        assert "<strong>app.py</strong>" in table
        description = (
            f"<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>"
            f"{table}</details>"
        )

        _, files = process_description(description)

        assert len(files) == 1
        assert files[0]["full_file_name"] == actual.filename
        add_ai_metadata_to_diff_files(obj.git_provider, files)
        assert actual.ai_file_summary == files[0]

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_ambiguous_normalized_paths_do_not_attach_metadata_to_wrong_file(self, mock_get_settings):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        diff_files = [FilePatchInfo("", "", "", name) for name in ("src/Foo.py", "src/foo.py")]
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = diff_files
        obj.git_provider.get_line_link.return_value = "https://example.test/file"
        table = obj.process_pr_files_prediction("", {"backend": [("src/FOO.py", "Update", "- Details")]})
        description = (
            f"<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>"
            f"{table}</details>"
        )

        _, files = process_description(description)

        assert files[0]["full_file_name"] == "src/FOO.py"
        assert '<a href=""></a>' in table
        assert "+" not in table and "-0" not in table
        obj.git_provider.get_line_link.assert_not_called()
        add_ai_metadata_to_diff_files(obj.git_provider, files)
        assert all(file.ai_file_summary is None for file in diff_files)

    @pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["lf", "crlf"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_escaped_row_with_short_plain_text_list_keeps_path(self, mock_get_settings, line_ending):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        filename = "src/ keep &copy;.py "
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = [FilePatchInfo("", "", "", filename)]
        obj.git_provider.get_line_link.return_value = "https://example.test/file"
        table = obj.process_pr_files_prediction("", {
            "backend": [(filename, "Keep path", "- Details")],
        }).replace("\n", line_ending)
        assert "<li>" not in table
        description = (
            f"<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>"
            f"{table}</details>"
        )

        _, files = process_description(description)

        assert len(files) == 1
        assert files[0]["full_file_name"] == filename
        assert files[0]["short_summary"] == "Keep path"

    @pytest.mark.parametrize(
        ("line_ending", "marker_suffix"),
        [("\n", ""), ("\r\n", ""), ("\r\n", " \t")],
        ids=["lf", "crlf", "crlf-and-marker-whitespace"],
    )
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_escaped_row_readback_keeps_filename_when_list_follows(
        self, mock_get_settings, line_ending, marker_suffix,
    ):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        filename = "src/ preserve &copy;<ul>\npart.py  "
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = [FilePatchInfo("", "", "", filename)]
        obj.git_provider.get_line_link.return_value = "https://example.test/file"
        table = obj.process_pr_files_prediction("", {
            "backend": [(filename, "Keep path", "- " + "A detailed list entry. " * 12)],
        })
        assert "<ul>" in table and "<li>" in table
        table = table.replace("\n", line_ending)
        if marker_suffix:
            marker = "<!-- pr-agent:file-walkthrough-escaped -->"
            table = table.replace(marker + line_ending, marker + marker_suffix + line_ending)
        intro = "Acceptance criteria before unfinished <!-- example"
        description = (
            f"{intro}\n\n<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>"
            f"{table}</details>"
        )

        base, files = process_description(description)

        assert base == intro
        assert len(files) == 1
        assert files[0]["full_file_name"] == filename
        assert files[0]["short_summary"] == "Keep path"

    @pytest.mark.parametrize("title_wrapper", ["<dd>{}</dd>", "<br><span>{}</span>"], ids=["legacy", "phrasing"])
    @pytest.mark.parametrize(
        "file_body,expected_path",
        [
            ("src/</details>\n<ul><li>Detail</li></ul>", "src/</details>"),
            ("\n\nscripts/build-server.sh\n- Build server.\n", ""),
        ],
        ids=["closing-tag-in-path", "blank-line-before-path"],
    )
    def test_readback_preserves_structural_boundaries(self, title_wrapper, file_body, expected_path):
        title = title_wrapper.format("<code>Title</code>")
        description = (
            f"Intro\n<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n"
            f"<table><tr><td><details><summary><strong>file</strong>{title}</summary>"
            f"<hr>{file_body}</details></td></tr></table></details>"
        )

        base, files = process_description(description)

        assert base == "Intro"
        assert len(files) == 1
        assert files[0]["full_file_name"] == expected_path
        assert files[0]["short_summary"] == "Title"

    @pytest.mark.parametrize("title_wrapper", ["<dd>{}</dd>", "<br><span>{}</span>"], ids=["legacy", "phrasing"])
    def test_long_file_summary_readback_stays_fast(self, title_wrapper):
        title = "<code>First change</code>" + "<br><code>More context</code>" * 128
        description = (
            f"Intro\n<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n"
            f"<table><tr><td><details><summary><strong>app.py</strong>{title_wrapper.format(title)}</summary>\n"
            f"<hr>\nsrc/app.py{' ' * 32768}\n\nDetails</details></td></tr></table></details>"
        )

        started = perf_counter()
        base, files = process_description(description)
        elapsed = perf_counter() - started

        assert base == "Intro"
        assert files == [{
            "short_file_name": "app.py", "full_file_name": "src/app.py",
            "short_summary": "First change", "long_summary": "* Details",
            "_legacy_filename": True,
        }]
        assert elapsed < 1.0, f"Walkthrough readback took {elapsed:.2f}s"

    @pytest.mark.parametrize("title_wrapper", ["<dd>{}</dd>", "<br><span>{}</span>"], ids=["legacy", "phrasing"])
    @pytest.mark.parametrize(
        ("file_body", "expected_long_summary"),
        [
            ("src/a&amp;b.py\n<ul><li>Details</li></ul>", "* Details"),
            ("src/a&amp;b.py\n\nDetails", "* Details"),
            ("src/a&amp;b.py\n- Details", "* Details"),
            ("src/a&amp;b.py\r\n\r\n- Details", "*  Details"),
        ],
        ids=["list", "paragraph", "hyphen", "legacy-crlf"],
    )
    def test_readback_accepts_legacy_and_phrasing_titles(self, title_wrapper, file_body, expected_long_summary):
        title_html = title_wrapper.format("<code>Keep &amp; names</code>")
        description = (
            f"Intro\n<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n"
            f"<table><tr><td><details><summary><strong>a&amp;b.py</strong>{title_html}</summary>\n"
            f"<hr>\n{file_body}</details></td></tr></table></details>"
        )

        base, files = process_description(description)

        assert base == "Intro"
        assert files == [{
            "short_file_name": "a&amp;b.py",
            "full_file_name": "src/a&amp;b.py",
            "short_summary": "Keep &amp; names",
            "long_summary": expected_long_summary,
            "_legacy_filename": True,
        }]

    @pytest.mark.parametrize("collapsible", [False, True], ids=["flat", "collapsible"])
    @pytest.mark.parametrize("filename", [
        'src/it\'s a "file"&copy;<tag>.py ',
        'src/keep<ul>',
        'src/embedded\n\nline.py',
        'src/a•b.py',
    ], ids=["quotes-and-entities", "literal-ul-suffix", "embedded-newlines", "literal-bullet"])
    @pytest.mark.parametrize("title", [
        'Fix "quoted" <table> &copy;',
        "Fix " + "a & b " * 9,
    ], ids=["quoted-markup", "entity-heavy-no-wrap"])
    @pytest.mark.parametrize("detail", [
        "- Updates the file",
        "- " + "A normal detailed summary of the change. " * 4,
    ], ids=["short-summary", "wrapped-markdown-list"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_escaped_walkthrough_preserves_file_identity(
        self, mock_get_settings, detail, title, filename, collapsible,
    ):
        mock_get_settings.return_value = _settings(collapsible_file_list=collapsible)
        obj = _make_instance()
        label = "back&<end>"
        link = 'https://example.test/view?file=a&title="quoted"'
        diff = FilePatchInfo("", "", "", filename, num_plus_lines=2, num_minus_lines=1)
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.side_effect = lambda cap: cap == "gfm_markdown"
        obj.git_provider.get_diff_files.return_value = [diff]
        obj.git_provider.get_line_link.return_value = link

        table = obj.process_pr_files_prediction("", {
            label: [(filename, title, detail)],
        })

        assert "<strong>Back&amp;&lt;end&gt;</strong>" in table
        assert html.escape(filename.split("/")[-1]).replace("•", "&#8226;").replace("\n", "&#10;") in table
        assert f"<code>{html.escape(title)}</code>" in table
        assert f'href="{html.escape(link, quote=True)}"' in table
        assert "<!-- pr-agent:file-walkthrough-escaped -->" in table
        obj.git_provider.get_line_link.assert_called_once_with(filename, relevant_line_start=-1)

        description = (
            f"<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n\n"
            f"{table}\n\n</details>"
        )
        _, files = process_description(description)
        assert len(files) == 1
        assert files[0]["full_file_name"] == filename
        assert files[0]["short_file_name"] == filename.split("/")[-1]
        assert files[0]["short_summary"] == title

    @patch("pr_agent.commands.pr_description.get_settings")
    def test_legacy_entities_stay_literal_beside_new_escaped_files(self, mock_get_settings):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = [FilePatchInfo("", "", "", "src/a&b.py")]
        obj.git_provider.get_line_link.return_value = "https://example.test/file"
        current = obj.process_pr_files_prediction("", {
            "backend": [("src/a&b.py", "Keep & names", "- Summary")],
        })
        legacy = (
            "<table><tr><td><details><summary><strong>report&copy;.py</strong>"
            "<br><span><code>Legacy &copy;</code></span></summary><hr>\n"
            "src/report&copy;.py\n\n- Original</details></td></tr></table>"
        )
        description = (
            f"<details><summary><h3>{PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n\n"
            f"{legacy}{current}\n\n</details>"
        )
        _, files = process_description(description)
        assert [(f["full_file_name"], f["short_summary"]) for f in files] == [
            ("src/report&copy;.py", "Legacy &copy;"),
            ("src/a&b.py", "Keep & names"),
        ]

    @pytest.mark.parametrize("suffix", ["\n", "\n\n", "\n\n\n"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_yaml_block_newlines_are_removed_only_for_known_paths(self, mock_get_settings, suffix):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = [FilePatchInfo("", "", "", "src/app.py")]
        obj.git_provider.get_line_link.return_value = "https://example.test/app.py"
        table = obj.process_pr_files_prediction("", {
            "backend": [("src/app.py" + suffix, "Update", "Details.")],
        })
        assert "src/app.py\n\nDetails." in table
        obj.git_provider.get_line_link.assert_called_once_with("src/app.py", relevant_line_start=-1)

    @pytest.mark.parametrize("intro", [
        "Some intro text.",
        "Require displaying the label File Walkthrough in the UI.\n\n"
        + "<details><summary>Acceptance criteria</summary>\n\n"
        + "Reject invoices without manager approval.\n\n</details>",
        '<table><thead><tr><th></th><th align="left">Relevant files</th></tr></thead><tbody>'
        + "</tbody></table>\n\nAcceptance: keep this user-authored table.",
        "An unmatched ` must not hide the generated walkthrough.",
    ], ids=["plain", "earlier-details", "earlier-table", "unmatched-backtick"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_walkthrough_table_round_trips_through_process_description(self, mock_get_settings, intro):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        diff = FilePatchInfo("", "", "", "src/app.py")
        diff.num_plus_lines = 3
        diff.num_minus_lines = 1
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.side_effect = lambda cap: cap == "gfm_markdown"
        obj.git_provider.get_diff_files.return_value = [diff]
        obj.git_provider.get_line_link.return_value = "https://example/blob/main/src/app.py#L1"

        value = {"backend": [("src/app.py", "Add cache", "Adds a bounded cache.")]}
        table = obj.process_pr_files_prediction("", value)

        full_description = (
            f"{intro}\n\n___\n\n"
            f"<details> <summary><h3> {PRDescriptionHeader.FILE_WALKTHROUGH.value}</h3></summary>\n\n"
            f"{table}\n\n</details>\n\n___\n\nFooter"
        )

        base, files = process_description(full_description)

        assert base == f"{intro}\n\n___"
        # At least one structured file entry was recovered.
        assert files, "expected process_description to recover at least one file entry"
        recovered = files[0]
        assert recovered["short_file_name"] == "app.py"
        assert recovered["full_file_name"] == "src/app.py"
        assert "Add cache" in recovered["short_summary"]

    @pytest.mark.parametrize("collapsible", [False, True], ids=["flat", "collapsible"])
    @pytest.mark.parametrize("summary", ["Require manager approval.", ""], ids=["full", "title-only"])
    @pytest.mark.parametrize("separator", ["\n\n", ": ", "\n\n- Details\n\n    "],
                             ids=["block", "inline", "nested-marker"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_marker_walkthrough_preserves_text_before_the_table(
        self, mock_get_settings, summary, separator, collapsible,
    ):
        mock_get_settings.return_value = _settings(collapsible_file_list=collapsible)
        obj = _make_instance()
        obj.vars = {"title": "Approval", "include_file_summary_changes": bool(summary)}
        intro = (
            "Require displaying the label File Walkthrough in the UI.\n\n"
            '<table><thead><tr><th></th><th align="left">Relevant files</th></tr></thead><tbody>'
            "</tbody></table>\n\n"
            "Acceptance criteria: reject invoices without manager approval.\n\n"
            f"## File Walkthrough{separator}"
        )
        obj.data = {"pr_files": [{
            "filename": "src/app.py", "label": "backend", "changes_title": "Require approval",
            "changes_summary": summary,
        }]}
        obj.file_label_dict = obj._prepare_file_labels()
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = []
        obj.git_provider.get_line_link.return_value = "https://example/blob/main/src/app.py#L1"
        intro = obj.process_pr_files_prediction("", obj.file_label_dict) + "\n\n" + intro
        obj.user_description = intro + "pr_agent:walkthrough"

        _, description = obj._prepare_pr_answer_with_markers()
        base, files = process_description(description)

        assert base == intro.strip()
        assert files == ([{
            "short_file_name": "app.py", "full_file_name": "src/app.py",
            "short_summary": "Require approval", "long_summary": "* Require manager approval.",
        }] if summary else [])

    @pytest.mark.parametrize("quoted", [
        "```html\n{}\n```",
        "~~~html\n{}\n~~~",
        "- Example:\n\n    ```html\n    {}\n    ```",
        "- Example:\r\n\r\n    ```html\r\n    {}\r\n    ```",
        "- Example:\n\n\t```html\n\t{}\n\t```",
        "- ```html\n  {}\n  ```",
        "> {}",
        "> ```html\n> {}\n> ```",
        "<!--\n{}\n-->",
        "> ```html\n> {}\n```\nAnother fenced example\n```",
        "Use `{}` as an example.",
        "Use ``literal ` {}`` as an example.",
        "An unmatched ` before ``{}`` is literal.",
    ], ids=["backticks", "tildes", "list-fence", "crlf-list-fence", "tab-list-fence", "list-inline-fence", "blockquote",
            "quoted-fence", "html-comment", "separate-fence-after-quote", "inline", "double-inline",
            "unmatched-inline"])
    def test_walkthrough_examples_are_not_description_boundaries(self, quoted):
        walkthrough = (
            "<details><summary><h3>File Walkthrough</h3></summary>"
            '<table><thead><tr><th></th><th align="left">Relevant files</th></tr></thead><tbody>'
            "</tbody></table></details>"
        )
        description = "Keep this example.\n\n" + quoted.format(walkthrough) + "\n\nKeep the acceptance criteria."

        assert process_description(description) == (description, [])

        assert process_description(description + "\n\n" + walkthrough) == (description, [])

    @pytest.mark.parametrize("intro", [
        "Intro",
        "Intro with a literal `<!--` example.",
        "Intro with an HTML example:\n\n```html\n<!--\n```",
        "> <!-- comment opener in a quote\n\nIntro",
    ], ids=["plain", "inline-code", "fenced-code", "blockquote"])
    def test_commented_walkthrough_with_escaped_file_marker_is_preserved(self, intro):
        walkthrough = (
            '<details><summary><h3>File Walkthrough</h3></summary>\n'
            '<table><tr><td><details><summary><strong>app.py</strong>'
            '<dd><code>Keep approval</code></dd></summary><hr>\n'
            '<!-- pr-agent:file-walkthrough-escaped -->\n'
            'src/app.py\n\n- Require manager approval</details></td></tr></table></details>'
        )
        description = f'{intro}\n\n<!--\n{walkthrough}\n-->\n\nAcceptance: keep this note.'

        assert process_description(description) == (description, [])
        generated = walkthrough.replace('app.py', 'real.py')
        base, files = process_description(description + '\n\n' + generated)
        assert base == description
        assert len(files) == 1
        assert files[0]['full_file_name'] == 'src/real.py'

    @pytest.mark.parametrize("summary", ["Require manager approval.", ""], ids=["full", "title-only"])
    @patch("pr_agent.commands.pr_description.get_settings")
    def test_marker_table_without_walkthrough_heading_preserves_author_text(self, mock_get_settings, summary):
        mock_get_settings.return_value = _settings(collapsible_file_list=False)
        obj = _make_instance()
        obj.git_provider = MagicMock()
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.get_diff_files.return_value = []
        obj.git_provider.get_line_link.return_value = "https://example.test/file"
        table = obj.process_pr_files_prediction("", {"backend": [("src/app.py", "Require approval", summary)]})
        description = "Intro\n\n" + table + "\n\nAcceptance: keep the authored text."

        base, files = process_description(description)

        assert base == description
        assert files == []

    def test_many_single_line_comments_do_not_hide_generated_walkthrough(self):
        intro = "Intro " + "<!-- example -->" * 32768
        walkthrough = "<details><summary><h3>File Walkthrough</h3></summary>Generated</details>"

        assert process_description(intro + walkthrough) == (intro.strip(), [])

    def test_fenced_nested_marker_inside_author_comment_preserves_description(self):
        description = (
            "Intro\n\n<!--\n```html\n<!-- pr-agent:file-walkthrough-escaped -->\n```\n"
            "<details><summary><h3>File Walkthrough</h3></summary>Example</details>\n"
            "-->\n\nAcceptance: keep the authored text."
        )

        assert process_description(description) == (description, [])

    @pytest.mark.parametrize("intro", [
        "Intro\n\n```html\n<p>Example</p>\n\nAcceptance: manager approval.\n\n",
        "Intro\n\n~~~html\n<p>Example</p>\n\nAcceptance: manager approval.\n\n",
        "- Example:\n\n    ```html\n    <p>Example</p>\n\nAcceptance: manager approval.\n\n",
        "- ```html\n  <p>Example</p>\n\nAcceptance: manager approval.\n\n",
    ], ids=["top-level-backticks", "top-level-tildes", "nested-list-fence", "list-marker-fence"])
    def test_unclosed_fence_does_not_hide_generated_walkthrough(self, intro):
        walkthrough = (
            "<details><summary><h3>File Walkthrough</h3></summary>\n"
            "<table><tr><td><details><summary><strong>app.py</strong>"
            "<dd><code>Keep approval</code></dd></summary>\n"
            "<hr>\nsrc/app.py\n- Require manager approval"
            "</details></td></tr></table></details>"
        )

        base, files = process_description(intro + walkthrough)

        assert base == intro.strip()
        assert len(files) == 1
        assert files[0]["full_file_name"] == "src/app.py"
        assert files[0]["short_summary"] == "Keep approval"

    def test_process_description_returns_empty_on_empty_input(self):
        assert process_description("") == ("", [])

    @pytest.mark.parametrize("text", [
        "Just a description without any walkthrough section.",
        "Require displaying the label File Walkthrough in the UI.\n\nAcceptance: require manager approval.",
        "File Walkthrough is the label required in the UI.",
        "The required label is File Walkthrough",
        "## File Walkthrough\n\nAcceptance: require manager approval.",
        "```\nFile Walkthrough\n```\n\nAcceptance: require manager approval.",
        "> File Walkthrough\n\nAcceptance: require manager approval.",
        "<details-foo><summary><h3>File Walkthrough</h3></summary>\n"
        + "Acceptance: keep this custom element.\n</details-foo>",
        "Show File Walkthrough in the UI. File Walkthrough must remain visible.",
        "File Walkthrough example:\n"
        + '<table><thead><tr><th></th><th align="left">Relevant files</th></tr></thead><tbody>'
        + "</tbody></table>\n\nAcceptance: require manager approval.",
        'Example:\n\n    <table><thead><tr><th></th><th align="left">Relevant files</th></tr></thead><tbody>'
        + "<tr><td><strong>Documentation</strong></td></tr></tbody></table>\n\n"
        + "Acceptance: require manager approval.",
        'Need the label File Walkthrough.\n\n'
        + '<table><thead><tr><th></th><th align="left">Relevant files</th></tr></thead><tbody>'
        + '<tr><td><strong>Documentation</strong></td><td>Release notes</td></tr></tbody></table>\n\n'
        + 'Acceptance: require manager approval.',
    ])
    def test_process_description_without_walkthrough_returns_full_text(self, text):
        base, files = process_description(text)
        assert base == text
        assert files == []


# ---------------------------------------------------------------------------
# _prepare_file_labels edge cases not covered elsewhere
# ---------------------------------------------------------------------------
class TestPrepareFileLabelsEdgeCases:
    def test_returns_empty_when_data_missing_pr_files(self):
        obj = _make_instance()
        obj.data = {"title": "t"}
        assert obj._prepare_file_labels() == {}

    def test_returns_empty_when_data_is_not_a_dict(self):
        obj = _make_instance()
        obj.data = None
        assert obj._prepare_file_labels() == {}

    def test_filename_quotes_are_preserved(self):
        obj = _make_instance()
        obj.vars = {"include_file_summary_changes": True}
        obj.data = {
            "pr_files": [
                {
                    "filename": "src/it's a \"file\".py",
                    "changes_title": "T",
                    "changes_summary": "S",
                    "label": "Backend",
                },
            ]
        }

        labels = obj._prepare_file_labels()

        assert list(labels.keys()) == ["backend"]
        assert labels["backend"][0][0] == "src/it's a \"file\".py"

    def test_null_required_field_skips_only_that_file(self):
        # A null/empty required field passes the old key-presence check and
        # then raised on .strip(), which dropped the file through the broad
        # except while its valid siblings were kept. An empty field must skip
        # only the offending file.
        obj = _make_instance()
        obj.vars = {"include_file_summary_changes": True}
        obj.data = {
            "pr_files": [
                {
                    "filename": "src/ok.py",
                    "changes_title": "Keep me",
                    "changes_summary": "Valid summary.",
                    "label": "backend",
                },
                {
                    "filename": "src/null_label.py",
                    "changes_title": "Null label",
                    "changes_summary": "Valid summary.",
                    "label": None,
                },
                {
                    "filename": "src/empty_summary.py",
                    "changes_title": "Empty summary",
                    "changes_summary": "   ",
                    "label": "backend",
                },
            ]
        }

        labels = obj._prepare_file_labels()

        assert labels == {"backend": [("src/ok.py", "Keep me", "Valid summary.")]}


# ---------------------------------------------------------------------------
# prompt gating for enable_pr_description
# ---------------------------------------------------------------------------
class TestDescriptionPromptGating:
    """The model should not be asked for a summary the command is going to drop."""

    PROMPT_VARS = {
        "title": "t",
        "branch": "main",
        "description": "",
        "language": "python",
        "diff": "diff",
        "extra_instructions": "",
        "artifact_context": None,
        "skills_context": "",
        "repo_context": "",
        "commit_messages_str": "",
        "enable_custom_labels": False,
        "custom_labels_class": "",
        "enable_semantic_files_types": True,
        "related_tickets": "",
        "include_file_summary_changes": True,
        "duplicate_prompt_examples": True,
        "enable_pr_diagram": True,
    }

    def _render(self, part: str, enable_pr_description: bool) -> str:
        template = getattr(get_settings().pr_description_prompt, part)
        environment = Environment(
            autoescape=select_autoescape(default_for_string=False), undefined=StrictUndefined)
        return environment.from_string(template).render(
            {**self.PROMPT_VARS, "enable_pr_description": enable_pr_description})

    @pytest.mark.parametrize("prompt_name", [
        "pr_description_prompt",
        "pr_description_only_description_prompts",
    ])
    @patch("pr_agent.commands.pr_description.get_logger")
    def test_duplicate_example_types_match_output_model(self, mock_get_logger, prompt_name):
        template = getattr(get_settings(), prompt_name).user
        environment = Environment(
            autoescape=select_autoescape(default_for_string=False), undefined=StrictUndefined)
        rendered = environment.from_string(template).render(
            {**self.PROMPT_VARS, "enable_pr_description": True})
        example = rendered.split("Example output:", 1)[1].split("type:", 1)[1].split("description:", 1)[0]
        example_types = [
            line.removeprefix("- ").strip()
            for line in example.splitlines()
            if line.startswith("- ") and line.strip() != "- ..."
        ]

        assert len(example_types) >= 2
        assert PRDescription._validate_description_schema({"type": example_types, "title": "Example"})
        mock_get_logger.return_value.warning.assert_not_called()

    @pytest.mark.parametrize("part", ["system", "user"])
    def test_description_field_is_dropped_when_disabled(self, part):
        rendered = self._render(part, enable_pr_description=False)

        assert "description: str" not in rendered
        assert "description: |" not in rendered
        # The remaining output fields are still requested.
        assert "title" in rendered

    @pytest.mark.parametrize("part", ["system", "user"])
    def test_description_field_is_requested_by_default(self, part):
        rendered = self._render(part, enable_pr_description=True)

        assert "description: |" in rendered


# Ensure SimpleNamespace import is used (kept for potential future fixtures);
# referenced here to avoid an unused-import warning without changing semantics.
_ = SimpleNamespace
