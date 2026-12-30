import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

from pr_agent.algo.pr_processing import FallbackEligibleError, retry_with_fallback_models
from pr_agent.algo.run_details import get_run_details, init_run_details
from pr_agent.algo.types import FilePatchInfo
from pr_agent.algo.utils import ModelType, load_yaml
from pr_agent.commands.pr_description import (
    PRDescription,
    _build_unprocessed_files_block,
    _longest_diagram_chain,
    _parse_diagram_edges,
    apply_diagram_direction,
    has_content_markers,
    refresh_marker_block,
    sanitize_diagram,
    with_generated_marker,
)
from pr_agent.config_loader import get_settings
from pr_agent.git_providers.gerrit_provider import GerritProvider
from pr_agent.git_providers.local_git_provider import LocalGitProvider

KEYS_FIX = ["filename:", "language:", "changes_summary:", "changes_title:", "description:", "title:"]

# Chains named relative to the default pr_diagram_direction_threshold of 5 nodes.
SHORT_CHAIN = 'A --> B --> C'
THRESHOLD_CHAIN = 'A --> B --> C --> D --> E'
LONG_CHAIN = 'A --> B --> C --> D --> E --> F'

def _make_instance(prediction_yaml: str):
    """Create a PRDescription instance, bypassing __init__."""
    with patch.object(PRDescription, '__init__', lambda self, *a, **kw: None):
        obj = PRDescription.__new__(PRDescription)
    obj.prediction = prediction_yaml
    obj.keys_fix = KEYS_FIX
    obj.user_description = ""
    obj.git_provider = MagicMock()
    return obj


def _make_large_pr_instance(diff_files=None):
    """Create a PRDescription instance configured for _prepare_prediction testing."""
    with patch.object(PRDescription, '__init__', lambda self, *a, **kw: None):
        obj = PRDescription.__new__(PRDescription)
    obj.pr_id = "1"
    obj.user_description = ""
    obj.keys_fix = KEYS_FIX
    obj.git_provider = MagicMock()
    obj.git_provider.pr = MagicMock()
    obj.git_provider.get_diff_files.return_value = diff_files or [
        FilePatchInfo("", "", "", "src/file1.py"),
        FilePatchInfo("", "", "", "src/file2.py"),
    ]
    obj.ai_handler = MagicMock()
    obj.token_handler = MagicMock()
    obj.vars = {
        "title": "Test PR",
        "branch": "feature",
        "description": "old desc",
        "language": "Python",
        "diff": "",
        "extra_instructions": "",
        "artifact_context": None,
        "skills_context": "",
        "repo_context": "",
        "commit_messages_str": "feat: initial",
        "enable_custom_labels": False,
        "custom_labels_class": "",
        "enable_semantic_files_types": True,
        "related_tickets": "",
        "include_file_summary_changes": True,
        "duplicate_prompt_examples": False,
        "enable_pr_diagram": False,
        "enable_pr_description": True,
    }
    return obj


def _large_pr_chunks():
    chunks = [
        ["diff --git a/src/file1.py b/src/file1.py\n... file1 ..."],
        ["diff --git a/src/file2.py b/src/file2.py\n... file2 ..."],
    ]
    return chunks, [10, 10], [], [], {}, [["src/file1.py"], ["src/file2.py"]]


def _file_prediction(filename: str) -> str:
    return f"""pr_files:
- filename: {filename}
  changes_title: Describe {filename}
  changes_summary: File summary
  label: enhancement"""


def _header_prediction() -> str:
    return """type:
- Enhancement
title: Partial description
description: Summarizes the successfully described files."""


@pytest.mark.asyncio
async def test_normal_description_rejects_clipped_packed_diff():
    command = _make_large_pr_instance()
    command._description_prompt_handlers = {}
    command.ai_handler.chat_completion = AsyncMock()

    class ClippingBudget:
        def fit_prompt_variable(self, _variables, _name, optional_text, **_kwargs):
            assert _kwargs["require_full_text"] is True
            return MagicMock(
                optional_text=optional_text[:-1],
                system_prompt="system",
                user_prompt="user",
            )

    with patch(
        "pr_agent.commands.pr_description.AttemptTokenBudget.for_prompt_attempt",
        return_value=ClippingBudget(),
    ):
        with pytest.raises(ValueError, match="complete packed description diff"):
            await command._get_prediction("fallback-model", "complete-diff")

    command.ai_handler.chat_completion.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
async def test_large_pr_header_allows_clipped_input_but_requires_complete_output(finish_reason):
    command = _make_large_pr_instance()
    header_handler = MagicMock()
    command._description_prompt_handlers = {
        "pr_description_only_description_prompts": header_handler,
    }
    command.ai_handler.chat_completion = AsyncMock(return_value=(_header_prediction(), finish_reason))

    fitted = MagicMock(
        optional_text="trimmed walkthrough\n...(truncated)\n",
        system_prompt="fitted system",
        user_prompt="fitted user",
    )
    budget = MagicMock()
    budget.fit_prompt_variable.return_value = fitted

    with patch(
        "pr_agent.commands.pr_description.AttemptTokenBudget.for_attempt",
        return_value=budget,
    ) as budget_factory:
        if finish_reason == "length":
            with pytest.raises(FallbackEligibleError, match="truncated"):
                await command._get_prediction(
                    "fallback-model", "complete walkthrough", prompt="pr_description_only_description_prompts",
                )
        else:
            result = await command._get_prediction(
                "fallback-model", "complete walkthrough", prompt="pr_description_only_description_prompts",
            )
            assert result == _header_prediction()

    budget_factory.assert_called_once_with(
        "fallback-model",
        header_handler,
        output_token_reserve=command.ai_handler.get_output_token_reserve,
    )
    budget.fit_prompt_variable.assert_called_once()
    fit_args, fit_kwargs = budget.fit_prompt_variable.call_args
    assert fit_args[1:] == ("diff", "complete walkthrough")
    assert fit_kwargs == {
        "ai_handler": command.ai_handler,
        "default_output_tokens": 1000,
        "preserve_minimum": True,
        "require_full_text": False,
    }
    command.ai_handler.chat_completion.assert_awaited_once_with(
        model="fallback-model",
        temperature=get_settings().config.temperature,
        system="fitted system",
        user="fitted user",
    )
    assert command.variables["diff"] == fitted.optional_text


@pytest.mark.asyncio
async def test_large_pr_header_ending_in_inline_code_keeps_closing_backtick():
    obj = _make_large_pr_instance()
    header = (
        "type:\n- Bug fix\n"
        "description: |\n  Rewrites `parse()`"
    )

    async def predict(model, patches_diff, prompt="pr_description_prompt"):
        if prompt == "pr_description_only_description_prompts":
            return header
        return _file_prediction("src/file1.py") if "file1" in patches_diff else _file_prediction("src/file2.py")

    obj._get_prediction = AsyncMock(side_effect=predict)
    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""),
        patch("pr_agent.commands.pr_description.get_pr_diff_multiple_patchs", return_value=_large_pr_chunks()),
        patch("pr_agent.algo.pr_processing._get_all_models", return_value=["gpt-4o", "gpt-4o-mini"]),
        patch("pr_agent.algo.pr_processing._get_all_deployments", return_value=[None, None]),
        patch("pr_agent.algo.pr_processing.route_primary_model", return_value=None),
    ):
        await retry_with_fallback_models(obj._prepare_prediction, ModelType.WEAK)

    assert "Rewrites `parse()`" in obj.prediction


@pytest.mark.asyncio
async def test_large_pr_header_rejects_required_prompt_overflow_before_dispatch():
    command = _make_large_pr_instance()
    command._description_prompt_handlers = {
        "pr_description_only_description_prompts": MagicMock(),
    }
    command.ai_handler.chat_completion = AsyncMock()

    budget = MagicMock()
    budget.fit_prompt_variable.side_effect = ValueError(
        "The required prompt exceeds the token limit for small-model"
    )

    with patch(
        "pr_agent.commands.pr_description.AttemptTokenBudget.for_attempt",
        return_value=budget,
    ):
        with pytest.raises(ValueError, match="required prompt exceeds"):
            await command._get_prediction(
                "small-model",
                "walkthrough",
                prompt="pr_description_only_description_prompts",
            )

    command.ai_handler.chat_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_primary_description_diff_uses_fallback_model(monkeypatch):
    obj = _make_large_pr_instance()
    obj._get_prediction = AsyncMock(return_value=_header_prediction())
    monkeypatch.setitem(get_settings().pr_description, "enable_large_pr_handling", False, )
    monkeypatch.setitem(get_settings().pr_description, "enable_semantic_files_types", False, )

    def get_pr_diff(_provider, _handler, model, **_kwargs):
        if model == "primary-model":
            return "", ["src/too-large.py"]
        return "fallback diff", []

    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", side_effect=get_pr_diff),
        patch(
            "pr_agent.commands.pr_description.fit_related_tickets_to_prompt_budget",
            side_effect=lambda _pr, raw_vars, _system, _user, _model, **_kwargs: (
                raw_vars,
                obj.token_handler,
            ),
        ),
        patch(
            "pr_agent.algo.pr_processing._get_all_models",
            return_value=["primary-model", "fallback-model"],
        ),
        patch(
            "pr_agent.algo.pr_processing._get_all_deployments",
            return_value=[None, None],
        ),
        patch("pr_agent.algo.pr_processing.route_primary_model", return_value=None),
    ):
        await retry_with_fallback_models(obj._prepare_prediction, ModelType.WEAK)

    obj._get_prediction.assert_awaited_once_with(
        "fallback-model",
        "fallback diff",
        prompt="pr_description_prompt",
    )
    assert obj.patches_diff == "fallback diff"
    assert obj.prediction == _header_prediction()


def _fit_tickets(token_handler):
    return lambda _pr, raw_vars, _system, _user, _model, **_kwargs: (raw_vars, token_handler)


@pytest.mark.asyncio
async def test_large_pr_skips_when_all_changed_files_are_filtered(monkeypatch):
    obj = _make_large_pr_instance()
    obj.prediction = None
    obj._get_prediction = AsyncMock(return_value=_header_prediction())

    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=("", [])),
        patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=([], [], [], [], {}, []),
        ),
        patch(
            "pr_agent.commands.pr_description.fit_related_tickets_to_prompt_budget",
            side_effect=_fit_tickets(obj.token_handler),
        ),
    ):
        await obj._prepare_prediction("gpt-4o")

    obj._get_prediction.assert_not_awaited()
    assert obj.prediction is None


@pytest.mark.asyncio
async def test_large_pr_keeps_fallback_when_unprocessed_files_remain(monkeypatch):
    obj = _make_large_pr_instance()
    obj.prediction = None
    obj._get_prediction = AsyncMock(return_value=_header_prediction())

    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=("", [])),
        patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=([[]], [0], [], ["package-lock.json"], {}, [[]]),
        ),
        patch(
            "pr_agent.commands.pr_description.fit_related_tickets_to_prompt_budget",
            side_effect=_fit_tickets(obj.token_handler),
        ),
        pytest.raises(FallbackEligibleError, match="Description chunk 1"),
    ):
        await obj._prepare_prediction("gpt-4o")

    obj._get_prediction.assert_not_awaited()
    assert obj.prediction is None


@pytest.mark.asyncio
async def test_describe_skips_when_large_pr_handling_is_off_and_diff_is_empty(monkeypatch):
    obj = _make_large_pr_instance()
    obj.prediction = None
    obj._get_prediction = AsyncMock(return_value=_header_prediction())
    monkeypatch.setitem(get_settings().pr_description, "enable_large_pr_handling", False)
    monkeypatch.setitem(get_settings().pr_description, "enable_semantic_files_types", False)

    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=("", [])),
        patch(
            "pr_agent.commands.pr_description.fit_related_tickets_to_prompt_budget",
            side_effect=_fit_tickets(obj.token_handler),
        ),
    ):
        await obj._prepare_prediction("gpt-4o")

    obj._get_prediction.assert_not_awaited()
    assert obj.prediction is None


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_response", ["null", "{}", "[]", "plain text"])
async def test_unusable_description_uses_fallback_before_extending_files(monkeypatch, invalid_response):
    obj = _make_large_pr_instance()
    monkeypatch.setitem(get_settings().pr_description, "enable_large_pr_handling", False)
    monkeypatch.setitem(get_settings().pr_description, "enable_semantic_files_types", True)

    async def predict(model, *_args, **_kwargs):
        return invalid_response if model == "primary-model" else _header_prediction()

    obj._get_prediction = AsyncMock(side_effect=predict)
    obj.extend_uncovered_files = AsyncMock(side_effect=lambda prediction: prediction)

    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=("complete diff", [])),
        patch(
            "pr_agent.commands.pr_description.fit_related_tickets_to_prompt_budget",
            side_effect=lambda _pr, raw_vars, _system, _user, _model, **_kwargs: (
                raw_vars, obj.token_handler,
            ),
        ),
        patch("pr_agent.algo.pr_processing._get_all_models", return_value=["primary-model", "fallback-model"]),
        patch("pr_agent.algo.pr_processing._get_all_deployments", return_value=[None, None]),
        patch("pr_agent.algo.pr_processing.route_primary_model", return_value=None),
    ):
        await retry_with_fallback_models(obj._prepare_prediction, ModelType.WEAK)

    assert [call.args[0] for call in obj._get_prediction.await_args_list] == ["primary-model", "fallback-model"]
    obj.extend_uncovered_files.assert_awaited_once_with(_header_prediction())
    assert obj.prediction == _header_prediction()


def test_usable_mapping_still_accepts_custom_description_fields():
    _make_instance("")._require_usable_prediction("type: [CustomCategory]")


@pytest.mark.asyncio
async def test_unusable_large_pr_header_retries_before_appending_file_walkthrough(monkeypatch):
    obj = _make_large_pr_instance()
    monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)
    header_models = []

    async def predict(model, patches_diff, prompt="pr_description_prompt"):
        if prompt == "pr_description_only_description_prompts":
            header_models.append(model)
            return "null" if model == "gpt-4o" else _header_prediction()
        return _file_prediction("src/file1.py") if "file1" in patches_diff else _file_prediction("src/file2.py")

    obj._get_prediction = AsyncMock(side_effect=predict)
    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""),
        patch("pr_agent.commands.pr_description.get_pr_diff_multiple_patchs", return_value=_large_pr_chunks()),
        patch("pr_agent.algo.pr_processing._get_all_models", return_value=["gpt-4o", "gpt-4o-mini"]),
        patch("pr_agent.algo.pr_processing._get_all_deployments", return_value=[None, None]),
        patch("pr_agent.algo.pr_processing.route_primary_model", return_value=None),
    ):
        await retry_with_fallback_models(obj._prepare_prediction, ModelType.WEAK)

    assert header_models == ["gpt-4o", "gpt-4o-mini"]
    assert load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)["title"] == "Partial description"
    assert "pr_files:" in obj.prediction


@pytest.mark.asyncio
@pytest.mark.parametrize("async_ai_calls", [True, False])
@pytest.mark.parametrize("first_answer", ["not yaml", _file_prediction("src/file2.py")], ids=["invalid", "partial"])
@pytest.mark.parametrize("semantic_files", [True, False])
async def test_large_pr_fallback_resends_only_chunks_without_a_complete_description(
    monkeypatch, async_ai_calls, first_answer, semantic_files,
):
    obj = _make_large_pr_instance([
        FilePatchInfo("", "", "", f"src/file{index}.py") for index in range(1, 4)
    ])
    monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", async_ai_calls)
    monkeypatch.setitem(get_settings().pr_description, "enable_semantic_files_types", semantic_files)
    init_run_details()
    chunks = _large_pr_chunks()
    chunks[5][1].append("src/file3.py")
    complete_answer = _file_prediction("src/file2.py") + _file_prediction("src/file3.py").removeprefix("pr_files:")
    chunk_calls = []

    async def predict(model, patches_diff, prompt="pr_description_prompt"):
        if prompt == "pr_description_only_description_prompts":
            return "null" if model == "gpt-4o" else _header_prediction()
        chunk = "file1" if "file1" in patches_diff else "file2"
        chunk_calls.append((model, chunk))
        if chunk == "file1":
            return _file_prediction("src/file1.py")
        return first_answer if model == "gpt-4o" else complete_answer

    obj._get_prediction = AsyncMock(side_effect=predict)
    with (
        patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""),
        patch("pr_agent.commands.pr_description.get_pr_diff_multiple_patchs", return_value=chunks),
        patch("pr_agent.algo.pr_processing._get_all_models", return_value=["gpt-4o", "gpt-4o-mini"]),
        patch("pr_agent.algo.pr_processing._get_all_deployments", return_value=[None, None]),
        patch("pr_agent.algo.pr_processing.route_primary_model", return_value=None),
    ):
        await retry_with_fallback_models(obj._prepare_prediction, ModelType.WEAK)

    assert sorted(chunk_calls) == [("gpt-4o", "file1"), ("gpt-4o", "file2"), ("gpt-4o-mini", "file2")]
    if semantic_files:
        files = [entry["filename"] for entry in load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)["pr_files"]]
        assert files == ["src/file1.py", "src/file2.py", "src/file3.py"]
    assert obj.description_failed_chunk_count == 0
    assert get_run_details().models_used == ["gpt-4o", "gpt-4o-mini"]


def _mock_settings(pr_diagram_direction: str = 'adaptive', pr_diagram_direction_threshold: int = 5):
    """Mock get_settings used by _prepare_data."""
    settings = MagicMock()
    settings.pr_description.add_original_user_description = False
    settings.pr_description.pr_diagram_direction = pr_diagram_direction
    settings.pr_description.pr_diagram_direction_threshold = pr_diagram_direction_threshold
    return settings


def _prediction_with_diagram(diagram_value: str) -> str:
    """Build a minimal YAML prediction string that includes changes_diagram."""
    return yaml.dump({
        'title': 'test',
        'description': 'test',
        'changes_diagram': diagram_value,
    })


class TestPRDescriptionDiagram:

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_diagram_not_starting_with_fence_is_removed(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings()
        obj = _make_instance(_prediction_with_diagram('graph LR\nA --> B'))
        obj._prepare_data()
        assert 'changes_diagram' not in obj.data

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_diagram_missing_closing_fence_is_appended(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings()
        obj = _make_instance(_prediction_with_diagram('```mermaid\ngraph LR\nA --> B'))
        obj._prepare_data()
        assert obj.data['changes_diagram'] == '\n```mermaid\ngraph LR\nA --> B\n```'

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_backticks_inside_label_are_removed(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings()
        obj = _make_instance(_prediction_with_diagram('```mermaid\ngraph LR\nA["`file`"] --> B\n```'))
        obj._prepare_data()
        assert obj.data['changes_diagram'] == '\n```mermaid\ngraph LR\nA["file"] --> B\n```'

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_backticks_outside_label_are_kept(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings()
        obj = _make_instance(_prediction_with_diagram('```mermaid\ngraph LR\nA["`file`"] -->|`edge`| B\n```'))
        obj._prepare_data()
        assert obj.data['changes_diagram'] == '\n```mermaid\ngraph LR\nA["file"] -->|`edge`| B\n```'

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_normal_diagram_only_adds_newline(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings()
        obj = _make_instance(_prediction_with_diagram('```mermaid\ngraph LR\nA["file.py"] --> B["output"]\n```'))
        obj._prepare_data()
        assert obj.data['changes_diagram'] == '\n```mermaid\ngraph LR\nA["file.py"] --> B["output"]\n```'

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_long_chain_diagram_is_flipped_during_prepare_data(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings()
        body = LONG_CHAIN
        obj = _make_instance(_prediction_with_diagram(f'```mermaid\nflowchart LR\n{body}\n```'))
        obj._prepare_data()
        assert obj.data['changes_diagram'] == f'\n```mermaid\nflowchart TD\n{body}\n```'

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_pinned_direction_is_respected_during_prepare_data(self, mock_get_settings):
        mock_get_settings.return_value = _mock_settings(pr_diagram_direction='LR')
        body = LONG_CHAIN
        obj = _make_instance(_prediction_with_diagram(f'```mermaid\nflowchart LR\n{body}\n```'))
        obj._prepare_data()
        assert obj.data['changes_diagram'] == f'\n```mermaid\nflowchart LR\n{body}\n```'

    def test_none_input_returns_empty(self):
        assert sanitize_diagram(None) == ''

    def test_non_string_input_returns_empty(self):
        assert sanitize_diagram(123) == ''

    def test_non_mermaid_fence_returns_empty(self):
        assert sanitize_diagram('```python\nprint("hello")\n```') == ''

    @pytest.mark.parametrize("diagram", [
        "Mention the ```mermaid marker inline without a diagram.",
        "```mermaid-extra\ngraph LR\nA --> B\n```",
    ])
    def test_mermaid_marker_that_is_not_a_fence_returns_empty(self, diagram):
        assert sanitize_diagram(diagram) == ''

    def test_fence_info_string_after_mermaid_is_kept(self):
        diagram = sanitize_diagram('```mermaid title="flow"\ngraph LR\nA --> B\n```')

        assert diagram == '\n```mermaid title="flow"\ngraph LR\nA --> B\n```'

    def test_leading_and_trailing_prose_around_mermaid_fence_is_ignored(self):
        diagram = sanitize_diagram(
            'Here is the requested diagram:\n'
            '```mermaid\n'
            'graph LR\n'
            'A --> B\n'
            '```\n'
            'The diagram shows the main flow.'
        )

        assert diagram == '\n```mermaid\ngraph LR\nA --> B\n```'

    def test_backticks_inside_a_label_do_not_end_the_fence(self):
        diagram = sanitize_diagram('```mermaid\ngraph LR\nA["```file```"] --> B\n```')

        assert diagram == '\n```mermaid\ngraph LR\nA["file"] --> B\n```'

    def test_longer_closing_fence_is_preserved(self):
        diagram = sanitize_diagram('```mermaid\ngraph LR\nA --> B\n````\nTrailing prose')

        assert diagram == '\n```mermaid\ngraph LR\nA --> B\n````'

    @pytest.mark.parametrize(("label", "quoted_label"), [
        ("Parse (safe)", "Parse (safe)"),
        ("status: ready", "status: ready"),
        ('say "hello"', "say #quot;hello#quot;"),
    ])
    def test_unquoted_square_node_labels_are_quoted(self, label, quoted_label):
        diagram = sanitize_diagram(f"```mermaid\ngraph LR\nA[{label}]\n```")

        assert diagram == f'\n```mermaid\ngraph LR\nA["{quoted_label}"]\n```'

    @pytest.mark.parametrize(("body", "expected"), [
        ('A["Use items[index]"] --> B[Next]', 'A["Use items[index]"] --> B["Next"]'),
        ('A["array]"] --> B[Next]', 'A["array]"] --> B["Next"]'),
        ('A -- "array[index]" --> B[Next]', 'A -- "array[index]" --> B["Next"]'),
    ])
    def test_square_brackets_inside_existing_labels_are_preserved(self, body, expected):
        diagram = sanitize_diagram(f"```mermaid\ngraph LR\n{body}\n```")

        assert diagram == f"\n```mermaid\ngraph LR\n{expected}\n```"

    @pytest.mark.parametrize("node", [
        "A[(Database)]",
        "B[[Subprocess]]",
        "C[/Input/]",
    ])
    def test_non_rectangular_node_shapes_are_preserved(self, node):
        diagram = sanitize_diagram(f"```mermaid\ngraph LR\n{node}\n```")

        assert diagram == f"\n```mermaid\ngraph LR\n{node}\n```"

    def test_escaped_quotes_inside_a_quoted_label_become_entities(self):
        diagram = sanitize_diagram('```mermaid\ngraph LR\nA["say \\"hi\\""]\n```')

        assert diagram == '\n```mermaid\ngraph LR\nA["say #quot;hi#quot;"]\n```'


class TestPRDescriptionCore:
    def test_prepare_file_labels_groups_valid_files_and_skips_incomplete_entries(self):
        obj = _make_instance("")
        obj.pr_id = "1"
        obj.vars = {"include_file_summary_changes": True}
        obj.data = {
            "pr_files": [
                {
                    "filename": "src/app.py",
                    "changes_title": "Add cache",
                    "changes_summary": "Adds a bounded cache.",
                    "label": "backend",
                },
                {
                    "filename": "src/skip.py",
                    "changes_title": "Missing summary",
                    "label": "backend",
                },
                {
                    "filename": "docs/readme.md",
                    "changes_title": "Update docs",
                    "changes_summary": "Clarifies setup.",
                    "label": "docs",
                },
            ]
        }

        labels = obj._prepare_file_labels()

        assert labels == {
            "backend": [("src/app.py", "Add cache", "Adds a bounded cache.")],
            "docs": [("docs/readme.md", "Update docs", "Clarifies setup.")],
        }

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_prepare_pr_answer_with_markers_replaces_plain_and_comment_markers(self, mock_get_settings):
        settings = MagicMock()
        settings.pr_description.generate_ai_title = True
        settings.pr_description.include_generated_by_header = False
        mock_get_settings.return_value = settings
        obj = _make_instance("")
        obj.pr_id = "1"
        obj.vars = {"title": "Original title"}
        obj.file_label_dict = {}
        obj.git_provider = MagicMock()
        obj.git_provider.last_commit_id.sha = "abc123"
        obj.user_description = (
            "pr_agent:type\n"
            "pr_agent:summary\n"
            "<!-- pr_agent:diagram -->\n"
        )
        obj.data = {
            "title": "AI title",
            "type": "Bug fix",
            "description": "Fixes the cache invalidation bug.",
            "changes_diagram": "\n```mermaid\ngraph LR\nA --> B\n```",
        }

        title, body = obj._prepare_pr_answer_with_markers()

        assert title == "AI title"
        assert "Bug fix" in body
        assert "Fixes the cache invalidation bug." in body
        assert "```mermaid" in body

    @staticmethod
    def _marker_instance(refresh: bool, include_header: bool = False, sha: str = "abc123"):
        settings = MagicMock()
        settings.pr_description.generate_ai_title = False
        settings.pr_description.include_generated_by_header = include_header
        settings.pr_description.get.side_effect = lambda key, default=None: {
            "use_description_markers": True,
            "refresh_description_markers": refresh,
            "enable_pr_description": True,
        }.get(key, default)
        obj = _make_instance("")
        obj.pr_id = "1"
        obj.vars = {"title": "Original title"}
        obj.file_label_dict = {}
        obj.git_provider = MagicMock()
        obj.git_provider.get_pr_head_sha.return_value = sha
        obj.data = {
            "type": "Bug fix",
            "description": "Fixes the cache invalidation bug.",
            "changes_diagram": "\n```mermaid\ngraph LR\nA --> B\n```",
        }
        return obj, settings

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_markers_without_refresh_do_not_add_delimiters(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=False)
        mock_get_settings.return_value = settings
        obj.user_description = "Intro\n\n## Type\npr_agent:type\n\n## Summary\npr_agent:summary\n"

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == "Intro\n\n## Type\nBug fix\n\n## Summary\nFixes the cache invalidation bug.\n"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_wraps_generated_sections_on_first_run(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.user_description = "Intro\n\n## Summary\npr_agent:summary\n\n<!-- pr_agent:diagram -->\n\nOutro\n"

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == (
            "Intro\n\n## Summary\n"
            "<!-- pr_agent:summary:start -->\nFixes the cache invalidation bug.\n<!-- pr_agent:summary:end -->\n\n"
            "<!-- pr_agent:diagram:start -->\n\n```mermaid\ngraph LR\nA --> B\n```\n<!-- pr_agent:diagram:end -->"
            "\n\nOutro\n"
        )

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_replaces_delimited_sections_on_later_runs(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True, include_header=True, sha="def456")
        mock_get_settings.return_value = settings
        obj.data["description"] = "Now also fixes the eviction race."
        obj.user_description = (
            "<!-- pr-agent-generated -->\nIntro kept by the user\n\n## Summary\n"
            "<!-- pr_agent:summary:start -->\n### 🤖 Generated by PR Agent at abc123\n\n"
            "Fixes the cache invalidation bug.\n<!-- pr_agent:summary:end -->\n\n"
            "- [x] a checkbox the user ticked\n"
        )

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == (
            "<!-- pr-agent-generated -->\nIntro kept by the user\n\n## Summary\n"
            "<!-- pr_agent:summary:start -->\n### 🤖 Generated by PR Agent at def456\n\n"
            "Now also fixes the eviction race.\n<!-- pr_agent:summary:end -->\n\n"
            "- [x] a checkbox the user ticked\n"
        )
        assert "abc123" not in body

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_keeps_backslashes_in_generated_content(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["description"] = "Escapes `\\n` and `\\1` literally"
        obj.data["changes_diagram"] = "\n```mermaid\ngraph LR\nA --\\|x\\|--> B\n```"
        obj.user_description = "pr_agent:summary\n<!-- pr_agent:diagram:start -->\nold\n<!-- pr_agent:diagram:end -->\n"

        _title, body = obj._prepare_pr_answer_with_markers()

        assert "Escapes `\\n` and `\\1` literally" in body
        assert "A --\\|x\\|--> B" in body
        assert "old" not in body

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_fills_bare_markers_added_next_to_an_existing_section(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.user_description = (
            "<!-- pr_agent:summary:start -->\nstale\n<!-- pr_agent:summary:end -->\n"
            "Also here: pr_agent:summary\n"
            "<!-- pr_agent:diagram:start -->\nold\n<!-- pr_agent:diagram:end -->\npr_agent:diagram\n"
        )

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body.count("<!-- pr_agent:summary:start -->") == 2
        assert body.count("<!-- pr_agent:summary:end -->") == 2
        assert body.count("Fixes the cache invalidation bug.") == 2
        assert body.count("<!-- pr_agent:diagram:start -->") == 2
        assert body.count("```mermaid") == 2
        assert "stale" not in body and "old" not in body

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_empty_a_stale_diagram_and_keep_its_slot(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["changes_diagram"] = ""
        obj.user_description = "Intro\n<!-- pr_agent:diagram:start -->\nold\n<!-- pr_agent:diagram:end -->\nOutro\n"

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == "Intro\n<!-- pr_agent:diagram:start -->\n\n<!-- pr_agent:diagram:end -->\nOutro\n"
        assert has_content_markers(body)

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_refill_an_emptied_diagram_slot(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["changes_diagram"] = ""
        obj.user_description = "Intro\n<!-- pr_agent:diagram:start -->\nold\n<!-- pr_agent:diagram:end -->\nOutro\n"
        _title, emptied = obj._prepare_pr_answer_with_markers()

        obj.data["changes_diagram"] = "new"
        obj.user_description = emptied
        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == "Intro\n<!-- pr_agent:diagram:start -->\nnew\n<!-- pr_agent:diagram:end -->\nOutro\n"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_survive_generated_text_quoting_a_delimiter(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["description"] = "Mentions <!-- pr_agent:summary:end --> in prose"
        obj.user_description = "pr_agent:summary\nOutro\n"

        _title, first = obj._prepare_pr_answer_with_markers()
        obj.user_description = first
        obj.data["description"] = "Second"
        _title, second = obj._prepare_pr_answer_with_markers()

        assert first.count("<!-- pr_agent:summary:end -->") == 1
        assert second == "<!-- pr_agent:summary:start -->\nSecond\n<!-- pr_agent:summary:end -->\nOutro\n"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_help_footer_is_a_refreshable_block_that_ignores_user_text(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        settings.pr_description.enable_help_text = False
        settings.pr_description.enable_help_comment = True
        mock_get_settings.return_value = settings
        obj.git_provider.is_supported.return_value = True
        obj.git_provider.supports_inline_help_footer.return_value = True
        body = "Intro asking: Need help?\n"

        footer = obj._help_footer()
        once = refresh_marker_block(body, "help", footer.strip(), append=True)
        twice = refresh_marker_block(once, "help", footer.strip(), append=True)

        assert "/help how to" in once
        assert once.count("<!-- pr_agent:help:start -->") == 1
        assert twice == once

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_do_not_nest_when_generated_text_quotes_the_marker(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["description"] = "Documents the pr_agent:summary marker"
        obj.user_description = "pr_agent:summary\nOutro\n"

        _title, first = obj._prepare_pr_answer_with_markers()
        obj.user_description = first
        obj.data["description"] = "Second"
        _title, second = obj._prepare_pr_answer_with_markers()

        assert first == ("<!-- pr_agent:summary:start -->\nDocuments the pr_agent:summary marker\n"
                         "<!-- pr_agent:summary:end -->\nOutro\n")
        assert second == "<!-- pr_agent:summary:start -->\nSecond\n<!-- pr_agent:summary:end -->\nOutro\n"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_do_not_nest_when_generated_text_quotes_another_marker(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["description"] = "See the pr_agent:diagram marker"
        obj.data["changes_diagram"] = "graph"
        obj.user_description = "pr_agent:summary\n\npr_agent:diagram\n"

        _title, first = obj._prepare_pr_answer_with_markers()
        obj.user_description = first
        obj.data["description"] = "Second"
        obj.data["changes_diagram"] = "graph 2"
        _title, second = obj._prepare_pr_answer_with_markers()

        assert first == ("<!-- pr_agent:summary:start -->\nSee the pr_agent:diagram marker\n"
                         "<!-- pr_agent:summary:end -->\n\n"
                         "<!-- pr_agent:diagram:start -->\ngraph\n<!-- pr_agent:diagram:end -->\n")
        assert second == ("<!-- pr_agent:summary:start -->\nSecond\n<!-- pr_agent:summary:end -->\n\n"
                          "<!-- pr_agent:diagram:start -->\ngraph 2\n<!-- pr_agent:diagram:end -->\n")

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_are_off_for_a_provider_that_cannot_reload_its_published_description(
            self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.git_provider.is_supported.side_effect = lambda capability: capability != "refresh_description_markers"
        obj.user_description = "pr_agent:summary\n"

        assert obj._refresh_markers_enabled() is False
        _title, body = obj._prepare_pr_answer_with_markers()
        assert body == "Fixes the cache invalidation bug.\n"

    @pytest.mark.parametrize("provider_class", [LocalGitProvider, GerritProvider])
    def test_local_and_gerrit_providers_do_not_support_refreshing_description_markers(self, provider_class):
        provider = provider_class.__new__(provider_class)

        assert provider.is_supported("refresh_description_markers") is False
        assert provider.is_supported("get_diff_files") is True

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_keep_refreshing_when_generated_text_quotes_an_html_marker(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["description"] = "Use <!-- pr_agent:summary --> in the template"
        obj.user_description = "pr_agent:summary\nOutro\n"

        _title, first = obj._prepare_pr_answer_with_markers()
        obj.user_description = first
        obj.data["description"] = "Second"
        _title, second = obj._prepare_pr_answer_with_markers()

        assert "<!-- pr_agent:summary -->" not in first
        assert second == "<!-- pr_agent:summary:start -->\nSecond\n<!-- pr_agent:summary:end -->\nOutro\n"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_empty_a_stale_walkthrough_and_keep_its_slot(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        settings.pr_description.enable_semantic_files_types = False
        mock_get_settings.return_value = settings
        obj.data.pop("pr_files", None)
        obj.user_description = (
            "Intro\n<!-- pr_agent:walkthrough:start -->\n<table>old</table>\n<!-- pr_agent:walkthrough:end -->\nOutro\n"
        )

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == "Intro\n<!-- pr_agent:walkthrough:start -->\n\n<!-- pr_agent:walkthrough:end -->\nOutro\n"
        assert has_content_markers(body)

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_prompt_description_strips_generated_sections_only_when_refreshing(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        settings.get.side_effect = lambda key, default=None: default
        mock_get_settings.return_value = settings
        obj.user_description = (
            "<!-- pr-agent-generated -->\nJira: ABC-1\n\n"
            "<!-- pr_agent:summary:start -->\ngenerated\n<!-- pr_agent:summary:end -->\n\n"
            "<!-- pr_agent:walkthrough:start -->\n<table>x</table>\n<!-- pr_agent:walkthrough:end -->\nOutro\n"
        )
        obj.git_provider.get_pr_description.return_value = "legacy"

        assert obj._prompt_description() == "Jira: ABC-1\n\n\n\n\nOutro"

        settings.pr_description.get.side_effect = lambda key, default=None: {
            "use_description_markers": True,
            "refresh_description_markers": False,
        }.get(key, default)

        assert obj._prompt_description() == "legacy"
        obj.git_provider.get_pr_description.assert_called_with(full=False)

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_empty_a_stale_summary_and_keep_its_slot(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.data["description"] = ""
        obj.user_description = "Intro\n<!-- pr_agent:summary:start -->\nold\n<!-- pr_agent:summary:end -->\nOutro\n"

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == "Intro\n<!-- pr_agent:summary:start -->\n\n<!-- pr_agent:summary:end -->\nOutro\n"
        assert has_content_markers(body)

    def test_has_content_markers_ignores_footer_blocks_and_guide_text(self):
        assert has_content_markers("pr_agent:type")
        assert has_content_markers("<!-- pr_agent:walkthrough -->")
        assert has_content_markers("<!-- pr_agent:summary:start -->\nx\n<!-- pr_agent:summary:end -->")
        assert not has_content_markers("plain text mentioning pr_agent:marker_name")
        assert not has_content_markers(
            "<!-- pr_agent:help:start -->\nreplaces pr_agent:summary and pr_agent:type\n<!-- pr_agent:help:end -->\n"
            "<!-- pr_agent:coverage:start -->\n1 of 2 failed\n<!-- pr_agent:coverage:end -->\n"
        )

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_user_authored_description_strips_generated_sections_only_when_refreshing(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.user_description = (
            "<!-- pr-agent-generated -->\nJira: ABC-1\n"
            "<!-- pr_agent:summary:start -->\ngenerated\n<!-- pr_agent:summary:end -->\n"
            "<!-- pr_agent:help:start -->\nguide\n<!-- pr_agent:help:end -->\n"
        )

        assert obj._user_authored_description() == "Jira: ABC-1"
        assert obj._template_has_markers()

        obj.user_description = "Jira: ABC-1\n<!-- pr_agent:help:start -->\nguide\n<!-- pr_agent:help:end -->\n"
        assert not obj._template_has_markers()

        settings.pr_description.get.side_effect = lambda key, default=None: {
            "use_description_markers": True,
            "refresh_description_markers": False,
        }.get(key, default)
        obj.user_description = "Jira: ABC-1\npr_agent:summary\n"
        assert obj._user_authored_description() == obj.user_description
        assert obj._template_has_markers()
        obj.user_description = "Jira: ABC-1\n"
        assert not obj._template_has_markers()

    @patch('pr_agent.commands.pr_description.append_run_details')
    @patch('pr_agent.commands.pr_description.show_relevant_configurations', return_value="\n\nconfig")
    @patch('pr_agent.commands.pr_description.get_settings')
    def test_run_footers_are_refreshable_blocks(self, mock_get_settings, _configs, mock_run_details):
        obj, settings = self._marker_instance(refresh=True)
        settings.get.side_effect = lambda key, default=None: {
            'config': {'output_relevant_configurations': True, 'output_run_details': True},
        }.get(key, default)
        mock_get_settings.return_value = settings
        mock_run_details.side_effect = lambda body, _provider: (
            body + "\n\nrun details" if settings.get('config', {}).get('output_run_details') else body)

        once = obj._append_run_footers("Intro\n", refresh_markers=True)
        twice = obj._append_run_footers(once, refresh_markers=True)
        plain = obj._append_run_footers("Intro\n", refresh_markers=False)

        assert once.count("<!-- pr_agent:config:start -->") == 1
        assert once.count("<!-- pr_agent:run_details:start -->") == 1
        assert twice == once
        assert plain == "Intro\n\n\nconfig\n\nrun details"

        settings.get.side_effect = lambda key, default=None: {
            'config': {'output_relevant_configurations': False, 'output_run_details': False},
        }.get(key, default)

        assert obj._append_run_footers(once, refresh_markers=True).strip() == "Intro"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_refresh_markers_disabled_summary_removes_the_delimited_section(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        settings.pr_description.get.side_effect = lambda key, default=None: {
            "use_description_markers": True,
            "refresh_description_markers": True,
            "enable_pr_description": False,
        }.get(key, default)
        mock_get_settings.return_value = settings
        obj.user_description = "Intro\n<!-- pr_agent:summary:start -->\nstale\n<!-- pr_agent:summary:end -->\nOutro\n"

        _title, body = obj._prepare_pr_answer_with_markers()

        assert body == "Intro\n\nOutro\n"

    @patch('pr_agent.commands.pr_description.get_settings')
    def test_load_user_description_uses_the_full_description_only_when_refreshing(self, mock_get_settings):
        obj, settings = self._marker_instance(refresh=True)
        mock_get_settings.return_value = settings
        obj.git_provider.get_pr_description_full.return_value = (
            "  <!-- pr-agent-generated -->\nIntro ABC-12\n<!-- pr_agent:summary:start -->\nold\n"
            "<!-- pr_agent:summary:end -->\n")
        obj.git_provider.get_user_description.return_value = ""

        assert obj._load_user_description() == (
            "<!-- pr-agent-generated -->\nIntro ABC-12\n<!-- pr_agent:summary:start -->\nold\n"
            "<!-- pr_agent:summary:end -->")
        assert obj.git_provider.user_description == "Intro ABC-12"

        settings.pr_description.get.side_effect = lambda key, default=None: {
            "use_description_markers": True,
            "refresh_description_markers": False,
        }.get(key, default)

        assert obj._load_user_description() == ""

    def test_with_generated_marker_is_idempotent(self):
        body = with_generated_marker("text")

        assert body == "<!-- pr-agent-generated -->\ntext"
        assert with_generated_marker(body) == body

    def test_refresh_marker_block_appends_replaces_and_removes(self):
        body = "Intro\n"

        unchanged = refresh_marker_block(body, "coverage", "", append=True)
        appended = refresh_marker_block(body, "coverage", "1 of 3 chunks failed", append=True)
        replaced = refresh_marker_block(appended, "coverage", "2 of 3 chunks failed", append=True)
        removed = refresh_marker_block(replaced, "coverage", "", append=True)

        assert unchanged == body
        assert appended == ("Intro\n\n<!-- pr_agent:coverage:start -->\n1 of 3 chunks failed\n"
                            "<!-- pr_agent:coverage:end -->\n")
        assert replaced == ("Intro\n\n<!-- pr_agent:coverage:start -->\n2 of 3 chunks failed\n"
                            "<!-- pr_agent:coverage:end -->\n")
        assert removed == "Intro\n\n\n"

    def test_refresh_marker_block_leaves_an_unclosed_section_alone_and_replaces_every_closed_one(self):
        body = ("<!-- pr_agent:summary:start -->\nno end\n"
                "<!-- pr_agent:walkthrough:start -->\nold\n<!-- pr_agent:walkthrough:end -->\n"
                "<!-- pr_agent:walkthrough:start -->\nold too\n<!-- pr_agent:walkthrough:end -->\n")

        unclosed = refresh_marker_block(body, "summary", "new")
        refreshed = refresh_marker_block(body, "walkthrough", "new")

        assert unclosed == body
        assert refreshed == ("<!-- pr_agent:summary:start -->\nno end\n"
                             "<!-- pr_agent:walkthrough:start -->\nnew\n<!-- pr_agent:walkthrough:end -->\n"
                             "<!-- pr_agent:walkthrough:start -->\nnew\n<!-- pr_agent:walkthrough:end -->\n")

    def test_refresh_marker_block_strips_a_delimiter_split_by_a_quoted_comment(self):
        body = "<!-- pr_agent:summary:start -->\nold\n<!-- pr_agent:summary:end -->\n"
        content = "ends with <!-- pr_agent:summary:e<!-- pr_agent:x -->nd --> quoted"

        once = refresh_marker_block(body, "summary", content)
        twice = refresh_marker_block(once, "summary", "second")

        assert once.count("<!-- pr_agent:summary:end -->") == 1
        assert twice == "<!-- pr_agent:summary:start -->\nsecond\n<!-- pr_agent:summary:end -->\n"

    def test_marker_helpers_stay_linear_on_many_unterminated_openers(self):
        # 320k characters of openers without a closer: a lazy `.*?` block pattern took seconds here
        body = "<!-- pr_agent:summary:start -->\n<!-- pr_agent:help:start -->\n" * 5000

        started = time.perf_counter()
        untouched = refresh_marker_block(body, "summary", "new")
        still_marked = has_content_markers(body)
        elapsed = time.perf_counter() - started

        assert untouched == body
        assert still_marked
        assert elapsed < 2.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("missing_count", "include_summaries"), [(0, True), (1, True), (5, True), (6, False)])
    async def test_extend_uncovered_files_keeps_missing_files_in_file_labels(self, missing_count, include_summaries):
        filenames = ["shown.py", *(f"missing_{index}.py" for index in range(missing_count))]
        obj = _make_large_pr_instance([FilePatchInfo("", "", "", filename) for filename in filenames])
        obj.vars["include_file_summary_changes"] = include_summaries
        prediction = _file_prediction("shown.py")

        extended = await obj.extend_uncovered_files(prediction)
        obj.data = yaml.safe_load(extended)
        labels = obj._prepare_file_labels()

        assert [file["filename"].strip() for file in obj.data["pr_files"]] == filenames
        assert [filename.strip() for files in labels.values() for filename, _, _ in files] == filenames
        assert obj.data["pr_files"][0] == yaml.safe_load(prediction)["pr_files"][0]
        expected_summary = "No detailed description available." if include_summaries else ""
        assert [summary for _, _, summary in labels.get("additional files", [])] == [expected_summary] * missing_count
        if not include_summaries:
            assert all("changes_summary" not in file for file in obj.data["pr_files"][1:])
        if not missing_count:
            assert extended == prediction

    @pytest.mark.asyncio
    async def test_extend_uncovered_files_canonicalizes_prediction_filename(self):
        filename = " src/keep.py "
        obj = _make_large_pr_instance([FilePatchInfo("", "", "", filename)])
        prediction = yaml.safe_dump(
            {
                "pr_files": [
                    {"filename": "src/keep.py"},
                    yaml.safe_load(_file_prediction("src/keep.py"))["pr_files"][0],
                    yaml.safe_load(_file_prediction(filename))["pr_files"][0],
                ],
            },
            sort_keys=False,
        )

        extended = await obj.extend_uncovered_files(prediction)
        files = yaml.safe_load(extended)["pr_files"]

        assert len(files) == 1
        assert files[0]["filename"] == filename
        assert files[0]["label"] == "enhancement"
        assert files[0]["changes_title"] == "Describe src/keep.py"

    @pytest.mark.asyncio
    async def test_extend_uncovered_files_replaces_incomplete_prediction_record(self):
        filename = "src/keep.py"
        obj = _make_large_pr_instance([FilePatchInfo("", "", "", filename)])
        prediction = yaml.safe_dump({"pr_files": [{"filename": filename}]}, sort_keys=False)

        extended = await obj.extend_uncovered_files(prediction)
        files = yaml.safe_load(extended)["pr_files"]

        assert len(files) == 1
        assert files[0]["filename"] == filename
        assert files[0]["label"] == "additional files"
        assert obj._description_degraded is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prediction", ["pr_files: null", "pr_files:\n- 42"])
    async def test_extend_uncovered_files_replaces_non_record_pr_files(self, prediction):
        filename = "src/keep.py"
        obj = _make_large_pr_instance([FilePatchInfo("", "", "", filename)])

        extended = await obj.extend_uncovered_files(prediction)
        files = yaml.safe_load(extended)["pr_files"]

        assert len(files) == 1
        assert files[0]["filename"] == filename
        assert files[0]["label"] == "additional files"
        assert obj._description_degraded is True

    @pytest.mark.asyncio
    async def test_extend_uncovered_files_deduplicates_complete_yaml_alias_without_degrading(self):
        filename = "src/keep.py"
        obj = _make_large_pr_instance([FilePatchInfo("", "", "", filename)])
        obj._description_degraded = False
        prediction = """pr_files:
- &entry
  filename: src/keep.py
  changes_title: Keep file
  changes_summary: Complete summary
  label: enhancement
- *entry
"""

        extended = await obj.extend_uncovered_files(prediction)
        files = yaml.safe_load(extended)["pr_files"]

        assert files == [{
            "filename": filename,
            "changes_title": "Keep file",
            "changes_summary": "Complete summary",
            "label": "enhancement",
        }]
        assert obj._description_degraded is False

    @pytest.mark.asyncio
    async def test_extend_uncovered_files_removes_unresolved_prediction_filenames(self):
        filenames = ["src/Foo.py", "src/foo.py"]
        obj = _make_large_pr_instance([
            FilePatchInfo("", "", "", filename) for filename in filenames
        ])
        prediction = yaml.safe_dump(
            {
                "pr_files": [
                    *[
                        yaml.safe_load(_file_prediction(filename))["pr_files"][0]
                        for filename in ["src/FOO.py", "missing.py"]
                    ],
                    yaml.safe_load(_file_prediction(filenames[0]))["pr_files"][0],
                ],
            },
            sort_keys=False,
        )

        extended = await obj.extend_uncovered_files(prediction)
        files = yaml.safe_load(extended)["pr_files"]

        assert [file["filename"] for file in files].count(filenames[0]) == 1
        assert all(file["filename"] not in {"src/FOO.py", "missing.py"} for file in files)
        assert any(file["filename"] == filenames[1] and file["label"] == "additional files" for file in files)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("missing_count", [100, 101])
    @pytest.mark.parametrize("include_summaries", [True, False])
    async def test_extend_uncovered_files_preserves_limit_and_overflow_row(self, missing_count, include_summaries):
        obj = _make_large_pr_instance([
            FilePatchInfo("", "", "", f"missing_{index}.py") for index in range(missing_count)
        ])
        obj.vars["include_file_summary_changes"] = include_summaries

        extended = await obj.extend_uncovered_files("pr_files: []")
        obj.data = yaml.safe_load(extended)
        labels = obj._prepare_file_labels()

        expected_filenames = [f"missing_{index}.py" for index in range(100)]
        if missing_count > 100:
            expected_filenames.append("Additional files not shown")
        assert [file["filename"].strip() for file in obj.data["pr_files"]] == expected_filenames
        assert [filename.strip() for filename, _, _ in labels["additional files"]] == expected_filenames
        expected_summary = "No detailed description available." if include_summaries else ""
        assert [summary for _, _, summary in labels["additional files"][:100]] == [expected_summary] * 100
        if missing_count > 100:
            expected_overflow = "Additional changed files are omitted from this table." if include_summaries else ""
            assert labels["additional files"][-1][2] == expected_overflow
        if not include_summaries:
            assert all("changes_summary" not in file for file in obj.data["pr_files"])

    @pytest.mark.asyncio
    async def test_extend_uncovered_files_keeps_list_walkthrough_shape(self):
        obj = _make_large_pr_instance([
            FilePatchInfo("", "", "", "shown.py"),
            FilePatchInfo("", "", "", "missing.py"),
        ])
        prediction = yaml.safe_dump([{"filename": "shown.py"}]).strip()

        extended = await obj.extend_uncovered_files(prediction)

        files = yaml.safe_load(extended)
        assert isinstance(files, list)
        assert [file["filename"].strip() for file in files] == ["shown.py", "missing.py"]
        combined = _header_prediction() + "\npr_files:\n" + extended
        assert combined.count("pr_files:") == 1
        assert len(yaml.safe_load(combined)["pr_files"]) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("yaml_tag", ["!!omap", "!!pairs"])
    async def test_extend_uncovered_files_preserves_multiline_filename_as_yaml_data(self, yaml_tag):
        filename = f"bad\n  extra: {yaml_tag}\n    - x: y"
        obj = _make_large_pr_instance([
            FilePatchInfo("", "", "", "shown.py"),
            FilePatchInfo("", "", "", filename),
        ])
        files = [{
            "filename": "shown.py",
            "changes_title": "Describe shown.py",
            "changes_summary": "Keep the original summary.",
            "label": "enhancement",
        }]
        prediction = yaml.safe_dump(files, sort_keys=False).strip()

        extended = await obj.extend_uncovered_files(prediction)

        extended_files = yaml.safe_load(extended)
        assert extended_files[0] == files[0]
        assert extended_files[1]["filename"] == filename
        assert extended_files[1]["label"] == "additional files"


class TestDiagramEdgeParsing:

    def test_simple_edge(self):
        assert _parse_diagram_edges(['A --> B']) == [('A', 'B')]

    def test_chained_statement_becomes_consecutive_edges(self):
        assert _parse_diagram_edges(['A --> B --> C']) == [('A', 'B'), ('B', 'C')]

    def test_node_shapes_are_stripped(self):
        assert _parse_diagram_edges(['A["file.py"] --> B("output")']) == [('A', 'B')]

    def test_quoted_middle_label_does_not_create_a_node(self):
        assert _parse_diagram_edges(['A -- "calls" --> B']) == [('A', 'B')]

    def test_unquoted_middle_label_does_not_create_a_node(self):
        assert _parse_diagram_edges(['A -- calls --> B']) == [('A', 'B')]

    def test_open_link_still_chains(self):
        # `---` is a real link rather than a label opener, so B stays a node.
        assert _parse_diagram_edges(['A --- B --> C']) == [('A', 'B'), ('B', 'C')]

    def test_pipe_edge_label_does_not_create_a_node(self):
        assert _parse_diagram_edges(['A -->|calls| B']) == [('A', 'B')]

    def test_arrow_inside_a_label_is_not_an_edge(self):
        assert _parse_diagram_edges(['A["a --> b"]']) == []

    @pytest.mark.parametrize('line', ['A --- B', 'A -.-> B', 'A ==> B', 'A --o B'])
    def test_arrow_variants(self, line):
        assert _parse_diagram_edges([line]) == [('A', 'B')]

    def test_fan_out_shorthand_expands(self):
        assert _parse_diagram_edges(['A --> B & C']) == [('A', 'B'), ('A', 'C')]

    def test_structural_statements_are_ignored(self):
        lines = ['subgraph one', 'direction LR', 'A --> B', 'end', 'style A fill:#fff', '%% A --> Z']
        assert _parse_diagram_edges(lines) == [('A', 'B')]

    def test_fence_and_frontmatter_lines_produce_no_edges(self):
        assert _parse_diagram_edges(['```', '---', 'config:', '---']) == []

    def test_hyphenated_node_ids_are_kept_whole(self):
        lines = ['api-gateway["Gateway"] -- "routes" --> api-auth["Auth"]', 'api-auth --> db-users']
        assert _parse_diagram_edges(lines) == [('api-gateway', 'api-auth'), ('api-auth', 'db-users')]


class TestLongestDiagramChain:

    def test_empty_graph_is_zero(self):
        assert _longest_diagram_chain([]) == 0

    def test_chain_length_counts_nodes(self):
        assert _longest_diagram_chain([('A', 'B'), ('B', 'C')]) == 3

    def test_fan_out_is_two_regardless_of_width(self):
        edges = [('A', chr(ord('B') + i)) for i in range(8)]
        assert _longest_diagram_chain(edges) == 2

    def test_longest_branch_wins(self):
        assert _longest_diagram_chain([('A', 'B'), ('B', 'C'), ('C', 'D'), ('A', 'E')]) == 4

    def test_cycle_raises(self):
        with pytest.raises(ValueError):
            _longest_diagram_chain([('A', 'B'), ('B', 'A')])


def _fenced(body: str) -> str:
    return f'\n```mermaid\n{body}\n```'


def _adapt(diagram: str, direction: str = 'adaptive', threshold: int = 5) -> str:
    """Call the SUT with the settings configuration.toml ships, unless a test overrides them."""
    return apply_diagram_direction(diagram, direction, threshold)


def test_shipped_defaults_match_what_these_tests_assume():
    """Guards the test defaults above against drift in configuration.toml."""
    assert get_settings().pr_description.pr_diagram_direction == 'adaptive'
    assert get_settings().pr_description.pr_diagram_direction_threshold == 5


class TestApplyDiagramDirection:

    @pytest.mark.parametrize('body', [
        pytest.param(f'flowchart LR\n{SHORT_CHAIN}', id='short_chain'),
        pytest.param(f'flowchart LR\n{THRESHOLD_CHAIN}', id='chain_exactly_at_threshold'),
        pytest.param('flowchart LR\n' + '\n'.join(f'A --> {node}' for node in 'BCDEFGHI'), id='wide_fan_out'),
        pytest.param('sequenceDiagram\nA->>B: hello', id='not_a_flowchart'),
        pytest.param('flowchart LR\nA["only a node"]', id='no_edges'),
        pytest.param(f'flowchart LR\n{LONG_CHAIN} --> A', id='cycle'),
    ])
    def test_diagram_is_left_untouched(self, body):
        diagram = _fenced(body)
        assert _adapt(diagram) == diagram

    @pytest.mark.parametrize('header_in, header_out', [
        pytest.param('flowchart LR', 'flowchart TD', id='flowchart'),
        pytest.param('graph LR', 'graph TD', id='graph_alias'),
        pytest.param('  graph LR;', '  graph TD;', id='indent_and_semicolon_preserved'),
    ])
    def test_long_chain_becomes_vertical(self, header_in, header_out):
        assert _adapt(_fenced(f'{header_in}\n{LONG_CHAIN}')) == _fenced(f'{header_out}\n{LONG_CHAIN}')

    def test_vertical_short_diagram_is_flipped_back_to_horizontal(self):
        assert _adapt(_fenced('flowchart TD\nA --> B')) == _fenced('flowchart LR\nA --> B')

    def test_explicit_direction_pins_and_ignores_shape(self):
        diagram = _fenced(f'flowchart LR\n{LONG_CHAIN}')
        assert _adapt(diagram, direction='LR') == diagram
        assert _adapt(_fenced('flowchart LR\nA --> B'), direction='TD') == _fenced('flowchart TD\nA --> B')

    @pytest.mark.parametrize('direction', ['adaptive', 'ADAPTIVE', ' adaptive ', 'sideways', '', None])
    def test_unrecognised_direction_falls_back_to_adaptive(self, direction):
        assert _adapt(_fenced(f'flowchart LR\n{LONG_CHAIN}'), direction=direction) == \
            _fenced(f'flowchart TD\n{LONG_CHAIN}')

    def test_custom_threshold_is_honoured(self):
        assert _adapt(_fenced(f'flowchart LR\n{SHORT_CHAIN}'), threshold=2) == \
            _fenced(f'flowchart TD\n{SHORT_CHAIN}')

    def test_unparseable_threshold_leaves_diagram_untouched(self):
        diagram = _fenced(f'flowchart LR\n{LONG_CHAIN}')
        assert _adapt(diagram, threshold='not-a-number') == diagram

    def test_long_chain_of_hyphenated_ids_becomes_vertical(self):
        body = 'a-1 --> a-2 --> a-3 --> a-4 --> a-5 --> a-6'
        assert _adapt(_fenced(f'flowchart LR\n{body}')) == _fenced(f'flowchart TD\n{body}')

    def test_subgraph_edges_are_counted(self):
        body = 'subgraph one\nA --> B --> C\nend\nsubgraph two\nC --> D --> E --> F\nend'
        assert _adapt(_fenced(f'flowchart LR\n{body}')) == _fenced(f'flowchart TD\n{body}')

    def test_unquoted_edge_labels_do_not_inflate_the_chain(self):
        # Five real nodes joined by unquoted labels: the labels must not count as nodes.
        body = 'A -- calls --> B -- reads --> C -- writes --> D -- returns --> E'
        diagram = _fenced(f'flowchart LR\n{body}')
        assert _adapt(diagram) == diagram


class TestPRDescriptionLargePR:

    def test_large_pr_prompt_sections_loaded(self):
        """Verify both prompt sections are registered, present in settings, and expose system and user."""
        settings = get_settings()
        assert "pr_description_only_files_prompts" in settings
        assert "pr_description_only_description_prompts" in settings

        files_prompts = settings.pr_description_only_files_prompts
        assert isinstance(files_prompts.system, str) and len(files_prompts.system) > 0
        assert isinstance(files_prompts.user, str) and len(files_prompts.user) > 0

        desc_prompts = settings.pr_description_only_description_prompts
        assert isinstance(desc_prompts.system, str) and len(desc_prompts.system) > 0
        assert isinstance(desc_prompts.user, str) and len(desc_prompts.user) > 0

    def test_large_pr_handling_gate_logic(self):
        """Verify the large-PR gate condition evaluates correctly with loaded settings and isolated configs."""
        real_settings = get_settings()
        is_active = (
            real_settings.pr_description.get("enable_large_pr_handling", True)
            and "pr_description_only_files_prompts" in real_settings
        )
        assert is_active is True

        # Test isolated settings dictionary without mutating global Dynaconf state
        class FakeSettings:
            def __init__(self, enable_large=True, has_section=True):
                self.pr_description = {"enable_large_pr_handling": enable_large}
                self._has_section = has_section

            def __contains__(self, item):
                return self._has_section if item == "pr_description_only_files_prompts" else False

        assert (
            FakeSettings(enable_large=True, has_section=True).pr_description.get("enable_large_pr_handling", True)
            and "pr_description_only_files_prompts" in FakeSettings(enable_large=True, has_section=True)
        )
        assert not (
            FakeSettings(enable_large=False, has_section=True).pr_description.get("enable_large_pr_handling", True)
            and "pr_description_only_files_prompts" in FakeSettings(enable_large=False, has_section=True)
        )
        assert not (
            FakeSettings(enable_large=True, has_section=False).pr_description.get("enable_large_pr_handling", True)
            and "pr_description_only_files_prompts" in FakeSettings(enable_large=True, has_section=False)
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_calls", [True, False])
    @pytest.mark.parametrize("header_fence", ["yaml", "yml", "YAML", " yaml", " \t ", " \tYML \t"])
    async def test_prepare_prediction_large_pr_multi_patch_flow(self, monkeypatch, async_calls, header_fence):
        """Force _prepare_prediction() into the large-PR branch and verify chunk + header flow."""
        obj = _make_large_pr_instance()
        obj.git_provider.get_filtered_diff_file_names.return_value = ["pnpm-lock.yaml"]
        obj.token_handler.prompt_tokens = 0
        obj.token_handler.count_tokens.side_effect = lambda value: len(value.split())
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", async_calls)

        recorded_prompts = []

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            recorded_prompts.append((prompt, patches_diff))
            if prompt == "pr_description_only_files_prompts":
                if "file1" in patches_diff:
                    return """```yaml
pr_files:
- filename: |
    src/file1.py
  changes_title: |
    Add feature 1
  changes_summary: |
    - Detail 1
  label: |
    enhancement
```"""
                else:
                    return """```yaml
pr_files:
- filename: |
    src/file2.py
  changes_title: |
    Fix bug in file 2
  changes_summary: |
    - Detail 2
  label: |
    bug fix
```"""
            elif prompt == "pr_description_only_description_prompts":
                return f"""```{header_fence}
type:
- Enhancement
- Bug fix
title: |
  Combined PR Title
description: |
  - Point 1
  - Point 2
```"""
            raise ValueError(f"Unexpected prompt: {prompt}")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)

        chunks = [
            ["diff --git a/src/file1.py b/src/file1.py\n... file1 ..."],
            ["diff --git a/src/file2.py b/src/file2.py\n... file2 ..."],
        ]

        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value="") as mock_diff, patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(chunks, [10, 10], [], [], {}, [["src/file1.py"], ["src/file2.py"]]),
        ) as mock_multi:
            await obj._prepare_prediction("gpt-4o")

            # Verify get_pr_diff was called with exact production arguments
            mock_diff.assert_called_once()
            _, diff_kwargs = mock_diff.call_args
            assert diff_kwargs.get("large_pr_handling") is True
            assert diff_kwargs.get("return_remaining_files") is True
            assert diff_kwargs.get("output_token_reserve") is obj.ai_handler.get_output_token_reserve

            # Verify get_pr_diff_multiple_patchs was invoked
            mock_multi.assert_called_once()
            assert mock_multi.call_args.kwargs["output_token_reserve"] is obj.ai_handler.get_output_token_reserve

        # Verify calls to prompts
        prompts_called = [p for p, _ in recorded_prompts]
        # Chunk predictions used files prompt
        assert prompts_called.count("pr_description_only_files_prompts") == 2
        # Final pass used description prompt
        assert prompts_called.count("pr_description_only_description_prompts") == 1
        header_prompt = next(content for prompt, content in recorded_prompts
                             if prompt == "pr_description_only_description_prompts")
        assert "pnpm-lock.yaml" in header_prompt
        # Negative assertion: standard single-prompt path was NOT called
        assert "pr_description_prompt" not in prompts_called

        # Verify final prediction YAML structure and parsing
        assert obj.prediction is not None
        assert "pr_files:" in obj.prediction
        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert isinstance(parsed, dict)
        assert parsed["title"].strip() == "Combined PR Title"
        assert parsed["type"] == ["Enhancement", "Bug fix"]
        assert len(parsed["pr_files"]) == 2

        file_names = [f["filename"].strip() for f in parsed["pr_files"]]
        assert file_names == ["src/file1.py", "src/file2.py"]

        # Downstream _prepare_data populates obj.data properly
        obj._prepare_data()
        assert obj.data["title"].strip() == "Combined PR Title"
        assert [f["filename"].strip() for f in obj.data["pr_files"]] == ["src/file1.py", "src/file2.py"]

    @pytest.mark.asyncio
    async def test_large_pr_without_semantic_file_types_publishes_no_walkthrough(self, monkeypatch):
        """Without semantic file types, as on every provider without GFM, nothing renders the file walkthrough:
        the chunked path keeps it out of the description, as the one-call path does, instead of printing None."""
        obj = _make_large_pr_instance()
        obj.file_label_dict = None  # run() fills it only with semantic file types
        monkeypatch.setitem(get_settings().pr_description, "enable_semantic_files_types", False)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return _file_prediction("src/file1.py" if "file1" in patches_diff else "src/file2.py")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ):
            await obj._prepare_prediction("gpt-4o")
        obj._prepare_data()
        _, pr_body, changes_walkthrough = obj._prepare_pr_answer()

        assert pr_body == ("### **PR Type**\nEnhancement\n\n\n___\n\n"
                           "### **Description**\nSummarizes the successfully described files.\n")
        assert changes_walkthrough == ""
        # The chunks' file summaries are still the input of the summary call.
        header_call = obj._get_prediction.await_args_list[-1]
        assert header_call.kwargs["prompt"] == "pr_description_only_description_prompts"
        assert "Describe src/file1.py" in header_call.kwargs["patches_diff"]
        assert "Describe src/file2.py" in header_call.kwargs["patches_diff"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("prefix", "suffix"), [
        ("```yml\n", "\n```"),
        ("```YAML\n", "\n```"),
        ("``` \tYML \t\n", "\n```"),
        ("# File summaries\n", ""),
        ("---\n", ""),
    ])
    async def test_large_pr_preserves_valid_yaml_chunk_wrappers(self, monkeypatch, prefix, suffix):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            filename = "src/file1.py" if "file1" in patches_diff else "src/file2.py"
            return prefix + _file_prediction(filename) + suffix

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [file["changes_title"].strip() for file in parsed["pr_files"]] == [
            "Describe src/file1.py", "Describe src/file2.py",
        ]
        assert obj.description_failed_chunk_count == 0
        assert obj._get_prediction.await_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_calls", [True, False])
    async def test_large_pr_retains_valid_chunk_when_sibling_raises(self, monkeypatch, async_calls):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", async_calls)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            if "file1" in patches_diff:
                return _file_prediction("src/file1.py")
            raise RuntimeError("file2 transport failed")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [file["filename"].strip() for file in parsed["pr_files"]] == ["src/file1.py", "src/file2.py"]
        assert parsed["pr_files"][1]["label"].strip() == "additional files"
        assert obj.description_failed_chunk_count == 1
        assert obj.description_total_chunk_count == 2
        assert obj.description_failed_files == ["src/file2.py"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("malformed_prediction", [
        "pr_files: []",
        "pr_files:\n- not-a-file-record",
        "pr_files:\n- {}",
        """pr_files:
- filename: src/file2.py
  changes_title: Missing label
  changes_summary: File summary
  label:""",
    ])
    async def test_large_pr_retains_valid_chunk_when_sibling_is_malformed(
            self, monkeypatch, malformed_prediction):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            if "file1" in patches_diff:
                return _file_prediction("src/file1.py")
            return malformed_prediction

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [file["filename"].strip() for file in parsed["pr_files"]] == ["src/file1.py", "src/file2.py"]
        assert obj.description_failed_chunk_count == 1
        assert obj.description_failed_files == ["src/file2.py"]

    @pytest.mark.asyncio
    async def test_large_pr_keeps_complete_records_from_mixed_chunk(self, monkeypatch):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return """pr_files:
- filename: src/file1.py
  changes_title: Describe src/file1.py
  changes_summary: File summary
  label: enhancement
- filename: src/file2.py
  changes_title: Missing summary
  label: enhancement"""

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [["diff --git a/src/file1.py b/src/file1.py\n... file1 ...",
                  "diff --git a/src/file2.py b/src/file2.py\n... file2 ..."]],
                [20],
                [],
                [],
                {},
                [["src/file1.py", "src/file2.py"]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [file["filename"].strip() for file in parsed["pr_files"]] == ["src/file1.py", "src/file2.py"]
        obj._prepare_data()
        file_labels = obj._prepare_file_labels()
        assert file_labels["enhancement"] == [("src/file1.py", "Describe src/file1.py", "File summary")]
        assert file_labels["additional files"][0][0].strip() == "src/file2.py"
        assert obj.description_failed_chunk_count == 1
        assert obj.description_failed_files == ["src/file2.py"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("partial_prediction", [
        _file_prediction("src/file1.py"),
        _file_prediction("src/file1.py") + """
- filename: src/file2.py
  changes_title: Describe src/file2.py
  label: enhancement""",
    ], ids=["omitted-file", "incomplete-file-record"])
    async def test_large_pr_marks_partially_described_chunk_as_failed(
            self, monkeypatch, partial_prediction):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return partial_prediction

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [[
                    "diff --git a/src/file1.py b/src/file1.py\n... file1 ...",
                    "diff --git a/src/file2.py b/src/file2.py\n... file2 ...",
                ]],
                [20],
                [],
                [],
                {},
                [["src/file1.py", "src/file2.py"]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [file["filename"].strip() for file in parsed["pr_files"]] == ["src/file1.py", "src/file2.py"]
        assert parsed["pr_files"][1]["label"].strip() == "additional files"
        assert obj.description_failed_chunk_count == 1
        assert obj.description_total_chunk_count == 1
        assert obj.description_failed_files == ["src/file2.py"]
        footer = obj._get_description_coverage_footer()
        assert "failed or were incomplete" in footer
        assert "detailed summaries are unavailable" in footer
        assert "src/file2.py" in footer

    @pytest.mark.asyncio
    async def test_large_pr_ignores_valid_record_from_another_chunk(self, monkeypatch):
        obj = _make_large_pr_instance(
            diff_files=[
                FilePatchInfo("", "", "", "src/file1.py"),
                FilePatchInfo("", "", "", "src/file2.py"),
                FilePatchInfo("", "", "", "src/file3.py"),
            ]
        )
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            if "file1" in patches_diff:
                return _file_prediction("src/file1.py") + _file_prediction("src/file2.py").removeprefix("pr_files:")
            return _file_prediction("src/file3.py")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [
                    ["diff --git a/src/file1.py b/src/file1.py\n... file1 ..."],
                    [
                        "diff --git a/src/file2.py b/src/file2.py\n... file2 ...",
                        "diff --git a/src/file3.py b/src/file3.py\n... file3 ...",
                    ],
                ],
                [10, 20],
                [],
                [],
                {},
                [["src/file1.py"], ["src/file2.py", "src/file3.py"]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        file_rows = {file["filename"].strip(): file for file in parsed["pr_files"]}
        assert file_rows["src/file2.py"]["label"].strip() == "additional files"
        assert obj.description_failed_chunk_count == 1
        assert obj.description_failed_files == ["src/file2.py"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("diff_filename", "predicted_filename"),
        [
            ("/SRC/App.py/", "src/app.py"),
            (" src/keep.py ", "src/keep.py"),
        ],
        ids=["slashes-and-case", "path-whitespace"],
    )
    async def test_large_pr_canonicalizes_and_deduplicates_chunk_filename(
            self, monkeypatch, diff_filename, predicted_filename):
        obj = _make_large_pr_instance(
            diff_files=[FilePatchInfo("", "", "", diff_filename)]
        )
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return (
                _file_prediction(predicted_filename)
                + _file_prediction(diff_filename).removeprefix("pr_files:")
            )

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [[f"diff --git a/{diff_filename} b/{diff_filename}"]],
                [10],
                [],
                [],
                {},
                [[diff_filename]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert len(parsed["pr_files"]) == 1
        assert parsed["pr_files"][0]["filename"] == diff_filename
        assert parsed["pr_files"][0]["label"].strip() == "enhancement"
        assert obj.description_failed_chunk_count == 0

    @pytest.mark.asyncio
    async def test_large_pr_rejects_ambiguous_normalized_chunk_filename(self, monkeypatch):
        filenames = ["src/Foo.py", "src/foo.py", "src/other.py"]
        obj = _make_large_pr_instance(
            diff_files=[FilePatchInfo("", "", "", filename) for filename in filenames]
        )
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            if "other" in patches_diff:
                return _file_prediction("src/other.py")
            return _file_prediction("src/FOO.py")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [
                    ["diff --git a/src/Foo.py b/src/Foo.py", "diff --git a/src/foo.py b/src/foo.py"],
                    ["diff --git a/src/other.py b/src/other.py"],
                ],
                [10, 10],
                [],
                [],
                {},
                [["src/Foo.py", "src/foo.py"], ["src/other.py"]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        file_rows = {file["filename"].strip(): file for file in parsed["pr_files"]}
        assert file_rows["src/Foo.py"]["label"].strip() == "additional files"
        assert file_rows["src/foo.py"]["label"].strip() == "additional files"
        assert file_rows["src/other.py"]["label"].strip() == "enhancement"
        assert obj.description_failed_chunk_count == 1
        assert obj.description_failed_files == ["src/Foo.py", "src/foo.py"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("block_style", ["|", "|+"], ids=["single-newline", "extra-newline"])
    async def test_large_pr_rejects_newline_filename_from_another_chunk(self, monkeypatch, block_style):
        filenames = ["src/app.py", "src/app.py\n"]
        obj = _make_large_pr_instance(
            diff_files=[FilePatchInfo("", "", "", filename) for filename in filenames]
        )
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)
        plain_chunk = "diff for src/app.py"
        newline_chunk = "diff for src/app.py with trailing newline"
        newline_prediction = f"""pr_files:
- filename: {block_style}
    src/app.py

  changes_title: Describe newline path
  changes_summary: File summary
  label: enhancement
"""

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return newline_prediction

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [[plain_chunk], [newline_chunk]],
                [10, 10],
                [],
                [],
                {},
                [[filenames[0]], [filenames[1]]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        assert obj.description_failed_chunk_count == 1
        assert obj.description_failed_files == [filenames[0]]
        assert set(obj._described_chunks) == {newline_chunk}
        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [
            (file["filename"], file["label"].strip()) for file in parsed["pr_files"]
        ] == [
            (filenames[1], "enhancement"),
            (filenames[0], "additional files"),
        ]

    @pytest.mark.asyncio
    async def test_large_pr_accepts_yaml_newline_for_unambiguous_chunk_filename(self, monkeypatch):
        filenames = ["src/Foo.py", "src/foo.py"]
        obj = _make_large_pr_instance(
            diff_files=[FilePatchInfo("", "", "", filename) for filename in filenames]
        )
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return f"""pr_files:
- filename: |
    {filenames[0] if "Foo" in patches_diff else filenames[1]}
  changes_title: Describe file
  changes_summary: File summary
  label: enhancement
"""

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(
                [[f"diff for {filenames[0]}"], [f"diff for {filenames[1]}"]],
                [10, 10],
                [],
                [],
                {},
                [[filenames[0]], [filenames[1]]],
            ),
        ):
            await obj._prepare_prediction("gpt-4o")

        assert obj.description_failed_chunk_count == 0
        assert len(obj._described_chunks) == 2
        parsed = load_yaml(obj.prediction, keys_fix_yaml=obj.keys_fix)
        assert [file["filename"] for file in parsed["pr_files"]] == filenames

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_calls", [True, False])
    async def test_large_pr_all_failed_chunks_raise_for_model_fallback(self, monkeypatch, async_calls):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", async_calls)
        chunk_calls = []

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            chunk_calls.append(patches_diff)
            raise RuntimeError(f"{patches_diff.splitlines()[0]} failed")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ), pytest.raises(RuntimeError, match="file1.py"):
            await obj._prepare_prediction("gpt-4o")

        assert len(chunk_calls) == 2

    @pytest.mark.asyncio
    async def test_large_pr_all_malformed_chunks_raise_for_model_fallback(self, monkeypatch):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)

        obj._get_prediction = AsyncMock(return_value="pr_files:\n- not-a-file-record")
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ), pytest.raises(ValueError, match="invalid YAML"):
            await obj._prepare_prediction("gpt-4o")

        assert all(
            call.kwargs["prompt"] == "pr_description_only_files_prompts"
            for call in obj._get_prediction.await_args_list
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_calls", [True, False])
    async def test_large_pr_empty_chunk_keeps_result_associated_with_its_files(self, monkeypatch, async_calls):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", async_calls)
        chunks = [[], ["diff --git a/src/file2.py b/src/file2.py\n... file2 ..."]]

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            return _file_prediction("src/file2.py")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=(chunks, [0, 10], [], [], {}, [["src/file1.py"], ["src/file2.py"]]),
        ):
            await obj._prepare_prediction("gpt-4o")

        assert obj.description_failed_files == ["src/file1.py"]
        assert obj.description_failed_chunk_count == 1
        assert len(obj._get_prediction.await_args_list) == 2  # one non-empty chunk and the header pass

    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_calls", [True, False])
    @pytest.mark.parametrize(
        "first_chunk_outcome",
        ["success", "error"],
        ids=["after-successful-chunk", "after-failed-chunk"],
    )
    async def test_large_pr_chunk_cancellation_propagates(self, monkeypatch, first_chunk_outcome, async_calls):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", async_calls)
        chunks = _large_pr_chunks()
        chunks[0].append(["diff for src/file3.py"])
        chunks[1].append(10)
        chunks[5].append(["src/file3.py"])
        settled = []

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if "file2" in patches_diff:
                raise asyncio.CancelledError()
            await asyncio.sleep(0)
            filename = "src/file1.py" if "file1" in patches_diff else "src/file3.py"
            settled.append(filename)
            if filename == "src/file1.py" and first_chunk_outcome == "error":
                raise RuntimeError("transient chunk error")
            return _file_prediction(filename)

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=chunks,
        ), patch("pr_agent.commands.pr_description.load_yaml", wraps=load_yaml) as mock_load_yaml, patch(
            "pr_agent.commands.pr_description.get_logger"
        ) as mock_get_logger, pytest.raises(asyncio.CancelledError):
            await obj._prepare_prediction("gpt-4o")

        mock_load_yaml.assert_not_called()
        mock_get_logger.return_value.warning.assert_not_called()
        assert obj._described_chunks == {}
        assert settled == (["src/file1.py", "src/file3.py"] if async_calls else ["src/file1.py"])

    @pytest.mark.asyncio
    async def test_large_pr_all_fail_then_fallback_model_keeps_partial_result(self, monkeypatch):
        obj = _make_large_pr_instance()
        monkeypatch.setitem(get_settings().pr_description, "async_ai_calls", True)
        calls = []

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            calls.append((model, prompt, patches_diff))
            if model == "gpt-4o":
                raise TimeoutError("primary chunk failed")
            if prompt == "pr_description_only_description_prompts":
                return _header_prediction()
            if "file1" in patches_diff:
                return _file_prediction("src/file1.py")
            raise RuntimeError("fallback file2 failed")

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)
        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=_large_pr_chunks(),
        ), patch(
            "pr_agent.algo.pr_processing._get_all_models", return_value=["gpt-4o", "gpt-4o-mini"]
        ), patch(
            "pr_agent.algo.pr_processing._get_all_deployments", return_value=[None, None]
        ), patch(
            "pr_agent.algo.pr_processing.route_primary_model", return_value=None
        ):
            await retry_with_fallback_models(obj._prepare_prediction, ModelType.WEAK)

        assert [(model, prompt) for model, prompt, _ in calls] == [
            ("gpt-4o", "pr_description_only_files_prompts"),
            ("gpt-4o", "pr_description_only_files_prompts"),
            ("gpt-4o-mini", "pr_description_only_files_prompts"),
            ("gpt-4o-mini", "pr_description_only_files_prompts"),
            ("gpt-4o-mini", "pr_description_only_description_prompts"),
        ]
        assert obj.description_failed_chunk_count == 1
        assert obj.description_failed_files == ["src/file2.py"]

    def test_description_coverage_footer_names_failed_chunks_and_files(self):
        obj = _make_large_pr_instance()
        obj.description_failed_chunk_count = 1
        obj.description_total_chunk_count = 2
        obj.description_failed_files = ["src/file2.py"]

        footer = obj._get_description_coverage_footer()

        assert "1 of 2 file-description chunks failed or were incomplete" in footer
        assert "detailed summaries are unavailable" in footer
        assert "`src/file2.py`" in footer
        assert "<hr>" not in footer

    def test_description_coverage_footer_escapes_filename_code_span(self):
        obj = _make_large_pr_instance()
        obj.description_failed_chunk_count = 1
        obj.description_total_chunk_count = 1
        obj.description_failed_files = ["src/`quoted`\nfile.py"]

        footer = obj._get_description_coverage_footer()

        assert "- ``src/`quoted`\\nfile.py``" in footer

    @pytest.mark.asyncio
    async def test_prepare_prediction_normal_diff_uses_single_prompt(self):
        """Verify normal diff under token limit does NOT fall into the large-PR multi-patch path."""
        obj = _make_large_pr_instance()

        recorded_prompts = []

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            recorded_prompts.append((prompt, patches_diff))
            return """```yaml
type:
- Enhancement
title: |
  Normal PR Title
pr_files:
- filename: |
    src/file1.py
  changes_title: |
    Normal change
  label: |
    enhancement
```"""

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)

        with patch(
            "pr_agent.commands.pr_description.get_pr_diff", return_value="normal diff content"
        ) as mock_diff, patch("pr_agent.commands.pr_description.get_pr_diff_multiple_patchs") as mock_multi:
            await obj._prepare_prediction("gpt-4o")

            mock_diff.assert_called_once()
            mock_multi.assert_not_called()

        prompts_called = [p for p, _ in recorded_prompts]
        assert prompts_called == ["pr_description_prompt"]
        assert "pr_description_only_files_prompts" not in prompts_called
        assert "pr_description_only_description_prompts" not in prompts_called

    @pytest.mark.asyncio
    async def test_prepare_prediction_large_pr_with_diagram(self):
        """Verify changes_diagram in header prediction flows into final prediction and parsed data."""
        obj = _make_large_pr_instance([FilePatchInfo("", "", "", "src/file1.py")])
        obj.vars["enable_pr_diagram"] = True

        async def mock_get_prediction(model, patches_diff, prompt="pr_description_prompt"):
            if prompt == "pr_description_only_files_prompts":
                return """pr_files:
- filename: src/file1.py
  changes_title: Add diagram support
  changes_summary: Adds diagram support.
  label: enhancement"""
            elif prompt == "pr_description_only_description_prompts":
                return """type:
- Enhancement
title: Diagram PR
description: Adds mermaid diagram
changes_diagram: |
  ```mermaid
  flowchart LR
    A --> B
  ```"""
            raise ValueError(prompt)

        obj._get_prediction = AsyncMock(side_effect=mock_get_prediction)

        with patch("pr_agent.commands.pr_description.get_pr_diff", return_value=""), patch(
            "pr_agent.commands.pr_description.get_pr_diff_multiple_patchs",
            return_value=([["diff"]], [10], [], [], {}, [["src/file1.py"]]),
        ):
            await obj._prepare_prediction("gpt-4o")

        assert "changes_diagram:" in obj.prediction
        obj._prepare_data()
        assert "changes_diagram" in obj.data
        assert "```mermaid" in obj.data["changes_diagram"]
        assert [f["filename"].strip() for f in obj.data["pr_files"]] == ["src/file1.py"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prompt_name", [
        "pr_description_only_files_prompts",
        "pr_description_only_description_prompts",
    ])
    async def test_prompt_templates_render_with_strict_undefined(self, prompt_name):
        """Render both new prompts through the real _get_prediction() code path.

        Only ai_handler.chat_completion is mocked; the Jinja rendering with
        StrictUndefined happens for real, so a misspelled variable name would
        raise UndefinedError and fail the test.
        """
        obj = _make_large_pr_instance()
        # Set up an ai_handler whose chat_completion captures rendered prompts
        rendered = {}

        async def capture_chat(*, model, temperature, system, user):
            rendered["system"] = system
            rendered["user"] = user
            return ("type:\n- Enhancement\ntitle: stub", "stop")

        obj.ai_handler = MagicMock()
        obj.ai_handler.chat_completion = AsyncMock(side_effect=capture_chat)

        # Call the real _get_prediction which renders templates via StrictUndefined
        await obj._get_prediction("gpt-4o", "sample diff content", prompt=prompt_name)

        # Both system and user must have been rendered without StrictUndefined errors
        assert "system" in rendered and len(rendered["system"]) > 0
        assert "user" in rendered and len(rendered["user"]) > 0

        # Structural checks per prompt type
        if prompt_name == "pr_description_only_files_prompts":
            # Files-only prompt must request pr_files / FileDescription
            assert "pr_files" in rendered["system"] or "FileDescription" in rendered["system"]
            # Must receive the diff
            assert "sample diff content" in rendered["user"]
            # Must NOT request overall PR title/type/description as output fields
            assert "PRDescriptionHeaders" not in rendered["system"]
        else:
            # Description-only prompt must request header fields
            assert "PRDescriptionHeaders" in rendered["system"]
            assert "PRType" in rendered["system"]
            # Must receive the walkthrough as diff
            assert "sample diff content" in rendered["user"]
            # Must NOT request pr_files output
            assert "FileDescription" not in rendered["system"]
            assert "pr_files" not in rendered["system"].split("PRDescriptionHeaders")[1]

    def test_prompt_jinja_variables_match_production_vars(self):
        """Cross-check every Jinja variable referenced in both new prompts
        against the production self.vars keys from _make_large_pr_instance."""
        env = Environment(undefined=StrictUndefined, autoescape=True)
        settings = get_settings()
        production_vars = _make_large_pr_instance().vars
        # _get_prediction adds 'diff' from patches_diff, so ensure it's present
        production_vars["diff"] = "placeholder diff"

        for prompt_name in [
            "pr_description_only_files_prompts",
            "pr_description_only_description_prompts",
        ]:
            system_tpl = settings.get(prompt_name, {}).get("system", "")
            user_tpl = settings.get(prompt_name, {}).get("user", "")

            # These must not raise UndefinedError
            rendered_sys = env.from_string(system_tpl).render(production_vars)
            rendered_usr = env.from_string(user_tpl).render(production_vars)

            assert len(rendered_sys) > 0, f"{prompt_name} system rendered empty"
            assert len(rendered_usr) > 0, f"{prompt_name} user rendered empty"


def test_unprocessed_files_block_lists_up_to_limit():
    files = [f"path/{i}.py" for i in range(60)]
    block = _build_unprocessed_files_block(files, "Additional files:")
    assert block.count("\n- path/") == 50
    assert block.endswith("... and 10 more")


def test_unprocessed_files_block_reports_the_exact_remainder():
    # Regression: the previous loop appended the (limit+1)-th file before clipping,
    # so it listed 51 files yet reported "and 1 more", an off-by-one in both counts.
    files = [f"path/{i}.py" for i in range(51)]
    block = _build_unprocessed_files_block(files, "Additional files:")
    assert block.count("\n- path/") == 50
    assert block.endswith("... and 1 more")
    assert len(block.split("\n- path/")) - 1 == 50


def test_unprocessed_files_block_shows_everything_within_the_budget():
    files = [f"path/{i}.py" for i in range(50)]
    block = _build_unprocessed_files_block(files, "Additional files:")
    assert block.count("\n- path/") == 50
    assert "... and " not in block
