from copy import deepcopy
from types import SimpleNamespace

import pytest
from requests.exceptions import Timeout

from pr_agent.algo.git_patch_processing import check_if_hunk_lines_matches_to_file, extend_patch
from pr_agent.commands import pr_reviewer as pr_reviewer_module
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings, safe_request_cycle_context
from pr_agent.git_providers.github_provider import GithubProvider

SETTINGS_PATCH = (
    "@@ -1,4 +1,3 @@\n"
    "-# legacy settings\n"
    ' HOST = "localhost"\n'
    " PORT = 8080\n"
    " RETRIES = 3\n"
)
SETTINGS_BASE = (
    "# legacy settings\n"
    'HOST = "localhost"\n'
    "PORT = 8080\n"
    "RETRIES = 3\n"
    "TIMEOUT = 30\n"
    "BACKOFF = 2\n"
    'LOG_LEVEL = "INFO"\n'
)
SETTINGS_TARGET_TIP = SETTINGS_BASE.replace("# legacy settings\n", "")
SETTINGS_HEAD = SETTINGS_BASE.replace("# legacy settings\n", "")

PRICE_PATCH = (
    "@@ -1,3 +1,4 @@\n"
    '+"\"\"\"Pricing.\"\"\"\n'
    " def price(x):\n"
    "     tax = 1\n"
    "     subtotal = x + tax\n"
)
PRICE_BASE = (
    "def price(x):\n"
    "    tax = 1\n"
    "    subtotal = x + tax\n"
    "    return subtotal\n"
)
PRICE_TARGET_TIP = (
    "def price(x: int):\n"
    "    tax = 1\n"
    "    subtotal = x + tax\n"
    "    return subtotal * 2\n"
)
PRICE_HEAD = '"""Pricing."""\n' + PRICE_BASE


@pytest.mark.parametrize(
    ("original_lines", "patch_lines", "expected"),
    [
        (
            ["# legacy settings\n", 'HOST = "localhost"\n'],
            ["@@ -1,2 +1,1 @@\n", "-# legacy settings\n", ' HOST = "localhost"\n'],
            True,
        ),
        (
            ['HOST = "localhost"\n', "PORT = 8080\n"],
            ["@@ -1,2 +1,1 @@\n", "-# legacy settings\n", ' HOST = "localhost"\n'],
            False,
        ),
    ],
    ids=["matching-deletion", "mismatched-deletion"],
)
def test_hunk_validation_checks_leading_deletion_payload(original_lines, patch_lines, expected):
    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 1) is expected


def test_hunk_validation_skips_leading_addition_but_checks_following_context():
    original_lines = PRICE_BASE.splitlines(keepends=True)
    patch_lines = PRICE_PATCH.splitlines(keepends=True)

    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 1) is True

    original_lines[0] = "def price(x: int):\n"
    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 1) is False


def test_hunk_validation_checks_non_leading_original_file_consuming_lines():
    original_lines = ["keep\n", "old\n", "tail\n"]
    patch_lines = ["@@ -1,3 +1,2 @@\n", " keep\n", "-wrong\n", " tail\n"]

    assert check_if_hunk_lines_matches_to_file(0, original_lines, patch_lines, 1) is False


def test_extend_patch_skips_deletion_first_hunk_when_fallback_base_does_not_match():
    extended = extend_patch(
        SETTINGS_TARGET_TIP,
        SETTINGS_PATCH,
        patch_extra_lines_before=5,
        patch_extra_lines_after=1,
        filename="settings.py",
        new_file_str=SETTINGS_HEAD,
    )

    lines = extended.strip().splitlines()
    assert lines[0].rstrip() == "@@ -1,4 +1,3 @@"
    assert lines[1:] == SETTINGS_PATCH.strip().splitlines()[1:]
    assert "BACKOFF = 2" not in extended


def test_extend_patch_still_extends_when_deletion_matches_original_file():
    extended = extend_patch(
        SETTINGS_BASE,
        SETTINGS_PATCH,
        patch_extra_lines_before=5,
        patch_extra_lines_after=1,
        filename="settings.py",
        new_file_str=SETTINGS_HEAD,
    )

    assert "@@ -1,5 +1,4 @@" in extended
    assert "4  BACKOFF = 2" not in extended
    assert " TIMEOUT = 30" in extended


class _PromptCaptured(BaseException):
    pass


def _review_prompt(monkeypatch, patch, base_file, head_file, *, timeout):
    base_sha = "base-sha"
    head_sha = "head-sha"
    contents = {base_sha: base_file, head_sha: head_file}

    provider = GithubProvider.__new__(GithubProvider)
    provider.repo = "example/sample"
    provider.git_files = [
        SimpleNamespace(
            filename="settings.py",
            patch=patch,
            status="modified",
            additions=1,
            deletions=1,
        )
    ]
    provider.pr = SimpleNamespace(
        base=SimpleNamespace(sha=base_sha),
        head=SimpleNamespace(sha=head_sha),
        title="Update settings",
        body="",
        number=1,
    )
    provider.incremental = SimpleNamespace(is_incremental=False)
    provider.diff_files = None
    provider.repo_obj = SimpleNamespace()
    if timeout:
        provider.repo_obj.compare = lambda *args, **kwargs: (_ for _ in ()).throw(Timeout("compare"))
    else:
        provider.repo_obj.compare = lambda *args, **kwargs: SimpleNamespace(
            merge_base_commit=SimpleNamespace(sha=base_sha)
        )
    provider.repo_obj.get_contents = lambda *args, **kwargs: SimpleNamespace(decoded_content=b"")
    provider._prefetch_revision_contents = lambda reads: None
    provider._get_pr_file_content = lambda file, sha, path=None, **kwargs: contents[sha]
    provider.get_languages = lambda: {"Python": 100}
    provider.get_pr_description = lambda **kwargs: ("", [])
    provider.get_pr_branch = lambda: "feature"
    provider.get_num_of_files = lambda: 1
    provider.get_commit_messages = lambda *args, **kwargs: "change"

    captured = []

    class CaptureAI:
        def __init__(self):
            self.main_pr_language = None

        async def chat_completion(self, **kwargs):
            captured.append(kwargs["user"])
            raise _PromptCaptured

    monkeypatch.setattr(pr_reviewer_module, "get_git_provider_with_context", lambda url: provider)
    monkeypatch.setattr(pr_reviewer_module, "build_repo_context", lambda provider: "")

    # PRReviewer mutates nested settings during initialization; keep those changes off global settings.
    with safe_request_cycle_context({"settings": deepcopy(get_settings(use_context=False))}):
        settings = get_settings()
        settings.set("config.git_provider", "local")
        settings.set("config.publish_output", False)
        settings.set("config.model", "gpt-4o")
        settings.set("config.allow_dynamic_context", True)
        settings.set("config.patch_extra_lines_before", 5)
        settings.set("config.patch_extra_lines_after", 1)

        reviewer = PRReviewer(
            "https://github.com/example/sample/pull/1",
            args=[],
            ai_handler=CaptureAI,
        )
        with pytest.raises(_PromptCaptured):
            import asyncio

            asyncio.run(reviewer._prepare_prediction("gpt-4o"))

    assert len(captured) == 1
    return captured[0]


def test_github_merge_base_timeout_does_not_add_wrong_deletion_context_to_review_prompt(monkeypatch):
    prompt = _review_prompt(
        monkeypatch, SETTINGS_PATCH, SETTINGS_TARGET_TIP, SETTINGS_HEAD, timeout=True
    )

    assert '1  HOST = "localhost"' in prompt
    assert "4  BACKOFF = 2" not in prompt
    assert "-# legacy settings" in prompt


def test_github_merge_base_success_keeps_deletion_context_extension(monkeypatch):
    prompt = _review_prompt(
        monkeypatch, SETTINGS_PATCH, SETTINGS_BASE, SETTINGS_HEAD, timeout=False
    )

    assert "4  TIMEOUT = 30" in prompt
    assert "BACKOFF = 2" not in prompt


def test_github_merge_base_timeout_does_not_add_wrong_addition_context_to_review_prompt(monkeypatch):
    prompt = _review_prompt(
        monkeypatch, PRICE_PATCH, PRICE_TARGET_TIP, PRICE_HEAD, timeout=True
    )

    assert "def price(x):" in prompt
    assert "return subtotal * 2" not in prompt


def test_github_merge_base_success_keeps_addition_context_extension(monkeypatch):
    prompt = _review_prompt(
        monkeypatch, PRICE_PATCH, PRICE_BASE, PRICE_HEAD, timeout=False
    )

    assert any(line.startswith("5 ") and line.endswith("return subtotal") for line in prompt.splitlines())
    assert "return subtotal * 2" not in prompt
