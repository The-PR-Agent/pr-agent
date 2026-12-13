"""Regression guard for unreachable code.

Every function and method defined in pr_agent/ must be referenced somewhere in
pr_agent/ or docs/. References from tests/ do not count: a helper that only its
own tests call is dead code and must be removed, not kept alive by its tests.
Detection is deliberately conservative: entry points that are named from outside
Python (route handlers, Lambda handlers) and members of third-party interfaces
called by the library that owns them are recorded in the allowlist with a note
pointing at the caller.

Abstract methods, properties, validators and dunders are skipped: they are
reached through the interface or the descriptor protocol rather than by name.

Adding a definition nothing calls fails this test, so the dead-code ledger
cleared in #3182 cannot silently regrow.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PR_AGENT_SOURCE = ROOT / "pr_agent"
# tests/ is deliberately absent: a helper referenced only from tests is dead code.
SEARCH_ROOTS = (ROOT / "pr_agent", ROOT / "docs")
SEARCH_SUFFIXES = (".py", ".md", ".toml", ".yaml", ".yml")

# Decorators that mark a definition as reachable from outside Python.
_ENTRY_POINT_DECORATORS = (
    "get", "post", "put", "delete", "patch", "route", "head", "options",
    "on_event", "exception_handler", "middleware", "websocket",
)
# Decorators after which the name is reached through the descriptor protocol.
_INDIRECT_DECORATORS = ("property", "setter", "deleter", "validator", "abstractmethod")

# Definitions with no in-repo reference that are nonetheless live. Each entry
# documents what calls it.
_ALLOWLIST = {
    ("pr_agent/servers/github_lambda_webhook.py", "lambda_handler"):
        "AWS Lambda entry point, named in docker/Dockerfile.lambda",
    ("pr_agent/servers/gitlab_lambda_webhook.py", "lambda_handler"):
        "AWS Lambda entry point, named in docker/Dockerfile.lambda",
    ("pr_agent/algo/ai_handlers/agent_ai_handler.py", "from_settings"): "Staged direct OpenAI handler factory.",
    ("pr_agent/algo/ai_handlers/cloud_auth.py", "get_aws_security_credentials"):
        "google.auth.aws.AwsSecurityCredentialsSupplier interface method, called by google-auth",
    ("pr_agent/algo/ai_handlers/cloud_auth.py", "get_aws_region"):
        "google.auth.aws.AwsSecurityCredentialsSupplier interface method, called by google-auth",
    ("pr_agent/algo/ai_handlers/providers/gemini_developer.py", "_generate"): "Required LangChain model hook.",
    ("pr_agent/algo/ai_handlers/providers/bedrock_converse.py", "_generate"): "Required LangChain model hook.",
    ("pr_agent/algo/ai_handlers/providers/openai_text_completions.py", "_generate"): "Required LangChain model hook.",
    ("pr_agent/algo/ai_handlers/providers/ollama_generate.py", "_generate"): "Required LangChain model hook.",
    ("pr_agent/mosaico/observability.py", "langfuse_parent"): "Staged MOSAICO parent span for model attempts.",
    ("pr_agent/telemetry/langfuse_exporter.py", "from_host_environment"): "Staged Langfuse wiring factory.",
    ("pr_agent/telemetry/langsmith_attempt.py", "open_langsmith_tracing"): "Staged LangSmith wiring factory.",
}


def _is_skipped(node) -> bool:
    name = node.name
    if name.startswith("__") and name.endswith("__"):
        return True
    for decorator in node.decorator_list:
        rendered = ast.unparse(decorator)
        attribute = rendered.split("(")[0].split(".")[-1]
        if any(marker in rendered for marker in _INDIRECT_DECORATORS):
            return True
        if "." in rendered and attribute in _ENTRY_POINT_DECORATORS:
            return True
    return False


def _definitions() -> dict[tuple[str, str], int]:
    """Map (relative path, name) to the line the definition starts on."""
    found = {}
    for path in sorted(PR_AGENT_SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if _is_skipped(node):
                continue
            found.setdefault(
                (path.relative_to(ROOT).as_posix(), node.name), node.lineno
            )
    return found


def _corpus(roots: tuple[Path, ...] = SEARCH_ROOTS) -> list[str]:
    # This file names every allowlisted definition, so reading it would make
    # each of them look referenced.
    this_file = Path(__file__).resolve()
    texts = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in SEARCH_SUFFIXES:
                continue
            if path.resolve() == this_file:
                continue
            texts.append(path.read_text(encoding="utf-8", errors="ignore"))
    return texts


_DEFINITION_PATTERN = r"[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+{}\b"
_WORD = re.compile(r"\w+")
_DEFINITION = re.compile(_DEFINITION_PATTERN.format(r"(\w+)"))


def _is_referenced(name: str, corpus: list[str]) -> bool:
    occurrence = re.compile(r"\b" + re.escape(name) + r"\b")
    definition = re.compile(_DEFINITION_PATTERN.format(re.escape(name)))
    for text in corpus:
        if name not in text:
            continue
        for match in occurrence.finditer(text):
            line_start = text.rfind("\n", 0, match.start()) + 1
            if definition.match(text, line_start):
                continue
            return True
    return False


def _referenced_names(corpus: list[str], names: set[str]) -> set[str]:
    # Index references once, preserving the original whole-word and
    # definition-line exclusions. Some Unicode identifiers contain non-word
    # characters; retain the original matcher for those.
    word_names = {name for name in names if _WORD.fullmatch(name)}
    referenced = set()
    for text in corpus:
        for line in text.split("\n"):
            words = word_names.intersection(_WORD.findall(line))
            if words:
                definition = _DEFINITION.match(line)
                if definition:
                    words.discard(definition[1])
                referenced.update(words)
    return referenced | {name for name in names - word_names if _is_referenced(name, corpus)}


@pytest.mark.parametrize(("corpus", "expected"), [
    (["other()"], False),
    (["def target(): pass\nasync def target(): pass\nclass target: pass\n"], False),
    (["target_helper() _target() target2()"], False),
    (["étarget() targeté()"], False),
    (["target()"], True),
    (["other()", "def target(): pass\n", "target()"], True),
    (["def target():\r\n    return target()\r\n"], True),
])
def test_is_referenced_preserves_match_rules(corpus, expected):
    assert _is_referenced("target", corpus) is expected
    assert ("target" in _referenced_names(corpus, {"target"})) is expected


def test_reference_index_preserves_definition_line_and_unicode_rules():
    corpus = ["def target(): other(target)\n", "def x\u0338y(): pass\n", "def f(): x\u0338y()\n"]
    names = {"target", "other", "x\u0338y", "f"}
    assert _referenced_names(corpus, names) == {"other", "x\u0338y"}
    assert _referenced_names(corpus, names) == {name for name in names if _is_referenced(name, corpus)}


def test_reference_index_agrees_across_definition_forms():
    names = {"target", "other", "é", "x\u0338y"}
    for prefix in ("", "def ", "async def ", "class ", "\tasync\tdef\t"):
        for name in sorted(names):
            for suffix in ("(): pass", "(): other(target)", "\r\n    return other", "_suffix", "\u2028other"):
                corpus = [f"{prefix}{name}{suffix}"]
                expected = {candidate for candidate in names if _is_referenced(candidate, corpus)}
                assert _referenced_names(corpus, names) == expected, corpus


def test_search_roots_exclude_tests():
    """A helper referenced only from tests/ is dead code and must not be kept alive by its tests (#4690)."""
    assert all(root.name != "tests" for root in SEARCH_ROOTS)


def test_helper_referenced_only_from_tests_is_dead(tmp_path):
    """A definition whose sole reference lives under tests/ is reported as unreachable (#4690)."""
    source = tmp_path / "pr_agent"
    source.mkdir()
    (source / "tool.py").write_text("def helper_only_tests_call():\n    return 1\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_tool.py").write_text("from pr_agent.tool import helper_only_tests_call\n")

    assert not _referenced_names(_corpus((source,)), {"helper_only_tests_call"})
    # Control: with tests/ in the corpus the same helper looks referenced.
    assert _referenced_names(_corpus((source, tests)), {"helper_only_tests_call"}) == {"helper_only_tests_call"}


def test_every_definition_is_reachable_or_allowlisted():
    definitions = _definitions()
    referenced = _referenced_names(_corpus(), {name for _, name in definitions})
    unreferenced = {location for location in definitions if location[1] not in referenced}
    allowlisted = set(_ALLOWLIST)

    assert unreferenced <= allowlisted, (
        "definitions in pr_agent/ have no reference in pr_agent/ or docs/ "
        "(references from tests/ do not count); "
        f"remove them or allowlist them: {sorted(unreferenced - allowlisted)}"
    )
    assert allowlisted - unreferenced == set(), (
        "allowlist has stale entries (those definitions are now referenced or no "
        f"longer present): {sorted(allowlisted - unreferenced)}"
    )
