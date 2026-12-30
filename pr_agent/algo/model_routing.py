"""Route a small pull request to a cheaper primary model.

The [model_routing] settings hold an ordered list of rules, each naming a model and the largest
pull request it takes, measured in diff hunks, changed files, or supplied patch characters.
These sizes come from the provider's diff and do not depend on a model's tokenizer.
"""
from __future__ import annotations

from pr_agent.algo.types import FilePatchInfo
from pr_agent.algo.utils import ModelType
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger


def count_hunks(diff_files: list[FilePatchInfo]) -> int:
    """Count the diff hunks across the files. A patch without hunk headers still counts as one."""
    total = 0
    for diff_file in diff_files:
        patch = getattr(diff_file, "patch", "") or ""
        if not patch or patch.isspace():
            continue
        # Git delimits diff lines with LF; other separators may occur in source text.
        total += (patch.count("\n@@") + patch.startswith("@@")) or 1
    return total


def count_patch_chars(diff_files: list[FilePatchInfo]) -> int | None:
    """Count literal supplied patch characters, or return None for untrustworthy patches."""
    total = 0
    for diff_file in diff_files:
        patch = getattr(diff_file, "patch", None)
        if getattr(diff_file, "content_fetch_failed", False) or not isinstance(patch, str):
            return None
        total += len(patch)
    return total


def _limit(rule, key: str) -> int | None:
    value = rule.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    return int(value)


def configured_model_routing_rules(settings, *, warn: bool = False):
    """Yield usable rule models, deployments and limits in configured order."""
    if not settings.get("model_routing.enable", False):
        return
    global_deployment_id = settings.get("openai.deployment_id", None)
    for rule in settings.get("model_routing.rules", None) or []:
        try:
            model = rule.get("model")
            deployment_id = rule.get("deployment_id") or None
            max_hunks = _limit(rule, "max_hunks")
            max_files = _limit(rule, "max_files")
            max_patch_chars = _limit(rule, "max_patch_chars")
        except (AttributeError, TypeError, ValueError, OverflowError):
            model = max_hunks = max_files = max_patch_chars = None
        if not isinstance(model, str) or not model.strip() or all(
            limit is None for limit in (max_hunks, max_files, max_patch_chars)
        ):
            if warn:
                get_logger().warning(f"Ignoring model routing rule without a model or a limit: {rule}")
            continue
        if global_deployment_id and not deployment_id:
            if warn:
                get_logger().warning(f"Model routing rule for '{model}' has no deployment_id while "
                                     f"openai.deployment_id is set, skipping it")
            continue
        yield model, deployment_id, max_hunks, max_files, max_patch_chars


def route_primary_model(model_type: ModelType, git_provider) -> tuple[str, str | None] | None:
    """Return the (model, deployment_id) a routing rule picks for this pull request.

    None keeps the configured primary. Only a call for the regular model is routed: a command that
    asked for the weak or the reasoning tier made that choice deliberately. Rules are checked in
    order and the first one whose limits the pull request fits wins.
    """
    if model_type != ModelType.REGULAR or git_provider is None:
        return None
    settings = get_settings()
    if not settings.get("model_routing.enable", False):
        return None
    rules = settings.get("model_routing.rules", None) or []
    if not rules:
        return None

    diff_files = git_provider.get_diff_files()
    num_files = len(diff_files)
    num_hunks = None
    num_patch_chars = None
    patch_chars_computed = False
    for model, deployment_id, max_hunks, max_files, max_patch_chars in configured_model_routing_rules(
        settings, warn=True,
    ):
        if max_files is not None and num_files > max_files:
            continue
        if max_patch_chars is not None:
            if not patch_chars_computed:
                num_patch_chars = count_patch_chars(diff_files)
                patch_chars_computed = True
                if num_patch_chars is None:
                    get_logger().warning(
                        "Patch character count is unknown; skipping character-limited model routing rules"
                    )
            if num_patch_chars is None or num_patch_chars > max_patch_chars:
                continue
        if max_hunks is not None:
            if num_hunks is None:
                num_hunks = count_hunks(diff_files)
            if num_hunks > max_hunks:
                continue
        size = f"{num_hunks} hunks in {num_files} files" if num_hunks is not None else f"{num_files} files"
        if num_patch_chars is not None:
            size += f", {num_patch_chars} patch characters"
        get_logger().info(f"Model routing: {size}, using '{model}' as the primary model")
        return model, deployment_id

    size = f"{num_hunks} hunks in {num_files} files" if num_hunks is not None else f"{num_files} files"
    if num_patch_chars is not None:
        size += f", {num_patch_chars} patch characters"
    get_logger().info(f"Model routing: {size} fit no rule, keeping the configured primary model")
    return None
