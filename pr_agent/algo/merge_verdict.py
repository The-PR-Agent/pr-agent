"""Compute /review's published merge recommendation from deterministic checks.

The model describes what it found, but a clean recommendation is only trustworthy when
facts it cannot see agree: CI on the reviewed head, a head that is current with its base,
human authors, no sensitive paths or risky shapes, and a bounded diff. A check that cannot
be evaluated fails, so a provider that does not expose it cannot publish
`no_concerns_found`. The model's own recommendation and risk level may only veto a clean
result, never raise a blocked one.
"""

from __future__ import annotations

import html
from typing import Any

from pr_agent.algo.deterministic_risk import build_risk_checks
from pr_agent.algo.git_patch_processing import count_patch_lines, to_hunk_only_patch
from pr_agent.algo.i18n import t
from pr_agent.config_loader import get_settings

MERGE_RECOMMENDATIONS = ("no_concerns_found", "needs_review", "changes_required")
RISK_LEVELS = ("low", "medium", "high")
DEFAULT_MAX_CHANGED_LINES = 100
_RECOMMENDATION_RANK = {value: rank for rank, value in enumerate(MERGE_RECOMMENDATIONS)}
_RISK_RANK = {value: rank for rank, value in enumerate(RISK_LEVELS)}
_RANK_RECOMMENDATION = dict(enumerate(MERGE_RECOMMENDATIONS))

_UNSET = object()


_CI_STATUSES = ("passed", "failed", "pending", "none")


def _check(name: str, passed: bool, detail: str, name_key: str = "", detail_key: str = "",
           detail_params: dict | None = None) -> dict:
    """Build one check row. `name` and `detail` stay the stable English consumed by `decided_by` and tests;
    the catalog keys let the renderer localize the row without renaming the stored values.
    """
    return {"name": name, "passed": passed, "detail": detail,
            "name_key": name_key, "detail_key": detail_key, "detail_params": detail_params or {}}


def _read_provider_check(git_provider: Any, method_name: str) -> Any:
    """Call one optional provider capability, treating an error as unavailable."""
    method = getattr(git_provider, method_name, None)
    if not callable(method):
        return None
    try:
        return method()
    except Exception:
        return None


def _ci_check(git_provider: Any) -> dict:
    name_key = "merge_verdict.check_ci_on_reviewed_head"
    status = _read_provider_check(git_provider, "get_head_ci_status")
    if status == "passed":
        return _check("CI on reviewed head", True, "passed", name_key, "merge_verdict.ci_passed")
    if status is None:
        return _check("CI on reviewed head", False, "status unavailable", name_key,
                      "merge_verdict.status_unavailable")
    detail = str(status)
    detail_key = f"merge_verdict.ci_{detail}" if detail in _CI_STATUSES else ""
    return _check("CI on reviewed head", False, detail, name_key, detail_key)


def _staleness_check(git_provider: Any) -> dict:
    name_key = "merge_verdict.check_head_current_with_base"
    stale = _read_provider_check(git_provider, "is_head_stale_against_base")
    if stale is False:
        return _check("Head is current with its base", True, "up to date", name_key, "merge_verdict.head_up_to_date")
    if stale is True:
        return _check("Head is current with its base", False, "base branch changed the reviewed files",
                      name_key, "merge_verdict.head_base_changed_files")
    return _check("Head is current with its base", False, "status unavailable", name_key,
                  "merge_verdict.status_unavailable")


def _authors_check(git_provider: Any) -> dict:
    name_key = "merge_verdict.check_human_authors"
    human = _read_provider_check(git_provider, "are_all_authors_human")
    if human is True:
        return _check("Human authors", True, "all authors are human", name_key, "merge_verdict.authors_all_human")
    if human is False:
        return _check("Human authors", False, "bot or unlinked author", name_key,
                      "merge_verdict.authors_bot_or_unlinked")
    return _check("Human authors", False, "status unavailable", name_key, "merge_verdict.status_unavailable")


def _risk_check(diff_files: list | None, risk_checks: Any) -> dict:
    name_key = "merge_verdict.check_no_sensitive_changes"
    if risk_checks is _UNSET:
        try:
            risk_checks = build_risk_checks(diff_files, include_clean=True)
        except Exception:
            risk_checks = None
    if not isinstance(risk_checks, dict) or not isinstance(risk_checks.get("has_findings"), bool):
        return _check("No sensitive paths or risky changes", False, "risk checks unavailable", name_key,
                      "merge_verdict.risk_checks_unavailable")
    if risk_checks["has_findings"]:
        count = sum(len(risk_checks.get(key) or []) for key in ("sensitive_paths", "risky_shapes", "deleted_files"))
        return _check("No sensitive paths or risky changes", False, f"{count} finding(s)", name_key,
                      "merge_verdict.risk_findings_count", {"count": count})
    return _check("No sensitive paths or risky changes", True, "none detected", name_key,
                  "merge_verdict.risk_none_detected")


def count_changed_lines(diff_files: list | None) -> int | None:
    """Count added and removed lines across the diff, or None when a patch cannot be counted."""
    if not isinstance(diff_files, (list, tuple)):
        return None
    total = 0
    for file in diff_files:
        if isinstance(file, dict) and (file.get("too_large") is True or file.get("collapsed") is True):
            return None
        if isinstance(file, dict):
            plus = file.get("additions", -1)
            minus = file.get("deletions", -1)
        else:
            plus = getattr(file, "num_plus_lines", -1)
            minus = getattr(file, "num_minus_lines", -1)
            if not isinstance(plus, int) or plus < 0:
                plus = getattr(file, "additions", -1)
            if not isinstance(minus, int) or minus < 0:
                minus = getattr(file, "deletions", -1)
        if isinstance(plus, int) and plus >= 0 and isinstance(minus, int) and minus >= 0:
            total += plus + minus
            continue
        patch = file.get("patch", file.get("diff")) if isinstance(file, dict) else getattr(file, "patch", None)
        if patch is None:
            return None
        try:
            if isinstance(file, dict):
                patch = to_hunk_only_patch(patch)
            counted = count_patch_lines(patch)
        except Exception:
            return None
        total += sum(counted)
    return total


def _max_changed_lines() -> int | None:
    value = get_settings().pr_reviewer.get("max_changed_lines", DEFAULT_MAX_CHANGED_LINES)
    if isinstance(value, bool):
        return None
    try:
        cap = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return cap if cap >= 0 else None


def _changed_lines_check(diff_files: list | None, cap: int | None = None) -> dict:
    name_key = "merge_verdict.check_changed_lines_within_cap"
    cap = _max_changed_lines() if cap is None else cap
    if cap is None:
        return _check("Changed lines within cap", False, "cap is invalid", name_key,
                      "merge_verdict.changed_lines_cap_invalid")
    total = count_changed_lines(diff_files)
    if total is None:
        return _check("Changed lines within cap", False, "changed lines unavailable", name_key,
                      "merge_verdict.changed_lines_unavailable")
    params = {"total": total, "cap": cap}
    if total <= cap:
        return _check("Changed lines within cap", True, f"{total} changed lines (cap {cap})", name_key,
                      "merge_verdict.changed_lines_within_cap", params)
    return _check("Changed lines within cap", False, f"{total} changed lines exceeds cap {cap}", name_key,
                  "merge_verdict.changed_lines_over_cap", params)


def _model_recommendation(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in _RECOMMENDATION_RANK else None


def _model_risk(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in _RISK_RANK else None


def compute_merge_verdict(git_provider: Any,
                          diff_files: list | None,
                          model_recommendation: Any = None,
                          model_risk_level: Any = None,
                          risk_checks: Any = _UNSET,
                          max_changed_lines: int | None = None) -> dict:
    """Return the deterministic recommendation plus the checks that decided it.

    `risk_checks` lets the caller reuse the row already built for the review, so the diff
    is not scanned twice. Passing `max_changed_lines` overrides the configured cap.
    """
    checks = [
        _ci_check(git_provider),
        _staleness_check(git_provider),
        _authors_check(git_provider),
        _risk_check(diff_files, risk_checks),
        _changed_lines_check(diff_files, max_changed_lines),
    ]
    failures = [check["name"] for check in checks if not check["passed"]]
    base_rank = 0 if not failures else _RECOMMENDATION_RANK["needs_review"]

    recommendation = _model_recommendation(model_recommendation)
    risk = _model_risk(model_risk_level)
    if model_recommendation is None:
        recommendation_rank = 0
    elif recommendation is None:
        recommendation_rank = _RECOMMENDATION_RANK["needs_review"]
    else:
        recommendation_rank = _RECOMMENDATION_RANK[recommendation]
    if model_risk_level is None:
        risk_rank = 0
    elif risk is None:
        risk_rank = _RECOMMENDATION_RANK["needs_review"]
    else:
        risk_rank = _RISK_RANK[risk]

    vetoes = []
    if recommendation_rank > base_rank:
        detail = recommendation or "unrecognized value; needs_review"
        detail_key = (f"merge_verdict.recommendation_{recommendation}" if recommendation
                      else "merge_verdict.model_value_unrecognized")
        vetoes.append(f"model merge recommendation: {detail}")
        checks.append(_check("Model merge recommendation", False, detail,
                             "merge_verdict.check_model_merge_recommendation", detail_key))
    if risk_rank > base_rank:
        detail = risk or "unrecognized value; needs_review"
        detail_key = (f"merge_verdict.risk_{risk}" if risk else "merge_verdict.model_value_unrecognized")
        vetoes.append(f"model risk level: {detail}")
        checks.append(_check("Model risk level", False, detail,
                             "merge_verdict.check_model_risk_level", detail_key))

    final_rank = max(base_rank, recommendation_rank, risk_rank)
    return {
        "recommendation": _RANK_RECOMMENDATION[final_rank],
        "checks": checks,
        "decided_by": failures + vetoes,
    }


def _localized(catalog_key: Any, params: dict, fallback: str) -> str:
    """Return the catalog text in the response language; checks without a known key render their stored English."""
    if not isinstance(catalog_key, str) or not catalog_key:
        return fallback
    try:
        return t(catalog_key, **params)
    except KeyError:
        return fallback


def render_merge_recommendation_checks(checks: Any, gfm_supported: bool) -> str:
    """Render the deterministic checks that decided the published recommendation, in the response language."""
    if not isinstance(checks, list):
        return ""
    lines = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        name = str(check.get("name") or "").strip()
        if not name:
            continue
        detail = str(check.get("detail") or "").strip()
        params = check.get("detail_params") if isinstance(check.get("detail_params"), dict) else {}
        name_text = _localized(check.get("name_key"), params, name)
        detail_text = _localized(check.get("detail_key"), params, detail)
        mark = "✅" if check.get("passed") is True else "⚠️"
        text = f"{html.escape(name_text)}: {html.escape(detail_text)}" if detail_text else html.escape(name_text)
        lines.append(f"{mark} {text}")
    if not lines:
        return ""
    heading = t("merge_verdict.checks_heading")
    if gfm_supported:
        return (f"<tr><td><strong>{heading}</strong><br>\n"
                + "<br>\n".join(lines) + "\n</td></tr>\n")
    return f"### {heading}\n\n" + "\n".join(f"- {line}" for line in lines) + "\n\n"
