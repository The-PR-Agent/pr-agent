"""Decide whether a `/review` run may approve the commit it reviewed (issue #4698)."""


def approval_allowed(*, review_completed, verdict, model_merge_recommendation, model_risk_level, is_incremental,
                     unreviewed_file_count, failed_chunk_count, partial_review_error,
                     state_blocked) -> tuple[bool, str]:
    """Return whether the run may approve, and the first reason it may not.

    Every input must pass. Anything missing or unexpected refuses, so the caller can dismiss
    an earlier approval whenever this returns False.
    """
    for name, value in (("review_completed", review_completed), ("is_incremental", is_incremental),
                        ("state_blocked", state_blocked)):
        if not isinstance(value, bool):
            return False, f"{name} must be a boolean, got {type(value).__name__}"
    for name, value in (("unreviewed_file_count", unreviewed_file_count), ("failed_chunk_count", failed_chunk_count)):
        # bool is an int subclass, and a True count would otherwise read as one file.
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return False, f"{name} must be a non-negative integer, got {value!r}"
    if not review_completed:
        return False, "the review did not complete"
    if verdict != "no_concerns_found":
        return False, f"computed verdict is {verdict or 'unavailable'}"
    if not all(isinstance(value, str) and value for value in (model_merge_recommendation, model_risk_level)):
        return False, "the model did not return both a merge recommendation and a risk level"
    if is_incremental:
        return False, "incremental reviews do not cover the whole pull request"
    if unreviewed_file_count or failed_chunk_count or partial_review_error is not None:
        return False, "part of the diff was not reviewed"
    if state_blocked:
        return False, "review finding state could not be updated"
    return True, "all approval conditions passed"
