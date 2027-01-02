"""Bitbucket Cloud review comment metadata and revision guards."""

import hashlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass


def account(user: dict | None) -> str:
    value = user.get("account_id") if isinstance(user, dict) else None
    return value.strip().casefold() if isinstance(value, str) else ""


def revision(pr: dict) -> tuple[str, str]:
    pair = (pr["source"]["commit"]["hash"], pr["destination"]["commit"]["hash"])
    if pr.get("state") != "OPEN" or not all(isinstance(sha, str) and sha.strip() for sha in pair):
        raise ValueError("Missing revision or closed pull request")
    return pair


@dataclass(frozen=True)
class ReviewThread:
    opener: dict
    replies: list[dict]
    status: str

    @property
    def body(self) -> str:
        return self.opener["content"]["raw"]


def review_threads(comments: list[dict], bot: str) -> dict[int, ReviewThread]:
    """Group all pages before interpreting parent IDs. Unknown resolvers are never dismissals."""
    if not bot:
        raise ValueError("Missing authenticated account")
    children = defaultdict(list)
    by_id = {}
    for item in comments:
        key = item["id"]
        if type(key) is not int or key <= 0 or key in by_id:
            raise ValueError("Invalid or duplicate comment ID")
        by_id[key] = item
        if item.get("parent") is not None:
            parent = item["parent"]["id"]
            if type(parent) is not int:
                raise ValueError("Invalid parent ID")
            children[parent].append(item)

    result = {}
    for key, item in by_id.items():
        if (item.get("parent") is not None or not item.get("inline") or item.get("deleted")
                or item.get("pending") or account(item.get("user")) != bot.casefold()):
            continue
        replies = children[key].copy()
        for reply in replies:
            replies.extend(children[reply["id"]])
        resolution = item.get("resolution")
        status = "open"
        if resolution is not None:
            resolver = account(resolution.get("user"))
            status = "unknown" if not resolver else "auto_resolved" if resolver == bot.casefold() else "resolved"
        result[key] = ReviewThread(item, replies, status)
    return result


def resolve_thread(comment_id: int, expected: tuple[str, str], get_revision: Callable,
                   read_thread: Callable, post: Callable, bot: str) -> bool:
    """Return True only for a newly verified write. Bitbucket has no conditional resolve."""
    if type(comment_id) is not int or comment_id <= 0 or not bot:
        return False
    thread = read_thread(comment_id)
    if not thread or thread.status != "open" or thread.replies:
        return False
    if get_revision() != expected:
        raise RuntimeError("Pull request changed before resolution")
    response = post(comment_id)
    if get_revision() != expected:
        raise RuntimeError("Pull request changed during resolution; verify thread manually")
    if response.status_code == 409:
        refreshed = read_thread(comment_id)
        if refreshed and refreshed.status in ("resolved", "auto_resolved"):
            return False
    response.raise_for_status()
    if response.status_code != 200 or account(response.json().get("user")) != bot.casefold():
        raise RuntimeError("Unverified comment resolution response")
    refreshed = read_thread(comment_id)
    if not refreshed or refreshed.status != "auto_resolved" or refreshed.replies:
        raise RuntimeError("Unverified thread after resolution")
    return True


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def expected_file(content: str, start: int, end: int, existing: str, improved: str) -> str | None:
    """Fingerprint the whole file after exactly one validated substitution."""
    if not content or not existing or not improved or type(start) is not int or type(end) is not int:
        return None
    lines = content.split("\n")
    old = existing.replace("\r\n", "\n").rstrip("\n")
    new = improved.replace("\r\n", "\n").rstrip("\n")
    if (not old.strip() or not new.strip() or old == new or not 1 <= start <= end <= len(lines)
            or "\n".join(line.removesuffix("\r") for line in lines[start - 1:end]) != old
            or content.replace("\r\n", "\n").count(old) != 1):
        return None
    # Preserve the last replaced line's terminator and every byte outside the edit.
    separator = "\r\n" if lines[start - 1].endswith("\r") else "\n"
    replacement = new.replace("\n", separator)
    if lines[end - 1].endswith("\r"):
        replacement += "\r"
    return digest("\n".join([*lines[:start - 1], replacement, *lines[end:]]))


def eligible_thread(record: dict, thread: ReviewThread | None, head: str, base: str, content: str,
                    *, status: str = "open") -> bool:
    """Check the stored publication against the live opener and complete reviewed file."""
    evidence = record.get("bitbucket_fix")
    if (not isinstance(evidence, dict) or not thread or thread.status != status or thread.replies
            or record.get("state") != "ACTIVE" or not content or not head or not base):
        return False
    inline = thread.opener["inline"]
    return bool(
        evidence.get("head") and evidence["head"] != head and evidence["head"] == record.get("last_seen_head_sha")
        and evidence.get("base") == base and evidence.get("expected") == digest(content)
        and evidence.get("id") == thread.opener["id"] and evidence.get("body") == digest(thread.body)
        and inline.get("path") == record.get("path") and inline.get("to") == record.get("line_end")
        and (inline.get("start_to") or inline.get("to")) == record.get("line_start")
    )
