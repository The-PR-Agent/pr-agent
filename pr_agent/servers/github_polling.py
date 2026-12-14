import asyncio
import copy
import math
import multiprocessing
import os
import re
import shlex
import sys
import traceback
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime

import aiohttp

from pr_agent.agent.pr_agent import PRAgent, command2class, commands, load_default_ai_handler
from pr_agent.algo.run_output import get_version
from pr_agent.config_loader import get_settings, global_settings, safe_request_cycle_context
from pr_agent.git_providers import get_git_provider, get_git_provider_with_context
from pr_agent.log import LoggingFormat, get_logger, setup_logger

setup_logger(fmt=LoggingFormat.JSON, level=get_settings().get("CONFIG.LOG_LEVEL", "INFO"))
DEFAULT_POLLING_REQUEST_TIMEOUT = 10
MAX_POLLING_REQUEST_TIMEOUT = 60
POLLING_CAPACITY_CHECK_INTERVAL = 0.25
POLLING_COMMENT_SCAN_LIMIT = 4


class _PollingWorkerStartError(RuntimeError):
    """Stop dispatch when child startup leaves process state uncertain."""


class _InvalidPaginationMetadata(ValueError):
    """Reject untrusted pagination metadata without retaining its contents."""


class _CommentPaginationDrift(_InvalidPaginationMetadata):
    """Keep a notification retryable when bounded scans cannot obtain one stable tail."""


_RETRY_POLLING_NOTIFICATION = object()


def _pr_comments_url(pr_url: str) -> str:
    """Map an API pull request URL to its issue comments URL."""
    base, sep, number = pr_url.rpartition("/pulls/")
    return f"{base}/issues/{number}/comments" if sep else f"{pr_url}/comments"


def _notifications_url() -> str:
    """Notifications endpoint on the configured GitHub API host (github.com, GHES or GHE.com)."""
    base_url = global_settings.get("GITHUB.BASE_URL", "https://api.github.com").rstrip("/")
    return f"{base_url}/notifications"


def _get_polling_request_timeout() -> float:
    """Bound the timeout for notification fallback requests."""
    value = global_settings.get("github.polling_request_timeout", DEFAULT_POLLING_REQUEST_TIMEOUT)
    try:
        timeout = float(value) if not isinstance(value, bool) else 0.0
    except (TypeError, ValueError, OverflowError):
        timeout = 0.0
    if not math.isfinite(timeout) or timeout <= 0:
        get_logger().warning(
            f"Invalid github.polling_request_timeout; using {DEFAULT_POLLING_REQUEST_TIMEOUT} seconds"
        )
        return float(DEFAULT_POLLING_REQUEST_TIMEOUT)
    if timeout > MAX_POLLING_REQUEST_TIMEOUT:
        get_logger().warning(f"Capping github.polling_request_timeout at {MAX_POLLING_REQUEST_TIMEOUT} seconds")
    return min(timeout, float(MAX_POLLING_REQUEST_TIMEOUT))


def _normalize_repository_name(full_name) -> str | None:
    """Return a canonical owner/repo name, or None when it is not usable."""
    if not isinstance(full_name, str):
        return None
    parts = full_name.strip().strip("/").split("/")
    if len(parts) != 2 or not all(parts):
        return None
    return "/".join(parts).casefold()


def _get_polling_repositories() -> frozenset[str]:
    """Return the host allowlist of repositories whose mentions polling may handle."""
    value = global_settings.get("github.polling_repositories", [])
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple, set, frozenset)):
        get_logger().warning(
            "Invalid github.polling_repositories; expected a list of owner/repo entries"
        )
        return frozenset()
    return frozenset(
        repository
        for entry in value
        if (repository := _normalize_repository_name(entry))
    )


def _is_polling_repository_allowed(notification) -> bool:
    """Fail closed unless the notification names an allowlisted repository."""
    repository = notification.get("repository")
    if not isinstance(repository, dict):
        return False
    return _normalize_repository_name(repository.get("full_name")) in _get_polling_repositories()


def _remaining_polling_timeout(deadline: float) -> float:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0:
        raise TimeoutError("Comment history request timed out")
    return remaining


def _comment_page_number(response, relation: str) -> int | None:
    links = response.links.getall(relation, [])
    if not links:
        return None
    if len(links) != 1:
        raise _InvalidPaginationMetadata("Ambiguous comment page relation")
    values = links[0]["url"].query.getall("page", [])
    if (len(values) != 1 or not values[0].isascii() or not values[0].isdecimal()
            or int(values[0]) < 1):
        raise _InvalidPaginationMetadata("Invalid comment page number")
    return int(values[0])


async def _fetch_comment_page(session, url, headers, deadline: float, page=None) -> tuple[list, int | None, int | None]:
    """Read page numbers from Link while requesting only the original endpoint."""
    params = {"per_page": 100}
    if page is not None:
        params["page"] = page
    async with session.get(
        url, headers=headers, params=params,
        timeout=aiohttp.ClientTimeout(total=_remaining_polling_timeout(deadline)),
        allow_redirects=True, max_redirects=30,
    ) as response:
        response.raise_for_status()
        if not 200 <= response.status < 300:
            raise _InvalidPaginationMetadata("Unexpected comment history response status")
        comments = await response.json(content_type=None)
        last_page = _comment_page_number(response, "last")
        next_page = _comment_page_number(response, "next")
        _remaining_polling_timeout(deadline)
    if not isinstance(comments, list):
        raise ValueError("Expected a list of pull request comments")
    return comments, last_page, next_page


async def _fetch_comment_history_scan(session, url, headers, deadline: float) -> list | None:
    """Return a tail, or retry if the requested pages changed during the scan."""
    comments, last_page, next_page = await _fetch_comment_page(session, url, headers, deadline)
    if next_page is None:
        if last_page not in (None, 1):
            raise _InvalidPaginationMetadata("Missing next comment page")
        return comments[-POLLING_COMMENT_SCAN_LIMIT:]
    if last_page is None or next_page != 2 or last_page < next_page:
        raise _InvalidPaginationMetadata("Missing or invalid last comment page")

    comments, current_last, next_page = await _fetch_comment_page(session, url, headers, deadline, last_page)
    if not comments or next_page is not None or current_last not in (None, last_page):
        return None
    if len(comments) >= POLLING_COMMENT_SCAN_LIMIT:
        return comments[-POLLING_COMMENT_SCAN_LIMIT:]

    previous, current_last, next_page = await _fetch_comment_page(session, url, headers, deadline, last_page - 1)
    if not previous or next_page != last_page or current_last not in (None, last_page):
        return None
    refreshed, current_last, next_page = await _fetch_comment_page(session, url, headers, deadline, last_page)
    if (next_page is not None or current_last not in (None, last_page)
            or [comment["id"] for comment in refreshed] != [comment["id"] for comment in comments]
            or {comment["id"] for comment in previous} & {comment["id"] for comment in refreshed}):
        return None
    return (previous + refreshed)[-POLLING_COMMENT_SCAN_LIMIT:]


async def _fetch_comment_history(session, url, headers) -> list:
    """Fetch the newest four comments, retrying one changed scan within one deadline."""
    deadline = asyncio.get_running_loop().time() + _get_polling_request_timeout()
    for attempt in range(2):
        try:
            comments = await _fetch_comment_history_scan(session, url, headers, deadline)
        except TimeoutError as error:
            if attempt:
                raise _CommentPaginationDrift("Comment history changed during polling") from error
            raise
        if comments is not None:
            return comments
    raise _CommentPaginationDrift("Comment history changed during polling")


async def mark_notification_as_read(headers, notification, session):
    async with session.patch(
            f"{_notifications_url()}/threads/{notification['id']}",
            headers=headers) as mark_read_response:
        if mark_read_response.status != 205:
            get_logger().error(
                f"Failed to mark notification as read. Status code: {mark_read_response.status}")


def now() -> str:
    """
    Get the current UTC time in ISO 8601 format.

    Returns:
        str: The current UTC time in ISO 8601 format.
    """
    now_utc = datetime.now(UTC).isoformat()
    now_utc = now_utc.replace("+00:00", "Z")
    return now_utc

def litellm_callbacks_registered():
    if "litellm" not in sys.modules:
        return False
    from pr_agent.algo.ai_handlers.litellm_helpers import litellm_callbacks_registered as registered

    return registered()


async def drain_litellm_callbacks(timeout):
    from pr_agent.algo.ai_handlers.litellm_helpers import drain_litellm_callbacks as drain

    await drain(timeout)


def _polled_command(request):
    """The command ``PRAgent`` dispatches a polled comment to, parsed as it does, else ``unknown``."""
    lexer = shlex.shlex(request, posix=True)
    lexer.whitespace_split, lexer.quotes, lexer.commenters = True, '"', ''
    try:
        action = next(lexer, "").lstrip("/").lower()
    except ValueError:
        return "unknown"
    return action if action in command2class else "unknown"


@asynccontextmanager
async def _native_agent(native_handler, request):
    """Yield the comment's agent; the staged native route opens, and on every exit closes, the host's tracing."""
    from pr_agent.algo.setting_utils import _as_bool_setting
    from pr_agent.telemetry.attempt_tracing import callback_control_settings, host_attempt_tracing

    controls = await callback_control_settings(global_settings)
    labels = {}
    if _as_bool_setting(
        controls.get("LITELLM.ENABLE_CALLBACKS", False), setting_name="LITELLM.ENABLE_CALLBACKS"
    ):
        command, provider = _polled_command(request), get_settings().config.git_provider
        labels = {"run_name": command, "tags": (provider, command, f"version:{get_version()}")}
    async with host_attempt_tracing(
        os.environ, global_settings,
        callback_timeout_seconds=controls.get("LITELLM.CALLBACK_TIMEOUT_SECONDS"), **labels,
    ) as tracing:
        yield PRAgent(ai_handler=native_handler(tracing))


async def async_handle_request(pr_url, rest_of_comment, comment_id, agent=None):
    agent = PRAgent() if agent is None else agent
    return await agent.handle_request(
        pr_url,
        rest_of_comment,
        notify=lambda: get_git_provider_with_context(pr_url).add_eyes_reaction(comment_id)
    )

async def _handle_request_and_drain(pr_url, rest_of_comment, comment_id, native_handler=None):
    """
    Run the request, then flush litellm's deferred callbacks before the loop closes.

    This runs in a short-lived child process, so asyncio.run() below tears the loop
    down and the process exits immediately afterwards - without the drain the last
    completion's callback is dropped.
    """
    if native_handler is not None:
        async with _native_agent(native_handler, rest_of_comment) as agent:
            return await async_handle_request(pr_url, rest_of_comment, comment_id, agent)
    try:
        return await async_handle_request(pr_url, rest_of_comment, comment_id)
    finally:
        if litellm_callbacks_registered():
            from pr_agent.algo.ai_handlers.litellm_helpers import DEFAULT_CALLBACK_TIMEOUT_SECONDS

            await drain_litellm_callbacks(
                get_settings().litellm.get("callback_timeout_seconds", DEFAULT_CALLBACK_TIMEOUT_SECONDS)
            )


def run_handle_request(pr_url, rest_of_comment, comment_id, *, native_handler=None):
    """Run one comment; ``native_handler(tracing)`` is the staged native handler factory, and None keeps LiteLLM."""
    return asyncio.run(_handle_request_and_drain(pr_url, rest_of_comment, comment_id, native_handler))


def _polling_request_settings():
    """Clone global settings with the polling-mode overrides applied.

    Applying the overrides here instead of in ``polling_loop`` makes them reach
    the task regardless of the multiprocessing start method: fork children
    inherit the parent's globals, spawn/forkserver children do not - and
    forkserver is the Linux default from Python 3.14.
    """
    settings = copy.deepcopy(global_settings)
    settings.set("CONFIG.PUBLISH_OUTPUT_PROGRESS", False)
    settings.set("pr_description.publish_description_as_comment", True)
    return settings


@contextmanager
def _polling_settings_scope():
    """Scope request settings to one polled comment and reset on any exit."""
    with safe_request_cycle_context({"settings": _polling_request_settings()}):
        yield


def process_comment_sync(pr_url, rest_of_comment, comment_id, *, native_handler=None):
    try:
        with _polling_settings_scope():
            run_handle_request(pr_url, rest_of_comment, comment_id, native_handler=native_handler)
    except Exception as e:
        get_logger().error(f"Error processing comment: {e}", artifact={"traceback": traceback.format_exc()})


_LEADING_COMMAND_WHITESPACE = re.compile(r"\s*")


def _find_command_mention(comment_body: str, pattern: re.Pattern, user_tag: str) -> re.Match | None:
    """Select a mention without changing legacy exact-case precedence."""
    matches = list(pattern.finditer(comment_body))
    if not matches:
        return None
    for match in matches:
        if match.group(0) == user_tag:
            return match

    for index, match in enumerate(matches):
        start = _LEADING_COMMAND_WHITESPACE.match(comment_body, match.end()).end()
        if index + 1 < len(matches):
            # If the next mention's '@' is inside the first token, the token
            # cannot be a registered command, even if a quote closes later.
            # Otherwise the first token ends before that mention. Each probe
            # spans only a disjoint gap, so repeated mentions remain linear.
            end = matches[index + 1].start()
            request = comment_body[start:end] + "@"
        else:
            request = comment_body[start:].rstrip()
        lexer = shlex.shlex(request, posix=True)
        lexer.whitespace_split = True
        lexer.quotes = '"'
        lexer.commenters = ''
        try:
            action = next(lexer, None)
        except ValueError:
            continue
        if action and action.lstrip("/").lower() in commands:
            # Later bare words in prose must not start a new command.
            if index == 0 or action.startswith("/"):
                return match
    return None

async def is_valid_notification(
    notification, headers, handled_ids, session, user_id, added_handled_ids=None
):
    try:
        if 'reason' in notification and notification['reason'] == 'mention':
            if 'subject' in notification and notification['subject']['type'] == 'PullRequest':
                if not _is_polling_repository_allowed(notification):
                    repository = notification.get('repository')
                    repository_name = repository.get('full_name') if isinstance(repository, dict) else None
                    get_logger().debug(
                        "Ignoring polling notification from a repository not in "
                        f"github.polling_repositories: {repository_name}"
                    )
                    return False, handled_ids
                pr_url = notification['subject']['url']
                latest_comment = notification['subject']['latest_comment_url']
                if not latest_comment or not isinstance(latest_comment, str):
                    get_logger().debug("no latest_comment")
                    return False, handled_ids
                async with session.get(latest_comment, headers=headers) as comment_response:
                    check_prev_comments = False
                    user_tag = "@" + user_id
                    mention_pattern = re.compile(
                        r"(?<![a-z0-9_-])" + re.escape(user_tag) + r"(?![a-z0-9_-])",
                        re.IGNORECASE | re.ASCII,
                    )
                    if comment_response.status == 200:
                        comment = await comment_response.json()
                        latest_comment_id = comment.get('id')
                        if 'id' in comment:
                            if comment['id'] in handled_ids:
                                get_logger().debug("comment['id'] in handled_ids")
                                return False, handled_ids
                            else:
                                handled_ids.add(comment['id'])
                                if added_handled_ids is not None:
                                    added_handled_ids.add(comment['id'])
                        if 'user' in comment and 'login' in comment['user']:
                            if comment['user']['login'].casefold() == user_id.casefold():
                                get_logger().debug("comment['user']['login'] == user_id")
                                check_prev_comments = True
                        comment_body = comment.get('body', '')
                        mention = (
                            _find_command_mention(comment_body, mention_pattern, user_tag)
                            if comment_body else None
                        )
                        if not comment_body:
                            get_logger().debug("no comment_body")
                            check_prev_comments = True
                        elif mention is None:
                            get_logger().debug("user_tag not in comment_body")
                            check_prev_comments = True
                        else:
                            get_logger().info(f"Polling, pr_url: {pr_url}",
                                              artifact={"comment": comment_body})

                        if not check_prev_comments:
                            return True, handled_ids, comment, comment_body[mention.start():], pr_url, mention.group(0)
                        else: # we could not find the user tag in the latest comment. Check previous comments
                            # get all comments in the PR
                            requests_url = _pr_comments_url(pr_url)
                            try:
                                comments = (await _fetch_comment_history(session, requests_url, headers))[::-1]
                            except _CommentPaginationDrift:
                                if 'id' in comment:
                                    handled_ids.discard(comment['id'])
                                    if added_handled_ids is not None:
                                        added_handled_ids.discard(comment['id'])
                                get_logger().warning(
                                    f"Deferring polling notification after concurrent comment changes for PR: "
                                    f"{pr_url}"
                                )
                                return False, handled_ids, _RETRY_POLLING_NOTIFICATION
                            except _InvalidPaginationMetadata:
                                get_logger().warning(
                                    f"Ignoring invalid comment pagination metadata for PR: {pr_url}"
                                )
                                return False, handled_ids
                            for comment in comments[:POLLING_COMMENT_SCAN_LIMIT]:
                                if 'user' in comment and 'login' in comment['user']:
                                    if comment['user']['login'].casefold() == user_id.casefold():
                                        continue
                                comment_body = comment.get('body', '')
                                if not comment_body:
                                    continue
                                mention = _find_command_mention(comment_body, mention_pattern, user_tag)
                                if mention is not None:
                                    if 'id' in comment:
                                        # Allow mentions added to the latest comment between the two API reads.
                                        if comment['id'] in handled_ids and comment['id'] != latest_comment_id:
                                            return False, handled_ids
                                        handled_ids.add(comment['id'])
                                        if added_handled_ids is not None:
                                            added_handled_ids.add(comment['id'])
                                    get_logger().info("found user tag in previous comments")
                                    get_logger().info(f"Polling, pr_url: {pr_url}",
                                                      artifact={"comment": comment_body})
                                    return (
                                        True, handled_ids, comment,
                                        comment_body[mention.start():], pr_url, mention.group(0),
                                    )

                            get_logger().warning(f"Failed to fetch comments for PR: {pr_url}",
                                                    artifact={"comments": comments})
                            return False, handled_ids

        return False, handled_ids
    except Exception as e:
        get_logger().exception("Error processing polling notification",
                               artifact={"notification": notification, "error": e})
        return False, handled_ids


def _reap_finished_processes(active_processes):
    """Release completed workers without waiting for live ones."""
    for process in active_processes[:]:
        if not process.is_alive():
            process.join(timeout=0)
            process.close()
            active_processes.remove(process)


async def _start_queued_processes(task_queue, max_allowed_parallel_tasks, active_processes):
    """Keep the batch limit, waiting for capacity shared across polling iterations."""
    if max_allowed_parallel_tasks <= 0:
        raise ValueError("The polling process limit must be positive")
    overflow = len(task_queue) - max_allowed_parallel_tasks
    if overflow > 0:
        get_logger().error(f"Dropping {overflow} tasks from polling session")
        for _ in range(overflow):
            task_queue.pop()

    waiting_logged = False
    try:
        while task_queue:
            _reap_finished_processes(active_processes)
            if len(active_processes) >= max_allowed_parallel_tasks:
                if not waiting_logged:
                    get_logger().info(
                        f"Polling dispatch waiting for capacity: {len(active_processes)} workers active, "
                        f"{len(task_queue)} tasks queued"
                    )
                    waiting_logged = True
                await asyncio.sleep(POLLING_CAPACITY_CHECK_INTERVAL)
                continue
            func, args = task_queue[0]
            process = multiprocessing.Process(target=func, args=args)
            try:
                process.start()
            except BaseException as exc:
                # Treat a PID-bearing child as potentially dispatched; never retry its task.
                if process.pid is not None:
                    active_processes.append(process)
                    task_queue.popleft()
                else:
                    process.close()
                if isinstance(exc, Exception):
                    raise _PollingWorkerStartError("Polling worker startup failed; stopping dispatch") from exc
                raise
            active_processes.append(process)
            task_queue.popleft()
    finally:
        if task_queue:
            get_logger().error(f"Polling dispatch stopped with {len(task_queue)} tasks not dispatched")


async def polling_loop():
    """
    Polls for notifications and handles them accordingly.
    """
    handled_ids = set()
    since = [now()]
    last_modified = [None]
    git_provider = get_git_provider()()
    user_id = git_provider.get_user_id()

    try:
        deployment_type = get_settings().github.deployment_type
        token = get_settings().github.user_token
    except AttributeError:
        deployment_type = 'none'
        token = None

    if deployment_type != 'user':
        raise ValueError("Deployment mode must be set to 'user' to get notifications")
    if not token:
        raise ValueError("User token must be set to get notifications")
    if not _get_polling_repositories():
        get_logger().warning(
            "github.polling_repositories is empty or invalid; all polling notifications will be ignored"
        )

    active_processes = []
    async with aiohttp.ClientSession() as session:
        while True:
            task_queue = deque()
            dispatch_started = False
            try:
                await asyncio.sleep(5)
                headers = {
                    "Accept": "application/vnd.github.v3+json",
                    "Authorization": f"Bearer {token}"
                }
                params = {
                    "participating": "true"
                }
                if since[0]:
                    params["since"] = since[0]
                if last_modified[0]:
                    headers["If-Modified-Since"] = last_modified[0]

                async with session.get(_notifications_url(), headers=headers, params=params) as response:
                    if response.status == 200:
                        if 'Last-Modified' in response.headers:
                            last_modified[0] = response.headers['Last-Modified']
                            since[0] = None
                        notifications = await response.json()
                        if not notifications:
                            continue
                        get_logger().info(f"Received {len(notifications)} notifications")
                        for notification in notifications:
                            if not notification:
                                continue
                            added_handled_ids = set()
                            output = await is_valid_notification(
                                notification,
                                headers,
                                handled_ids,
                                session,
                                user_id,
                                added_handled_ids,
                            )
                            if (
                                len(output) > 2
                                and output[0] is False
                                and output[2] is _RETRY_POLLING_NOTIFICATION
                            ):
                                # Force an unconditional notification fetch next iteration because
                                # unread notifications may not update GitHub's Last-Modified.
                                last_modified[0] = None
                                continue

                            try:
                                await mark_notification_as_read(headers, notification, session)
                            except Exception:
                                handled_ids.difference_update(added_handled_ids)
                                # Reset conditional-fetch state because an unread notification may
                                # retain its modification timestamp.
                                last_modified[0] = None
                                get_logger().exception("Failed to mark polling notification as read; retrying later")
                                break
                            if output[0]:
                                _, handled_ids, comment, comment_body, pr_url, user_tag = output
                                rest_of_comment = comment_body.split(user_tag, 1)[1].strip()
                                comment_id = comment['id']

                                # Add to the task queue
                                get_logger().info(
                                    f"Adding comment processing to task queue for PR, {pr_url},"
                                    f" comment_body: {comment.get('body', comment_body)}")
                                task_queue.append((process_comment_sync, (pr_url, rest_of_comment, comment_id)))
                                get_logger().info(f"Queued comment processing for PR: {pr_url}")
                            else:
                                get_logger().debug("Skipping comment processing for PR")

                        max_allowed_parallel_tasks = 10
                        if task_queue:
                            dispatch_started = True
                            await _start_queued_processes(task_queue, max_allowed_parallel_tasks, active_processes)

                    elif response.status != 304:
                        print(f"Failed to fetch notifications. Status code: {response.status}")

            except _PollingWorkerStartError:
                raise
            except Exception as e:
                get_logger().error(f"Polling exception during processing of a notification: {e}",
                                   artifact={"traceback": traceback.format_exc()})
            finally:
                if task_queue and not dispatch_started:
                    get_logger().error(f"Polling dispatch stopped with {len(task_queue)} tasks not dispatched")
                _reap_finished_processes(active_processes)


if __name__ == '__main__':
    load_default_ai_handler()  # imported before the workers start, as the webhook servers do
    if "forkserver" in multiprocessing.get_all_start_methods():  # Linux default since Python 3.14
        multiprocessing.set_forkserver_preload(["__main__", "pr_agent.algo.ai_handlers.litellm_ai_handler"])
    asyncio.run(polling_loop())
