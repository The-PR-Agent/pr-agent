# This file contains the code for the Azure DevOps Server webhook server.
# The server listens for incoming webhooks from Azure DevOps Server and forwards them to the PR Agent.
# ADO webhook documentation: https://learn.microsoft.com/en-us/azure/devops/service-hooks/services/webhooks?view=azure-devops

import asyncio
import copy
import json
import os
import re
from urllib.parse import quote, urlsplit

import uvicorn
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from starlette import status
from starlette.background import BackgroundTasks
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette_context import context
from starlette_context.middleware import RawContextMiddleware

from pr_agent.agent.pr_agent import PRAgent, command2class, prepare_command
from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.azuredevops_provider import AZURE_AGENT_RESPONSE_MARKER, AzureDevopsProvider
from pr_agent.git_providers.utils import apply_repo_settings
from pr_agent.log import LoggingFormat, get_logger, setup_logger
from pr_agent.servers.request_body_limit import create_server_app
from pr_agent.servers.utils import (
    DefaultDictWithTimeout,
    auto_feedback_disabled,
    basic_auth_matches,
    dedupe_review_commands,
    get_pr_commands,
    preload_host_settings_for_new_automatic_event,
    push_trigger_slot,
    pushed_base_branch_merge,
)
from pr_agent.telemetry.prometheus import attach_metrics_endpoint, prometheus_metrics_enabled

setup_logger(fmt=LoggingFormat.JSON, level=get_settings().get("CONFIG.LOG_LEVEL", "INFO"))
security = HTTPBasic(auto_error=False)
router = APIRouter()
available_commands_rgx = re.compile(r"^\/(" + "|".join(command2class.keys()) + r")\s*")
# Match current Markdown mentions and legacy HTML mentions.
_AZURE_MARKDOWN_MENTION_PATTERN = re.compile(
    r"^@<(?P<identity>[^>\r\n]+)>\s*(?:[:,\-]\s*)?(?P<question>\S.*)$",
    re.DOTALL,
)
_AZURE_HTML_MENTION_PATTERN = re.compile(
    r"^<a\b(?P<attributes>[^>]*)>(?P<label>.*?)</a>\s*(?:[:,\-]\s*)?(?P<question>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
_AZURE_HTML_MENTION_ID_PATTERN = re.compile(
    r"data-vss-mention=[\"']version:2\.0,(?P<identity>[^\"']+)[\"']",
    re.IGNORECASE,
)
_CLI_ARG_PATTERN = re.compile(
    r"""(?P<arg>--[A-Za-z0-9_.]+=(?:"[^"]*"|'[^']*'|\S*))(?:\s+|$)"""
)

azure_devops_server = get_settings().get("azure_devops_server")
WEBHOOK_USERNAME = azure_devops_server.get("webhook_username", None)
WEBHOOK_PASSWORD = azure_devops_server.get("webhook_password", None)

async def handle_request_comment(url: str, body: str, thread_id: int, comment_id: int, log_context: dict):
    log_context["action"] = body
    log_context["api_url"] = url
    try:
        with get_logger().contextualize(**log_context):
            agent = PRAgent()
            provider = get_git_provider_with_context(pr_url=url)
            body = handle_line_comment(body, thread_id, comment_id, provider)
            if body is None:
                return
            is_question = body.startswith("/ask")
            handled = await agent.handle_request(
                url, body, notify=lambda: provider.reply_to_thread(thread_id, "On it! ⏳", True),
                # A command that fails internally returns normally while `propagate_command_errors` is
                # false, and then a resolved discussion thread plus a deleted progress comment would
                # read as "review done" for a review that was never published.
                propagate_command_errors=True)
            if handled is RequestOutcome.SKIPPED:
                return
            if handled and not is_question:
                provider.set_thread_status(thread_id, "closed")
            # The progress reply was posted before the command ran, so a failed run still has to
            # take it back; only closing the thread depends on the outcome.
            provider.remove_initial_comment()
    except Exception as e:
        get_logger().exception("Failed to handle webhook", artifact={"url": url, "body": body}, error=str(e))

def extract_azure_mention(body: str):
    if not isinstance(body, str):
        return None
    if AZURE_AGENT_RESPONSE_MARKER in body:
        return None
    text = body.strip()
    match = _AZURE_MARKDOWN_MENTION_PATTERN.match(text)
    if match:
        return {match["identity"].strip()}, match["question"].strip()
    match = _AZURE_HTML_MENTION_PATTERN.match(text)
    if match:
        mention_id = _AZURE_HTML_MENTION_ID_PATTERN.search(match["attributes"])
        if not mention_id:
            return None
        label = re.sub(r"<[^>]+>", "", match["label"]).strip().lstrip("@").strip()
        identities = {mention_id["identity"].strip()}
        if label:
            identities.add(label)
        return identities, match["question"].strip()
    return None


def extract_agent_question(body: str, aliases=()):
    mention = extract_azure_mention(body)
    if not mention:
        return None
    identities, question = mention
    normalized_aliases = {str(alias).strip().casefold() for alias in aliases if str(alias).strip()}
    if any(identity.casefold() in normalized_aliases for identity in identities):
        return question
    return None


def _split_leading_cli_args(text: str) -> tuple[str, str]:
    cli_args = []
    remainder = text.lstrip()
    while True:
        match = _CLI_ARG_PATTERN.match(remainder)
        if not match:
            break
        cli_args.append(match["arg"].strip())
        remainder = remainder[match.end():]
    return " ".join(cli_args), remainder.strip()


def handle_line_comment(body: str, thread_id: int, comment_id: int, provider: AzureDevopsProvider):
    if not isinstance(body, str):
        return None
    body = body.strip()
    cli_args = ""
    parts = body.split(maxsplit=1)
    if parts and parts[0] in ("/ask", "/ask_question"):
        cli_args, question = _split_leading_cli_args(parts[1] if len(parts) > 1 else "")
    elif available_commands_rgx.match(body):
        return body
    else:
        # Mention text is untrusted free-form input, so it is never parsed for overrides.
        question = extract_agent_question(body, provider.get_agent_mention_aliases())
        if not question:
            return None
    encoded_question = encode_user_text_arg(question) if question else ""
    threaded_question = " ".join(part for part in (
        f"/ask --comment_id={thread_id} --origin_comment_id={comment_id}",
        cli_args,
        encoded_question,
    ) if part)
    thread_context = provider.get_thread_context(thread_id)
    if not thread_context:
        return threaded_question

    path = getattr(thread_context, "file_path", None)
    left_start = getattr(thread_context, "left_file_start", None)
    left_end = getattr(thread_context, "left_file_end", None)
    right_start = getattr(thread_context, "right_file_start", None)
    right_end = getattr(thread_context, "right_file_end", None)
    if left_end or left_start:
        start_position = left_start or left_end
        end_position = left_end or start_position
        side = "left"
    elif right_end or right_start:
        start_position = right_start or right_end
        end_position = right_end or start_position
        side = "right"
    else:
        get_logger().info("No line range found in thread context", artifact={"thread_context": thread_context})
        if isinstance(path, str) and path.strip():
            # A thread on a whole file: PRQuestions reads the file and the thread from the request context
            # and answers from that file's diff, in this thread.
            context["file_question_path"] = path
            context["file_question_comment_id"] = thread_id
            context["file_question_origin_comment_id"] = comment_id
            context["file_question_comment_url"] = f"{provider.get_pr_url()}?discussionId={thread_id}"
        return threaded_question

    start_line = getattr(start_position, "line", None)
    end_line = getattr(end_position, "line", None)
    if (not isinstance(path, str) or not path or not isinstance(start_line, int)
            or isinstance(start_line, bool) or not isinstance(end_line, int)
            or isinstance(end_line, bool) or start_line < 1 or end_line < start_line):
        get_logger().info("Invalid line range in thread context", artifact={"thread_context": thread_context})
        return threaded_question

    encoded_path = quote(path, safe="")
    return " ".join(part for part in (
        f"/ask_line --line_start={start_line} --line_end={end_line} --side={side} "
        f"--file_name={encoded_path} --file_name_encoded=true --comment_id={thread_id} "
        f"--origin_comment_id={comment_id}",
        cli_args,
        encoded_question,
    ) if part)

# currently only basic auth is supported with azure webhooks
# for this reason, https must be enabled to ensure the credentials are not sent in clear text
def authorize(credentials: HTTPBasicCredentials = Depends(security)):  # noqa: B008
    if not WEBHOOK_USERNAME or not WEBHOOK_PASSWORD:
        get_logger().error("Rejecting Azure DevOps webhook: set both "
                           "azure_devops_server.webhook_username and azure_devops_server.webhook_password")
        raise HTTPException(status_code=403, detail="Webhook authentication is not configured.")

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing credentials.",
            headers={"WWW-Authenticate": "Basic"},
        )

    if not basic_auth_matches(credentials, WEBHOOK_USERNAME, WEBHOOK_PASSWORD):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Incorrect username or password.',
            headers={'WWW-Authenticate': 'Basic'},
        )


async def _load_settings_for_automatic_event(api_url: str, log_context: dict) -> bool:
    # RawContextMiddleware preserves request context through Starlette BackgroundTasks.
    if not await preload_host_settings_for_new_automatic_event():
        get_logger().warning("Request ignored: host settings could not be loaded", **log_context)
        return False
    apply_repo_settings(api_url)
    # auto commands for PR, and auto feedback is disabled
    if auto_feedback_disabled():
        get_logger().info(f"Auto feedback is disabled, skipping auto commands for PR {api_url=}", **log_context)
        return False
    return True


async def _perform_commands_azure(commands_conf: str, agent: PRAgent, api_url: str, log_context: dict,
                                  settings_loaded: bool = False):
    if not settings_loaded and not await _load_settings_for_automatic_event(api_url, log_context):
        return
    commands = (
        get_pr_commands("azure_devops_server")
        if commands_conf == "pr_commands"
        else normalize_setting_list(get_settings().get(f"azure_devops_server.{commands_conf}"))
    )
    if commands:
        commands = dedupe_review_commands(commands)
    if not commands:
        return

    get_settings().set("config.is_auto_command", True)
    for command in commands:
        try:
            # Reset diff state between auto commands, like the gitlab/github loops (#4372).
            if context.exists():
                provider = context.get("git_provider", {}).get(api_url)
                reset_diff_cache = getattr(provider, "reset_diff_cache_for_command", None)
                if callable(reset_diff_cache):
                    reset_diff_cache()
            new_command = prepare_command(command)
            get_logger().info(f"Performing command: {new_command}")
            with get_logger().contextualize(**log_context):
                if await agent.handle_request(api_url, new_command) is RequestOutcome.SKIPPED:
                    return RequestOutcome.SKIPPED
        except Exception as e:
            get_logger().error(f"Failed to perform command {command}: {e}")


def _created_event_pr_url(data):
    """Use the web link or build the created event's structured PR identity."""
    resource = data["resource"]
    if not isinstance(resource, dict):
        return None
    links = resource.get("_links", {})
    if not isinstance(links, dict):
        return None
    web = links.get("web", {})
    if not isinstance(web, dict):
        return None
    href = web.get("href", "")
    if not isinstance(href, str):
        return None
    if href:
        return href.replace("_apis/git/repositories", "_git")

    repository = resource["repository"]
    project = repository["project"]["name"]
    repo = repository["name"]
    base_url = data["resourceContainers"]["collection"]["baseUrl"]
    pr_id = resource["pullRequestId"]
    if (not all(isinstance(value, str) and value.strip() for value in (project, repo, base_url))
            or type(pr_id) is not int or pr_id <= 0):
        return None
    collection = urlsplit(base_url)
    port = collection.port  # Validate self-hosted collection ports.
    if (collection.scheme not in {"http", "https"} or not collection.hostname
            or collection.username is not None or collection.password is not None
            or (port is None and collection.netloc.endswith(":"))
            or "?" in base_url or "#" in base_url):
        return None
    return f"{base_url.rstrip('/')}/{quote(project, safe='')}/_git/{quote(repo, safe='')}/pullrequest/{pr_id}"


_MERGE_POLL_INTERVAL_SECONDS = 5
# Last source head each PR's push commands ran for, or were deliberately skipped for. After a push, every
# later update (a vote, a reviewer, a status) still shows the push in the iterations; this keeps it from
# running again. Process-local: config.skip_unchanged_diff covers a restart.
_handled_push_heads = DefaultDictWithTimeout(ttl=24 * 60 * 60)

_MERGED, _MERGE_UNUSABLE, _SUPERSEDED, _TIMED_OUT = "merged", "unusable", "superseded", "timed out"


async def _wait_for_merge(provider, source_sha: str, log_context: dict) -> str:
    """Wait until Azure has merged `source_sha` into the target.

    Returns _MERGED; _MERGE_UNUSABLE on conflicts or a failed merge; _SUPERSEDED once a newer push has
    replaced `source_sha` (that push's own event runs it); or _TIMED_OUT.
    """
    timeout = get_settings().get("azure_devops_server.push_trigger_merge_timeout", 120)
    try:
        timeout = max(0, int(timeout))
    except (TypeError, ValueError):
        timeout = 120
    waited = 0
    while True:
        merge_status = provider.merge_status_for(source_sha)
        if merge_status == "succeeded":
            return _MERGED
        if merge_status != "pending":
            get_logger().info(f"Skipping push commands: Azure's merge of {source_sha} is {merge_status!r}",
                              **log_context)
            return _MERGE_UNUSABLE
        if provider.get_push_commits()[1] != source_sha:
            get_logger().info(f"Skipping push commands for {source_sha}: a newer push replaced it", **log_context)
            return _SUPERSEDED
        if waited >= timeout:
            get_logger().warning(f"Skipping push commands: Azure had not merged {source_sha} after {timeout}s",
                                 **log_context)
            return _TIMED_OUT
        await asyncio.sleep(_MERGE_POLL_INTERVAL_SECONDS)
        waited += _MERGE_POLL_INTERVAL_SECONDS


def _has_previous_review(provider, log_context: dict) -> bool:
    try:
        return bool(provider.get_previous_review(full=True, incremental=True))
    except Exception as e:
        get_logger().warning(f"Could not look up PR-Agent's previous review; handling the push: {e}", **log_context)
        return False


async def handle_push_trigger_azure(resource: dict, pr_url: str, log_context: dict):
    """Run `push_commands` when a push updates an open PR's source branch.

    Azure sends one "pull request updated" event for pushes, status, reviewer and vote changes alike, and
    the payload does not say which. The PR's iterations do: a push adds one, so the event is a push when
    the latest iteration's source head is new. The diff comes from Azure's merge commit, which Azure
    computes after the push, so the commands wait for it; a push that leaves conflicts is skipped, like a
    PR created with conflicts.
    """
    if resource.get("status") != "active":
        get_logger().info("Ignoring updated event for a PR that is not active", **log_context)
        return
    if not await _load_settings_for_automatic_event(pr_url, log_context):
        return
    if not _as_bool_setting(get_settings().get("azure_devops_server.handle_push_trigger", False),
                            setting_name="azure_devops_server.handle_push_trigger"):
        get_logger().info("Ignoring updated event: push trigger is disabled", **log_context)
        return
    if not normalize_setting_list(get_settings().get("azure_devops_server.push_commands")):
        get_logger().info("Ignoring updated event: no push commands", **log_context)
        return

    provider = get_git_provider_with_context(pr_url=pr_url)
    if not _unhandled_push(provider, pr_url, log_context):
        return

    # One run per PR at a time, plus one queued run; later events while a run is queued are dropped. The
    # queued run doesn't use its own event's push: it reads the PR's latest push once it starts, so a push
    # whose event was dropped is still handled.
    async with push_trigger_slot(pr_url, allow_backlog=True, ttl=300) as proceed:
        if not proceed:
            return
        push = _unhandled_push(provider, pr_url, log_context)
        if not push:
            return
        previous_head, head = push
        outcome = await _wait_for_merge(provider, head, log_context)
        if outcome in (_SUPERSEDED, _TIMED_OUT):
            # Not handled: a later event for this push (or the newer one) tries again.
            return
        _handled_push_heads[pr_url] = head
        if outcome == _MERGE_UNUSABLE:
            return
        if (_as_bool_setting(get_settings().get("azure_devops_server.push_trigger_ignore_merge_commits", True),
                             default=True, setting_name="azure_devops_server.push_trigger_ignore_merge_commits")
                and pushed_base_branch_merge(provider, previous_head, head)
                and _has_previous_review(provider, log_context)):
            # Merging the target branch in is also how conflicts are usually resolved. A PR created with
            # conflicts was never reviewed, so that merge still runs the commands.
            get_logger().info("Skipping push commands: the push only merged the target branch", **log_context)
            return
        get_settings().set("config.is_new_pr", False)
        get_logger().info(f"Performing push commands for {pr_url=} after a push to {head}", **log_context)
        await _perform_commands_azure("push_commands", PRAgent(), pr_url, log_context, settings_loaded=True)


def _unhandled_push(provider, pr_url: str, log_context: dict) -> tuple[str, str] | None:
    """The PR's latest push as `(previous_head, head)`, or None if there is none or it was already handled."""
    previous_head, head = provider.get_push_commits()
    if not head or not previous_head or head == previous_head:
        # Not a push: the source head has not moved since the previous iteration. The created event
        # already handled a PR's first iteration. (The payload's lastMergeSourceCommit can't tell:
        # until Azure has merged the push it still names the previous one.)
        get_logger().info("Ignoring updated event: no new push", **log_context)
        return None
    if _handled_push_heads.get(pr_url) == head:
        get_logger().info(f"Ignoring updated event: the push to {head} was already handled", **log_context)
        return None
    return previous_head, head


async def handle_request_azure(data, log_context):
    if data["eventType"] == "git.pullrequest.created":
        # API V1 (latest)
        try:
            pr_url = _created_event_pr_url(data)
        except (AttributeError, KeyError, TypeError, ValueError):
            pr_url = None
        if pr_url is None:
            get_logger().warning("Ignoring Azure created event with invalid pull request identity")
            return
        log_context["event"] = data["eventType"]
        log_context["api_url"] = pr_url
        await _perform_commands_azure("pr_commands", PRAgent(), pr_url, log_context)
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=jsonable_encoder({"message": "webhook triggered successfully"})
        )
    elif data["eventType"] == "git.pullrequest.updated":
        # The updated event's resource has the created event's shape.
        try:
            pr_url = _created_event_pr_url(data)
        except (AttributeError, KeyError, TypeError, ValueError):
            pr_url = None
        if pr_url is None:
            get_logger().warning("Ignoring Azure updated event with invalid pull request identity")
            return
        log_context["event"] = data["eventType"]
        log_context["api_url"] = pr_url
        await handle_push_trigger_azure(data["resource"], pr_url, log_context)
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=jsonable_encoder({"message": "webhook triggered successfully"})
        )
    elif data["eventType"] == "ms.vss-code.git-pullrequest-comment-event" and "content" in data["resource"]["comment"]:
        comment = data["resource"]["comment"]
        comment_content = comment["content"]
        if (isinstance(comment_content, str)
                and (available_commands_rgx.match(comment_content) or extract_azure_mention(comment_content))):
            if data["resourceVersion"] == "2.0":
                repo = data["resource"]["pullRequest"]["repository"]["webUrl"]
                pr_url = f'{repo}/pullrequest/{data["resource"]["pullRequest"]["pullRequestId"]}'
                action = comment["content"]
                thread_url = comment["_links"]["threads"]["href"]
                thread_id = int(thread_url.split("/")[-1])
                comment_id = int(comment["id"])
                pass
            else:
                # API V1 not supported as it does not contain the PR URL
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content=json.dumps(
                        {"message": "version 1.0 webhook for Azure Devops PR comment is not supported. "
                                    "please upgrade to version 2.0"})),
        else:
            return JSONResponse(
                status_code=status.HTTP_204_NO_CONTENT,
                content=json.dumps({"message": "Comment does not address PR-Agent"}),
            )
    else:
        return JSONResponse(
            status_code=status.HTTP_204_NO_CONTENT,
            content=json.dumps({"message": "Unsupported event"}),
        )

    log_context["event"] = data["eventType"]
    log_context["api_url"] = pr_url

    try:
        await handle_request_comment(pr_url, action, thread_id, comment_id, log_context)
    except Exception as e:
        get_logger().error("Azure DevOps Trigger failed. Error:" + str(e))
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=json.dumps({"message": "Internal server error"}),
        )
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED, content=jsonable_encoder({"message": "webhook triggered successfully"})
    )

@router.post("/", dependencies=[Depends(authorize)])
async def handle_webhook(background_tasks: BackgroundTasks, request: Request):
    log_context = {"server_type": "azure_devops_server"}
    data = await request.json()
    context["settings"] = copy.deepcopy(global_settings)
    # get_logger().info(json.dumps(data))

    background_tasks.add_task(handle_request_azure, data, log_context)

    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED, content=jsonable_encoder({"message": "webhook triggered successfully"})
    )

@router.get("/")
async def root():
    return {"status": "ok"}

def start():
    app = create_server_app(middleware=[Middleware(RawContextMiddleware)])
    if prometheus_metrics_enabled():
        attach_metrics_endpoint(router)
    app.include_router(router)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "3000")))

if __name__ == "__main__":
    start()
