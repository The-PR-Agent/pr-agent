# This file contains the code for the Azure DevOps Server webhook server.
# The server listens for incoming webhooks from Azure DevOps Server and forwards them to the PR Agent.
# ADO webhook documentation: https://learn.microsoft.com/en-us/azure/devops/service-hooks/services/webhooks?view=azure-devops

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

from pr_agent.agent.pr_agent import PRAgent, command2class, load_default_ai_handler, prepare_command
from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.utils import encode_user_text_arg
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.git_providers import get_git_provider_with_context
from pr_agent.git_providers.azuredevops_provider import AZURE_AGENT_RESPONSE_MARKER, AzureDevopsProvider
from pr_agent.git_providers.utils import apply_repo_settings
from pr_agent.log import LoggingFormat, get_logger, setup_logger
from pr_agent.servers.request_body_limit import create_server_app
from pr_agent.servers.utils import (
    auto_feedback_disabled,
    basic_auth_matches,
    dedupe_review_commands,
    get_pr_commands,
    preload_host_settings_for_new_automatic_event,
)
from pr_agent.telemetry.prometheus import attach_metrics_endpoint, prometheus_metrics_enabled

# Load the default handler at server startup, including before Gunicorn forks.
load_default_ai_handler()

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


async def _perform_commands_azure(commands_conf: str, agent: PRAgent, api_url: str, log_context: dict):
    # RawContextMiddleware preserves request context through Starlette BackgroundTasks.
    if not await preload_host_settings_for_new_automatic_event():
        get_logger().warning("Request ignored: host settings could not be loaded", **log_context)
        return
    apply_repo_settings(api_url)
    # auto commands for PR, and auto feedback is disabled
    if auto_feedback_disabled():
        get_logger().info(f"Auto feedback is disabled, skipping auto commands for PR {api_url=}", **log_context)
        return
    commands = (
        get_pr_commands("azure_devops_server")
        if commands_conf == "pr_commands"
        else get_settings().get(f"azure_devops_server.{commands_conf}")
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
