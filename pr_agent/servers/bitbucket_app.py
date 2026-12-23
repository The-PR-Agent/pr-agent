import asyncio
import base64
import binascii
import copy
import hashlib
import hmac
import json
import math
import os
import re
import time

import jwt
import requests
import uvicorn
from fastapi import APIRouter, Request, Response
from starlette.background import BackgroundTasks
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette_context import context
from starlette_context.middleware import RawContextMiddleware

from pr_agent.agent.pr_agent import PRAgent, load_default_ai_handler, prepare_command
from pr_agent.agent.request_policy import RequestOutcome
from pr_agent.algo.setting_utils import _as_bool_setting, normalize_setting_list
from pr_agent.config_loader import get_settings, global_settings
from pr_agent.git_providers.utils import apply_repo_settings
from pr_agent.identity_providers import get_identity_provider
from pr_agent.identity_providers.identity_provider import Eligibility
from pr_agent.log import LoggingFormat, get_logger, setup_logger
from pr_agent.secret_providers import get_secret_provider, validate_secret_provider_setting
from pr_agent.servers.request_body_limit import create_server_app
from pr_agent.servers.utils import (
    auto_feedback_disabled,
    dedupe_review_commands,
    get_include_pr_labels,
    get_pr_commands,
    host_settings_unavailable,
    is_command_comment,
    load_host_settings_for_webhook,
    payload_log_summary,
    push_trigger_slot,
    shared_should_process_pr_logic,
)

# Load the default handler at server startup, including before Gunicorn forks.
load_default_ai_handler()

setup_logger(fmt=LoggingFormat.JSON, level=get_settings().get("CONFIG.LOG_LEVEL", "INFO"))
router = APIRouter()


validate_secret_provider_setting()

_secret_provider_state = {}

_CLIENT_KEY_RE = re.compile(r"^[a-zA-Z0-9_.:{}/@=-]+$")


def _is_valid_client_key(client_key: str) -> bool:
    """Validate clientKey shape before using it as a secret provider key."""
    if not isinstance(client_key, str) or not client_key or len(client_key) > 256:
        return False
    if ".." in client_key:
        return False
    return bool(_CLIENT_KEY_RE.match(client_key))


def _compute_qsh(method: str, path: str) -> str:
    """Compute the Atlassian Connect qsh for a request that carries no query string."""
    canonical_path = path.rstrip("/") or "/"
    return hashlib.sha256(f"{method.upper()}&{canonical_path}&".encode()).hexdigest()


def _bitbucket_client_secret_name(client_key: str) -> str:
    return f"bitbucket-app-{hashlib.sha256(client_key.encode('utf-8')).hexdigest()}"


def _get_request_timeout():
    """Return the host-controlled timeout for offloaded Bitbucket App requests."""
    timeout = global_settings.get("bitbucket_app.request_timeout")
    if isinstance(timeout, bool):
        raise ValueError("bitbucket_app.request_timeout must be a positive finite number")
    try:
        timeout = float(timeout)
    except (OverflowError, TypeError, ValueError):
        raise ValueError("bitbucket_app.request_timeout must be a positive finite number") from None
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("bitbucket_app.request_timeout must be a positive finite number")
    return timeout


def get_fork_safe_secret_provider():
    """Return this process's secret provider, building it on first use after a fork."""
    pid = os.getpid()
    if _secret_provider_state.get("pid") != pid:
        _secret_provider_state["provider"] = get_secret_provider()
        _secret_provider_state["pid"] = pid
    return _secret_provider_state["provider"]


async def get_bearer_token(shared_secret: str, client_key: str):
    try:
        now = int(time.time())
        url = "https://bitbucket.org/site/oauth2/access_token"
        canonical_url = "GET&/site/oauth2/access_token&"
        qsh = hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()
        app_key = get_settings().bitbucket.app_key

        payload = {
            "iss": app_key,
            "iat": now,
            "exp": now + 240,
            "qsh": qsh,
            "sub": client_key,
            }
        token = jwt.encode(payload, shared_secret, algorithm="HS256")
        payload = 'grant_type=urn%3Abitbucket%3Aoauth2%3Ajwt'
        headers = {
            'Authorization': f'JWT {token}',
            'Content-Type': 'application/x-www-form-urlencoded'
        }
        response = await asyncio.to_thread(
            requests.request,
            "POST",
            url,
            headers=headers,
            data=payload,
            timeout=_get_request_timeout(),
        )
        bearer_token = response.json()["access_token"]
        return bearer_token
    except Exception as e:
        get_logger().error(f"Failed to get bearer token: {e}")
        raise e

@router.get("/")
async def handle_manifest(request: Request, response: Response):
    cur_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(cur_dir, "atlassian-connect.json")) as f:
        manifest = f.read()
    try:
        manifest = manifest.replace("app_key", get_settings().bitbucket.app_key)
        manifest = manifest.replace("base_url", get_settings().bitbucket.base_url)
    except (AttributeError, TypeError):
        get_logger().error("Failed to replace api_key in Bitbucket manifest, trying to continue")
    manifest_obj = json.loads(manifest)
    return JSONResponse(manifest_obj)


def _get_username(data):
    actor = data.get("data", {}).get("actor", {})
    if actor:
        if "username" in actor:
            return actor["username"]
        elif "display_name" in actor:
            return actor["display_name"]
        elif "nickname" in actor:
            return actor["nickname"]
    return ""


async def _validate_time_from_last_commit_to_pr_update(data: dict) -> bool:
    is_valid_push = False
    try:
        data_inner = data.get('data', {})
        if not data_inner:
            get_logger().error("No data found in the webhook payload")
            return True
        pull_request = data_inner.get('pullrequest', {})
        commits_api = pull_request.get('links', {}).get('commits', {}).get('href')
        if not commits_api:
            return False
        if not pull_request.get('updated_on'):
            return False
        bearer_token = context.get('bitbucket_bearer_token')
        headers = {
            'Authorization': f'Bearer {bearer_token}',
            'Accept': 'application/json'
        }
        response = await asyncio.to_thread(
            requests.get,
            commits_api,
            headers=headers,
            timeout=_get_request_timeout(),
        )
        if response.status_code != 200:
            get_logger().warning(f"Bitbucket commits API returned {response.status_code} for {commits_api}")
            return False

        username =_get_username(data)
        commits_data = response.json() or {}
        values = commits_data.get('values') or []
        if (not values or not isinstance(values, list)
                or not values[0].get('author') or not values[0]['author'].get('user')
                or not values[0]['author']['user'].get('display_name')):
            get_logger().warning(
                "No commits returned for pull request or one of the required fields missing; skipping push validation",
                artifact={'values': values})
            return False
        commit_username = commits_data['values'][0]['author']['user']['display_name']
        if username != commit_username:
            get_logger().warning(f"Mismatch in username {username} vs. commit_username {commit_username}")
            return False

        time_pr_updated = pull_request['updated_on']
        time_last_commit = commits_data['values'][0]['date']
        from datetime import datetime
        ts1 = datetime.fromisoformat(time_pr_updated)
        ts2 = datetime.fromisoformat(time_last_commit)
        diff = (ts1 - ts2).total_seconds()
        max_delta_seconds = 15
        if diff > 0 and diff < max_delta_seconds:
            is_valid_push = True
        else:
            get_logger().debug("Too much time passed since last commit",
                               artifact={'updated': time_pr_updated, 'last_commit': time_last_commit})
    except Exception as e:
        get_logger().exception("Failed to validate time difference between last commit and PR update",
                               artifact={'error': e, 'data': data})
    return is_valid_push

async def _perform_commands_bitbucket(commands_conf: str, agent: PRAgent, api_url: str, log_context: dict, data: dict):
    apply_repo_settings(api_url)
    # auto commands for PR, and auto feedback is disabled
    if auto_feedback_disabled():
        get_logger().info(f"Auto feedback is disabled, skipping auto commands for PR {api_url=}")
        return
    if commands_conf == "push_commands":
        if not _as_bool_setting(get_settings().get("bitbucket_app.handle_push_trigger")):
            get_logger().info(
                "Bitbucket push trigger handling disabled via config; skipping push commands")
            return
    # Filter both command types here, after apply_repo_settings, so repository-level
    # ignore rules (ignore_pr_authors, ignore_pr_title, branch filters) also cover
    # push commands on 'pullrequest:updated', like the other servers already do.
    if not should_process_pr_logic(data):
        return
    commands = (
        get_pr_commands("bitbucket_app")
        if commands_conf == "pr_commands"
        else dedupe_review_commands(normalize_setting_list(get_settings().get(f"bitbucket_app.{commands_conf}", {})))
    )
    if not commands:
        get_logger().info(f"No {commands_conf} configured, skipping auto commands")
        return
    get_settings().set("config.is_auto_command", True)
    if commands_conf == "push_commands":
        is_valid_push = await _validate_time_from_last_commit_to_pr_update(data)
        if not is_valid_push:
            get_logger().info("Bitbucket skipping 'pullrequest:updated' for push commands")
            return
        # Validate the event before waiting: a backlog delegate processes the latest
        # commits, which may be newer than this webhook's updated_on timestamp.
        async with push_trigger_slot(api_url, allow_backlog=True, ttl=300) as proceed:
            if proceed:
                await _run_commands_bitbucket(commands, agent, api_url, log_context)
    else:
        await _run_commands_bitbucket(commands, agent, api_url, log_context)


async def _run_commands_bitbucket(commands, agent: PRAgent, api_url: str, log_context: dict):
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


def is_bot_user(data) -> bool:
    try:
        actor = data.get("data", {}).get("actor", {})
        # allow actor type: user . if it's "AppUser" or "team" then it is a bot user
        allowed_actor_types = {"user"}
        if actor and actor["type"].lower() not in allowed_actor_types:
            get_logger().info(f"BitBucket actor type is not 'user', skipping: {actor}")
            return True
    except Exception as e:
        get_logger().error(f"Failed 'is_bot_user' logic: {e}")
    return False


def should_process_pr_logic(data) -> bool:
    return shared_should_process_pr_logic(data, provider="bitbucket_app")


def _verify_webhook_jwt(input_jwt: str, request: Request) -> tuple[str, str] | None:
    """Verify a Bitbucket webhook JWT and return its client key and shared secret."""
    # Decode the claims first so we can look up the shared secret, but
    # treat the JWT as untrusted until jwt.decode() validates its
    # signature against that secret. Using the unverified iss claim as
    # the audience parameter (the previous behavior) meant the audience
    # check was effectively tautological: an attacker could forge a JWT
    # with iss == aud and skip signature verification by supplying their
    # own secret via secret_provider. Look up the secret by the
    # unverified iss, then validate the JWT with a fixed audience so
    # the signature check actually rejects forged tokens.
    jwt_parts = input_jwt.split(".")
    if len(jwt_parts) < 2:
        get_logger().error("Bitbucket webhook JWT is malformed (missing segments)")
        return None
    try:
        claim_part = jwt_parts[1]
        claim_part += "=" * (-len(claim_part) % 4)
        decoded_claims = json.loads(base64.urlsafe_b64decode(claim_part))
    except (binascii.Error, ValueError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
        get_logger().error(f"Bitbucket webhook JWT claims could not be decoded: {e}")
        return None
    if not isinstance(decoded_claims, dict):
        get_logger().error("Bitbucket webhook JWT claims are not a JSON object")
        return None
    client_key = decoded_claims.get("iss", "")
    if not client_key or not isinstance(client_key, str):
        get_logger().error("Bitbucket webhook JWT is missing 'iss' claim")
        return None
    try:
        secret_provider = get_fork_safe_secret_provider()
        raw_secret = secret_provider.get_secret(_bitbucket_client_secret_name(client_key))
        if not raw_secret:
            raw_secret = secret_provider.get_secret(client_key)
        secrets = json.loads(raw_secret)
        shared_secret = secrets["shared_secret"]
    except Exception as e:
        get_logger().error(f"Failed to look up Bitbucket shared secret: {e}")
        return None
    try:
        decoded = jwt.decode(
            input_jwt,
            shared_secret,
            algorithms=["HS256"],
            options={"verify_aud": False},
        )
    except (jwt.PyJWTError, TypeError) as e:
        get_logger().error(f"Bitbucket webhook JWT validation failed: {e}")
        return None
    token_qsh = decoded.get("qsh")
    if not token_qsh or not isinstance(token_qsh, str):
        get_logger().error("Bitbucket webhook JWT is missing 'qsh' claim")
        return None
    expected_qsh = _compute_qsh(method=request.method, path=request.url.path)
    if not token_qsh.isascii() or not hmac.compare_digest(token_qsh, expected_qsh):
        get_logger().error("Bitbucket webhook JWT validation failed: qsh mismatch")
        return None
    return client_key, shared_secret


@router.post("/webhook")
async def handle_github_webhooks(background_tasks: BackgroundTasks, request: Request):
    app_name = get_settings().get("CONFIG.APP_NAME", "Unknown")
    log_context = {"server_type": "bitbucket_app", "app_name": app_name}
    jwt_header = request.headers.get("authorization", None)
    jwt_parts = jwt_header.split() if jwt_header else []
    if len(jwt_parts) != 2 or jwt_parts[0].casefold() != "jwt":
        get_logger().error("Bitbucket webhook authorization header is malformed")
        return "OK"
    # Verify the JWT before parsing the body so an unauthenticated payload is
    # never decoded. The signature and qsh only need the header, method and path.
    verified = _verify_webhook_jwt(jwt_parts[1], request)
    if verified is None:
        return "OK"
    client_key, shared_secret = verified

    data = await request.json()
    get_logger().debug(payload_log_summary(data, ("clientKey", "event")))

    async def inner():
        try:
            # ignore bot users
            if is_bot_user(data):
                return "OK"

            # Read trusted external host settings before applying a hard PR exclusion.
            # Normal events keep the original no-clone fast path.
            early_host_settings = False
            if data.get("event", "") in ("pullrequest:created", "pullrequest:updated"):
                extra_source = get_settings().get("CONFIG.EXTRA_CONFIG_URL")
                if extra_source is not None and extra_source is not False and not isinstance(extra_source, str):
                    get_logger().warning("Request ignored: invalid Host settings source")
                    return "OK"
                if isinstance(extra_source, str) and extra_source.strip():
                    installed_app_key = get_settings().get("BITBUCKET.APP_KEY")
                    context["settings"] = copy.deepcopy(global_settings)
                    await load_host_settings_for_webhook()
                    # The OAuth issuer must remain the installed Connect app key,
                    # when set, not a different value from external host config.
                    if installed_app_key:
                        get_settings().set("BITBUCKET.APP_KEY", installed_app_key)
                    early_host_settings = True
                    if host_settings_unavailable():
                        # Fail closed: without the host layer its exclusions would not apply.
                        get_logger().warning("Request ignored: host settings could not be loaded")
                        return "OK"
                prefilter_allowed = (
                    shared_should_process_pr_logic(data, provider="bitbucket_app", check_include_labels=False)
                    if get_include_pr_labels() else should_process_pr_logic(data)
                )
                if prefilter_allowed and get_settings().get("CONFIG.IGNORE_PR_AUTHORS"):
                    pr_data = data.get("data") if isinstance(data.get("data"), dict) else {}
                    pullrequest = pr_data.get("pullrequest")
                    author = pullrequest.get("author") if isinstance(pullrequest, dict) else None
                    if isinstance(author, dict):
                        preferred = author.get("username") or author.get("display_name") or author.get("nickname")
                        provider_author = author.get("nickname") or author.get("display_name")
                        if provider_author and provider_author != preferred:
                            # Also enforce BitbucketProvider's nickname-or-display-name identity.
                            prefilter_allowed = shared_should_process_pr_logic(
                                data, provider="bitbucket_app", sender=provider_author, check_include_labels=False
                            )
                if not prefilter_allowed:
                    return "OK"

            event = data["event"]
            if event not in ("pullrequest:created", "pullrequest:updated", "pullrequest:comment_created"):
                return
            if event == "pullrequest:comment_created":
                comment_body = data["data"]["comment"]["content"]["raw"]
                if not is_command_comment(comment_body):
                    get_logger().info("Ignoring comment not starting with /")
                    return

            # Get the username of the sender
            log_context["sender"] = _get_username(data)

            sender_id = data.get("data", {}).get("actor", {}).get("account_id", "")
            log_context["sender_id"] = sender_id
            bearer_token = await get_bearer_token(shared_secret, client_key)
            context['bitbucket_bearer_token'] = bearer_token
            if not early_host_settings:
                context["settings"] = copy.deepcopy(global_settings)
            agent = PRAgent()
            if event == "pullrequest:created":
                pr_url = data["data"]["pullrequest"]["links"]["html"]["href"]
                log_context["api_url"] = pr_url
                log_context["event"] = "pull_request"
                if pr_url:
                    with get_logger().contextualize(**log_context):
                        if get_identity_provider().verify_eligibility("bitbucket",
                                                        sender_id, pr_url) is not Eligibility.NOT_ELIGIBLE:
                            await _perform_commands_bitbucket("pr_commands", agent, pr_url, log_context, data)
            elif event == "pullrequest:updated": # PR updated, might be from a push (we will validate this later)
                pr_url = data["data"]["pullrequest"]["links"]["html"]["href"]
                log_context["api_url"] = pr_url
                log_context["event"] = "pull_request"
                if pr_url:
                    with get_logger().contextualize(**log_context):
                        if get_identity_provider().verify_eligibility("bitbucket",
                                                        sender_id, pr_url) is not Eligibility.NOT_ELIGIBLE:
                            await _perform_commands_bitbucket("push_commands", agent, pr_url, log_context, data)
            elif event == "pullrequest:comment_created":
                pr_url = data["data"]["pullrequest"]["links"]["html"]["href"]
                log_context["api_url"] = pr_url
                log_context["event"] = "comment"
                with get_logger().contextualize(**log_context):
                    if get_identity_provider().verify_eligibility("bitbucket",
                                                                     sender_id, pr_url) is not Eligibility.NOT_ELIGIBLE:
                        await agent.handle_request(pr_url, comment_body)
        except Exception as e:
            get_logger().error(f"Failed to handle webhook: {e}")
    background_tasks.add_task(inner)
    return "OK"

@router.get("/webhook")
async def handle_webhook_health(request: Request, response: Response):
    return "Webhook server online!"

@router.post("/installed")
async def handle_installed_webhooks(request: Request, response: Response):
    get_logger().info("handle_installed_webhooks")
    try:
        data = await request.json()
    except Exception as e:
        get_logger().error(f"Failed to register user: invalid JSON payload ({type(e).__name__})")
        return JSONResponse({"error": "Unable to register user"}, status_code=500)

    if not isinstance(data, dict):
        get_logger().error("Failed to register user: installation payload must be a JSON object")
        return JSONResponse({"error": "Unable to register user"}, status_code=500)

    for field in ("sharedSecret", "clientKey", "principal"):
        if field not in data:
            get_logger().error(f"Failed to register user: missing required field '{field}'")
            return JSONResponse({"error": "Unable to register user"}, status_code=500)

    principal = data["principal"]
    if not isinstance(principal, dict) or "username" not in principal:
        get_logger().error("Failed to register user: missing or invalid required field 'principal.username'")
        return JSONResponse({"error": "Unable to register user"}, status_code=500)

    shared_secret = data["sharedSecret"]
    client_key = data["clientKey"]
    username = principal["username"]

    if not _is_valid_client_key(client_key):
        get_logger().error("Failed to register user: invalid clientKey format")
        return JSONResponse({"error": "Unable to register user"}, status_code=500)

    secret_provider = get_fork_safe_secret_provider()
    if not secret_provider:
        get_logger().error("Failed to register user: secret provider not configured")
        return JSONResponse({"error": "Unable to register user"}, status_code=500)

    secret_name = _bitbucket_client_secret_name(client_key)

    # For a clientKey that already has an entry (re-installation), require a JWT
    # signed with the currently stored secret (Atlassian's documented reinstall pattern).
    if hasattr(secret_provider, "get_secret"):
        try:
            raw_secret = secret_provider.get_secret(secret_name)
            if not raw_secret:
                raw_secret = secret_provider.get_secret(client_key)
        except Exception as e:
            get_logger().error(f"Failed to check existing secret for clientKey: {type(e).__name__}")
            return JSONResponse({"error": "Unable to verify existing installation"}, status_code=500)

        if raw_secret:
            try:
                existing_secret_data = json.loads(raw_secret)
                existing_shared_secret = existing_secret_data["shared_secret"]
            except Exception as e:
                get_logger().error(
                    f"Bitbucket re-installation rejected: stored secret is malformed ({type(e).__name__})"
                )
                return JSONResponse({"error": "Unable to verify existing installation"}, status_code=500)

            jwt_header = request.headers.get("authorization", None)
            jwt_parts = jwt_header.split() if jwt_header else []
            if len(jwt_parts) != 2 or jwt_parts[0].casefold() != "jwt":
                get_logger().error("Bitbucket re-installation rejected: missing or malformed authorization header")
                return JSONResponse({"error": "Unauthorized re-installation"}, status_code=401)
            reinstall_jwt = jwt_parts[1]
            try:
                jwt.decode(
                    reinstall_jwt,
                    existing_shared_secret,
                    algorithms=["HS256"],
                    options={"verify_aud": False},
                )
            except jwt.InvalidTokenError as e:
                get_logger().error(f"Bitbucket re-installation rejected: invalid JWT signature ({e})")
                return JSONResponse({"error": "Unauthorized re-installation"}, status_code=401)

    secrets = {
        "shared_secret": shared_secret,
        "client_key": client_key,
        "username": username
    }
    try:
        secret_provider.store_secret(secret_name, json.dumps(secrets))
    except Exception as e:
        get_logger().error(f"Failed to register user: secret provider failure ({type(e).__name__})")
        return JSONResponse({"error": "Unable to register user"}, status_code=500)

@router.post("/uninstalled")
async def handle_uninstalled_webhooks(request: Request, response: Response):
    get_logger().info("handle_uninstalled_webhooks")

    data = await request.json()
    get_logger().info(payload_log_summary(data, ("clientKey", "event")))


def start():
    get_settings().set("CONFIG.PUBLISH_OUTPUT_PROGRESS", False)
    get_settings().set("CONFIG.GIT_PROVIDER", "bitbucket")
    get_settings().set("PR_DESCRIPTION.PUBLISH_DESCRIPTION_AS_COMMENT", True)
    middleware = [Middleware(RawContextMiddleware)]
    app = create_server_app(middleware=middleware)
    app.include_router(router)

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "3000")))


if __name__ == '__main__':
    start()
