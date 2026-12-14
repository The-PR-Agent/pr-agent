"""MOSAICO A2A server (A2A 1.0).

Builds a plain Starlette app with A2A routes (agent-card + JSONRPC) plus a GET /health
route, with RawContextMiddleware on the SAME app so every request runs inside a
starlette_context scope (MANDATORY: the executor installs a request-scoped deepcopy of
the settings there; without the scope it raises ContextDoesNotExistError).

Import applies MOSAICO environment settings and registers its Git provider. Legacy apps initialize
the process-wide Langfuse client at build time. Native apps own their tracing in their lifespan.
uvicorn.run is only invoked under __main__."""
import os
from threading import Lock

from a2a.server.context import ServerCallContext
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.request_handlers.request_handler import validate_request_params
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.types import CancelTaskRequest, Task
from a2a.utils.errors import TaskNotFoundError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette_context.middleware import RawContextMiddleware

# Fully load pr-agent's config first. pr_agent.log imports config_loader, whose
# module-level load_file() lazily triggers Dynaconf's custom_merge_loader, which in turn
# imports pr_agent.log. Importing config_loader as the first pr_agent import here ensures
# that chain completes before any get_settings() call below, avoiding a partial-init
# circular import when server.py is the first module loaded (e.g. at test collection).
import pr_agent.config_loader  # noqa: F401  (import-order load; do not remove)
from pr_agent.config_loader import get_settings
from pr_agent.log import LoggingFormat, get_logger, setup_logger
from pr_agent.mosaico.auth import MosaicoAuthenticationBackend, MosaicoCallContextBuilder, authentication_error
from pr_agent.mosaico.card import build_agent_card
from pr_agent.mosaico.env_bridge import apply_mosaico_env, langfuse_env_present
from pr_agent.mosaico.executor import PRAgentExecutor, health_check
from pr_agent.mosaico.native import NativeRoute
from pr_agent.mosaico.task_store import MosaicoTaskStore
from pr_agent.servers.request_body_limit import RequestBodyLimitMiddleware, get_max_request_body_size

HEALTH_PATH = "/health"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9000
_legacy_langfuse_lock = Lock()
_legacy_langfuse_initialized = False


class MosaicoRequestHandler(DefaultRequestHandler):
    @validate_request_params
    async def on_cancel_task(self, params: CancelTaskRequest, context: ServerCallContext) -> Task | None:
        # Apply the same owner-scoped lookup as GetTask before cancellation.
        if await self.task_store.get(params.id, context) is None:
            raise TaskNotFoundError
        return await super().on_cancel_task(params, context)


def _health_route(native: NativeRoute | None):
    async def route(request: Request) -> JSONResponse:
        health = await (health_check() if native is None else health_check(native.health_handler))
        is_healthy = health == "OK"
        status_code = 200 if is_healthy else 503
        content = {"is_healthy": is_healthy, "status": health}
        if not is_healthy:
            content["detail"] = health
        return JSONResponse(content, status_code=status_code)

    return route


def _configure_runtime() -> None:
    """Idempotent import-time configuration. Safe to call from tests (no server start).

    NOTE: setup_logger(JSON) is deliberately NOT called here. Reconfiguring the loguru
    sink as an import-time side effect runs *before* pr_agent's lazy Dynaconf config has
    finished loading, which trips a circular import (pr_agent.log <-> custom_merge_loader)
    when server.py is the first module to trigger the config load (e.g. at test collection).
    The JSON logger is configured in start() instead (real runtime), where the config is
    already loaded. build_app() does not depend on the JSON sink."""
    apply_mosaico_env()
    # Idempotent registration (register_git_provider("mosaico_diff", ...)).
    import pr_agent.mosaico.provider_registration  # noqa: F401


def _configure_langfuse() -> None:
    """Construct the Langfuse client ONCE with a2a transport spans suppressed.
    No-op when creds are absent; degrades on any failure."""
    if not langfuse_env_present():
        return
    try:
        from langfuse import Langfuse
        # Preserve pre-v4 export behavior while suppressing only A2A transport spans.
        Langfuse(should_export_span=lambda span: (
            span.instrumentation_scope is None or span.instrumentation_scope.name != "a2a-python-sdk"
        ))
        get_logger().info("MOSAICO: Langfuse client initialised (a2a-python-sdk spans blocked).")
    except Exception as e:
        get_logger().warning(f"MOSAICO: Langfuse client init failed (continuing untraced): {e}")


def _configure_legacy_langfuse() -> None:
    global _legacy_langfuse_initialized
    with _legacy_langfuse_lock:
        if not _legacy_langfuse_initialized:
            _configure_langfuse()
            _legacy_langfuse_initialized = True


def build_app(native_handler=None):
    """Build the Starlette app: A2A card + JSONRPC routes + /health, with RawContextMiddleware on it (A2A 1.0).

    ``native_handler(tracing)`` is the staged native handler factory, and None keeps the shipping handler."""
    native = None if native_handler is None else NativeRoute(native_handler)
    if native is None:
        _configure_legacy_langfuse()
    auth_backend = MosaicoAuthenticationBackend(get_settings().get("MOSAICO.BEARER_TOKENS", {}))
    card = build_agent_card(require_auth=auth_backend.enabled)
    executor = PRAgentExecutor(native=native)
    task_store = MosaicoTaskStore(
        max_tasks_per_owner=get_settings().get("MOSAICO.TASK_STORE_MAX_TASKS_PER_OWNER", 1000),
        on_task_evicted=executor.forget_task,
    )
    executor.task_store = task_store
    handler = MosaicoRequestHandler(
        agent_executor=executor,
        task_store=task_store,
        agent_card=card,
    )
    routes = [
        *create_agent_card_routes(card),          # GET /.well-known/agent-card.json
        *create_jsonrpc_routes(handler, rpc_url="/", context_builder=MosaicoCallContextBuilder()),
        Route(HEALTH_PATH, _health_route(native), methods=["GET"]),
    ]
    return Starlette(routes=routes, lifespan=None if native is None else native.lifespan, middleware=[
        Middleware(AuthenticationMiddleware, backend=auth_backend, on_error=authentication_error),
        Middleware(RequestBodyLimitMiddleware, max_body_size=get_max_request_body_size()),
        Middleware(RawContextMiddleware),
    ])


def start() -> None:
    import uvicorn
    setup_logger(fmt=LoggingFormat.JSON)
    host = os.getenv("HOST", DEFAULT_HOST)
    port = int(os.getenv("PORT", DEFAULT_PORT))
    app = build_app()
    get_logger().info(f"Starting PR-Agent MOSAICO solution agent on {host}:{port}")
    uvicorn.run(app, host=host, port=port)


# Import-time configuration (so build_app works in tests). uvicorn only starts in __main__.
_configure_runtime()


if __name__ == "__main__":
    start()
