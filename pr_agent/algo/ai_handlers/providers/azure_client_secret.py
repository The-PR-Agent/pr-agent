"""Resolve configured Azure AD client-secret tokens for native Azure Chat and Responses routes."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from typing import TYPE_CHECKING

from pr_agent.log import get_logger

if TYPE_CHECKING:
    from azure.core.credentials import TokenCredential

AZURE_OPENAI_SCOPE = "https://cognitiveservices.azure.com/.default"
_REDACT_CREDENTIAL_LOGS = ContextVar("redact_azure_credential_logs", default=False)
_CREDENTIAL_LOGGERS = (
    "azure.identity._internal.get_token_mixin",
    "azure.identity._internal.decorators",
    "msal.application",
    "msal.token_cache",
)


def _keep_sdk_log(_record: logging.LogRecord) -> bool:
    return not _REDACT_CREDENTIAL_LOGS.get()


def _create_credential(factory, **options) -> TokenCredential:
    for name in _CREDENTIAL_LOGGERS:
        logging.getLogger(name).addFilter(_keep_sdk_log)
    context = _REDACT_CREDENTIAL_LOGS.set(True)
    try:
        return factory(**options)
    except Exception as error:
        get_logger().error(f"Failed to create Azure AD credential: {type(error).__name__}")
        failure = ValueError if isinstance(error, ValueError) else RuntimeError
    finally:
        _REDACT_CREDENTIAL_LOGS.reset(context)
    raise failure("Failed to create Azure AD credential")


def create_azure_ad_credential(
    tenant_id: str, client_id: str, client_secret: str, *, authority: str | None = None,
) -> TokenCredential:
    """Create the handler-owned credential, which keeps its own unexpired token."""
    from azure.identity import ClientSecretCredential

    return _create_credential(
        ClientSecretCredential, tenant_id=tenant_id, client_id=client_id,
        client_secret=client_secret, authority=authority,
    )


def create_azure_password_credential(
    client_id: str, username: str, password: str, *, authority: str | None = None,
) -> TokenCredential:
    from azure.identity import UsernamePasswordCredential

    return _create_credential(
        UsernamePasswordCredential, client_id=client_id, username=username, password=password, authority=authority,
    )


def _read_token(credential: TokenCredential, scope: str) -> str:
    from azure.core.exceptions import ClientAuthenticationError

    context = _REDACT_CREDENTIAL_LOGS.set(True)
    try:
        return credential.get_token(scope).token
    except Exception as error:
        get_logger().error(f"Failed to get Azure AD token: {type(error).__name__}")
        failure = ClientAuthenticationError if isinstance(error, ClientAuthenticationError) else RuntimeError
    finally:
        _REDACT_CREDENTIAL_LOGS.reset(context)
    raise failure("Failed to get Azure AD token")


async def resolve_azure_ad_token(credential: TokenCredential, scope: str = AZURE_OPENAI_SCOPE) -> str:
    """Resolve one attempt's bearer token in a worker thread, which a cancelled caller leaves running."""
    token = await asyncio.to_thread(_read_token, credential, scope)
    if not isinstance(token, str) or not token or token.startswith("oidc/") or any(
        not 33 <= ord(char) <= 126 for char in token
    ):
        raise ValueError("Azure AD token was not resolved for this request")
    return token
