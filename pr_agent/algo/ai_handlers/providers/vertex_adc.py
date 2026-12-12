"""Load request-owned Google Cloud ADC for Vertex generation."""

from __future__ import annotations

import asyncio
from threading import Lock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from google.auth.credentials import Credentials as GoogleCredentials
    from google.oauth2.credentials import Credentials
    from google.oauth2.service_account import Credentials as ServiceAccountCredentials

VERTEX_ADC_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def resolve_vertex_adc_project(
    snapshot: Mapping[str, object], project_id: str | None, credential_project: str | None = None,
) -> str:
    """Resolve the resource project from captured inputs."""
    resolved_project = project_id or credential_project or snapshot["sdk_project"]
    if not resolved_project:
        if snapshot["sdk_project_error"]:
            raise ValueError(f"Unable to snapshot Cloud SDK project: {snapshot['sdk_project_error']}")
        raise ValueError("Could not resolve project_id")
    if not isinstance(resolved_project, str):
        raise TypeError("Expected project_id to be a str")
    return resolved_project


def _captured_credential_info(snapshot: Mapping[str, object], credential_type: str) -> dict[str, object]:
    if snapshot["error"]:
        raise ValueError(f"Unable to snapshot default Vertex credentials: {snapshot['error']}")
    info = snapshot["info"]
    if not isinstance(info, dict) or info.get("type") != credential_type:
        raise ValueError(f"Vertex AI requires a captured {credential_type.replace('_', '-')} ADC file")
    return info


def load_captured_vertex_user_adc(
    snapshot: Mapping[str, object], project_id: str | None,
) -> tuple[Credentials, str]:
    """Load an authorized-user credential from an existing file snapshot."""
    from google.oauth2.credentials import Credentials

    info = _captured_credential_info(snapshot, "authorized_user")
    credentials = Credentials.from_authorized_user_info(info, scopes=[VERTEX_ADC_SCOPE])
    if quota_project := snapshot["quota_project"]:
        credentials = credentials.with_quota_project(quota_project)
    return credentials, resolve_vertex_adc_project(snapshot, project_id)


def load_captured_vertex_service_adc(
    snapshot: Mapping[str, object], project_id: str | None,
) -> tuple[ServiceAccountCredentials, str]:
    """Load a service account from an existing ADC file snapshot."""
    from google.oauth2.service_account import Credentials

    info = _captured_credential_info(snapshot, "service_account")
    credentials = Credentials.from_service_account_info(info, scopes=[VERTEX_ADC_SCOPE])
    if quota_project := snapshot["quota_project"]:
        credentials = credentials.with_quota_project(quota_project)
    return credentials, resolve_vertex_adc_project(snapshot, project_id, credentials.project_id)


def _read_access_token(credentials: GoogleCredentials) -> str:
    token = credentials.token
    if not isinstance(token, str) or not token.strip():
        raise ValueError("Captured Vertex ADC did not provide an access token")
    return token


def _refresh_access_token(credentials: GoogleCredentials) -> str:
    from google.auth.transport.requests import Request

    credentials.refresh(Request())
    return _read_access_token(credentials)


class VertexAuthorizedUserADC:
    """Own one captured authorized-user or service-account Vertex ADC identity and resource project."""

    __slots__ = ("_credentials", "_project", "_refresh_lock", "_refreshed")

    def __init__(self, snapshot: Mapping[str, object], project_id: str | None = None):
        info = snapshot["info"]
        service = isinstance(info, dict) and info.get("type") == "service_account"
        load = load_captured_vertex_service_adc if service else load_captured_vertex_user_adc
        self._credentials, self._project = load(snapshot, project_id)
        self._refresh_lock = Lock()
        self._refreshed = False

    @property
    def project(self) -> str:
        return self._project

    async def bearer_token(self) -> str:
        """Reuse a fresh access token from this credential instance."""
        return await asyncio.to_thread(self._read_or_refresh_token)

    def _read_or_refresh_token(self) -> str:
        from google.auth.credentials import TokenState

        credentials = self._credentials
        with self._refresh_lock:
            # The first exchange uses the captured refresh credential, as the legacy cold path does.
            if not self._refreshed or credentials.expiry is None or credentials.token_state is not TokenState.FRESH:
                self._refreshed = False
                token = _refresh_access_token(credentials)
            else:
                token = _read_access_token(credentials)
            self._refreshed = True
            return token


def prepare_captured_vertex_adc(
    snapshot: Mapping[str, object], project_id: str | None,
) -> tuple[Callable[[], Awaitable[str]], str]:
    """Bind a captured credential to the generation request that will refresh it."""
    info = snapshot["info"]
    if isinstance(info, dict) and info.get("type") == "service_account":
        credentials, project = load_captured_vertex_service_adc(snapshot, project_id)

        async def bearer_token() -> str:
            return await asyncio.to_thread(_refresh_access_token, credentials)

        return bearer_token, project
    credential = VertexAuthorizedUserADC(snapshot, project_id)
    return credential.bearer_token, credential.project
