"""Load request-owned Google Cloud ADC for Vertex generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from google.oauth2.credentials import Credentials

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


def load_captured_vertex_user_adc(
    snapshot: Mapping[str, object], project_id: str | None,
) -> tuple[Credentials, str]:
    """Load an authorized-user credential from an existing file snapshot."""
    from google.oauth2.credentials import Credentials

    if snapshot["error"]:
        raise ValueError(f"Unable to snapshot default Vertex credentials: {snapshot['error']}")
    info = snapshot["info"]
    if not isinstance(info, dict) or info.get("type") != "authorized_user":
        raise ValueError("Vertex AI requires a captured authorized-user ADC file")
    credentials = Credentials.from_authorized_user_info(info, scopes=[VERTEX_ADC_SCOPE])
    if quota_project := snapshot["quota_project"]:
        credentials = credentials.with_quota_project(quota_project)
    return credentials, resolve_vertex_adc_project(snapshot, project_id)
