"""Sign Bedrock Runtime requests with request-scoped SigV4 credentials."""

import asyncio
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from urllib.parse import urlsplit

from botocore import UNSIGNED
from botocore.auth import SIGV4_TIMESTAMP, SigV4Auth, get_current_datetime
from botocore.awsrequest import AWSRequest
from botocore.config import Config
from botocore.credentials import (
    AssumeRoleWithWebIdentityCredentialFetcher,
    ContainerProvider,
    CredentialProvider,
    Credentials,
    DeferredRefreshableCredentials,
    InstanceMetadataProvider,
)
from botocore.exceptions import BotoCoreError, ClientError
from botocore.httpsession import URLLib3Session
from botocore.session import Session
from botocore.utils import FileWebIdentityTokenLoader, InstanceMetadataFetcher

from pr_agent.log import get_logger

BEDROCK_ROLE_ENVIRONMENT = (
    "AWS_EC2_METADATA_DISABLED", "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_ROLE_ARN", "AWS_ROLE_SESSION_NAME",
    ContainerProvider.ENV_VAR, ContainerProvider.ENV_VAR_FULL, ContainerProvider.ENV_VAR_AUTH_TOKEN,
    ContainerProvider.ENV_VAR_AUTH_TOKEN_FILE,
)


class BedrockRoleCredentials:
    """Resolve and refresh a single captured AWS workload credential source."""

    def __init__(self, provider: CredentialProvider):
        self._provider = provider
        self._identity = None
        self._lock = Lock()

    def read_credentials(self):
        with self._lock:
            if self._identity is None:
                self._identity = self._provider.load()
            return self._identity.get_frozen_credentials() if self._identity is not None else None


class _WebIdentityProvider(CredentialProvider):
    def __init__(self, region: str, token_path: str, role_arn: str, session_name: str | None):
        self._region = region
        self._token_loader = FileWebIdentityTokenLoader(token_path)
        self._role_arn = role_arn
        self._session_name = session_name

    def load(self):
        def sts_client(service: str, **_):
            return Session().create_client(
                service, region_name=self._region, endpoint_url=f"https://sts.{self._region}.amazonaws.com",
                config=Config(signature_version=UNSIGNED, proxies={}),
            )

        options = {"RoleSessionName": self._session_name} if self._session_name else {}
        fetcher = AssumeRoleWithWebIdentityCredentialFetcher(
            sts_client, self._token_loader, self._role_arn, extra_args=options,
        )
        return DeferredRefreshableCredentials(fetcher.fetch_credentials, "assume-role-with-web-identity")


def capture_bedrock_role(region: str, env: Mapping[str, str]) -> BedrockRoleCredentials:
    """Select explicit IRSA, AWS container metadata, or standard EC2 IMDSv2."""
    token_path, role_arn = env.get("AWS_WEB_IDENTITY_TOKEN_FILE"), env.get("AWS_ROLE_ARN")
    if token_path or role_arn:
        if not token_path or not re.fullmatch(r"arn:aws:iam::\d{12}:role/[A-Za-z0-9_/+=,.@-]+", role_arn or ""):
            raise ValueError("Bedrock web identity requires a token file and an AWS IAM role ARN")
        provider = _WebIdentityProvider(region, token_path, role_arn, env.get("AWS_ROLE_SESSION_NAME"))
        return BedrockRoleCredentials(provider)

    relative = env.get(ContainerProvider.ENV_VAR)
    full_url = env.get(ContainerProvider.ENV_VAR_FULL)
    if relative or full_url:
        if relative:
            endpoint = urlsplit(relative)
            allowed = relative.startswith("/") and not relative.startswith("//") and not endpoint.netloc
        else:
            endpoint = urlsplit(full_url)
            allowed = endpoint.scheme in ("http", "https") and endpoint.hostname in (
                "169.254.170.2", "169.254.170.23", "fd00:ec2::23",
            ) and endpoint.username is None
        if not allowed or endpoint.fragment or any(char.isspace() for char in (relative or full_url)):
            raise ValueError("Bedrock task-role credentials require an AWS container metadata endpoint")
        selectors = (
            ContainerProvider.ENV_VAR, ContainerProvider.ENV_VAR_FULL, ContainerProvider.ENV_VAR_AUTH_TOKEN,
            ContainerProvider.ENV_VAR_AUTH_TOKEN_FILE,
        )
        environ = {name: env[name] for name in selectors if env.get(name)}
        return BedrockRoleCredentials(ContainerProvider(environ=environ))

    fetcher = InstanceMetadataFetcher(env=env, config={"ec2_metadata_v1_disabled": True})
    fetcher._session.close()
    fetcher._session = URLLib3Session(timeout=1, proxies={})
    return BedrockRoleCredentials(InstanceMetadataProvider(fetcher))


@dataclass(frozen=True)
class BedrockSigV4Credentials:
    region: str
    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)
    role: BedrockRoleCredentials | None = field(default=None, repr=False, compare=False)
    static_fallback: "BedrockSigV4Credentials | None" = field(default=None, repr=False, compare=False)

    async def for_attempt(self) -> "BedrockSigV4Credentials":
        """Resolve managed credentials off the event loop and retain a configured static fallback."""
        if self.role is None:
            return self
        try:
            identity = await asyncio.to_thread(self.role.read_credentials)
        except (BotoCoreError, ClientError, OSError) as error:
            get_logger().warning(f"Bedrock workload credentials failed: {type(error).__name__}")
            identity = None
        if identity and identity.access_key and identity.secret_key:
            return BedrockSigV4Credentials(self.region, identity.access_key, identity.secret_key, identity.token)
        if self.access_key_id and self.secret_access_key:
            return BedrockSigV4Credentials(self.region, self.access_key_id, self.secret_access_key, self.session_token)
        raise ValueError("Bedrock could not resolve workload credentials")

    def fallback_after_rejection(self, attempted: "BedrockSigV4Credentials") -> "BedrockSigV4Credentials | None":
        fallback = self.static_fallback
        if self.role is not None and self.access_key_id and self.secret_access_key:
            fallback = BedrockSigV4Credentials(
                self.region, self.access_key_id, self.secret_access_key, self.session_token,
            )
        return fallback if fallback is not None and fallback != attempted else None


def _sign_converse_request(request: AWSRequest, credentials: BedrockSigV4Credentials) -> None:
    identity = Credentials(credentials.access_key_id, credentials.secret_access_key, credentials.session_token)
    signer = SigV4Auth(identity, "bedrock", credentials.region)
    request.context["timestamp"] = get_current_datetime().strftime(SIGV4_TIMESTAMP)
    # SigV4Auth.add_auth also logs the canonical request, including the session token.
    signer._modify_request_before_signing(request)
    canonical = signer.canonical_request(request)
    signature = signer.signature(signer.string_to_sign(request, canonical), request)
    signer._inject_signature_to_request(request, signature)
