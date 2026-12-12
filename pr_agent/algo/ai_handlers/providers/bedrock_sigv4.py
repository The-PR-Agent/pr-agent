"""Sign Bedrock Runtime requests with captured static SigV4 credentials."""

from dataclasses import dataclass, field

from botocore.auth import SIGV4_TIMESTAMP, SigV4Auth, get_current_datetime
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials


@dataclass(frozen=True)
class BedrockSigV4Credentials:
    region: str
    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str | None = field(default=None, repr=False)


def _sign_converse_request(request: AWSRequest, credentials: BedrockSigV4Credentials) -> None:
    identity = Credentials(credentials.access_key_id, credentials.secret_access_key, credentials.session_token)
    signer = SigV4Auth(identity, "bedrock", credentials.region)
    request.context["timestamp"] = get_current_datetime().strftime(SIGV4_TIMESTAMP)
    # SigV4Auth.add_auth also logs the canonical request, including the session token.
    signer._modify_request_before_signing(request)
    canonical = signer.canonical_request(request)
    signature = signer.signature(signer.string_to_sign(request, canonical), request)
    signer._inject_signature_to_request(request, signature)
