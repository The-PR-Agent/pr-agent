import base64
from unittest.mock import patch

import pytest

from pr_agent.git_providers.bitbucket_provider import BitbucketProvider

REPO_URL = "https://bitbucket.org/workspace/repo.git"


def _b64(value: str) -> str:
    return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _clone(provider, tmp_path):
    captured = {}

    def fake_run(args, env, **kwargs):
        captured["args"] = args
        captured["env"] = env

    with patch("pr_agent.git_providers.git_provider.get_git_ssl_env", return_value={}), \
            patch("pr_agent.git_providers.git_provider.subprocess.run", side_effect=fake_run):
        cloned = provider.clone(REPO_URL, str(tmp_path / "repo"))
    return cloned, captured


def _provider(auth_type, **tokens):
    provider = BitbucketProvider.__new__(BitbucketProvider)
    provider.auth_type = auth_type
    for name, value in tokens.items():
        setattr(provider, name, value)
    return provider


def test_basic_auth_clone_uses_the_api_token_with_the_static_git_username(tmp_path):
    provider = _provider("basic", basic_token=_b64("alice@example.com:api-token-123"))

    cloned, captured = _clone(provider, tmp_path)

    assert cloned is not None
    assert captured["args"][-2] == REPO_URL
    assert captured["env"]["GIT_CONFIG_KEY_0"] == "http.extraHeader"
    assert captured["env"]["GIT_CONFIG_VALUE_0"] == (
        "Authorization: Basic " + _b64("x-bitbucket-api-token-auth:api-token-123")
    )


def test_bearer_auth_clone_still_uses_x_token_auth(tmp_path):
    provider = _provider("bearer", bearer_token="bearer-token-123")

    cloned, captured = _clone(provider, tmp_path)

    assert cloned is not None
    assert captured["env"]["GIT_CONFIG_VALUE_0"] == "Authorization: Basic " + _b64("x-token-auth:bearer-token-123")


@pytest.mark.parametrize("basic_token", ["not base64!", _b64("no-separator"), _b64("alice@example.com:")])
def test_basic_auth_clone_rejects_a_malformed_basic_token(tmp_path, basic_token):
    provider = _provider("basic", basic_token=basic_token)

    cloned, captured = _clone(provider, tmp_path)

    assert cloned is None
    assert captured == {}
