"""Startup validation and credential-free SDK call context for MOSAICO."""
from collections.abc import Mapping

import pytest
from dynaconf import Dynaconf
from starlette.authentication import AuthCredentials, SimpleUser
from starlette.requests import Request

from pr_agent.config_loader import current_dir, dynconf_kwargs
from pr_agent.mosaico.auth import MosaicoAuthenticationBackend, MosaicoCallContextBuilder


@pytest.mark.parametrize("tokens", [
    None, "secret", [], {"": "secret"}, {"a b": "secret"}, {"alice": ""},
    {"alice": "with spaces"}, {"alice": "nonascii-é"}, {"alice": 123},
    {"alice": "same", "bob": "same"},
])
def test_invalid_credentials_fail_startup(tokens):
    with pytest.raises(ValueError, match="mosaico.bearer_tokens"):
        MosaicoAuthenticationBackend(tokens)


@pytest.mark.parametrize("tokens", [
    '@json {"alice": "secret"}',
    '@json{"alice":"secret"}',
])
def test_json_encoded_credentials_are_parsed(tokens):
    backend = MosaicoAuthenticationBackend(tokens)
    assert backend.enabled
    assert backend.credentials == (("alice", b"secret"),)


@pytest.mark.parametrize(("tokens", "match"), [
    ("@json {not json}", "is not valid @json"),
    ('@json ["alice"]', "must map principal names"),
    ('@json {"alice": "same", "bob": "same"}', "must use a distinct secret"),
    ('@json {"alice": "with spaces"}', "invalid principal or bearer secret"),
    ('@json {"alice": "a", "alice": "b"}', "duplicate key"),
])
def test_invalid_json_encoded_credentials_fail_startup(tokens, match):
    with pytest.raises(ValueError, match=match):
        MosaicoAuthenticationBackend(tokens)


def test_malformed_json_error_does_not_retain_the_value():
    with pytest.raises(ValueError) as excinfo:
        MosaicoAuthenticationBackend('@json {"alice": "super-secret"')
    assert "super-secret" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_empty_json_credentials_keep_authentication_disabled():
    assert not MosaicoAuthenticationBackend("@json {}").enabled


def test_json_env_value_reaches_the_backend_as_a_string(monkeypatch):
    monkeypatch.setenv("AUTO_CAST_FOR_DYNACONF", "false")
    monkeypatch.setenv("MOSAICO__BEARER_TOKENS", '@json {"alice": "secret"}')
    settings = Dynaconf(
        envvar_prefix=False,
        load_dotenv=False,
        settings_files=[f"{current_dir}/settings/configuration.toml"],
        **dynconf_kwargs,
    )
    raw = settings.get("MOSAICO.BEARER_TOKENS")
    assert isinstance(raw, str)
    assert MosaicoAuthenticationBackend(raw).credentials == (("alice", b"secret"),)


def test_toml_env_value_reaches_the_backend_as_a_mapping(monkeypatch):
    monkeypatch.setenv("AUTO_CAST_FOR_DYNACONF", "false")
    monkeypatch.setenv("MOSAICO__BEARER_TOKENS", '{"alice"="secret"}')
    settings = Dynaconf(
        envvar_prefix=False,
        load_dotenv=False,
        settings_files=[f"{current_dir}/settings/configuration.toml"],
        **dynconf_kwargs,
    )
    raw = settings.get("MOSAICO.BEARER_TOKENS")
    assert isinstance(raw, Mapping)
    assert not isinstance(raw, str)
    assert MosaicoAuthenticationBackend(raw).credentials == (("alice", b"secret"),)


def test_toml_table_still_reaches_the_backend_as_a_mapping(monkeypatch, tmp_path):
    monkeypatch.delenv("MOSAICO__BEARER_TOKENS", raising=False)
    configuration = tmp_path / "configuration.toml"
    configuration.write_text('[mosaico]\nbearer_tokens = { alice = "secret" }\n')
    settings = Dynaconf(
        envvar_prefix=False,
        load_dotenv=False,
        settings_files=[str(configuration)],
        **dynconf_kwargs,
    )
    raw = settings.get("MOSAICO.BEARER_TOKENS")
    assert isinstance(raw, Mapping)
    assert not isinstance(raw, str)
    assert MosaicoAuthenticationBackend(raw).credentials == (("alice", b"secret"),)


def test_call_context_uses_authenticated_user_and_drops_bearer_secret():
    request = Request({
        "type": "http", "method": "POST", "path": "/",
        "headers": [(b"authorization", b"Bearer private-secret"), (b"a2a-version", b"1.0")],
        "user": SimpleUser("alice"), "auth": AuthCredentials(["authenticated"]),
    })
    ctx = MosaicoCallContextBuilder().build(request)
    assert ctx.user.user_name == "alice"
    assert ctx.user.is_authenticated
    assert ctx.state["headers"] == {"a2a-version": "1.0"}
    assert "private-secret" not in repr(ctx)
