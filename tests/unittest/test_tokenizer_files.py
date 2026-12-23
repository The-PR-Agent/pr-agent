import hashlib
import os

import pytest
import requests
from tiktoken.load import read_file_cached

from pr_agent import _configure_tiktoken_cache


@pytest.fixture
def clean_cache_env(monkeypatch):
    for name in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR", "CUSTOM_TIKTOKEN_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("cache_present", [False, True])
def test_uses_seeded_image_cache_when_present(clean_cache_env, monkeypatch, cache_present):
    monkeypatch.setattr(os.path, "isdir", lambda path: path == "/opt/pr-agent/tiktoken" and cache_present)

    _configure_tiktoken_cache()

    assert os.environ.get("TIKTOKEN_CACHE_DIR") == ("/opt/pr-agent/tiktoken" if cache_present else None)


@pytest.mark.parametrize("variable", ["TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"])
@pytest.mark.parametrize("directory", ["", "/host/cache"])
def test_keeps_host_chosen_cache(clean_cache_env, monkeypatch, variable, directory):
    monkeypatch.setenv(variable, directory)
    monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", "/custom/cache")

    _configure_tiktoken_cache()

    assert os.environ[variable] == directory
    assert variable == "TIKTOKEN_CACHE_DIR" or "TIKTOKEN_CACHE_DIR" not in os.environ


def test_honours_custom_cache_variable(clean_cache_env, monkeypatch):
    monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", "/custom/cache")

    _configure_tiktoken_cache()

    assert os.environ["TIKTOKEN_CACHE_DIR"] == "/custom/cache"


def test_cached_tokenizer_bytes_load_without_network(clean_cache_env, monkeypatch, tmp_path):
    monkeypatch.setenv("CUSTOM_TIKTOKEN_CACHE_DIR", str(tmp_path))
    location = "https://tokenizer.invalid/fixture.tiktoken"
    contents = b"YQ== 0\n"
    (tmp_path / hashlib.sha1(location.encode()).hexdigest()).write_bytes(contents)

    def no_network(*args, **kwargs):
        raise AssertionError("tiktoken tried to download")

    monkeypatch.setattr(requests, "get", no_network)
    _configure_tiktoken_cache()

    assert read_file_cached(location, hashlib.sha256(contents).hexdigest()) == contents
