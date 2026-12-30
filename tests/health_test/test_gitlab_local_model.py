"""Opt-in real-inference checks for the shared GitHub/GitLab local-model launcher."""

import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(
    os.environ.get("PR_AGENT_TEST_OLLAMA") != "1",
    reason="Set PR_AGENT_TEST_OLLAMA=1 with the example model installed in a running local Ollama",
)
@pytest.mark.parametrize("provider", ["github", "gitlab"])
@pytest.mark.parametrize("command", ["review", "describe", "ask"])
def test_shared_launcher_with_real_local_inference(tmp_path, provider, command):
    endpoint = os.environ.get("PR_AGENT_TEST_OLLAMA_URL", "http://127.0.0.1:11434")
    address = urlsplit(endpoint)
    assert address.scheme == "http" and address.hostname in ("127.0.0.1", "::1"), "Use a loopback Ollama"
    environment = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("CONFIG__", "MODEL_ROUTING__", "LITELLM__", "OLLAMA__", "OPENAI"))
    }
    environment.update({
        "PYTHONPATH": os.pathsep.join((str(tmp_path), str(_REPO_ROOT))),
        "AWS_EC2_METADATA_DISABLED": "true",
    })
    diff = tmp_path / "change.diff"
    diff.write_text(
        "diff --git a/average.py b/average.py\n"
        "--- a/average.py\n"
        "+++ b/average.py\n"
        "@@ -1,4 +1,2 @@\n"
        " def average(values):\n"
        "-    if not values:\n"
        "-        return 0\n"
        "     return sum(values) / len(values)\n",
        encoding="utf-8",
    )
    markdown = tmp_path / "review.md"
    structured = tmp_path / "review.json"
    local_only_cli = """
import ipaddress
import socket
import sys

original_connect = socket.socket.connect
original_getaddrinfo = socket.getaddrinfo

def require_loopback(host):
    if isinstance(host, bytes):
        host = host.decode("ascii")
    if host == "localhost":
        return
    try:
        permitted = ipaddress.ip_address(host).is_loopback
    except ValueError:
        permitted = False
    if not permitted:
        raise RuntimeError(f"Local-model smoke test blocked non-loopback network access: {host}")

def local_connect(connection, address):
    require_loopback(address[0])
    return original_connect(connection, address)

def local_getaddrinfo(host, *arguments, **options):
    require_loopback(host)
    return original_getaddrinfo(host, *arguments, **options)

socket.socket.connect = local_connect
socket.getaddrinfo = local_getaddrinfo
"""
    (tmp_path / "sitecustomize.py").write_text(local_only_cli, encoding="utf-8")
    arguments = [
        "--provider", provider, "--api-base", endpoint, "--diff-file", str(diff),
        "--json-output", str(structured),
    ]
    if command == "review":
        arguments.extend(("--output", str(markdown)))
    arguments.append(command)
    if command == "ask":
        arguments.append("What happens when values is empty?")
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "examples" / "local_model.py"), *arguments],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=1200, encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(structured.read_text(encoding="utf-8"))
    assert isinstance(output["usage"], dict)
    if command == "review":
        assert markdown.read_text(encoding="utf-8").strip()
        assert isinstance(output["review"], dict)
        findings = output["review"]["key_issues_to_review"]
        assert findings, "The local model missed the deliberately introduced empty-input division error"
        assert any(word in json.dumps(findings).lower() for word in ("zero", "empty", "division"))
    elif command == "describe":
        assert output["title"]
        assert output["pr_files"]
    else:
        assert output["question"] == "What happens when values is empty?"
        assert output["answer"].strip()
        assert any(word in output["answer"].lower() for word in ("zero", "empty", "division"))
