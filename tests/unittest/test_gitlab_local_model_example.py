"""Keep the GitLab local-model recipe usable without hosted inference."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO_ROOT / "examples" / "gitlab-local-model.yml"


def test_gitlab_local_recipe_resolves_without_cloud_models():
    job = yaml.safe_load(_EXAMPLE.read_text(encoding="utf-8"))["pr_agent_local"]
    environment = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("CONFIG__", "MODEL_ROUTING__", "LITELLM__", "OLLAMA__"))
    }
    environment.update(job["variables"])
    environment["PYTHONPATH"] = str(_REPO_ROOT)
    environment["AWS_EC2_METADATA_DISABLED"] = "true"
    environment.pop("OPENAI_API_KEY", None)
    environment.pop("OPENAI_KEY", None)
    check = """
from pr_agent.algo.ai_handlers.litellm_ai_handler import LiteLLMAIHandler
from pr_agent.config_loader import get_settings

settings = get_settings()
assert settings.config.git_provider == "gitlab"
assert settings.config.model.startswith("ollama_chat/")
assert settings.config.model_weak == settings.config.model
assert settings.config.fallback_models == []
assert settings.model_routing.enable is False
assert settings.config.use_repo_settings_file is False
assert settings.config.use_global_settings_file is False
handler = LiteLLMAIHandler()
assert handler._custom_llm_provider == "ollama_chat"
for model in (settings.config.model, settings.config.model_weak):
    params = handler._get_provider_request_params(model)
    assert params["api_base"] == "http://127.0.0.1:11434"
"""
    result = subprocess.run(
        [sys.executable, "-c", check], cwd=_REPO_ROOT, env=environment,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("failed_command", "expected_commands"), [
    ("", ["doctor", "describe", "review"]),
    ("doctor", ["doctor"]),
    ("describe", ["doctor", "describe"]),
])
def test_gitlab_local_recipe_stops_on_failure(tmp_path, failed_command, expected_commands):
    shell = shutil.which("bash")
    if os.name == "nt":
        git = shutil.which("git")
        shell = str(Path(git).parent.parent / "bin" / "bash.exe") if git else None
    if not shell or not Path(shell).is_file():
        pytest.skip("Bash is required to execute the Linux shell-runner example")
    job = yaml.safe_load(_EXAMPLE.read_text(encoding="utf-8"))["pr_agent_local"]
    script = "\n".join(job["script"])
    environment = os.environ | job["variables"] | {
        "GITLAB_PERSONAL_ACCESS_TOKEN": "synthetic-token",
        "CI_SERVER_URL": "https://gitlab.example",
        "CI_MERGE_REQUEST_PROJECT_URL": "https://gitlab.example/group/project",
        "CI_MERGE_REQUEST_IID": "7",
        "FAILED_COMMAND": failed_command,
    }
    stub = """
python() {
    [ "$GITLAB__PERSONAL_ACCESS_TOKEN" = "synthetic-token" ] || return 8
    [ "$GITLAB__URL" = "https://gitlab.example" ] || return 8
    printf '%s\\n' "$*" >> calls.txt
    [ "${!#}" != "$FAILED_COMMAND" ] || return 7
}
"""
    result = subprocess.run(
        [shell, "-c", stub + script], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=30,
    )
    calls = (tmp_path / "calls.txt").read_text(encoding="utf-8").splitlines()
    assert result.returncode == (7 if failed_command else 0), result.stdout + result.stderr
    assert [call.split()[-1] for call in calls] == expected_commands
    for call in calls[1:]:
        assert "--pr_url=https://gitlab.example/group/project/-/merge_requests/7" in call
