"""Run the same local Ollama workflow against GitHub, GitLab, or a unified diff."""

import argparse
import os
import subprocess
import sys
from urllib.parse import urlsplit


def run(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("github", "gitlab"))
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--pr-url")
    target.add_argument("--diff-file")
    parser.add_argument("--model", default="qwen2.5-coder:1.5b", help="A locally installed Ollama model tag")
    parser.add_argument("--api-base", default="http://127.0.0.1:11434")
    parser.add_argument("--context-tokens", type=int, default=16384)
    parser.add_argument("--output")
    parser.add_argument("--json-output")
    parser.add_argument("command", choices=("doctor", "review", "describe", "ask"))
    parser.add_argument("question", nargs="?")
    options = parser.parse_args(arguments)
    if (
        not options.model.strip() or "/" in options.model
        or any(character.isspace() for character in options.model)
        or options.model.lower().endswith((":cloud", "-cloud"))
    ):
        parser.error("--model must be a local Ollama tag without a provider prefix, cloud suffix, or whitespace")
    try:
        endpoint = urlsplit(options.api_base)
        valid_endpoint = (
            endpoint.scheme == "http" and endpoint.hostname in ("localhost", "127.0.0.1", "::1")
            and endpoint.username is None and endpoint.password is None
            and endpoint.path in ("", "/") and not endpoint.query and not endpoint.fragment
            and (endpoint.port is None or endpoint.port > 0)
        )
    except ValueError:
        valid_endpoint = False
    if not valid_endpoint:
        parser.error("--api-base must be a loopback HTTP Ollama endpoint")
    if options.context_tokens < 8192:
        parser.error("--context-tokens must be at least 8192; match the running Ollama server")
    if options.command == "doctor":
        if options.pr_url or options.diff_file or options.output or options.json_output or options.question:
            parser.error("doctor accepts no target, question, or output options")
    elif not options.pr_url and not options.diff_file:
        parser.error("provide --pr-url or --diff-file")
    if options.pr_url:
        if not options.provider:
            parser.error("--provider is required for --pr-url, including self-managed hosts")
        try:
            address = urlsplit(options.pr_url)
            valid_url = (
                address.scheme in ("http", "https") and bool(address.hostname)
                and address.username is None and address.password is None
                and (address.port is None or address.port > 0)
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            parser.error("--pr-url must be an HTTP(S) URL without embedded credentials")
    if options.command == "ask" and not options.question:
        parser.error("ask requires a question")
    if options.command != "ask" and options.question:
        parser.error("only ask accepts a question")
    if options.output and options.command != "review":
        parser.error("--output is supported for review; use --json-output for describe or ask")

    environment = os.environ.copy()
    environment.pop("PR_AGENT_EXTRA_CONFIG_URL", None)
    model = f"ollama_chat/{options.model}"
    environment.update({
        "CONFIG__GIT_PROVIDER": options.provider or "github",
        "CONFIG__MODEL": model,
        "CONFIG__MODEL_WEAK": model,
        "CONFIG__FALLBACK_MODELS": "[]",
        "CONFIG__USE_REPO_SETTINGS_FILE": "false",
        "CONFIG__USE_GLOBAL_SETTINGS_FILE": "false",
        "CONFIG__USE_GROUP_SETTINGS_FILE": "false",
        "CONFIG__EXTRA_CONFIG_URL": "",
        "CONFIG__CUSTOM_MODEL_MAX_TOKENS": str(options.context_tokens),
        "CONFIG__MAX_OUTPUT_TOKENS": "4096",
        "CONFIG__AI_TIMEOUT": "600",
        "CONFIG__DUPLICATE_PROMPT_EXAMPLES": "true",
        "MODEL_ROUTING__ENABLE": "false",
        "LITELLM__CUSTOM_LLM_PROVIDER": "ollama_chat",
        "LITELLM__ENABLE_CALLBACKS": "false",
        "LITELLM__TURN_OFF_MESSAGE_LOGGING": "true",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "OLLAMA__API_BASE": options.api_base,
    })
    command = [sys.executable, "-m", "pr_agent.cli"]
    invocation = []
    for flag, value in (
        ("--pr_url", options.pr_url), ("--diff-file", options.diff_file),
        ("--output", options.output), ("--json-output", options.json_output),
    ):
        if value is not None:
            invocation.extend((flag, value))
    invocation.append(options.command)
    if options.question is not None:
        invocation.append(options.question)
    try:
        preflight = subprocess.run([*command, "doctor"], env=environment, check=False)
        if preflight.returncode or options.command == "doctor":
            return preflight.returncode
        return subprocess.run([*command, *invocation], env=environment, check=False).returncode
    except OSError as error:
        parser.error(f"Could not start PR-Agent: {error}")


if __name__ == "__main__":
    raise SystemExit(run())
