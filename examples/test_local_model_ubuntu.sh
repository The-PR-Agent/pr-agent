#!/bin/bash
set -eu

. /etc/os-release
if [ "$ID" != ubuntu ] || [ "$VERSION_ID" != 24.04 ]; then
    echo "This validation requires Ubuntu 24.04" >&2
    exit 1
fi
printf 'Testing on %s\n' "$PRETTY_NAME"

python -m pytest \
    tests/unittest/test_local_model_example.py \
    tests/unittest/test_gitlab_local_model_example.py \
    tests/unittest/test_cli_doctor.py \
    tests/unittest/test_plain_diff_mode_e2e.py \
    tests/unittest/test_git_provider_lazy_imports.py \
    tests/unittest/test_gitlab*.py \
    tests/unittest/test_github_provider*.py -q

ollama serve </dev/null >/tmp/pr-agent-ollama.log 2>&1 &
ollama_process=$!
trap 'kill "$ollama_process"; wait "$ollama_process" || true' EXIT
ready=false
for attempt in $(seq 1 30); do
    if curl --silent --fail http://127.0.0.1:11434/api/version; then
        ready=true
        break
    fi
    sleep 1
done
if [ "$ready" != true ]; then
    cat /tmp/pr-agent-ollama.log >&2
    exit 1
fi

PR_AGENT_TEST_OLLAMA=1 python -m pytest tests/health_test/test_gitlab_local_model.py -q
