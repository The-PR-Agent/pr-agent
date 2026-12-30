---
title: "Gerrit Integration"
sidebar_position: 9
---

PR-Agent integrates with Gerrit over `git` and SSH and provides an optional webhook server for triggering commands on Gerrit changes.

## Prerequisites

- **`git` and `ssh` on `PATH`**: PR-Agent clones and fetches changes using `git`, and queries or posts review comments via `ssh -p <port> <user>@<host> gerrit review` and `gerrit query`.
- **Gerrit user account**: Create a dedicated Gerrit user with SSH key authentication configured on the host running PR-Agent and permissions to read target repositories and post reviews.
- **AI model API key**: Configure an API key for your model provider (see [Changing a model](../usage-guide/changing_a_model.md)).

## Configuration

Set `config.git_provider = "gerrit"` (or `CONFIG__GIT_PROVIDER=gerrit`) and configure the `[gerrit]` section in `pr_agent/settings/configuration.toml`, `.secrets.toml`, or via environment variables (`GERRIT__<KEY>`).

| Option | Default | Description |
| --- | --- | --- |
| `gerrit.url` | *(unset, required)* | Endpoint to the Gerrit service (for example `ssh://gerrit.example.com:29418`). Scheme, host, and port are parsed from this URL. |
| `gerrit.user` | *(unset, required)* | Gerrit username for SSH and Git authentication (for example `ai-reviewer`). |
| `gerrit.command_timeout_seconds` | `120` | Host-only positive finite timeout in seconds for each direct `git` or `ssh` child process. Timed-out SSH review writes are not retried because Gerrit may have accepted them. |
| `gerrit.webhook_username` | `""` | HTTP Basic Auth username required by the webhook server. |
| `gerrit.webhook_password` | `""` | HTTP Basic Auth password required by the webhook server. Both `webhook_username` and `webhook_password` must be set; otherwise the server rejects every call with HTTP `403`. |
| `gerrit.patch_server_endpoint` | *(unset, optional)* | External patch server URL where generated code-suggestion patches are uploaded (`POST` JSON `{"content", "path"}`), bounded by `config.http_request_timeout`. |
| `gerrit.patch_server_token` | *(unset, optional)* | Bearer token sent in the `Authorization` header when uploading patches to `patch_server_endpoint`. |

Example TOML configuration:

```toml
[config]
git_provider = "gerrit"

[gerrit]
url = "ssh://gerrit.example.com:29418"
user = "ai-reviewer"
command_timeout_seconds = 120
# Required when running the webhook server:
webhook_username = "pr-agent-webhook"
webhook_password = "<strong-password>"
# Optional external patch server for code suggestions:
# patch_server_endpoint = "http://127.0.0.1:5000/patch"
# patch_server_token = "<patch-server-token>"
```

Equivalent environment variables:

```bash
export CONFIG__GIT_PROVIDER=gerrit
export GERRIT__URL="ssh://gerrit.example.com:29418"
export GERRIT__USER="ai-reviewer"
export GERRIT__WEBHOOK_USERNAME="pr-agent-webhook"
export GERRIT__WEBHOOK_PASSWORD="<strong-password>"
export OPENAI__KEY="<your-openai-api-key>"
```

## Run via CLI

In Gerrit mode, `--pr_url` takes `<project>:<refspec>`, where `<refspec>` must match `refs/changes/NN/<change>/<patchset>` (for example `my-project:refs/changes/34/1234/1`):

```bash
CONFIG__GIT_PROVIDER=gerrit \
GERRIT__URL="ssh://gerrit.example.com:29418" \
GERRIT__USER="ai-reviewer" \
OPENAI__KEY="<your-openai-api-key>" \
pr-agent --pr_url my-project:refs/changes/34/1234/1 review
```

## Run as a webhook server

Start the Gerrit webhook server with:

```bash
python -m pr_agent.servers.gerrit_server
```

The server sets `CONFIG.GIT_PROVIDER=gerrit` and `CONFIG.CLI_MODE=True`, binds to `0.0.0.0:${PORT:-3000}`, and runs directly under Uvicorn rather than Gunicorn.

### Endpoints

- `GET /` — Health check returning `{"status": "ok"}`.
- `POST /api/v1/gerrit/{action}` — Runs a PR-Agent command on a Gerrit patchset. Requires HTTP Basic Auth matching `gerrit.webhook_username` and `gerrit.webhook_password`.
  - Allowed `{action}` values: `review`, `describe`, `ask`, `improve`.
  - Request JSON body:
    ```json
    {
      "project": "my-project",
      "refspec": "refs/changes/34/1234/1",
      "msg": ""
    }
    ```
    `msg` is required for `ask` (blank `msg` returns HTTP `400`) and optional/ignored for other actions.

Example request:

```bash
curl -X POST "https://<PR_AGENT_HOSTNAME>/api/v1/gerrit/review" \
  -u "pr-agent-webhook:<strong-password>" \
  -H "Content-Type: application/json" \
  -d '{"project": "my-project", "refspec": "refs/changes/34/1234/1"}'
```

## Capabilities and limitations

See [Supported platforms](../overview/supported_platforms.md#gerrit-and-codecommit) for the full support matrix. In addition:

- Gerrit does not support `gfm_markdown`, so comments are converted to plain text and `/describe` omits semantic file types and a few other sections.
- Inline comments and `/ask_line` are not supported.
- `/help` without a question displays an unsupported-format notice instead of the command list (`/help <question>` works normally).
- Repository settings (`.pr_agent.toml`) are read from the cloned default branch, not the change itself.
- `ignore.glob` and `ignore.regex` apply to both the changed-file list and the reviewed diff.
