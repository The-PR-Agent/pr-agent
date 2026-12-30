# PR-Agent — MOSAICO solution-agent deployment bundle

Deployment assets for running **PR-Agent** as a [MOSAICO](https://mosaico-project.eu/) A2A
*solution agent*. This directory contains no Python and no pr-agent source — it consumes
PR-Agent as a published, version-pinned Docker image. The agent's source lives in
[`The-PR-Agent/pr-agent`](https://github.com/The-PR-Agent/pr-agent), under `pr_agent/mosaico/`;
it is merged into `main` and ships in every release wheel and image starting at `v0.36.0`.

## Relationship to the PR-Agent repository

This is not a fork and it never becomes one:

- The MOSAICO A2A server is PR-Agent code, released in tags `v0.36.0` onwards. This bundle
  holds zero Python — a compose overlay, registration and env templates, a smoke test,
  and this README.
- The release workflow publishes `pragent/pr-agent:<version>-mosaico_agent` for every release,
  from the same CI matrix that builds its other images — the MOSAICO target cannot silently
  stop being built without the whole release failing.
- [Eclipse CI](https://gitlab.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent)
  republishes the existing `0.41.0-mosaico_agent` image, pinned by its upstream index digest,
  as `registry.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent:0.41.0-mosaico_agent`.
  Same-project merge requests publish `mr-<iid>-<full-commit-sha>` previews. Only a push to
  the default branch publishes the stable version tag, after the preceding CI checks.
  The initial stable tag becomes available after the Eclipse CI change is merged and its
  publication succeeds; validate its preview with `IMAGE=<preview-image> ./smoke_test.sh` meanwhile.
- Shared deployment files are maintained here, under `docker/mosaico/` in
  `github.com/The-PR-Agent/pr-agent`. Apply matching focused edits to the Eclipse deployment
  mirror. Its root `Dockerfile` and `.gitlab-ci.yml` belong to Eclipse and are maintained there.
- To upgrade, change the upstream version and index digest in Eclipse's `Dockerfile` and
  the stable `IMAGE_TAG` in its `.gitlab-ci.yml`. Update the matching image references in
  the compose overlay, smoke default, and README here and in Eclipse, then validate the
  published preview with the existing smoke script before merging the release change.

## Quick start (standalone, no demonstrator)

Boots from a bare `docker pull` in a couple of seconds — no repo clone, no build:

```bash
docker pull registry.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent:0.41.0-mosaico_agent
docker run -d --name pr-agent-mosaico -p 9000:9000 \
  -e API_BASE=https://your-openai-compatible-endpoint/v1 \
  -e API_KEY=sk-... \
  -e MODEL_NAME=openai/your-model-slug \
  registry.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent:0.41.0-mosaico_agent

curl -s http://localhost:9000/.well-known/agent-card.json | python3 -m json.tool
```

Endpoints (port `9000`):
- `GET /.well-known/agent-card.json` — the A2A agent card
- `POST /` — A2A 1.0 JSON-RPC. Send the `SendMessage` method with an
  `A2A-Version: 1.0` header; the header is required, as the server treats a request
  without it as protocol 0.3 and rejects it. The reply comes back as a task artifact
  (`result.task.artifacts[].parts[].text`), not as a status message.
- `GET /health` — a **live LLM connectivity probe** (200 healthy / 503 unhealthy)

Env-var contract (MOSAICO agent requirements are defined in the demonstrator's
[`docs/agent-requirements.md`](https://gitlab.eclipse.org/eclipse-research-labs/mosaico-project/mosaico-demonstrator/-/blob/main/docs/agent-requirements.md)):
- `API_BASE`, `API_KEY`, `MODEL_NAME` — the LLM connection
- `HOST` (default `0.0.0.0`), `PORT` (default `9000`) — bind address
- `AGENT_CARD_HOST`, `AGENT_CARD_PORT` — see below; unset by default
- `MODEL_MAX_TOKENS` (default `32000`) — token budget for models whose context size
  pr-agent does not already know
- `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` — optional observability

Expect a card whose top level carries `name: "PR-Agent Solution Agent"` and `version` equal to
the image tag's version (it is derived from the running build, never hand-maintained), with
skills `review`, `improve`, `describe`, `ask`, and the required
`https://mosaico-project.eu/extensions/mosaico-observability` extension.

### Caller authentication and request limits

Configure `MOSAICO__BEARER_TOKENS='@json {"reference-agent":"replace-with-generated-secret"}'`
in the agent's secret environment to require bearer authentication for JSON-RPC and the
live `/health` probe. Each configured principal has a distinct secret and its own tasks,
histories and artifacts. The public agent card advertises this requirement. Configure the
reference caller to send `Authorization: Bearer <secret>` over your HTTPS ingress.
The default empty map permits anonymous shared ownership; use it only on a trusted,
single-tenant network.

For `smoke_test.sh`, also set the client-side `MOSAICO_BEARER_TOKEN` in the script's environment.
For the overlay, add the server's `MOSAICO__BEARER_TOKENS` to the service environment through
your secret configuration, and set `PR_AGENT_BEARER_TOKEN` for its healthcheck. The reference
caller needs its own credential configuration. Missing/invalid credentials produce HTTP 401;
the agent-card GET remains public. Anonymous-mode probes need no token.

The shared `config.max_webhook_request_body_bytes` cap defaults to 5 MiB and returns HTTP 413
before parsing oversized bodies. `mosaico.routing_scan_max_chars` defaults to 65536 characters
for PR URL and command detection per segment; put those near the start of a message or its
surrounding prose. Diffs remain complete. Invalid observability UUIDs are ignored individually.
These controls do not impose task eviction, request rates, concurrency quotas or health caching.

### `AGENT_CARD_HOST` / `AGENT_CARD_PORT` — the one thing to get right

These two variables set the URL the agent advertises in `supportedInterfaces`. Leave them
unset and the card advertises `http://localhost:9000/`, which is reachable only from inside
the container itself. The failure this causes is **silent and late**: registration with
MOSAICO succeeds, the repository stores the unreachable URL, and the reference agent only
fails to dereference it once it tries to route a task to this agent.

In the demonstrator overlay below, these are already wired correctly:

```yaml
AGENT_CARD_HOST: ${PR_AGENT_HOST:-${DEFAULT_TASK_AGENT_HOST}}
AGENT_CARD_PORT: ${PR_AGENT_PORT:-23000}
```

Standalone, set them explicitly to whatever host/port the *caller* will use to reach the
container. Verify with:

```bash
curl -s http://<host>:<port>/.well-known/agent-card.json \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['supportedInterfaces'][0]['url'])"
```

If that prints a `localhost` URL, the deployment is wrong.

## Deploy into the mosaico-demonstrator

1. Copy `docker-compose.pr-agent.yml` into the demonstrator's `compose/` directory, next to
   `base-definitions.yml` — the overlay's `extends:` references resolve relative to that
   directory.
2. Copy `pr-agent-solution-agent.json` into the demonstrator's
   `docker/agent-registrations/` directory.
3. Append the "demonstrator overlay" block from `pr-agent.env.example` to the demonstrator's
   `env/llm.env` and fill in `PR_AGENT_MODEL` (`PR_AGENT_HOST` may stay empty to use the
   demonstrator's auto-detected LAN IP; `PR_AGENT_PORT` defaults to `23000`).
4. Add `-f compose/docker-compose.pr-agent.yml` to the demonstrator's `01-compose.sh`, next to
   the other task-agent overlays.
5. `./01-compose.sh up -d`.

## Registration

The demonstrator's `register-agent.py` reads `pr-agent-solution-agent.json` and injects, at
registration time: `name` (from the overlay's `AGENT_NAME`), `a2aAgentCardUrl` (from
`AGENT_CARD_URL`), and `deployment.mode = ENDPOINT`. That is why the template carries only
four fields: `description`, `role`, `objective`, `version`.

Two names are intentionally different, so don't "fix" the mismatch:
- The MOSAICO repository entry's `name` is `pr-agent-solution-agent` (kebab-case, what
  `register-agent.py` looks the agent up by).
- The A2A card's own `name` field is `"PR-Agent Solution Agent"` (a display string, asserted
  by `smoke_test.sh`).

## Verify

`smoke_test.sh` reads its LLM settings from `.env` in the script directory by default. Set
`ENV_FILE` to use a different file. To start from the template, copy `pr-agent.env.example` to that
path, then uncomment `API_BASE`, `API_KEY`, and `MODEL_NAME` and fill in their values. The script
runs the full round-trip test only when all three settings have non-empty values in that file.

```bash
./smoke_test.sh
```

Both modes pull the image (pinned by default), start the container, and validate the A2A
agent card.

- **`SMOKE PASSED`** — the settings file was missing or incomplete. The test ended after validating the card.
- **`FULL ROUND-TRIP PASSED`** — `GET /health` returned HTTP 200. The script also submitted an inline
  diff via A2A `SendMessage` and confirmed that the review task completed with non-empty review text in its artifact.

## Troubleshooting

- **Container stays `unhealthy`, registration never runs.** `/health` is a live LLM probe and
  returns `503` on bad/missing credentials — this is intended: a registered card backed by
  a dead LLM is worse than no registration. Images with health-probe hardening return
  `Unhealthy: LLM probe failed` for provider failures. The health check's own warning logs only the exception type,
  not the provider's error text.
  `mosaico.health_timeout_seconds` sets the deadline for cooperative asynchronous work
  (default: 10 seconds; must be a finite positive number). Synchronous
  handler construction and blocking SDK work can still exceed it. Existing image tags may
  predate this behavior and expose provider error details.
  Set `MOSAICO__HEALTH_TIMEOUT_SECONDS` in the agent container's environment to override
  the default; with Compose, add it to the service's `environment` mapping.
  Invalid values make `/health` return the generic unhealthy response (503), not the default timeout.
  The bundled Compose probe has its own 25-second HTTP timeout. Stream cleanup may continue
  after `/health` times out without delaying its unhealthy response; it has no separate
  wait budget or local stream admission limit. Allow a margin over the health timeout in
  the HTTP timeout and Docker's `healthcheck.timeout` so registration can run.
  Check `API_BASE`/`API_KEY`/`MODEL_NAME`, not the compose file.
- **Agent registers but the reference agent never reaches it.** The advertised card URL is
  `localhost`; see the `AGENT_CARD_HOST`/`AGENT_CARD_PORT` section above.
- **The registration container itself can't fetch the agent card.** `01-compose.sh` falls back
  to `get_fallback_ip`, which can resolve to `localhost` — reachable from the host, but not
  from inside the `pr-agent-solution-agent-registration` container on the Docker network. If
  registration fails to fetch `AGENT_CARD_URL`, set `PR_AGENT_HOST` explicitly to an address
  reachable from inside Docker (e.g. the host's LAN IP, or `host.docker.internal`). Every peer
  task agent shares this same exposure; it is not specific to PR-Agent.

## License

MIT — see the bundled [`LICENSE`](./LICENSE). `The-PR-Agent/pr-agent` is MIT-licensed too.
