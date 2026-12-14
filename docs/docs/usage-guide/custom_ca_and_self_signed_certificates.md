---
title: "Custom CA and Self-Signed Certificates"
sidebar_position: 11
---

When PR-Agent runs behind a corporate TLS-inspecting proxy or against servers using self-signed certificates, HTTPS calls to the LLM provider and git operations can fail with `certificate verify failed` errors. Configure the HTTP clients to trust the CA bundle used by your proxy or server.

## Environment variables for CA trust

PR-Agent reads three environment variables when building the git clone environment, in the order below. The first one that is **nonempty** wins, and if it points to a file that does not exist PR-Agent logs a warning and returns the original environment rather than falling through to the next variable:

| Variable | Scope | Notes |
|---|---|---|
| `SSL_CERT_FILE` | git clone and httpx-based LLM calls | Preferred for git bundle selection; read directly by httpx. |
| `REQUESTS_CA_BUNDLE` | git clone and Python `requests` | Fallback. Honoured by the `requests` library directly. |
| `GIT_SSL_CAINFO` | git only | Last resort. Used by git when the other two are absent. |

If more than one variable is set and points to a different file, PR-Agent logs a warning and picks one according to the precedence above. All three variables should point to the same PEM file in practice.

Example (runner environment or shell profile):

```bash
export SSL_CERT_FILE=/etc/ssl/certs/corporate-ca-bundle.crt
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
```

Python [`requests`](https://requests.readthedocs.io/en/latest/user/advanced/#ssl-cert-verification) uses `REQUESTS_CA_BUNDLE`, not `SSL_CERT_FILE`. The git clone environment does not change the parent process, so export both variables when both HTTP clients need the custom bundle.

These variables are read from the process environment, so they must be exported in the runner or shell profile; a `.secrets.toml` `[env]` section does **not** reach `os.environ` and cannot set them.

## Model transport CA trust {#litellm-transport-fallback}

HTTPX-based adapters use `SSL_CERT_FILE` when reading the process environment.
Other provider SDKs use their own CA configuration, so check the documentation
for the SDK in use. Remove the earlier `litellm.disable_aiohttp` setting during
migration.

## Scope of `gitlab.ssl_verify`

The `gitlab.ssl_verify` setting (or `gitlab__SSL_VERIFY` environment variable) is passed only to the python-gitlab client that talks to the GitLab API. It does **not** affect the LLM call, git clone operations, or any other HTTPS client in the process. If you are seeing certificate errors from model calls or git clone, use the environment variables above instead.

## Putting it all together

For a runner behind a corporate proxy with a custom CA:

1. Export `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` pointing to your CA bundle. `GIT_SSL_CAINFO` covers git only.
2. If you also use the GitLab API, keep `gitlab.ssl_verify` pointed at the same bundle for the python-gitlab client.
