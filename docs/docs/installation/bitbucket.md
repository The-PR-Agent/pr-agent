---
title: "BitBucket Integration"
sidebar_position: 6
---

## Run as a Bitbucket Pipeline

You can use the Bitbucket Pipeline system to run PR-Agent on every pull request open or update.

1. Add the following file in your repository bitbucket-pipelines.yml

   ```yaml
   pipelines:
       pull-requests:
         '**':
           - step:
               name: PR Agent Review
               image: pragent/pr-agent:latest
               script:
                 - pr-agent --pr_url=https://bitbucket.org/$BITBUCKET_WORKSPACE/$BITBUCKET_REPO_SLUG/pull-requests/$BITBUCKET_PR_ID review
   ```

2. Add the following secure variables to your repository under Repository settings > Pipelines > Repository variables.

   - CONFIG__GIT_PROVIDER: `bitbucket`
   - OPENAI__KEY: `<your key>`
   - BITBUCKET__AUTH_TYPE: `basic` or `bearer` (default is `bearer`)
   - BITBUCKET__BEARER_TOKEN: `<your token>` (required when auth_type is bearer)
   - BITBUCKET__BASIC_TOKEN: `<your token>` (required when auth_type is basic)

   For bearer authentication, create a repository access token under Repository settings > Security > Access tokens.
   For basic authentication, follow the [API token instructions](#bitbucket-cloud-api-token-scopes) below.

The pipeline above runs on pull request events. Posting a command in a PR comment does not trigger this pipeline.

## Bitbucket Cloud API token scopes

For the CLI or Pipelines, create a [scoped Bitbucket API token](https://support.atlassian.com/bitbucket-cloud/docs/api-token-permissions/)
for the account that will publish reviews. Select these five scopes for
[finding tracking and automatic resolution](../commands/review.md#bitbucket-cloud-finding-state).

| Scope | Why PR-Agent needs it |
| --- | --- |
| `read:user:bitbucket` | Identify the authenticated account and verify comment authorship. |
| `read:workspace:bitbucket` | Load the workspace before looking up the repository. |
| `read:repository:bitbucket` | Read source files and compare revisions. |
| `read:pullrequest:bitbucket` | Read the pull request, its diff, comments and resolution status. |
| `write:pullrequest:bitbucket` | Publish and update reviews, post inline findings and resolve eligible threads. |

Set `BITBUCKET__AUTH_TYPE=basic`. For `BITBUCKET__BASIC_TOKEN`, encode the Atlassian account email,
a colon and the API token together as a single Base64 string, without a trailing newline or a `Basic ` prefix.
Store the encoded value as a secret. See [Atlassian's API token guide](https://support.atlassian.com/bitbucket-cloud/docs/using-api-tokens/).

A successful `GET /2.0/user` only verifies account access. If workspace lookup fails with HTTP 403,
check `read:workspace:bitbucket`. Reviews do not require `write:repository:bitbucket`.
Use separate Git credentials to push changes.

## Bitbucket Cloud behavior

### Persistent comments on Bitbucket Cloud

Review and code-suggestion identity markers use invisible Markdown link references on Bitbucket Cloud.
Existing comments with older HTML identity markers are still recognized and updated in place.
No configuration change is required.

### Incomplete pull-request diff

PR-Agent stops when Bitbucket Cloud returns a different number of patches than
entries in the filtered changed-file list, instead of treating the diff as empty.
An affected `/add_docs`, `/generate_labels`, `/describe`, or `/review`
run may post **PR-Agent command was not run** with a Bitbucket-specific explanation
when `CONFIG.PUBLISH_OUTPUT` is enabled. This provider-specific notice replaces the
generic `/review` failure output to avoid duplicate comments.

Retry the command. If the problem persists, check the pull request's diff in
Bitbucket. PR-Agent does not recover missing patches automatically.

## Bitbucket Server and Data Center

Login into your on-prem instance of Bitbucket with your service account username and password.
Navigate to `Manage account`, `HTTP Access tokens`, `Create Token`.
Generate the token and add it to `pr_agent/settings/.secrets.toml` under `bitbucket_server` section

```toml
[bitbucket_server]
bearer_token = "<your key>"
```

Don't forget to also set the URL of your Bitbucket Server instance (either in `.secrets.toml` or in `configuration.toml`):

```toml
[bitbucket_server]
url = "<full URL to your Bitbucket instance, e.g.: https://git.bitbucket.com>"
```

### Run it as CLI

In `configuration.toml`, change `git_provider` in the `[config]` section:

```toml
[config]
git_provider = "bitbucket_server"
```



and pass the Pull request URL:

```shell
uv run pr-agent --pr_url https://git.on-prem-instance-of-bitbucket.com/projects/PROJECT/repos/REPO/pull-requests/1 review
```

### Run it as service

To run PR-Agent as webhook, build the docker image:

```bash
docker build . -t pr-agent:bitbucket_server_webhook --target bitbucket_server_webhook -f docker/Dockerfile

# Optional, to push it to your own Docker repository:
docker tag pr-agent:bitbucket_server_webhook <your-registry>/pr-agent:bitbucket_server_webhook
docker push <your-registry>/pr-agent:bitbucket_server_webhook
```

Navigate to `Projects` or `Repositories`, `Settings`, `Webhooks`, `Create Webhook`.
Fill in the name and URL. Configure a webhook **Secret** and set the same value in PR-Agent's `.secrets.toml`:

```toml
[bitbucket_server]
webhook_secret = "<webhook secret>"
```

Bitbucket signs webhook payloads with this secret in the `X-Hub-Signature` header. PR-Agent requires the secret and rejects webhook requests with HTTP 403 if it is missing or empty. Normal webhook deliveries without a valid signature also receive HTTP 403. Bitbucket's connection test remains available after the secret is configured.

The separate Authentication option can remain 'None' because this server verifies the secret-based signature rather than Basic authentication. Select the 'Pull Request Opened' checkbox to receive that event as a webhook.

The URL should end with `/webhook`, for example: https://domain.com/webhook

The webhook server runs under gunicorn with multiple worker processes. See [Sizing a self-hosted webhook server](./index.md#sizing-a-self-hosted-webhook-server) for the `GUNICORN_WORKERS` / `GUNICORN_MAX_WORKERS` knobs and memory guidance — worth reading before setting a memory limit.
