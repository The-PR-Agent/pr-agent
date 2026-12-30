---
title: "Usage and Automation"
sidebar_position: 5
---

## Local repo (CLI)

When running from the CLI, PR-Agent uses the [host configuration files](#where-the-cli-reads-its-configuration) of the `pr_agent` package you run.
Examples of invoking the different commands via the CLI:

- **Review**:       `python -m pr_agent.cli --pr_url=<pr_url>  review`
- **Describe**:     `python -m pr_agent.cli --pr_url=<pr_url>  describe`
- **Improve**:      `python -m pr_agent.cli --pr_url=<pr_url>  improve`
- **Ask**:          `python -m pr_agent.cli --pr_url=<pr_url>  ask "Write me a poem about this PR"`
- **Update Changelog**:      `python -m pr_agent.cli --pr_url=<pr_url>  update_changelog`

The commands above assume the `pr_agent` package is importable — use the venv created by `uv sync`, or install PR-Agent.

`<pr_url>` is the url of the relevant PR (for example: [#50](https://github.com/the-pr-agent/pr-agent/pull/50)).

**Notes:**

1. In addition to editing a [host configuration file](#where-the-cli-reads-its-configuration), you can also change repository-configurable values by adding them after the command, as `--<section>.<key>=<value>`:

   ```
   python -m pr_agent.cli --pr_url=<pr_url>  review --pr_reviewer.extra_instructions='"focus on the file: ..."'
   ```

   Host-controlled values, including provider authentication, TLS, and endpoint settings, are rejected in command arguments. See [Configuration Options](./configuration_options.md#local-configuration-file) for details.

2. You can print results locally, without publishing them, by setting in a [host configuration file](#where-the-cli-reads-its-configuration):

   ```
   [config]
   publish_output=false
   verbosity_level=2
   ```

   This is useful for debugging or experimenting with different commands.

3. **git provider**: The [git_provider](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/configuration.toml) field in a [host configuration file](#where-the-cli-reads-its-configuration), or the `CONFIG__GIT_PROVIDER` environment variable, determines the GIT provider that will be used by PR-Agent. Currently, the following providers are supported:
   `github` **(default)**, `gitlab`, `bitbucket`, `bitbucket_server`, `azure`, `codecommit`, `local`, `gerrit`, `gitea`, and `plain-diff`.

4. A failed request returns a non-zero process status, so scripts and CI jobs can detect it. The installed `pr-agent` command, `python -m pr_agent.cli`, and the customizable pip script exit with status 1 when the request fails or a command records a failure even though it returns successfully (for example, when no model produced a prediction). In the latter case, the CLI logs a warning explaining the non-zero exit.

   This does not depend on `config.propagate_command_errors`, which controls whether a command re-raises an internal error instead of swallowing it. A review that was published as a partial result after its fallback chain was exhausted still exits with status 0 unless that setting is enabled (see [`/review`](../commands/review.md)). Argparse parse and usage errors continue to exit with status 2.

### Where the CLI reads its configuration

The CLI reads its host configuration files from inside the `pr_agent` package it runs from. A later file overrides an earlier one:

1. `pr_agent/settings/configuration.toml`: the general settings and their defaults.
2. `pr_agent/settings/.secrets.toml`: optional, for keys and tokens. Create it from [`.secrets_template.toml`](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/.secrets_template.toml) in the same folder.
3. `pr_agent/settings_prod/.secrets.toml`: optional, same format.

In a source checkout, these paths are relative to the root of the PR-Agent repository. For a pip install, print the location of the `pr_agent` folder with:

```bash
python -c "import pr_agent; print(pr_agent.__path__[0])"
```

Files with these names in the directory where you run the command are not picked up, and a repository's `.pr_agent.toml` is read [through the Git provider](./configuration_options.md#local-configuration-file), not from your working directory. Reinstalling the package also replaces an edited `configuration.toml`, so with a pip install prefer one of these:

- [Environment variables](../installation/locally.md#utilizing-environment-variables) such as `CONFIG__GIT_PROVIDER`, which override all the files above.
- Your own TOML file, passed before the command with [`--extra_config_url=<path>`](./configuration_options.md#external-configuration-url). It can also hold keys and tokens. `pr-agent doctor` does not load it.

### CLI Health Check

For a quick preflight that needs no token and no PR, run:

```bash
pr-agent doctor
```

It checks that `config.model` is set and that a completion against the configured model succeeds. Where required, it also checks for a real static API key. The check reads the host configuration files and environment variables only: overrides such as `--config.model=...` are ignored after `doctor` and rejected before it, and neither the repository's `.pr_agent.toml` nor `--extra_config_url` is loaded. It can therefore validate a different model than a PR command would use, so set the model and the other options in a host configuration file or through environment variables. Azure AD, Bedrock IAM, Anthropic bearer tokens without captured API keys, keyless local endpoints, and custom endpoints defer authentication validation to the completion. For Watsonx, an API URL alone is insufficient: configure an API key, `WATSONX_TOKEN`, `WATSONX_ZENAPIKEY`, or an explicit `Authorization` header. Watsonx checks these credentials in header, bearer-token, Zen-key, then API-key order; placeholder credentials are not accepted. An Anthropic bearer token must also be non-placeholder. Keyless local providers and eligible OpenRouter gateway fallbacks defer placeholder-key validation to the model completion. Native providers that require a real key still reject placeholders. For Databricks, if the optional `databricks-sdk` package is installed and `DATABRICKS_HOST` is set with `DATABRICKS_TOKEN` (PAT) or `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET` (OAuth M2M), preflight also defers to the completion when no native API key is set. If both PAT and OAuth settings are present, set `DATABRICKS_AUTH_TYPE` to the matching authentication method. Other SDK credential sources are not inspected by the static check. The exit code is `0` only when every check passes, so CI setups can gate on it. It ships with the package, unlike the fuller health check below, which exercises real commands on a real PR.

In Docker, run it from the CLI image (`pragent/pr-agent:<version>` or `pragent/pr-agent:latest`), whose entrypoint takes the command directly:

```bash
docker run --rm --env-file .env pragent/pr-agent:latest doctor
```

Service images such as `pragent/pr-agent:<version>-github_app` are intended for long-running servers and do not install the `pr-agent` console script. To run the check from one of them, override the command with `python -m pr_agent.cli doctor`.

When host-configured `push_outputs` is enabled, `doctor` adds a fourth check for the selected output destinations: registered channel names, a nonempty file path, HTTPS scheme and hostname for webhook/Slack URLs, and a nonempty Telegram token string and a chat ID that is a nonempty string or nonzero integer. An omitted file path uses the normal default. Distinct custom sink names receive recognition-only checks; their private settings are not validated.

`push_outputs.enable` accepts booleans or strings. String values `false`, `0`, `no`, `off`, and the empty string disable it (ignoring case and surrounding whitespace); other strings enable it. Disabled output keeps the existing three checks and output unchanged.

The output check reads the active host settings but does not construct sinks, send output, access files, or contact destinations. It checks only the fields listed above; URL ports and other URL components are not validated. Success does not establish delivery, file writability, destination reachability, authentication, or permissions. The existing model ping still contacts the configured model before the output check. No PR URL or git-provider setup is needed.

To verify that PR-Agent has been configured correctly end to end, you can also run this health check command from the repository root:

```bash
python -m tests.health_test.main
```

If the health check passes, you will see the following output:

```
========
Health test passed successfully
========
```

At the end of the run.

Before running the health check, ensure you have:

- Configured your [LLM provider](./changing_a_model.md)
- Added a valid GitHub token to your configuration file

## Online usage

Online usage means invoking PR-Agent commands by [comments](https://github.com/the-pr-agent/pr-agent/pull/229#issuecomment-1695021901) on a PR.
Commands for invoking the different commands via comments:

- **Review**:       `/review`
- **Describe**:     `/describe`
- **Improve**:      `/improve`  (or `/improve_code` for bitbucket, since `/improve` is sometimes reserved). Runs `/review`; a list that names both runs one review.
- **Ask**:          `/ask "..."`
- **Update Changelog**:      `/update_changelog`

To edit a specific configuration value, just add `--<section>.<key>=<value>` to any command.
For example, if you want to edit the `review` command configurations, you can run:

```
/review --pr_reviewer.extra_instructions="..." --pr_reviewer.require_score_review=false
```

Most values in the [configuration file](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/configuration.toml) can be similarly edited. Host-controlled settings, including provider connection locations and credentials, cannot be changed through PR comments. Comment `/config` to see the list of available configurations.

## PR-Agent Automatic Feedback

### Disabling all automatic feedback

To easily disable all automatic feedback from PR-Agent (GitHub App, GitHub Action, GitLab Webhook, BitBucket App, Azure DevOps Webhook), set in a configuration file:

```toml
[config]
disable_auto_feedback = true
```

When this parameter is set to `true`, PR-Agent will not run any automatic commands (like `describe` and `review`) when a new PR is opened, or when new code is pushed to an open PR.

### Skipping runs when nothing changed

Rebases, reopened PRs and CI pipelines that re-run when the target branch moves can run `/review` and `/describe` again on a PR that has not changed. To skip those runs, set:

```toml
[config]
skip_unchanged_diff = true
```

An automatic or CLI `/review` or `/describe` run is then skipped, with no model calls, when, since that command last succeeded on the PR, either of these holds:

- The head commit and the target branch name are the same. The branch is compared by name, not by its latest commit, so new commits on the target branch do not trigger a run. This check needs the provider to report the target branch.
- The diff is the same, for example after a rebase that changed no content. Hunk line numbers are ignored, so a rebase that only moves the changes within their files counts as the same diff. This check is off when a file has no patch, such as a binary file, because its content can change without changing the diff.

PR-Agent keeps its record in one comment on the PR, and edits it to say when a run was skipped and why. The record is written only after a command finishes cleanly, so a failed, partial, or degraded run is retried next time, and clears that command's earlier record if it attempted to update the PR's output or labels.

- A command typed in a PR comment, such as `/review`, always runs. It takes down that command's skip notice but does not update the record, because arguments typed with it can change what the review covers.
- Incremental review (`/review -i`) and per commit review always run.
- Output that belongs to one head commit is never left behind by a skip. `/review` always runs while `config.enable_auto_approval` or `pr_reviewer.publish_merge_recommendation_status` is on, and both commands always run while `github.publish_as_check_run` is on.
- Some automatic runs are requested by a person: assigning PR-Agent as a GitLab reviewer (`gitlab.reviewer_commands`), a GitHub review request, or a GitHub review submitted with changes requested (`review_commands`). These are skipped too when nothing has changed; comment the command to run it.
- Changing the configuration or model does not count as a change. Comment the command to run it again.
- The setting works only on providers that can verify which comments PR-Agent wrote: GitHub, GitLab, and Azure DevOps when its identity is configured. On other providers every run goes ahead.

### GitHub App

:::note[Configurations for PR-Agent]
These settings apply to self-hosted GitHub App, GitLab webhook, and Bitbucket App deployments.
:::

#### GitHub app automatic commands when a new PR is opened

The [github_app](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/configuration.toml) section defines GitHub app specific configurations.

The configuration parameter `pr_commands` defines the list of commands that will be **run automatically** when a new PR is opened:

```toml
[github_app]
pr_commands = [
    "/describe",
    "/review",
]
```

This means that when a new PR is opened/reopened or marked as ready for review, PR-Agent will run the `describe` and `review` commands (`improve` runs `review`, so a list naming both runs one review).

**Draft PRs:**

By default, the GitHub App does not consider draft PRs for automatic commands. You can change this by setting the `feedback_on_draft_pr` parameter to `true` in the configuration file. The GitHub Action applies the same setting to `pull_request_review` events. The GitLab webhook also skips draft MRs by default, while Gitea, Azure DevOps, and Bitbucket do not apply a draft check.
When enabled, marking the PR as ready does not run `pr_commands` a second time.
Because this setting can be overridden per repository, draft PR events, including each `synchronize` event caused by a push, still fetch the repository configuration before being skipped.

```toml
[github_app]
feedback_on_draft_pr = true
```

**Changing default command parameters:**

You can override the default command parameters by using one the three options for a [configuration file](./configuration_options.md): **local**, **global**, or **external URL**.
For example, if your configuration file contains:

```toml
[pr_description]
generate_ai_title = true
```

Every time you run the `describe` command (including automatic runs) the PR title will be generated by the AI.


**Parameters for automated runs:**

You can customize configurations specifically for automated runs by using the `--<section>.<key>=<value>` parameter.
For App and webhook automatic commands, accepted parameters can affect the command's later repository-settings load and take precedence for command execution. GitHub Actions apply command parameters after loading repository settings.
Some repository-configurable settings cannot be set this way: `pr_reviewer.enable_risk_checks`, for example, is rejected as a command argument, while a repository's `.pr_agent.toml` can still set it.
App and webhook deployments load repository settings for the event before preparing the automatic command, so parameters cannot change that first load. Set options needed before repository files are read in host configuration.
The root `.pr_agent.toml` can override `config.enable_per_directory_settings` before nested files are read, including during the later command load; set it in the root file when it must control that load.
For instance, to modify the `review` command settings only for newly opened PRs, use:

```toml
[github_app]
pr_commands = [
    "/describe",
    "/review --pr_reviewer.extra_instructions='focus on the file: ...'",
]
```

#### Automatic commands for push actions (commits to an open PR)

In addition to running automatic commands when a PR is opened, PR-Agent can also respond to new code that is pushed to an open PR. This works for both **GitHub App** and **GitHub Action** deployments.

The configuration toggle `handle_push_trigger` can be used to enable this feature.
The configuration parameter `push_commands` defines the list of commands that will be **run automatically** when new code is pushed to the PR.

```toml
[github_app]
handle_push_trigger = true
push_commands = [
    "/describe",
    "/review",
]
```

For GitHub Action, settings fall back from `github_action_config.*` to `github_app.*`, so you can set either section.

This means that when new code is pushed to the PR, PR-Agent will run the `describe` and `review` commands, with the specified parameters.

The `push_trigger_pending_tasks_backlog` and `push_trigger_pending_tasks_ttl` settings apply to the GitHub App only; the GitLab, Gitea, and Bitbucket servers use fixed values.

### GitHub Action

`GitHub Action` is a different way to trigger PR-Agent commands, and uses a different configuration mechanism than `GitHub App`.<br>
You can configure settings for `GitHub Action` by adding environment variables under the env section in `.github/workflows/pr_agent.yml` file.

:::tip[Fork/contribution support]
To support PRs from forked repositories, use the `pull_request_target` event instead of `pull_request`. See the [fork contribution guide](../installation/github.md#using-with-pull_request_target-forkcontribution-support) for a complete example and security considerations.
:::

Specifically, start by setting the following environment variables:

```yaml
      env:
        OPENAI_KEY: ${{ secrets.OPENAI_KEY }} # Make sure to add your OpenAI key to your repo secrets
        GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }} # Make sure to add your GitHub token to your repo secrets
        github_action_config.auto_review: "true" # enable\disable auto review
        github_action_config.auto_describe: "true" # enable\disable auto describe
        github_action_config.auto_improve: "true" # enable\disable auto improve
        github_action_config.pr_actions: '["opened", "reopened", "ready_for_review", "review_requested"]'
```

`github_action_config.auto_review`, `github_action_config.auto_describe` and `github_action_config.auto_improve` are used to enable/disable automatic commands that run when a new PR is opened.
`/improve` runs `/review`, so the review runs when either `auto_review` or `auto_improve` is enabled, and only once. If not set, `describe` and `review` run automatically when a new PR is opened.

`github_action_config.pr_actions` is used to configure which `pull_requests` events will trigger the enabled auto flags
If not set, the default configuration is `["opened", "reopened", "ready_for_review", "review_requested"]`
Adding `"synchronize"` to this list enables auto commands on new commits pushed to an open PR. You must also add `synchronize` to the workflow `pull_request: types:` list.

`github_action_config.handle_push_trigger` controls whether synchronize events run the push commands (default `false`). Settings fall back to `github_app.*` if not set under `github_action_config`. Since it defaults to `false`, synchronize is opt-in — you must explicitly enable it by either adding `"synchronize"` to `pr_actions` or setting `handle_push_trigger = true`.

`github_action_config.push_commands` defines which commands run on synchronize events when `handle_push_trigger` is enabled (fallback to `github_app.push_commands`).

`github_action_config.push_trigger_ignore_merge_commits` (default `true`) skips processing when the push only merges the base branch into the PR, as "Update branch" does, avoiding duplicate reviews on those clicks. The pushed head must be a merge commit whose first parent is the previous head and whose second parent is on the base branch. Any other push is processed, including one that adds commits before the merge or merges another branch.

`github_action_config.push_trigger_ignore_bot_commits` (default `true`) skips processing when the push author is a bot, avoiding redundant runs on automated commits.

`github_action_config.fail_on_command_errors` (default `true`) makes the Action exit non-zero when a command recorded a swallowed failure (the default `propagate_command_errors = false` case), instead of finishing green on a pull request that got no review. Set it to `false` to restore the previous behavior of ignoring recorded command failures. Set it in the workflow configuration; comment arguments such as `/review --github_action_config.fail_on_command_errors=false` are rejected.

#### Automatic commands after a submitted GitHub review

The GitHub App can run configured commands after a human reviewer submits a native GitHub review. This is opt-in: `review_commands` is empty by default. By default, only reviews submitted with the `changes_requested` state by a `User` review author trigger the commands. This conservative default avoids running on the repository's high-volume `commented` reviews; set `review_states` or `review_author_types` explicitly when a different workflow is needed.

```toml
[github_app]
review_states = ["changes_requested"]
review_author_types = ["User"]
review_commands = [
    "/review",
]
```

The event must be `submitted`; edited or dismissed reviews do not trigger commands. The review author's `user.type` must match `review_author_types`, which defaults to `User` and prevents bot reviews from triggering commands. Existing repository filtering, draft-PR handling, eligibility checks, and `config.disable_auto_feedback` still apply. The review text is not treated as a command; each configured command runs with the normal pull-request context.

For GitHub Action, add the review event to the workflow and configure the equivalent settings. `github_action_config.*` overrides the corresponding `github_app.*` setting when present.

```yaml
on:
  pull_request_review:
    types: [submitted]

env:
  github_action_config.review_states: '["changes_requested"]'
  github_action_config.review_author_types: '["User"]'
  github_action_config.review_commands: '["/review"]'
```

#### Output and Check Run settings

`github_action_config.enable_output` are used to enable/disable github actions [output parameter](https://docs.github.com/en/actions/creating-actions/metadata-syntax-for-github-actions#outputs-for-docker-container-and-javascript-actions) (default is `true`).
Review result is output as JSON to `steps.{step-id}.outputs.review` property.
The JSON structure is equivalent to the yaml data structure defined in [pr_reviewer_prompts.toml](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/pr_reviewer_prompts.toml).

`github.publish_as_check_run` controls whether command output (review, describe) is published as a GitHub Check Run instead of a PR comment (default is `false`). When enabled, results appear in the "Checks" tab of the PR. Requires `checks: write` permission in the workflow YAML. On the GitHub App, each automatic command opens its check run as in progress before the command runs, so the author sees that PR-Agent picked the pull request up before any output exists; while a chunked command runs, that in-progress run also shows the analyzed chunk count, for example `PR-Agent is running /review analyzed 2 of 3 chunks`. The run is completed with the command's output, or marked failed if the command did not finish.

Note that you can give additional config parameters by adding environment variables to `.github/workflows/pr_agent.yml`, or by using a `.pr_agent.toml` [configuration file](./configuration_options.md#global-configuration-file) in the root of your repo

For example, you can set an environment variable: `pr_description.publish_labels=false`, or add a `.pr_agent.toml` file with the following content:

```toml
[pr_description]
publish_labels = false
```

to prevent PR-Agent from publishing labels when running the `describe` command.

#### Enable using commands in PR

You can configure your GitHub Actions workflow to trigger on `issue_comment` [events](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#issue_comment) (`created` and `edited`).

Example GitHub Actions workflow configuration:

```yaml
on:
  issue_comment:
    types: [created, edited]
```

When this is configured, PR-Agent can be invoked by commenting on the PR.

#### Quick Reference: Model Configuration in GitHub Actions

For detailed step-by-step examples of configuring different models (Gemini, Claude, Azure OpenAI, etc.) in GitHub Actions, see the [Configuration Examples](../installation/github.md#configuration-examples) section in the installation guide.

**Common Model Configuration Patterns:**

- **OpenAI**: Set `config.model: "<openai-model>"` and `OPENAI_KEY`
- **Gemini**: Set `config.model` to a `gemini/` model ID and `GOOGLE_AI_STUDIO.GEMINI_API_KEY` (no `OPENAI_KEY` needed)
- **Claude**: Set `config.model` to an `anthropic/` model ID and `ANTHROPIC.KEY` (no `OPENAI_KEY` needed)
- **Azure OpenAI**: Set `OPENAI.API_TYPE: "azure"`, `OPENAI.API_BASE`, and `OPENAI.DEPLOYMENT_ID`
- **Local Models**: Set `config.model: "ollama/model-name"` and `OLLAMA.API_BASE`

**Environment Variable Format:**
- Use dots (`.`) to separate sections and keys: `config.model`, `pr_reviewer.extra_instructions`
- Boolean values as strings: `"true"` or `"false"`
- Arrays as JSON strings: `'["item1", "item2"]'`

For complete model configuration details, see [Changing a model in PR-Agent](changing_a_model.md).

### GitLab Webhook

After setting up a GitLab webhook, to control which commands will run automatically when a new MR is opened, you can set the `pr_commands` parameter in the configuration file, similar to the GitHub App:

```toml
[gitlab]
pr_commands = [
    "/describe",
    "/review",
]
```

Draft MRs are skipped by default. Set `feedback_on_draft_pr = true` under `[gitlab]` to enable automatic feedback.
When enabled, marking the MR as ready does not run `pr_commands` a second time.
Because this setting can be overridden per repository, draft MR events still fetch the repository configuration before being skipped.
For environment-based deployments, set `GITLAB__FEEDBACK_ON_DRAFT_PR=true`.

the GitLab webhook can also respond to new code that is pushed to an open MR.
The configuration toggle `handle_push_trigger` can be used to enable this feature.
The configuration parameter `push_commands` defines the list of commands that will be **run automatically** when new code is pushed to the MR.

```toml
[gitlab]
handle_push_trigger = true
push_commands = [
    "/describe",
    "/review",
]
```

To use `handle_push_trigger`, enable GitLab `Merge request events`. New commits trigger a merge request `update` event with `oldrev`; the separate `Push events` trigger is not required.

The GitLab webhook can also respond to the bot being assigned or explicitly re-requested as a reviewer on an open MR.
The configuration toggle `handle_reviewer_assignment` can be used to enable this feature.
The configuration parameter `reviewer_commands` defines the list of commands that will be **run automatically** for these events.

```toml
[gitlab]
handle_reviewer_assignment = true
reviewer_commands = [
    "/review",
]
```

The commands run when the bot is newly added to the reviewer list or its review is explicitly re-requested, so re-saving an MR without either change does not run them again.
Review re-request webhook events require [GitLab 18.6 or later](https://docs.gitlab.com/releases/18/gitlab-18-6-released/#webhook-notifications-for-merge-request-review-re-requests).
The bot is identified by the user behind `gitlab.personal_access_token`, which must therefore be set for this feature to work.
Draft MRs and MRs matching the [ignore settings](additional_configurations.md#ignoring-automatic-commands-in-prs) are skipped.

### BitBucket App

Similar to GitHub app, when running PR-Agent from BitBucket App, the default [configuration file](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/configuration.toml) will be initially loaded.

By uploading a local `.pr_agent.toml` file to the root of the repo's default branch, you can customize parameters that support repository-level overrides. Note that you need to upload `.pr_agent.toml` prior to creating a PR, in order for the configuration to take effect.

Provider endpoint settings are host-controlled. Values for the endpoint keys listed in the [local configuration guide](./configuration_options.md#local-configuration-file) are ignored when set in repository-local `.pr_agent.toml` and must be configured on the host.

For example, if your local `.pr_agent.toml` file contains:

```toml
[pr_reviewer]
extra_instructions = "Answer in japanese"
```

Each time you invoke a `/review` command, it will use the extra instructions you set in the local configuration file.

Note that among other limitations, BitBucket provides relatively low rate-limits for applications (up to 1000 requests per hour), and does not provide an API to track the actual rate-limit usage.
If you experience a lack of responses from PR-Agent, you might want to set: `bitbucket_app.avoid_full_files=true` in your configuration file.
This will prevent PR-Agent from acquiring the full file content, and will only use the diff content. This will reduce the number of requests made to BitBucket, at the cost of small decrease in accuracy, as dynamic context will not be applicable.

For self-hosted BitBucket App deployments, `bitbucket_app.request_timeout` sets both the connection timeout and
response-read inactivity timeout, in positive seconds, for offloaded BitBucket HTTP requests. It defaults to `30` and
is read from host-level configuration or the `BITBUCKET_APP__REQUEST_TIMEOUT` environment variable; repository
`.pr_agent.toml` overrides do not apply to this host resource limit.

#### BitBucket Self-Hosted App automatic commands

To control which commands will run automatically when a new PR is opened, you can set the `pr_commands` parameter in the configuration file:
Specifically, set the following values:

```toml
[bitbucket_app]
pr_commands = [
    "/review --pr_code_suggestions.committable_code_suggestions=true",
]
```

Since this platform only supports inline code suggestions, `/review` posts each finding inline and limits their number with `pr_reviewer.num_max_findings` (6 by default).

To enable BitBucket app to respond to each **push** to the PR, set (for example):

```toml
[bitbucket_app]
handle_push_trigger = true
push_commands = [
    "/describe",
    "/review",
]
```

### BitBucket Server webhook

For a BitBucket Server webhook deployment, new commits pushed to an open PR arrive as `pr:from_ref_updated` ("Source branch updated" in the webhook settings) and run no commands by default. The repository "Push" event (`repo:refs_changed`) carries no pull request and is ignored. To run commands on each **push**, subscribe the webhook to `pr:from_ref_updated` and set (for example):

```toml
[bitbucket_server]
handle_push_trigger = true
push_commands = [
    "/describe",
    "/review",
]
```

### Azure DevOps provider

To use Azure DevOps provider use the following settings in configuration.toml:

```toml
[config]
git_provider="azure"
```

Azure DevOps provider supports [PAT token](https://learn.microsoft.com/en-us/azure/devops/organizations/accounts/use-personal-access-tokens-to-authenticate?view=azure-devops&tabs=Windows) or [DefaultAzureCredential](https://learn.microsoft.com/en-us/azure/developer/python/sdk/authentication-overview#authentication-in-server-environments) authentication.
PAT is faster to create, but has build in expiration date, and will use the user identity for API calls.
Using DefaultAzureCredential you can use managed identity or Service principle, which are more secure and will create separate ADO user identity (via AAD) to the agent.

If PAT was chosen, you can assign the value in .secrets.toml.
If DefaultAzureCredential was chosen, you can assigned the additional env vars like AZURE_CLIENT_SECRET directly,
or use managed identity/az cli (for local development) without any additional configuration.
in any case, 'org' value must be assigned in .secrets.toml:

```
[azure_devops]
org = "https://dev.azure.com/YOUR_ORGANIZATION/"
# pat = "YOUR_PAT_TOKEN" needed only if using PAT for authentication
```

#### Azure DevOps Webhook

To control which commands will run automatically when a new PR is opened, you can set the `pr_commands` parameter in the configuration file, similar to the GitHub App:

```toml
[azure_devops_server]
pr_commands = [
    "/describe",
    "/review",
]
```

### Gitea Webhook

After setting up a Gitea webhook, to control which commands will run automatically when a new MR is opened, you can set the `pr_commands` parameter in the configuration file, similar to the GitHub App:

```toml
[gitea]
pr_commands = [
    "/describe",
    "/review",
]
```
