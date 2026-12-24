---
title: "Locally"
sidebar_position: 3
---

To run PR-Agent locally, you first need to acquire two keys:

Local execution has two distinct cases: use the hosted-provider examples below for an existing PR/MR URL, or use the [Local Git Provider guide](../usage-guide/local_git_provider.md) for branch comparisons without a hosted PR/MR.

1. An API key for your configured [language model provider](../usage-guide/changing_a_model.md). For OpenAI, create one <a href="https://platform.openai.com/api-keys" target="_blank" rel="noopener noreferrer">here</a>.
2. A personal access token from your Git platform (GitHub, GitLab, BitBucket, Gitea) with repo scope. GitHub token, for example, can be issued from <a href="https://github.com/settings/tokens" target="_blank" rel="noopener noreferrer">here</a>

## Using Docker image

A list of the relevant commands can be found in the [commands guide](../commands/index.md).

To invoke a command (for example `review`), you can run PR-Agent directly from the Docker image. Here's how:

- For GitHub:

    ```bash
    docker run --rm -it -e OPENAI__KEY=<your_openai_key> -e GITHUB__USER_TOKEN=<your_github_token> pragent/pr-agent:latest --pr_url <pr_url> review
    ```

    If you are using GitHub enterprise server, you need to specify the custom url as variable.
    For example, if your GitHub server is at `https://github.mycompany.com`, add the following to the command:

    ```bash
    -e GITHUB__BASE_URL=https://github.mycompany.com/api/v3
    ```

    For GitHub Enterprise Cloud with data residency (GHE.com), use the API host instead:

    ```bash
    -e GITHUB__BASE_URL=https://api.mycompany.ghe.com
    ```

- For GitLab:

    ```bash
    docker run --rm -it -e OPENAI__KEY=<your key> -e CONFIG__GIT_PROVIDER=gitlab -e GITLAB__PERSONAL_ACCESS_TOKEN=<your token> pragent/pr-agent:latest --pr_url <pr_url> review
    ```

    If you have a dedicated GitLab instance, you need to specify the custom url as variable:

    ```bash
    -e GITLAB__URL=<your gitlab instance url>
    ```

- For BitBucket:

    ```bash
    docker run --rm -it -e CONFIG__GIT_PROVIDER=bitbucket -e OPENAI__KEY=$OPENAI_API_KEY -e BITBUCKET__BEARER_TOKEN=$BITBUCKET_BEARER_TOKEN pragent/pr-agent:latest --pr_url=<pr_url> review
    ```

- For Gitea:

    ```bash
    docker run --rm -it -e OPENAI__KEY=<your key> -e CONFIG__GIT_PROVIDER=gitea -e GITEA__PERSONAL_ACCESS_TOKEN=<your token> pragent/pr-agent:latest --pr_url <pr_url> review
    ```

    If you have a dedicated Gitea instance, you need to specify the custom url as variable:

    ```bash
    -e GITEA__URL=<your gitea instance url>
    ```


For other git providers, update `CONFIG__GIT_PROVIDER` accordingly and check the [`pr_agent/settings/.secrets_template.toml`](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/.secrets_template.toml) file for environment variables expected names and values.

### Utilizing environment variables

It is also possible to provide or override the configuration by setting the corresponding environment variables.
You can define the corresponding environment variables by following this convention: `<TABLE>__<KEY>=<VALUE>`, with two underscores.
The `<TABLE>` refers to a table/section in a configuration file and `<KEY>=<VALUE>` refers to the key/value pair of a setting in the configuration file.
For example, this sets `gemini_api_key` in the `[google_ai_studio]` section:

```bash
export GOOGLE_AI_STUDIO__GEMINI_API_KEY="<your key>"
```

The form `<TABLE>.<KEY>=<VALUE>` is also read, but shells such as bash and zsh reject a dot in an `export` name, so use the two underscores there.

For example, suppose you want to run `pr_agent` that connects to a self-hosted GitLab instance similar to an example above.
You can define the environment variables in a plain text file named `.env` with the following content:

```bash
CONFIG__GIT_PROVIDER="gitlab"
GITLAB__URL="<your url>"
GITLAB__PERSONAL_ACCESS_TOKEN="<your token>"
OPENAI__KEY="<your key>"
```

Then, you can run `pr_agent` using Docker with the following command:

```shell
docker run --rm -it --env-file .env pragent/pr-agent:latest --pr_url <pr_url> <command> <command parameter>
```

---

### I get an error when running the Docker image. What should I do?

If you encounter an error when running the Docker image, it is almost always due to a misconfiguration of api keys or tokens.

Note that litellm, which is used by pr-agent, sometimes returns non-informative error messages such as `APIError: OpenAIException - Connection error.`
Carefully check the api keys and tokens you provided and make sure they are correct.
Adjustments may be needed depending on your llm provider.

For example, for Azure OpenAI, additional keys are [needed](../usage-guide/changing_a_model.md#azure).
Same goes for other providers, make sure to check the [documentation](../usage-guide/changing_a_model.md#changing-a-model-in-pr-agent)

## Using pip package

Install the package:

```bash
pip install "pr-agent[github]"
```

Git provider SDKs are optional extras, so install the one for your provider: `github`, `gitlab`, `bitbucket` (Bitbucket Cloud, Bitbucket Server and Jira), `azure`, `codecommit` or `gitea`.
`google` adds Vertex AI, `mosaico` adds the Mosaico server, and `pr-agent[all]` installs every integration.

The installed `pr-agent` command takes its settings from environment variables or configuration files, see [Where the CLI reads its configuration](../usage-guide/automations_and_usage.md#where-the-cli-reads-its-configuration).

You can also run the relevant command from Python with the script below.
<br>
Make sure to fill in the required parameters (`user_token`, `openai_key`, `pr_url`, `command`):

```python
from pr_agent import cli
from pr_agent.config_loader import get_settings

def main():
    # Fill in the following values
    provider = "github" # github/gitlab/bitbucket/azure
    user_token = "..."  #  user token
    openai_key = "..."  # OpenAI key
    pr_url = "..."      # PR URL, for example 'https://github.com/the-pr-agent/pr-agent/pull/809'
    command = "/review" # Command to run (e.g. '/review', '/describe', '/ask "What is the purpose of this PR?"', ...)

    # Setting the configurations
    get_settings().set("CONFIG.git_provider", provider)
    get_settings().set("openai.key", openai_key)
    get_settings().set("github.user_token", user_token)

    # Run the command. Feedback will appear in GitHub PR comments
    return cli.run_command(pr_url, command)


if __name__ == '__main__':
    raise SystemExit(main())
```

For other providers, change `provider` to its provider ID (for example, `gitlab`, `bitbucket`, or `azure`) and replace `github.user_token` with that provider's required credentials and connection settings.

Forwarding the return value through `SystemExit` makes this script exit with status 1 when the request fails or a command records a failure, whether or not `config.propagate_command_errors` is enabled.

The Python helper accepts quoted arguments, for example
`cli.run_command(pr_url, "/review --pr_reviewer.extra_instructions='be concise please'")`.
It uses the same quoting rules as configured automation commands: explicitly
quoted setting values stay strings, and unquoted values retain their normal
types. For questions containing apostrophes, use double quotes around the
question, such as `command = '/ask "What\'s changed?"'`.
This does not change how interactive PR comments are parsed.

## Run from source

1. Clone this repository:

   ```bash
   git clone https://github.com/the-pr-agent/pr-agent.git
   ```

2. Navigate to the `/pr-agent` folder and install dependencies with [uv](https://docs.astral.sh/uv/) (creates a `.venv` from `uv.lock`):

   ```bash
   uv sync
   ```

   *Note: If you get an error related to Rust in the dependency installation then make sure Rust is installed and in your `PATH`, instructions: https://rustup.rs*

3. Copy the secrets template file and fill in your OpenAI key and your GitHub user token:

   ```bash
   cp pr_agent/settings/.secrets_template.toml pr_agent/settings/.secrets.toml
   chmod 600 pr_agent/settings/.secrets.toml
   # Edit .secrets.toml file
   ```

4. Run the cli.py script:

   ```bash
   uv run pr-agent --pr_url <pr_url> review
   uv run pr-agent --pr_url <pr_url> ask "<your question>"
   uv run pr-agent --pr_url <pr_url> describe
   uv run pr-agent --pr_url <pr_url> add_docs
   uv run pr-agent --pr_url <pr_url> generate_labels
   uv run pr-agent --issue_url <issue_url> similar_issue
   ...
   ```

   *Note: the `similar_issue` command needs extra dependencies that a bare `uv sync` does not install. Install them with `uv sync --group similar-issue` before running it.*

### Save a hosted PR review without publishing

To inspect a real GitHub PR or GitLab MR locally, save the review as Markdown
without posting comments, labels, or approvals to the hosting platform:

```bash
uv run pr-agent --pr_url https://github.com/owner/repo/pull/123 --output review.md review
```

The `--output` option must appear before the command. It works with `review`,
`review_pr`, `improve`, and `improve_code` (`improve` runs `review`). The command
runs a single full-PR review even when per-commit review is configured. It
still requires the normal Git provider and model credentials and makes the
usual read-only API and model requests. It creates the Markdown file only after
a completed review with valid repository settings; missing results, invalid
settings, or file-write failures return a nonzero exit without replacing an
existing Markdown file. Plain-diff commands retain their existing `--output`
behavior; other hosted commands do not accept this option.

When running from a checkout that contains untrusted changes (such as a CI job),
choose an output directory that PR contributors cannot modify. Existing output
symlinks are followed, so the destination path must be trusted.

[Optional] Add the pr_agent folder to your PYTHONPATH

```bash
export PYTHONPATH=$PYTHONPATH:<PATH to pr_agent folder>
```
