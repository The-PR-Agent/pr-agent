---
title: "AWS CodeCommit Integration"
sidebar_position: 10
---

PR-Agent supports AWS CodeCommit as a CLI-only integration using `boto3` and AWS credentials configured in your environment. CodeCommit pull requests with multiple targets are reviewed across every target repository and commit comparison; single-target pull requests keep the same behavior.

When installing from PyPI, include the `codecommit` extra (or use `uv sync` when running from source):

```bash
pip install "pr-agent[codecommit]"
```

The AWS region is parsed directly from the CodeCommit console pull request URL hostname (`<region>.console.aws.amazon.com`, including AWS GovCloud `*-gov-*` regions).

## CLI setup

1. Create an IAM user that you will use to read CodeCommit pull requests and post comments.
   - Note: That user should have CLI access only, not Console access.
2. Add IAM permissions to that user to allow access to CodeCommit (see the [IAM role example](#aws-codecommit-iam-role-example) below).
3. Generate an Access Key for your IAM user.
4. Set the Access Key, Secret, and default region using environment variables (see [AWS credentials](#aws-credentials) below), or configure another standard `boto3` credential source.
5. Select the CodeCommit provider by setting `CONFIG__GIT_PROVIDER=codecommit` in the environment (or `git_provider = "codecommit"` under `[config]` in `pr_agent/settings/configuration.toml`).
6. If running from a source checkout without installing the console script, set `PYTHONPATH` to include your `pr-agent` project directory:
   - Option A: Run `export PYTHONPATH="/PATH/TO/PROJECTS/pr-agent"` in your shell. PR-Agent does not automatically load `.env` files.
   - Option B: Set `PYTHONPATH` and run the CLI in one command, for example:
     - `PYTHONPATH="/PATH/TO/PROJECTS/pr-agent" python pr_agent/cli.py [--ARGS]`

## AWS CodeCommit IAM role example

Example IAM permissions for that user to read CodeCommit repositories and post PR comments:

- Note: The following is a working example of IAM permissions that grant read access to repositories and write access to post comments.
- Note: If you only want PR-Agent to review your pull requests, you can tighten the IAM permissions further; however, this IAM example allows PR-Agent to post comments to the PR.
- Note: You may want to replace `"Resource": "*"` with your list of repositories to limit access to only those repositories.

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "codecommit:BatchDescribe*",
                "codecommit:BatchGet*",
                "codecommit:Describe*",
                "codecommit:EvaluatePullRequestApprovalRules",
                "codecommit:Get*",
                "codecommit:List*",
                "codecommit:PostComment*",
                "codecommit:PutCommentReaction",
                "codecommit:UpdateComment",
                "codecommit:UpdatePullRequestDescription",
                "codecommit:UpdatePullRequestTitle"
            ],
            "Resource": "*"
        }
    ]
}
```

## AWS credentials

Example setting the Access Key, Secret, and region using environment variables (standard `boto3` credential resolution such as AWS profiles or IAM roles also works):

```sh
export AWS_ACCESS_KEY_ID="XXXXXXXXXXXXXXXX"
export AWS_SECRET_ACCESS_KEY="XXXXXXXXXXXXXXXX"
export AWS_DEFAULT_REGION="us-east-1"
```

## CLI example

After setting up AWS CodeCommit using the instructions above, run `pr-agent` to **review** a given pull request:

```sh
export CONFIG__GIT_PROVIDER=codecommit
export OPENAI__KEY="XXXXXXXXXXXXXXXX"
pr-agent \
  --pr_url https://us-east-1.console.aws.amazon.com/codesuite/codecommit/repositories/MY_REPO_NAME/pull-requests/321 \
  review
```

Or from a source checkout (replace with your specific `PYTHONPATH` and PR URL):

```sh
PYTHONPATH="/PATH/TO/PROJECTS/pr-agent" python pr_agent/cli.py \
  --pr_url https://us-east-1.console.aws.amazon.com/codesuite/codecommit/repositories/MY_REPO_NAME/pull-requests/321 \
  review
```

## Capabilities and limitations

See [Supported platforms](../overview/supported_platforms.md#gerrit-and-codecommit) for the full support matrix. In addition:

- CodeCommit is CLI-only (no webhook server or CI pipeline integration).
- CodeCommit does not support `gfm_markdown`, so `/describe` omits semantic file types and a few other sections.
- Inline comments and `/ask_line` are not supported.
- `/help` without a question displays an unsupported-format notice instead of the command list (`/help <question>` works normally).
- CodeCommit API limits cap pull request comments and descriptions at 10,240 characters and pull request titles at 150 characters.
