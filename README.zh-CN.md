<br />

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/The-PR-Agent/pr-agent/main/docs/static/img/logo-dark.png" width="330">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/The-PR-Agent/pr-agent/main/docs/static/img/logo-light.png" width="330">
  <img src="https://raw.githubusercontent.com/The-PR-Agent/pr-agent/main/docs/static/img/logo-light.png" alt="PR-Agent 标志" width="330">

</picture>
<br>
开源 PR 审查工具的先行者
<br><br>
<a href="https://github.com/The-PR-Agent/pr-agent/releases/latest">
<img alt="最新版本" src="https://img.shields.io/github/v/release/The-PR-Agent/pr-agent?style=for-the-badge" height="20">
</a>
<a href="https://pypi.org/project/pr-agent/">
<img alt="PyPI" src="https://img.shields.io/pypi/v/pr-agent?style=for-the-badge" height="20">
</a>
<a href="https://hub.docker.com/r/pragent/pr-agent">
<img alt="Docker Hub" src="https://img.shields.io/badge/docker%20hub-pragent%2Fpr--agent-2496ED?style=for-the-badge&amp;logo=docker&amp;logoColor=white" height="20">
</a>
<a href="https://docs.pr-agent.ai/">
<img alt="项目文档" src="https://img.shields.io/badge/docs-docs.pr--agent.ai-267bbd?style=for-the-badge" height="20">
</a>
<a href="https://codecov.io/gh/The-PR-Agent/pr-agent">
<img alt="测试覆盖率" src="https://img.shields.io/codecov/c/github/The-PR-Agent/pr-agent/main?style=for-the-badge" height="20">
</a>
<a href="https://github.com/The-PR-Agent/pr-agent/blob/main/LICENSE">
<img alt="许可证" src="https://img.shields.io/github/license/The-PR-Agent/pr-agent?style=for-the-badge" height="20">
</a>
<a href="https://github.com/the-pr-agent/pr-agent/commits/main">
<img alt="GitHub" src="https://img.shields.io/github/last-commit/the-pr-agent/pr-agent/main?style=for-the-badge" height="20">
</a>
<a href="https://github.com/The-PR-Agent/pr-agent/actions/workflows/build-and-test.yaml?query=branch%3Amain">
<img alt="构建和测试" src="https://img.shields.io/github/actions/workflow/status/The-PR-Agent/pr-agent/build-and-test.yaml?branch=main&amp;event=push&amp;style=for-the-badge" height="20">
</a>
</div>

[English](README.md) | 简体中文

---

PR-Agent 是一款面向拉取请求（PR）的开源 AI 代码审查智能体，源码托管在本仓库。它是 Qodo 的早期项目，现由社区维护。

Qodo 目前的主要 AI 代码审查平台是另一款产品，为开源项目提供免费版。该平台功能丰富，可与 GitHub、GitLab、Bitbucket 和 Azure DevOps 无缝集成，结合代码上下文提供高质量的自动化审查。

## 赞助商

PR-Agent 由开源社区维护，赞助商为项目的持续开发提供支持。如果你愿意支持项目，可以[成为赞助商](https://github.com/sponsors/naorpeled)。

<p align="center">
  <h3 align="center">🥇 金牌赞助商</h3>
</p>

<p align="center">
  <a target="_blank" href="https://www.qodo.ai/">
    <img alt="金牌赞助商 Qodo" src="https://www.qodo.ai/wp-content/uploads/2025/03/qodo-logo.svg" width="150">
  </a>
</p>

<p align="center">
  <a target="_blank" href="https://www.qodo.ai/solutions/open-source/">面向开源项目的 Qodo 免费版</a>
</p>

## 目录

- [开始使用](#开始使用)
- [为什么使用 PR-Agent](#为什么使用-pr-agent)
- [功能](#功能)
- [使用演示](#使用演示)
- [工作原理](#工作原理)
- [数据隐私](#数据隐私)
- [参与贡献](#参与贡献)

### 仓库中文文档

- [贡献指南](CONTRIBUTING.zh-CN.md) · [贡献者行为准则](CODE_OF_CONDUCT.zh-CN.md) · [安全政策](SECURITY.zh-CN.md) · [编程智能体指南](AGENTS.zh-CN.md)
- [MOSAICO 部署指南](docker/mosaico/README.zh-CN.md) · [代码审查上下文构建器](scripts/review_context/README.zh-CN.md)
- [变更日志](CHANGELOG.zh-CN.md) · [发布说明](RELEASE_NOTES.zh-CN.md)

## 开始使用

> [!NOTE]
> **Docker Hub 命名空间已迁移。** 自 `0.34.2` 起，新版本的镜像发布到 [`pragent/pr-agent`](https://hub.docker.com/r/pragent/pr-agent)。旧命名空间 [`codiumai/pr-agent`](https://hub.docker.com/r/codiumai/pr-agent) 已归档，项目已停止向其推送新镜像。`v0.31` 及更早版本的镜像仍可从旧命名空间获取。升级到 `0.34.2+` 时，请检查 `image:` 配置、`docker pull` 命令和 `uses: docker://` 引用。若已固定使用旧命名空间的镜像，请将引用更新为新命名空间下的目标版本。

### 🚀 PR-Agent 快速上手

#### 1. GitHub Action（推荐）

在仓库中添加以下工作流文件，即可自动审查 PR。

```yaml
# .github/workflows/pr-agent.yml
name: PR Agent
on:
  pull_request:
    # PR-Agent 默认跳过 synchronize 事件。要在该事件发生时运行自动命令，请将其加入 github_action_config.pr_actions。
    # 也可启用 github_action_config.handle_push_trigger 来运行 push_commands，该设置优先。
    types: [opened, synchronize]
jobs:
  pr_agent_job:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      issues: write
      pull-requests: write
    steps:
    - name: PR Agent action step
      uses: the-pr-agent/pr-agent@main
      env:
        OPENAI_KEY: ${{ secrets.OPENAI_KEY }}
        GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
```

[GitHub Action 完整配置指南](https://docs.pr-agent.ai/installation/github/#run-as-a-github-action)

#### 2. 使用 CLI（本地开发）

在本地运行 PR-Agent，审查仓库中的 PR。

```bash
pip install "pr-agent[github]"
export OPENAI__KEY=your_openai_key
export GITHUB__USER_TOKEN=your_github_token
pr-agent --pr_url https://github.com/owner/repo/pull/123 review
```

Git 托管平台的 SDK 是可选依赖。按需安装[对应平台的 SDK](https://docs.pr-agent.ai/installation/locally/#using-pip-package)，或使用 `pr-agent[all]` 一次安装所有集成所需的依赖。

[CLI 完整配置指南](https://docs.pr-agent.ai/usage-guide/automations_and_usage/#local-repo-cli)

#### 3. 其他平台

- [配置 GitLab webhook](https://docs.pr-agent.ai/installation/gitlab/)
- [安装 Bitbucket 应用](https://docs.pr-agent.ai/installation/bitbucket/)
- [配置 Azure DevOps](https://docs.pr-agent.ai/installation/azure/)

## 发布动态

各版本的完整发布说明见[版本发布页](https://github.com/the-pr-agent/pr-agent/releases)。

## 为什么使用 PR-Agent

### 🎯 为开发团队设计

**速度快、成本低。** 简单的 `/review` 或 `/ask` 请求可能只需调用一次大语言模型（LLM）。如果需要重试、改用备用模型或审查较大的 PR，调用次数可能增加。

借助 [PR 压缩策略](https://docs.pr-agent.ai/core-abilities/compression_strategy/)，PR-Agent 可以**有效处理各种规模的 PR**。

基于 JSON 的提示词支持**灵活定制**。通过[配置文件](pr_agent/settings/configuration.toml)即可调整审查类别和行为。

**跨平台支持**

- **Git 托管平台**包括 GitHub、GitLab、Bitbucket、Azure DevOps 和 Gitea。
- **部署方式**包括 CLI、GitHub Actions、Docker、自托管和 webhook。
- **AI 模型**可选 OpenAI GPT、Anthropic Claude、Google Gemini、DeepSeek 和 Mistral，也可使用其他能通过 LiteLLM 访问的模型。LiteLLM 可对接 Azure OpenAI、AWS Bedrock、Vertex AI、Databricks、OpenRouter、Ollama 等。详情见[更换模型](https://docs.pr-agent.ai/usage-guide/changing_a_model/)。

**开源的优势**

- 完全掌控自己的数据和基础设施
- 根据团队需求定制提示词和工具行为
- 无供应商锁定
- 由社区推动开发

## 功能

<div style="text-align:left;">

各 Git 托管平台目前支持哪些功能，可查阅[平台功能对照表](https://docs.pr-agent.ai/overview/supported_platforms/)。

⚠️ 由于存在凭据暴露风险，`/help_docs` 自 `v0.36.1` 起暂时停用，等待修复。详见 [#2445](https://github.com/the-pr-agent/pr-agent/issues/2445)。

___

## 使用演示

</div>
<h4><a href="https://github.com/the-pr-agent/pr-agent/pull/530">/describe</a></h4>
<div align="center">
<p float="center">
<img src="https://raw.githubusercontent.com/The-PR-Agent/pr-agent/main/docs/static/img/describe_new_short_main.png" width="512">
</p>
</div>
<hr>

<h4><a href="https://github.com/the-pr-agent/pr-agent/pull/732#issuecomment-1975099151">/review</a></h4>
<div align="center">
<p float="center">
<kbd>
<img src="https://raw.githubusercontent.com/The-PR-Agent/pr-agent/main/docs/static/img/review_new_short_main.png" width="512">
</kbd>
</p>
</div>
<hr>

在 `v0.50.0` 之后的版本中，`/improve` 并入了 `/review`，不再单独生成代码建议。新版用法见[修复方案与可直接提交的代码建议](https://docs.pr-agent.ai/commands/review/#fixes-and-committable-suggestions)，旧版用法见 [v0.50.0 文档](https://github.com/The-PR-Agent/pr-agent/blob/v0.50.0/docs/docs/tools/improve.mdx)。

<hr>

### 使用示例

可以把 PR-Agent 命令写在 PR 评论里，也可以从 CLI 执行。下面是几个常用命令。

```bash
# 在 PR 下发表评论（GitHub、GitLab、Bitbucket 等平台）
/describe
/review
/ask "What does this PR change?" # 用自然语言就这个 PR 提问

# 以下命令仅适用于议题（Issue），请在对应 Issue 的评论区运行
/similar_issue # 在仓库中查找相似的 Issue

# 也可通过本地 CLI 运行
pr-agent --pr_url <PR_URL> review
pr-agent --issue_url <ISSUE_URL> similar_issue
```

[命令文档](https://docs.pr-agent.ai/commands/#usage-examples)列出了所有命令及使用示例，各命令的页面还提供截图和可用选项。

<hr>

## 工作原理

下图展示了 PR-Agent 的命令及其执行流程。

![PR-Agent 命令](https://raw.githubusercontent.com/The-PR-Agent/pr-agent/main/docs/static/img/diagram-v0.9.png)

## 数据隐私

### 自托管 PR-Agent

- 使用自己的 OpenAI API 密钥自托管 PR-Agent 时，OpenAI 直接向你提供模型服务。有关 API 数据的处理方式，请参阅 [OpenAI 的 API 数据隐私政策](https://openai.com/enterprise-privacy)。

## 参与贡献

想为项目做贡献，请先阅读[贡献指南](CONTRIBUTING.zh-CN.md)。

在本地验证改动时，从仓库根目录运行 `PYTHONPATH=. uv run pytest`。pytest 默认会发现并运行 `tests/unittest` 下的单元测试。`tests/e2e_tests` 下的端到端测试需要相应平台的凭据，请显式指定要运行的测试，例如 `PYTHONPATH=. uv run pytest tests/e2e_tests/test_github_app.py`。

## PR-Agent 移交开源社区

PR-Agent 有新家了！

Qodo 多年来与社区共同开发这款工具，如今已将 PR-Agent 捐赠给开源社区。我们非常期待项目接下来的发展。

项目现已迁入 GitHub 上的 PR-Agent 组织，完全归社区所有。欢迎参与贡献，也欢迎更多维护者加入。

项目还有以下变化。

- 文档已迁至 [docs.pr-agent.ai](https://docs.pr-agent.ai/)。
- Qodo Merge（Qodo 1.0）曾是 PR-Agent 的托管企业版，后来更名为 Qodo（Qodo 2.0），并发展为完整的 AI 代码审查平台。

## ❤️ 社区

这个开源版本是 Qodo 对社区的贡献，也是现代 AI 辅助代码协作的起点。我们很自豪能继续与大家分享 PR-Agent，也希望它能给世界各地的开发者带来启发。

Naor（[@naorpeled](https://github.com/naorpeled)）已成为项目的首位外部维护者。将项目捐赠给一家开源基金会的工作正在进行中。
