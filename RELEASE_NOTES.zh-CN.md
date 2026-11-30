# 发布说明

[English](RELEASE_NOTES.md) | 简体中文

**发布说明现已迁至 GitHub。** 从 `v0.12` 起，每个版本的发布说明都根据该版本合并的拉取请求（PR）生成，并发布在 [GitHub Releases](https://github.com/The-PR-Agent/pr-agent/releases)。本文件已停止按版本更新。

从 `0.34.2` 起，Docker 镜像发布在 [`pragent/pr-agent`](https://hub.docker.com/r/pragent/pr-agent)。下文归档中列出的 `codiumai/pr-agent` 标签属于旧命名空间，项目已停止向该命名空间推送新镜像。

---

## 历史存档

以下是 `v0.7` 至 `v0.11`（2023 年 9 月至 12 月）的发布说明，当时项目位于 `Codium-ai/pr-agent`。文中的旧仓库链接现会自动跳转，Docker 标签仍指向已停止更新的 `codiumai/` 命名空间。这些记录仅供查阅项目历史。

### 0.11 版（2023-12-07）

- `codiumai/pr-agent:0.11`
- `codiumai/pr-agent:0.11-github_app`
- `codiumai/pr-agent:0.11-bitbucket-app`
- `codiumai/pr-agent:0.11-gitlab_webhook`
- `codiumai/pr-agent:0.11-github_polling`
- `codiumai/pr-agent:0.11-github_action`

#### 功能更新

- `/describe` 生成的 PR 描述新增了 [PR 变更导览](https://github.com/Codium-ai/pr-agent/pull/509)一节。
- 改进 PR-Agent 的[提示词](https://github.com/Codium-ai/pr-agent/pull/501)。
- `/review` 更新原有的审查评论、`/describe` 更新 PR 描述时，默认都会在完成后另发一条[更新通知](https://github.com/Codium-ai/pr-agent/pull/499)。
- 新增对 [Amazon Bedrock](https://github.com/Codium-ai/pr-agent/pull/483) 的支持。

#### 修复

- 更新 `requirements.txt` 中的[依赖项](https://github.com/Codium-ai/pr-agent/pull/503)，以支持 Python 3.12。

### 0.10 版（2023-11-15）

- `codiumai/pr-agent:0.10`
- `codiumai/pr-agent:0.10-github_app`
- `codiumai/pr-agent:0.10-bitbucket-app`
- `codiumai/pr-agent:0.10-gitlab_webhook`
- `codiumai/pr-agent:0.10-github_polling`
- `codiumai/pr-agent:0.10-github_action`

#### 功能更新

- 对同一 PR 再次执行常规代码审查时，工具默认用最新结果[更新原有的审查评论](https://github.com/Codium-ai/pr-agent/pull/451)。
- 在 Bitbucket 上发布审查建议时，会附上[对应代码的链接](https://github.com/Codium-ai/pr-agent/pull/428)。
- 支持设置 [token 数量上限](https://github.com/Codium-ai/pr-agent/pull/437/files)。
- 支持 [`gpt-4-1106-preview`](https://github.com/Codium-ai/pr-agent/pull/437/files) 模型。
- 支持 Google 的 [Vertex AI](https://github.com/Codium-ai/pr-agent/pull/436)。
- 支持为增量代码审查设置[新增提交数和时间间隔的阈值](https://github.com/Codium-ai/pr-agent/pull/423)。
- 自定义标签现在可以独立于 [PR 类型](https://github.com/Codium-ai/pr-agent/pull/431)使用。

#### 修复

- 修复命令行中[引号解析](https://github.com/Codium-ai/pr-agent/pull/446)错误的问题。
- 在 PR 中保留[用户添加的标签](https://github.com/Codium-ai/pr-agent/pull/433)。
- 修复 GitLab 和 Bitbucket 集成中的问题。

### 0.9 版（2023-10-29）

- `codiumai/pr-agent:0.9`
- `codiumai/pr-agent:0.9-github_app`
- `codiumai/pr-agent:0.9-bitbucket-app`
- `codiumai/pr-agent:0.9-gitlab_webhook`
- `codiumai/pr-agent:0.9-github_polling`
- `codiumai/pr-agent:0.9-github_action`

#### 功能更新

- 新增 [`generate_labels` 工具](https://github.com/Codium-ai/pr-agent/blob/v0.9/docs/GENERATE_CUSTOM_LABELS.md)。
- `review` 和 `describe` 工具现在支持[自定义标签](https://github.com/Codium-ai/pr-agent/blob/v0.9/docs/GENERATE_CUSTOM_LABELS.md#how-to-enable-custom-labels)。
- 新增 [`add_docs` 工具](https://github.com/Codium-ai/pr-agent/blob/v0.9/docs/ADD_DOCUMENTATION.md)。
- GitHub Action 现在支持通过 `.pr_agent.toml` 文件设置配置参数。参见[使用指南](https://github.com/Codium-ai/pr-agent/blob/v0.9/Usage.md#working-with-github-action)。
- GitHub App 现在支持在[推送事件](https://github.com/Codium-ai/pr-agent/blob/v0.9/Usage.md#github-app-automatic-tools-for-new-code-pr-push)发生时触发工具。
- Azure DevOps 集成现在[支持使用自定义域名的 URL](https://github.com/Codium-ai/pr-agent/pull/381)。
- 生成 PR 描述时，默认以[项目符号列表](https://github.com/Codium-ai/pr-agent/blob/v0.9/pr_agent/settings/configuration.toml#L35)呈现。

#### 文档更新

大幅更新了[安装指南](https://github.com/Codium-ai/pr-agent/blob/v0.9/INSTALL.md)、[使用指南](https://github.com/Codium-ai/pr-agent/blob/v0.9/Usage.md)和[工具指南](https://github.com/Codium-ai/pr-agent/blob/v0.9/docs/TOOLS_GUIDE.md)。

#### 修复

- 修复 [Bitbucket Pipelines](https://github.com/Codium-ai/pr-agent/pull/386) 集成中的问题。
- 修复 `review -i` 工具中的问题。
- `add_docs` 工具新增[文件扩展名排除列表](https://github.com/Codium-ai/pr-agent/pull/385/)。

### 0.8 版（2023-09-27）

- `codiumai/pr-agent:0.8`
- `codiumai/pr-agent:0.8-github_app`
- `codiumai/pr-agent:0.8-bitbucket-app`
- `codiumai/pr-agent:0.8-gitlab_webhook`
- `codiumai/pr-agent:0.8-github_polling`
- `codiumai/pr-agent:0.8-github_action`

#### 功能更新

- GitHub Action 现在支持指定新建 PR 时自动运行的工具。参见[使用指南](https://github.com/Codium-ai/pr-agent/blob/v0.8/Usage.md#working-with-github-action)。
- 代码建议工具会尽量避免给出仅要求[添加注释](https://github.com/Codium-ai/pr-agent/pull/327)的建议。

#### 修复

- 修复 GitLab 集成中 `pr_id` 使用不当的问题。

### 0.7 版（2023-09-20）

#### Docker 标签

- `codiumai/pr-agent:0.7`
- `codiumai/pr-agent:0.7-github_app`
- `codiumai/pr-agent:0.7-bitbucket-app`
- `codiumai/pr-agent:0.7-gitlab_webhook`
- `codiumai/pr-agent:0.7-github_polling`
- `codiumai/pr-agent:0.7-github_action`

#### 功能更新

- 新增 `/similar_issue` 工具，当时可在 GitHub App 和 CLI 中使用。它为仓库中的议题（Issue）建立索引，再从中找出与目标 Issue 最相似的条目。
- 可以在 PR 描述模板中[插入标记](https://github.com/Codium-ai/pr-agent/pull/273)，指定 `/describe` 将生成的内容填入何处。
- `/review` 工具现在会在审查结果中[给出预计的审查工作量](https://github.com/Codium-ai/pr-agent/pull/306)。

#### 基础设施更新

- 实现 GitLab webhook。
- 实现 Bitbucket 应用。

#### 修复

- 工具现在能处理未生成任何代码建议的情况。
- 改进了无法自动识别仓库编程语言时的处理。
