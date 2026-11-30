# 安全政策

[English](SECURITY.md) | 简体中文

PR-Agent 是一款开源工具，可帮助你高效处理拉取请求（PR）并完成代码审查。

本文介绍开源 PR-Agent 项目的安全政策。[Qodo](https://www.qodo.ai/) 是由托管服务 Qodo Merge 发展而来的独立商业产品，有关该产品的安全信息，请参阅 Qodo 自身的安全政策。

## PR-Agent 自托管方案

使用自己的 OpenAI 或其他大语言模型（LLM）提供商的 API 密钥运行 PR-Agent 时，你直接使用该提供商的模型服务，相关安全事项按你与提供商之间的约定处理。PR-Agent 不会将你的代码发送到本项目运营的任何服务器。

[自托管方案](https://docs.pr-agent.ai/installation/)支持以下运行和集成方式。

- 本地运行
- GitHub 集成
- GitLab 集成
- Bitbucket 集成
- Azure DevOps 集成

## PR-Agent 受支持的版本

本节说明目前哪些版本的 PR-Agent 可获得安全更新。

### Docker 部署方式

#### 最新版本

要使用最新发布版，可选用滚动更新的 GitHub Action。每次发布新版本时，该 Action 使用的 `github_action` Docker 镜像都会更新。

```yaml
uses: the-pr-agent/pr-agent@main
```

#### 指定发布版本

要固定 Action 使用的版本，可以从 [PR-Agent 发行版列表](https://github.com/the-pr-agent/pr-agent/releases)中选择一个具体版本。

在 GitHub Actions 中使用指定版本的示例如下。

```yaml
steps:
  - name: PR Agent action step
    id: pragent
    uses: docker://pragent/pr-agent:0.41.0-github_action
```

版本标签一经发布便不可变。例如，`0.41.0-github_action` 始终指向同一个镜像。`latest` 和 `github_action` 等滚动标签可以指向新镜像。详见[安装页面](https://docs.pr-agent.ai/installation/)中的「Immutable releases and version tags」（不可变的发行版与版本标签）说明。

#### 使用 Docker 镜像摘要加强安全性

使用镜像摘要（digest）可以精确锁定要部署的 Docker 镜像。先查询目标版本的镜像摘要。

```sh
docker buildx imagetools inspect pragent/pr-agent:0.41.0-github_action --format '{{.Manifest.Digest}}'
```

然后用该摘要替换版本标签来引用镜像。

```yaml
steps:
  - name: PR Agent action step
    id: pragent
    uses: docker://pragent/pr-agent@sha256:<digest>
```

Docker Hub 上的官方发布镜像还附有 GitHub 构建产物证明（GitHub Artifact Attestations）。使用镜像前，可以用下面的命令按摘要指定镜像，验证其构建来源。

```sh
gh attestation verify \
  "oci://index.docker.io/pragent/pr-agent@sha256:<digest>" \
  --repo The-PR-Agent/pr-agent
```

## 报告漏洞

我们重视 PR-Agent 的安全。如果你发现安全漏洞，请使用本仓库已启用的 GitHub 漏洞报告功能，私下向维护者报告。

[**报告漏洞**](https://github.com/The-PR-Agent/pr-agent/security/advisories/new)

请在报告中描述漏洞，列出复现步骤，并注明受影响的 PR-Agent 版本。

请勿在公开的 GitHub 议题（Issue）中报告安全漏洞，以免在修复方案可用之前披露漏洞信息。
