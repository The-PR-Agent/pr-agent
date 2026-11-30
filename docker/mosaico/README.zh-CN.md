# PR-Agent 的 MOSAICO 部署包

[English](README.md) | 简体中文

本目录提供将 PR-Agent 接入 [MOSAICO](https://mosaico-project.eu/) 所需的部署文件。PR-Agent 在其中担任 solution agent，通过 A2A 协议接收并处理代码审查任务。部署包直接使用 PR-Agent 已发布的指定版本 Docker 镜像，另附部署配置和冒烟测试脚本。智能体源码位于 [`The-PR-Agent/pr-agent`](https://github.com/The-PR-Agent/pr-agent) 仓库的 `pr_agent/mosaico/` 目录，已合入 `main` 分支。自 `v0.36.0` 起，每个发行版的 wheel 包和镜像都包含该智能体。

## 与 PR-Agent 仓库的关系

本部署包始终使用上游发布的 PR-Agent 镜像，不另行维护 PR-Agent 的派生仓库（Fork）。

- MOSAICO A2A 服务端属于 PR-Agent，自 `v0.36.0` 起随各版本发布。部署包只包含 Docker Compose 叠加配置、注册模板、环境变量模板、冒烟测试脚本和本说明。
- 每个发行版都会通过发布工作流推送 `pragent/pr-agent:<version>-mosaico_agent` 镜像。它与其他镜像共用同一套 CI 构建矩阵，如果 MOSAICO 镜像未能构建，整个版本发布都会失败。
- [Eclipse CI](https://gitlab.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent) 根据上游镜像索引的摘要锁定已有的 `0.41.0-mosaico_agent` 镜像，并将其重新发布为 `registry.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent:0.41.0-mosaico_agent`。同一项目内的合并请求会发布带有 `mr-<iid>-<full-commit-sha>` 标签的预览镜像。只有推送到默认分支并通过前置 CI 检查后，才会发布稳定版本标签。首个稳定标签要等 Eclipse CI 的改动合并且发布成功后才可用，在此之前可用 `IMAGE=<preview-image> ./smoke_test.sh` 验证预览镜像。
- 共用的部署文件在 `github.com/The-PR-Agent/pr-agent` 的 `docker/mosaico/` 目录中维护。修改这些共用文件时，请把对应的改动同步到 Eclipse 存放部署文件的 Git 仓库。该仓库根目录的 `Dockerfile` 和 `.gitlab-ci.yml` 属于 Eclipse，由其自行维护。
- 升级时，请修改 Eclipse 仓库 `Dockerfile` 中的上游版本和镜像索引摘要，以及 `.gitlab-ci.yml` 中指定稳定版的 `IMAGE_TAG`。同时更新本仓库和 Eclipse 仓库中 Compose 叠加配置引用的镜像、冒烟测试的默认镜像和 README 中的镜像引用。合并版本更新前，请用现有的冒烟测试脚本验证已发布的预览镜像。

## 快速开始（独立运行，无需演示系统）

用 `docker pull` 拉取镜像后，几秒内即可启动智能体，无需克隆仓库或构建镜像。

```bash
docker pull registry.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent:0.41.0-mosaico_agent
docker run -d --name pr-agent-mosaico -p 9000:9000 \
  -e API_BASE=https://your-openai-compatible-endpoint/v1 \
  -e API_KEY=sk-... \
  -e MODEL_NAME=openai/your-model-slug \
  registry.eclipse.org/eclipse-research-labs/mosaico-project/qodo-pr-agent:0.41.0-mosaico_agent

curl -s http://localhost:9000/.well-known/agent-card.json | python3 -m json.tool
```

服务在 `9000` 端口提供以下接口。

- `GET /.well-known/agent-card.json` 返回 A2A 智能体卡片（Agent Card）。
- `POST /` 接受 A2A 1.0 JSON-RPC 请求。调用 `SendMessage` 方法时必须附带 `A2A-Version: 1.0` 请求头。缺少该请求头时，服务端会将请求按 0.3 版协议处理并拒绝。任务成功完成后，回复正文随任务产物（Artifact）返回，从 `result.task.artifacts[].parts[].text` 读取。任务失败时，`result.task.status.message` 可提供失败原因。
- `GET /health` **检查与大语言模型（LLM）服务的连通性**。服务端会尝试调用一次模型服务。探测成功时返回 HTTP 200，失败时返回 HTTP 503。启用认证时，服务端先核验调用方的 Bearer 令牌，认证失败会返回 HTTP 401。

演示系统的 [`docs/agent-requirements.md`](https://gitlab.eclipse.org/eclipse-research-labs/mosaico-project/mosaico-demonstrator/-/blob/main/docs/agent-requirements.md) 定义了 MOSAICO 对智能体的要求。智能体使用以下环境变量。

- `API_BASE`、`API_KEY` 和 `MODEL_NAME` 用于连接 LLM。
- `HOST`（默认 `0.0.0.0`）和 `PORT`（默认 `9000`）指定监听地址和端口。
- `AGENT_CARD_HOST` 和 `AGENT_CARD_PORT` 默认不设置，详见下文。
- `MODEL_MAX_TOKENS`（默认 `32000`）用于为 PR-Agent 尚未记录上下文窗口大小的模型指定 token 预算。
- `LANGFUSE_HOST`、`LANGFUSE_PUBLIC_KEY` 和 `LANGFUSE_SECRET_KEY` 用于可选的可观测性配置。

智能体卡片的顶层应包含 `name: "PR-Agent Solution Agent"`，且 `version` 应与镜像标签中的版本号一致。版本号取自正在运行的构建，无需手动维护。卡片上还应列出 `review`、`improve`、`describe` 和 `ask` 四项技能，以及必需的 `https://mosaico-project.eu/extensions/mosaico-observability` 扩展。

### 调用方认证与请求限制

要启用 Bearer 令牌认证，请在部署环境的机密配置中设置智能体的环境变量 `MOSAICO__BEARER_TOKENS='@json {"reference-agent":"replace-with-generated-secret"}'`。启用后，JSON-RPC 请求和 `/health` 探测都需要携带有效的调用方令牌。配置中的每个认证主体都使用独立的密钥，并拥有自己的任务、历史记录和产物。公开的智能体卡片会注明此认证要求。请配置负责分派任务的参考调用方（reference caller），使其通过 HTTPS 入口发送 `Authorization: Bearer <secret>` 请求头。映射默认为空，此时所有调用方共享同一匿名身份，任务、历史记录和产物不会按调用方隔离。仅在可信的单租户网络中使用此配置。

启用认证后，要运行 `smoke_test.sh` 的完整测试，请在脚本的 shell 环境中设置客户端令牌 `MOSAICO_BEARER_TOKEN`。使用 Compose 叠加配置时，请通过部署环境的机密配置为智能体服务设置 `MOSAICO__BEARER_TOKENS`。容器的健康检查使用 `PR_AGENT_BEARER_TOKEN` 提供的客户端令牌。参考调用方需要单独配置凭据。受保护的请求缺少令牌或令牌无效时，服务端返回 HTTP 401。获取智能体卡片的 GET 请求始终公开，匿名模式下的探测无需令牌。

共享的 `config.max_webhook_request_body_bytes` 设置限制请求体大小，默认上限为 5 MiB。请求体超过上限时，服务端会在解析前返回 HTTP 413。`mosaico.routing_scan_max_chars` 限制服务端在每段文本中查找拉取请求（PR）URL 和命令时扫描的字符数，默认值为 65536。请把 PR URL 和命令放在消息或相关说明文字的开头附近。服务端仍会保留完整的代码差异（diff），并逐个忽略可观测性数据中无效的 UUID。这些设置不涉及任务淘汰、请求速率限制、并发配额或健康检查结果缓存。

### 务必正确设置 `AGENT_CARD_HOST` 和 `AGENT_CARD_PORT`

这两个变量决定智能体在 `supportedInterfaces` 中公布的 URL。若均未设置，卡片会公布 `http://localhost:9000/`，这个地址只能从容器内部访问。智能体仍可在 MOSAICO 中成功注册，注册库也会保存这个地址。**直到参考智能体尝试向 PR-Agent 分派任务时，才会发现无法连接。**

下文的演示系统叠加配置已经设置了这两个变量。

```yaml
AGENT_CARD_HOST: ${PR_AGENT_HOST:-${DEFAULT_TASK_AGENT_HOST}}
AGENT_CARD_PORT: ${PR_AGENT_PORT:-23000}
```

独立部署时，请显式设置这两个变量，填入*调用方*实际用来访问容器的主机地址和端口。使用以下命令查看卡片公布的地址。

```bash
curl -s http://<host>:<port>/.well-known/agent-card.json \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['supportedInterfaces'][0]['url'])"
```

如果输出的 URL 指向 `localhost`，说明部署配置有误。

## 部署到 mosaico-demonstrator

1. 将 `docker-compose.pr-agent.yml` 复制到演示系统的 `compose/` 目录，与 `base-definitions.yml` 放在一起。叠加配置中的 `extends:` 引用以该目录为基准解析。
2. 将 `pr-agent-solution-agent.json` 复制到演示系统的 `docker/agent-registrations/` 目录。
3. 将 `pr-agent.env.example` 中的“demonstrator overlay”配置块追加到演示系统的 `env/llm.env`，并填写 `PR_AGENT_MODEL`。`PR_AGENT_HOST` 可以留空，以使用演示系统自动检测到的局域网 IP 地址。`PR_AGENT_PORT` 默认值为 `23000`。
4. 在演示系统的 `01-compose.sh` 中找到加载其他任务智能体叠加配置的位置，在那里加入 `-f compose/docker-compose.pr-agent.yml`。
5. 运行 `./01-compose.sh up -d`。

## 注册

演示系统的 `register-agent.py` 读取 `pr-agent-solution-agent.json`，并在注册时填入 `name`（取自叠加配置的 `AGENT_NAME`）、`a2aAgentCardUrl`（取自 `AGENT_CARD_URL`）和 `deployment.mode = ENDPOINT`。因此模板只包含 `description`、`role`、`objective` 和 `version` 这四个字段。

以下两个名称用途不同，请保留各自的写法。

- MOSAICO 智能体注册库中条目的 `name` 为 `pr-agent-solution-agent`。它采用小写字母加连字符的形式（kebab-case），供 `register-agent.py` 查找智能体。
- A2A 卡片自身的 `name` 字段为 `"PR-Agent Solution Agent"`。这是展示给用户的名称，`smoke_test.sh` 会断言其值与此字符串一致。

## 验证

`smoke_test.sh` 默认从脚本同目录的 `.env` 文件读取 LLM 配置，也可通过 `ENV_FILE` 指定其他文件。使用模板时，将 `pr-agent.env.example` 复制到所选路径，在副本中取消 `API_BASE`、`API_KEY` 和 `MODEL_NAME` 三行的注释，再填入实际值。脚本以该文件为准，三项都有非空值时才运行完整测试。

```bash
./smoke_test.sh
```

两种模式都会拉取镜像（默认使用固定版本）、启动容器并验证 A2A 智能体卡片。

- **`SMOKE PASSED`** 表示智能体卡片已通过验证。配置文件缺失或三项设置未填全时，脚本会在这一步结束。
- **`FULL ROUND-TRIP PASSED`** 表示 `GET /health` 返回了 HTTP 200。脚本还通过 A2A `SendMessage` 提交了内联 diff，确认审查任务已完成，产物中包含非空的审查正文。

## 故障排查

- **容器持续显示 `unhealthy`，注册步骤始终不执行。** `/health` 会探测 LLM 服务的连通性。模型服务的凭据缺失或无效导致探测失败时，接口返回 `503`。这样可以避免注册无法正常调用 LLM 服务的智能体。在已改进健康探测错误处理的镜像中，调用 LLM 服务失败时，`/health` 统一返回 `Unhealthy: LLM probe failed`。健康探测自身的警告日志只记录异常类型，不记录提供商的错误原文。
  对于能响应取消请求的异步操作，`mosaico.health_timeout_seconds` 指定其超时时间，默认 10 秒，取值必须是有限正数。以同步方式创建处理器或执行阻塞式 SDK 操作时，仍可能超出这一时限。早于这项改动发布的镜像可能仍会暴露提供商的错误详情。
  要覆盖默认值，请在智能体容器环境中设置 `MOSAICO__HEALTH_TIMEOUT_SECONDS`。使用 Compose 时，将该变量加入服务的 `environment` 映射。值无效时，`/health` 会返回通用的健康检查失败响应（HTTP 503），不会回退到默认超时时间。
  随附的 Compose 探测另有 25 秒的 HTTP 超时。`/health` 超时后会先返回健康检查失败响应，关闭 LLM 响应流的操作可能仍在继续。健康探测没有为关闭响应流另设等待时限，也不在本地限制可同时打开的响应流数量。将 HTTP 请求超时和 Docker 的 `healthcheck.timeout` 设得比健康检查时限稍长，让 `/health` 有时间返回探测结果。容器通过健康检查后，注册服务才能启动。排查 LLM 连接问题时，请先核对容器实际收到的 `API_BASE`、`API_KEY` 和 `MODEL_NAME` 的值。
- **智能体注册成功，但参考智能体始终连不上。** 卡片公布的 URL 指向 `localhost`。请参阅上文关于 `AGENT_CARD_HOST` 和 `AGENT_CARD_PORT` 的设置说明。
- **注册容器自身无法获取智能体卡片。** `01-compose.sh` 会回退到 `get_fallback_ip`，该函数可能返回 `localhost`。宿主机可以访问这个地址，Docker 网络中的 `pr-agent-solution-agent-registration` 容器却无法借此访问宿主机。如果注册时无法获取 `AGENT_CARD_URL`，请将 `PR_AGENT_HOST` 显式设为从 Docker 内部可访问的地址，例如宿主机的局域网 IP 地址或 `host.docker.internal`。同一部署中的所有任务智能体都可能遇到这个问题。

## 许可证

本部署包采用 MIT 许可证，见随附的 [`LICENSE`](./LICENSE)。`The-PR-Agent/pr-agent` 同样采用 MIT 许可证。
