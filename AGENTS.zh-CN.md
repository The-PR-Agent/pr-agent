# 仓库指南

[English](AGENTS.md) | 简体中文

本页是供开发者查阅的简体中文译本。各编程智能体共用英文 `AGENTS.md` 中的仓库规则，各工具的专用指令文件应直接引入该文件，避免重复维护同一套规则。

## 基本要求与禁止事项

- **使用符合要求的 Python 解释器。** `pyproject.toml` 要求 Python ≥ 3.12。运行工具前，先用 `uv sync` 按 `uv.lock` 安装运行时依赖和开发依赖。
- **运行测试时设置 `PYTHONPATH=.`**，确保模块能够正常导入，例如 `PYTHONPATH=. uv run pytest tests/unittest/test_output_models.py -q`。
- **通过配置文件调整设置。** 修改 `.pr_agent.toml` 或 `pr_agent/settings/` 下的文件，避免在代码中硬编码配置值。
- **不要提交机密信息或访问令牌。** 参照健康检查和端到端测试中的示例，通过环境变量提供这些值。
- **不要在整个仓库中批量格式化文件或重排文件内容。** Python 代码每行不得超过 120 个字符，导入顺序和文档字符串应沿用现有风格。
- **未经维护者批准，不得删除或重命名配置、提示词或工作流文件。**

## 项目结构与模块划分

PR-Agent 可借助 AI 自动审查多个 Git 托管平台上的拉取请求（PR）。

- `pr_agent/agent/` 通过 `pr_agent/agent/pr_agent.py` 调度 `review`、`describe`、`improve` 等命令。
- `pr_agent/commands/` 实现代码审查、代码建议、文档更新和标签生成等具体功能。
- `pr_agent/algo/` 包含共用算法、模型处理器、提示词与词元（token）的处理逻辑、类型定义和实用工具。
- `pr_agent/git_providers/` 对接 GitHub、GitLab、Bitbucket（Cloud 和 Server）、Azure DevOps、Gitea、Gerrit 和 CodeCommit，也能处理本地检出的代码或直接提供的原始 diff 文本。`pr_agent/identity_providers/` 负责身份处理，`pr_agent/secret_providers/` 负责处理机密信息。
- `pr_agent/settings/` 保存运行时使用的 Dynaconf 默认设置，包括提示词、配置模板和忽略列表。可用 `.pr_agent.toml` 在仓库级别覆盖默认行为。
- `pr_agent/servers/` 包含 webhook 和服务入口。
- `tests/unittest/`、`tests/e2e_tests/` 和 `tests/health_test/` 分别存放基于 pytest 的单元测试、端到端测试和冒烟测试。
- `docs/` 包含 Docusaurus 网站，配置位于 `docs/docusaurus.config.js` 和 `docs/sidebars.js`，页面内容位于 `docs/docs/`。主题覆盖文件位于 `docs/src/`，静态资源位于 `docs/static/`。
- `.github/workflows/` 定义单元测试、覆盖率统计、文档部署、pre-commit 检查，以及 PR-Agent 对自身拉取请求进行代码审查的 CI 流程。
- `docker/` 提供 `github_app`、`gitlab_webhook` 等服务的构建目标，以及 CI 使用的 `test` 阶段。根目录的 `Dockerfile.github_action_dockerhub` 仅封装已发布的 `github_action` 镜像，供 `action.yaml` 使用。

## 架构与请求流程

PR-Agent 可作为命令行工具或服务运行。它能对受支持的 Git 托管平台上的拉取请求或本地输入执行 `/review`、`/describe`、`/improve`、`/ask` 等 AI 命令。命令的主要分发路径为 `pr_agent/agent/pr_agent.py` → `command2class` → `pr_agent/commands/` 下对应的命令类。

命令通常先获取相应的 Git 适配器，收集拉取请求的上下文，准备提示词变量和模板，再调用配置的模型处理器，最后通过该适配器发布或保存结果。

### 构建提示词

使用提示词的命令通常会构建 `self.vars` 字典，并将它与系统提示词和用户提示词字符串一同传给 `TokenHandler`。渲染提示词时，Jinja2 启用了 `StrictUndefined`，因此模板引用的变量都应在对应的变量字典中定义。可选值也要显式定义，并用 Jinja 条件语句控制可选段落是否渲染。

系统提示词和用户提示词以 TOML 文件的形式存放在 `pr_agent/settings/` 下，由 `pr_agent/config_loader.py` 加载到 `global_settings`。命令与提示词文件的名称通常对应。

- `pr_reviewer.py` ↔ `pr_reviewer_prompts.toml`
- `pr_description.py` ↔ `pr_description_prompts.toml`
- `pr_questions.py` ↔ `pr_questions_prompts.toml`

新增提示词文件还必须在 `pr_agent/config_loader.py` 的 `settings_files=[...]` 列表中注册，才能加载到 `global_settings`。

### 设置与运行时配置

统一通过 `pr_agent/config_loader.py` 中的 `get_settings()` 读取设置。如果 `starlette_context` 中有当前请求专用的 Dynaconf 对象，函数会返回该对象，否则返回模块级 `global_settings` 对象。

默认值定义在 `pr_agent/settings/configuration.toml` 中。各仓库的覆盖配置来自自己的 `.pr_agent.toml`，由 `pr_agent/git_providers/utils.py::apply_repo_settings` 在分发命令前应用。新增配置节时，要将默认值和注释写入 `configuration.toml`，并同步更新相关提示词和配置。

若某个配置键需要在文档页详细说明，它在 `configuration.toml` 中的注释应限于一行且少于 160 个字符，写明该键的用途和允许值，并指向相应的文档页。

`docs/docs/usage-guide/configuration_reference.md` 根据 `configuration.toml` 自动生成，生成命令为 `python scripts/generate_config_reference.py [output_path]`，需在仓库根目录运行。页首注明请勿手动编辑。替换页面前，先将生成结果写到临时路径，再与现有页面比较差异。`tests/unittest/test_config_reference.py` 会检查页面是否与生成器输出一致，是否恰好列出了 `configuration.toml` 各配置节中所有未被注释掉的配置键。测试还会核对这些键的总数，因此增删配置键时要同步更新测试中的预期值。

仓库的覆盖配置由 `pr_agent/config_security.py` 过滤。有些配置项只能在 PR-Agent 的部署环境中设置，不能通过仓库级配置覆盖。合并配置文件时，同一配置节中的其他字段会保留，同名配置项的列表或字典值会整体替换，不会追加元素或做深度合并。环境变量优先于配置文件。

敏感值应保存在环境变量中，或写入 `pr_agent/settings/` 和 `pr_agent/settings_prod/` 下已被 Git 忽略的 `.secrets.toml` 文件。`apply_secrets_manager_config()` 可按需从 AWS Secrets Manager 加载这些值。

### Git 适配器

`pr_agent/git_providers/` 下的各个适配器都实现了 `pr_agent/git_providers/git_provider.py` 中定义的 `GitProvider` 接口。决定是否启用某项功能时，应通过 `provider.is_supported("feature")` 等方法检查当前适配器是否支持它。不同适配器对同一项功能可能只提供占位实现，也可能重写默认实现，因此应避免直接按适配器类型判断。`/describe` 中按改动性质（如文档、测试或缺陷修复）归类的文件清单和其他几个部分，只在适配器支持 `gfm_markdown` 时输出。

### 服务端与入口

`pr_agent/servers/` 提供 webhook 和服务入口，将 Git 托管平台发来的事件转换为 `PRAgent.handle_request(...)` 调用。CLI 入口为 `pr_agent/cli.py`，注册的命令行脚本名为 `pr-agent`。

## 构建、测试和开发命令

- 使用符合 `pyproject.toml` 中 `tool.uv.required-version` 要求的 uv 版本，运行 `uv sync`，根据锁文件将运行时依赖和开发依赖安装到项目虚拟环境中。`uv run` 会在每次执行命令前自动同步依赖。
- 单独运行一个单元测试文件可使用已验证的命令 `PYTHONPATH=. uv run pytest tests/unittest/test_output_models.py -q`。
- 要运行完整单元测试套件，执行 `PYTHONPATH=. uv run pytest tests/unittest -v`。
- CI 还会运行 `uv run pytest -q tests/packaging/test_help_docs_package.py`。该文件位于 `testpaths` 之外，运行单元测试套件时不会执行其中的测试。针对发行包的测试还会检查已安装的 uv 版本是否满足 `pyproject.toml` 中的 `tool.uv.required-version` 要求。
- 准备好依赖和 API 密钥后，可通过 `uv run pr-agent --pr_url <https://host/org/repo/pull/123> review` 在本地运行 CLI。
- 使用容器时，运行 `docker build -f docker/Dockerfile --target test .` 构建与 CI 相同的 Docker 测试目标。构建时会安装开发依赖，并复制 `tests/` 目录。
- 按 CI 的方式构建文档时使用 Node.js 22，在 `docs/` 中依次运行 `npm ci` 和 `npm run build`。`npm start` 可启动实时预览。构建完成后，在仓库根目录运行 `python3 scripts/check_docs_urls.py`，按 CI 的方式检查 `docs/build`。`docs-ci` 工作流会把 `docs/build` 发布到 GitHub Pages。

## 编码风格与现有工具

项目统一使用 Ruff 进行静态代码检查。配置位于 `pyproject.toml`，规则由 Ruff 的 pre-commit 钩子执行。Flake8 和独立的 isort 钩子均已移除。

- Python 代码每行不得超过 `pyproject.toml` 规定的 120 个字符。
- `pyproject.toml` 配置了 Ruff 的 `E`、`F`、`B`、`I`、`UP`、`FURB`、`PERF` 和 `PLE` 规则。对本次任务涉及的文件，应修复违反规则之处，避免新增忽略项。只有在某条忽略项不再需要时才将其移除，有意设置的例外要保留。
- 提交前，对本次改动的 Python 文件运行 `uv run ruff check --fix <paths>`，解决它报告的每一项问题。清理时仅作重命名、删除未使用的导入、调整导入语句的顺序等机械性修改，保持程序逻辑不变。如果某项修复会改变程序行为，应单独列出对应的检查项并说明影响，不要在清理时直接应用该修复。
- 已启用的 pre-commit 钩子以 `.pre-commit-config.yaml` 为准。对改动文件运行 `uvx pre-commit run --files <paths>`，检查自动修改的内容，避免带入与任务无关的改动。GitHub Actions 的 pre-commit 工作流会在拉取请求上运行，因此 CI 也会强制执行这些钩子。
- 目前不强制使用通用 Python 格式化工具，项目明确暂不采用 `ruff format`。保持所在文件的格式，避免无关改写或全仓库格式化。
- 在与文件现有风格一致的前提下，Python 字符串优先使用双引号。
- 文档字符串和注释应遵循现有风格。英文注释要简洁，仅在必要时使用祈使句。
- `pr_agent/settings/` 下的配置文件使用 TOML。修改提示词或默认值时，要保留原有格式、配置节顺序和注释。
- `docs/` 中的 Markdown 遵循 Docusaurus 约定。每个页面都以 YAML 前置元数据（`title`、`sidebar_position`）开头。提示块使用 `:::note` 围栏，可折叠内容使用 `<details>`。图片存放在 `docs/static/img/`，按 `/img/<file>` 引用。页面使用 `.md`（CommonMark），需要 JSX 组件时才使用 `.mdx`。每个新增页面都须在 `docs/sidebars.js` 中登记。

## 测试指南

- 项目以 pytest 为标准测试框架。新测试应按用途放到相应目录。单元测试放在 `tests/unittest/`，验证集成流程的测试放在 `tests/e2e_tests/`，冒烟测试放在 `tests/health_test/`。
- pytest 配置位于 `pyproject.toml`，包括 `asyncio_mode = "auto"` 和 `testpaths = ["tests/unittest"]`。Docker 测试镜像将 `pyproject.toml` 放在 `/app` 目录，uv 据此安装项目，因此 CI 也继承这些设置。直接运行 `PYTHONPATH=. uv run pytest` 默认只执行单元测试套件，端到端测试需显式调用。
- 优先编写有针对性的单元测试，单独验证 `pr_agent/algo/`、`pr_agent/commands/` 或平台适配器中的辅助函数。若现有测试文件已采用参数化测试，新增测试也沿用这一做法。
- 从仓库根目录调用 pytest 时，设置 `PYTHONPATH=.` 以免发生导入错误。
- 端到端测试套件需要 Git 托管平台的凭据，运行可能耗时数分钟。这些测试会在远端创建分支和拉取请求或合并请求，并依赖已部署的应用或 webhook 处理这些请求。运行前必须配置好凭据和沙箱。工作流 `.github/workflows/e2e_tests.yaml` 从 GitHub Actions 机密（Secrets）读取凭据，并通过下列环境变量传给测试容器。

  | CI 机密名称 | 测试容器内的环境变量名 |
  | --- | --- |
  | `TOKEN_GITHUB` | `GITHUB.USER_TOKEN` |
  | `TOKEN_GITLAB` | `gitlab.PERSONAL_ACCESS_TOKEN` |
  | `BITBUCKET_USERNAME` | `BITBUCKET.USERNAME` |
  | `BITBUCKET_PASSWORD` | `BITBUCKET.PASSWORD` |

- `tests/health_test/main.py` 用于手动测试 `/describe`、`/review` 和 `/improve`。脚本直接用断言检查各命令生成的产物是否包含预期标题，不与仓库中的产物文件比对。若提示词发生实质性变化，要同步更新这些断言。CI 通过 `tests/health_test/test_github_smoke.py` 对 GitHub 适配器进行冒烟测试，只运行 `/describe`。测试用固定回复模拟模型调用，并使用 `GITHUB.USER_TOKEN` 访问 GitHub 上的真实 PR。

## 代码审查清单

- 配置值可能是 TOML 列表、普通字符串，也可能来自 Dynaconf 按 TOML 语法解析的环境变量。例如，在 `SECTION__KEY=123` 中，值 `123` 会被解析为整数。读取配置的代码应能处理每一种形式。
- 对某个 Git 适配器、AI 处理器或服务端的修复通常也适用于同类实现。检查其他实现中的相同逻辑，发现同样的问题时应一并修复。如有受影响的实现未在本次改动中修复，应在 PR 中列明。
- 新增或修改的正则表达式必须以线性时间运行。不得嵌套或相邻使用能匹配相同字符的无界量词。在未锚定的搜索中，表达式不得以重复次数无上限的匹配片段（如 `.*` 或 `.+`）开头。对用户提供的模式和 glob 通配模式，要先限制长度，再编译或转换。
- 文档和配置注释应描述当前分支的实际行为。如果 PR 改变默认值或某项配置的行为，就要同步更新说明该行为的 `configuration.toml` 注释和文档页，两处均不应写入其他 PR 的行为。

## 提交与拉取请求指南

- 遵循 `CONTRIBUTING.md`，将改动集中在当前任务，新增或更新测试，并按约定式提交（Conventional Commits）的风格编写提交信息，例如 `fix: handle missing repo settings gracefully`。
- 开展较大改动时，工作分支应按 `feature/<name>` 或 `fix/<issue>` 命名。
- 在 PR 中引用相关议题（Issue）。若面向用户的行为有变化，应更新 README 或文档。
- 请求代码审查前，先运行上述与改动相关的本地检查，并确认相应 CI 工作流（`build-and-test`、`pre-commit`）通过。`build-and-test` 会收集并上传覆盖率数据。若 PR 只修改 `docs/docs/` 下的 `.md` 或 `.mdx` 页面，则执行打包和文档检查，跳过覆盖率收集与上传。只要拉取请求改动了 `docs/**`，`docs-ci` 就会构建文档。只有向 `main` 或 `add-docs-portal` 分支推送时才发布。遇到失效的链接或锚点会导致构建失败。构建过程中还会运行 `scripts/check_docs_urls.py`，确认 `pr_agent/` 和 README 中硬编码的文档 URL 仍然有效。
- 修改用户可见的输出或文档预览时，应附上截图或终端输出记录。

## 安全与权限

- 添加依赖、重命名文件或更改工作流定义前，应先征得确认。许多使用方会在自己的系统中直接引用这些路径和提示词。
- 遵守现有格式和目录约定，避免大范围重构或重新排列提示词。如需调整 Markdown 格式，应限于本次改动涉及的部分。
- 读取文件、列出目录和运行有针对性的静态检查、测试或文档命令，无需事先批准。运行完整 Docker 构建或依赖外部凭据的端到端测试套件前，要先与相关人员协调。
- 绝不能提交缓存的凭据、API 密钥或覆盖率产物。CI 已通过 GitHub Actions 管理机密信息。
- 提示词和配置均以相应文件为唯一依据。当行为发生变化时，应同步更新 `pr_agent/settings/` 下相关的默认值和提示词。根目录的 `.pr_agent.toml` 用于配置本仓库的 Qodo 托管代码审查，其内容不等同于随包分发的默认配置，其中部分条目没有开源实现。

## 安全与配置建议

- 应优先通过环境变量提供机密信息，用法可见 `tests/e2e_tests/test_github_app.py` 和 `tests/health_test/main.py`。在本地也可将机密信息写入 `pr_agent/settings/.secrets.toml` 或 `pr_agent/settings_prod/.secrets.toml`，这两个文件均已被 Git 忽略。不要将机密信息保存在代码或其他配置文件中。
- 可在 `.pr_agent.toml` 中覆盖配置键，或提供仓库专用的 Dynaconf 文件，以调整运行时行为。只覆盖必要的配置项，并在 PR 描述中记录。
- 披露漏洞前应阅读 `SECURITY.md`，并按其中指定的联系渠道负责任地报告漏洞。
