# 为 PR-Agent 做贡献

[English](CONTRIBUTING.md) | 简体中文

感谢你愿意为 PR-Agent 项目做贡献！

## 开始贡献

1. 使用 GitHub 的 Fork 功能，在自己的账号下创建本仓库的副本，再将该副本克隆到本地。
2. 安装 [uv](https://docs.astral.sh/uv/) 和 Python 3.12 或更高版本。解释器和 uv 的版本要求见 `pyproject.toml`。
3. 运行 `uv sync`。uv 会按需创建项目虚拟环境 `.venv`，并按 `uv.lock` 同步依赖。
4. 为本次改动创建一个新分支。
   - 开发新功能时使用 `git checkout -b feature/your-feature-name`。
   - 修复缺陷时使用 `git checkout -b fix/issue-description`。
5. 完成本次改动。
6. 按需编写或更新测试。
7. 在本地运行测试，确认所有测试通过。
   ```bash
   PYTHONPATH=. uv run pytest tests/unittest
   ```
   端到端测试和健康检查测试需要平台访问令牌或 API 密钥，因此本地默认运行单元测试。
8. 对改动过的文件运行静态检查，再对这些文件运行 pre-commit 钩子。
   ```bash
   uv run ruff check --fix <changed Python files>
   uvx pre-commit run --files <changed files>
   ```
9. 提交改动时，按约定式提交（Conventional Commits）规范编写提交信息。
10. 将改动推送到自己的 Fork 仓库，然后创建拉取请求（PR）。

## 开发指南

- 每个 PR 聚焦一个功能或一项修复。
- 遵循现有的代码风格和格式约定。
- 使用 pytest 为所有新增功能编写单元测试。
- 确保测试覆盖本次改动。
- 按需更新文档。

## 拉取请求流程

1. 在 PR 中清楚说明所做的改动。
2. 附上相关议题（Issue）的链接。
3. 如有需要，更新 README.md。
4. 等待维护者进行代码审查。

新推送触发 `Build-and-test` 时，工作流会取消同一 PR 上尚未结束的旧运行。这项规则仅适用于每次运行的首次尝试（`github.run_attempt == 1`）。`main` 分支的 CI 运行和手动重跑不受此规则影响。

## 有疑问或需要帮助？

- 在 [GitHub Discussions](https://github.com/the-pr-agent/pr-agent/discussions) 中提问或发起讨论。
- 查阅[项目文档](https://docs.pr-agent.ai/)获取详细信息。
- 通过 [GitHub Issues](https://github.com/the-pr-agent/pr-agent/issues) 报告缺陷或提出功能需求。
