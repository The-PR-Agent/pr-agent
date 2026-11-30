# 构建与代码变更相关的审查上下文，供 PR-Agent 通过 `[artifacts]` 加载

[English](README.md) | 简体中文

这套工具还处于初步阶段。`graph_bundle_ts.py` 使用 tree-sitter 为单个拉取请求（PR）构建代码审查上下文包，`instructions.txt` 向模型说明如何阅读这个包。[The-PR-Agent/pr-agent#2499](https://github.com/The-PR-Agent/pr-agent/issues/2499) 评测的就是这套构建器与阅读说明的组合。

构建器、阅读说明和最初的安全加固测试均引自 [IsmaelMartinez/pr-agent 的 `review-context-builder` 分支，提交 `3dcc022`](https://github.com/IsmaelMartinez/pr-agent/tree/3dcc02287589916e4b4a72897a208ee72ac1df26/scripts/review_context)。

上下文包围绕本次变更收录以下内容。

- 发生变更的符号，包括签名及代码差异中未显示的实现代码行。
- 这些符号使用的模块级常量、调用的函数，以及调用这些符号的代码位置。
- 相关类或同目录模块中的同名实现，以及变更文件所在目录中的相关配置、提示词和文档文件。
- 仍在使用本次 PR 已移除的代码模式的位置、与本次改动的函数或方法相似的实现，以及与新增代码使用相同模式的其他位置。
- 覆盖本次变更的测试，以及导入变更模块的代码。

上下文包的大小上限约为 1.2 万个 token。

某个符号的候选调用方超过 25 个时，构建器最多收录 10 个。排序时先看调用方是否传入本次变更涉及的参数，再看是否使用了返回值。前两项相同时，按调用方与被调用符号所在文件的路径远近排序，同一文件优先，其次是同一目录、同一顶层目录，最后是其他位置。

所有语言都由同一个类处理，该类使用 tree-sitter 标签查询（tags queries）识别符号。结合 tree-sitter-language-pack 1.22.1 和文件扩展名列表，构建器能识别并处理 30 种语言，包括 Python、JavaScript、TypeScript、Go、Java、C、C++、C#、Rust、Ruby、PHP 和 Kotlin 等。目前仅在 Python 代码上对构建器进行过量化效果评测，对 Go 和 TypeScript 的支持仅做过冒烟测试。为兼容现有工作流，构建器仍接受 `--generic` 参数。这个参数没有实际作用，构建器始终使用标签查询。

## 运行

构建器使用固定版本的依赖，目标平台为 Linux x86_64，解释器为 CPython 3.12。安装以下两个 wheel 包时启用哈希校验，解压指定版本的语法库归档前先校验归档文件。解压需要 GNU tar 和 zstd。

```bash
uv venv --python 3.12 /tmp/review-context-venv
uv pip install --python /tmp/review-context-venv/bin/python --require-hashes --only-binary :all: \
  -r scripts/review_context/requirements.txt
mkdir -p /tmp/review-context-grammars
curl --fail --location --max-time 60 \
  https://github.com/xberg-io/tree-sitter-language-pack/releases/download/v1.22.1/parsers-linux-x86_64.tar.zst \
  --output /tmp/review-context-grammars/parsers-linux-x86_64.tar.zst
(cd /tmp/review-context-grammars && sha256sum --check "$OLDPWD/scripts/review_context/grammars.sha256" && \
  tar --zstd --extract --file parsers-linux-x86_64.tar.zst --no-same-owner)
/tmp/review-context-venv/bin/python -I scripts/review_context/graph_bundle_ts.py \
  --repo "$PWD" --base "$BASE_SHA" --head "$HEAD_SHA" --pr "$PR_NUMBER" \
  --out-dir /tmp/review-context --generic --grammar-cache /tmp/review-context-grammars
```

`requirements.txt` 将依赖固定为 `tree-sitter-language-pack==1.22.1` 和 `tree-sitter==0.26.0`，并记录各 wheel 包的 SHA-256 哈希，供安装时校验文件内容。`grammars.sha256` 记录同一语言包发行版中 Linux x86_64 语法库归档的预期哈希，供解压前校验。更新依赖或语法库包时，需同时更新仓库中记录的哈希。构建流程不会从 GitHub Actions 缓存恢复原生库。

`--repo` 可指向任何包含 base 和 head 两个提交的克隆仓库。构建器从 Git 读取每个文件，因此无需检出 head 提交。上下文包写入 `<out-dir>/pr<N>.G6.md`，JSON 摘要写入标准输出。`--grammar-cache` 必须直接指向存放已校验语法库的目录。构建器使用本地 `LanguageRegistry`，不会下载本地缺失的语法库，也不会调用软件包中可自动下载语法库的全局加载器。

`--timeout` 默认 120 秒，涵盖语法库初始化、构建上下文包及将其写入临时文件的过程。超时后，构建器会向标准错误输出诊断信息并以退出码 2 结束，不会发布新的上下文包。临时文件在写入期间仅对所有者可访问，最终原子重命名前会获得新建文件的常规权限。构建器确认未超时后才会重命名文件并写入标准输出，这两项操作受工作流外层的 GNU `timeout` 限制。Git 子进程与构建器位于同一进程组，从外部向该进程组发送 SIGTERM 可同时终止两者。调用方必须在每次运行前删除旧的输出，仅在构建器成功退出后使用上下文包。

使用以下配置将上下文包传给 PR-Agent，本例中仅供 `/review` 使用。

```bash
export ARTIFACT_PATH=/tmp/review-context/pr$PR_NUMBER.G6.md
export ARTIFACT_INSTRUCTIONS="$(cat scripts/review_context/instructions.txt)"
export ARTIFACTS__TARGET_COMMANDS='["pr_reviewer"]'
# pr-agent 0.50.0 及更早版本读取旧的变量名
export ARTIFACTS__TARGET_TOOLS='["pr_reviewer"]'
```

在 GitHub Actions 中，将上述文件路径、阅读说明和目标命令变量写入 Action 步骤的 `env`。文件路径也可以通过 `artifact_path` 输入指定。上下文包必须写入 `GITHUB_WORKSPACE` 内，Action 会拒绝该目录以外的路径。

## 处理不受信任的 PR

构建器将 PR 视为可能包含恶意内容的输入。

- 只用 tree-sitter 解析目标仓库的文件，不会导入或执行仓库中的代码。
- 只读取 head 提交中由 Git 跟踪的普通文件。先用 `git ls-tree` 列出文件，再调用一次 `git cat-file --batch` 读取 Git blob。符号链接、子模块和未跟踪文件均排除在外，因此 PR 无法使上下文包收录仓库外的文件。
- 跳过大于 1 MB 的文件，以及文件名表明可能包含敏感信息的文件（`.env*`、`secrets.toml`、`.secrets.toml`、`*.pem`、`*.key`、SSH 密钥、`.netrc`、`.npmrc`、`.pypirc`、`credentials*` 和 Terraform 状态文件）。PR-Agent 还会隐去产物内容中符合常见凭据格式的字符串。
- 运行 Git 时使用 `--no-ext-diff --no-textconv`、`core.fsmonitor=false`、`core.hooksPath=/dev/null` 和 `protocol.allow=never`。即使仓库配置遭到篡改，其中指定的 diff 驱动程序、文件系统监视器或钩子程序也不会执行，部分克隆（partial clone）也无法抓取缺少的对象。
- 如果文件中的语法结构嵌套过深而无法遍历，构建器会跳过该文件。整个构建过程设有总执行时间上限，等待时间也计入其中。输出以原子方式写入，失败时不会留下不完整的上下文包。

`test_hardening.py` 使用带有恶意输入的仓库验证这些行为。测试仓库包含指向目录树外的符号链接、未跟踪文件、`.env`、`secrets.toml`、一个 `.pem` 文件、超大文件和嵌套达 30,000 层的语法结构。本地 Git 配置还指定了 textconv 驱动程序、fsmonitor 监视器和钩子路径。

```bash
uv sync
uv pip install --python .venv/bin/python --require-hashes --only-binary :all: \
  -r scripts/review_context/requirements.txt
GRAMMAR_CACHE=/tmp/review-context-grammars PYTHONPATH=. uv run pytest scripts/review_context -q
```

标题和文件列表中的路径使用 Markdown 行内代码格式。用作定界符的连续反引号比路径中任何一组连续反引号都长。控制字符会以可见形式显示，因此路径无法另起一行或插入标题。

## 本仓库的代码审查工作流

`.github/workflows/pr-agent-review.yaml` 会在非草稿 PR 新建或重新打开、草稿 PR 转为可审查状态，或收到经授权的 `/review` 评论时构建上下文。仅向已有 PR 推送新提交不会触发上下文构建。手动按 PR 编号重放打开事件，或按评论编号重放上述命令时，同样会构建上下文。`/describe`、`/improve` 和其他评论命令不会构建上下文包。打开 PR 的事件若同时运行这三个工具，产物仅供 `pr_reviewer` 使用。

工作流包含三个作业。

- `prepare_review` 检查事件是否获授权，并确定 PR 的 base 和 head 提交 SHA。它检出仓库的**默认分支**，记录工具所在的提交及上下文包的阅读说明。手动重放的事件数据也在此作业单独上传。
- `review_context` 仅拥有 `contents: read` 权限，工作流不会向它注入模型密钥等机密信息，也不会传入可用于发布评论的令牌。它检出上一步记录的默认分支提交，按锁定版本安装 wheel 包，并在安装时校验各包的哈希。随后校验并解压锁定版本的语法库归档，再抓取 PR 的 Git 对象并核对 head SHA。该作业不会检出 PR 的 head 提交或目标分支。构建器只在此作业运行。构建成功后仅上传 `review-context/bundle.md`，不会导出作业输出变量或阅读说明。
- `pr_agent_job` 使用新分配的 GitHub Actions 运行器（Runner），持有赞助方提供的模型 API 密钥和发布评论用的令牌。该作业下载上下文包，再确认固定路径上的文件是非空的普通文件，且大小未超过上限。检查通过后，它将 Docker 容器内的 `ARTIFACT_PATH` 设为 `/github/workspace/review-context/bundle.md`。PR-Agent 从该路径读取上下文包作为输入数据，阅读说明由单独的 `prepare_review` 作业提供。解析器写入 `GITHUB_ENV` 或 `GITHUB_OUTPUT` 的内容无法影响审查作业的运行器。

准备上下文、校验依赖、抓取对象、解析、上传或下载、校验产物等任一环节失败时，PR-Agent 仍会仅根据代码差异（diff）进行代码审查。首次部署时，如果默认分支尚未包含构建工具，也会回退到此模式。解析步骤的外层时限为 150 秒，依赖准备步骤另有 2 分钟时限。即使上下文作业失败或被跳过，使用密钥的作业也必须在授权成功后才能运行。

使用 `PYTHONPATH=. uv run pytest tests/unittest/test_review_context_workflow.py -q` 运行工作流的 shell 测试。测试需要 Bash、Git、jq 和 GNU timeout。缺少工具时，对应的 shell 测试用例会跳过并说明原因。例如，精简的 Docker 测试镜像中没有 jq，但仍会运行工作流结构检查。

测试把一个本地 Git 仓库设为远端，在其目标分支中放入修改过的构建器，再运行实际的工作流脚本。测试使用模拟的 API 和安装程序，覆盖授权、重放、SHA 不匹配、构建前清除旧输出、语法库归档的校验和检查失败、无效产物和不受信任的产物内容。构建器测试使用已校验的原生语法库，针对带有恶意内容的仓库运行，还会检查 Markdown 标题中的文件路径能否正确转义。对于每个以 `main` 为目标的 PR，`build-and-test` 工作流都会在专门的 Python 3.12 作业中运行这些构建器测试。该作业按锁定版本安装 wheel 包并校验哈希，也会在使用前校验语法库归档。准备环境或测试失败都会使该作业失败。本地测试不覆盖 GitHub 的实际事件投递，也不覆盖使用赞助方提供的模型 API 密钥运行的 Docker Action。
