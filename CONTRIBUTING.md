# Contributing to ok-ap / 贡献指南

[简体中文](#简体中文) | [English](#english)

## 简体中文

欢迎参与 `ok-ap` 的开发与维护。提交代码前，请先阅读下面的分支策略、环境配置与测试检查方式。

### 1. 分支策略与 PR 规范

- **禁止直接向 `main` 分支提交 PR**：`main` 仅用于正式发版合入。
- **基于 `dev` 分支开发**：请从最新的 `dev` 分支切出特性或修复分支（如
  `feat/...`、`fix/...`），发起 PR 时将目标分支（Base）设为 `dev`。
- **保持 PR 聚焦**：一个 PR 尽量只解决一个问题，不要顺手夹带无关重构。
- **勿提交本地运行数据**：不要将 `configs/`、`user_data/`、`logs/`、
  `screenshots/` 或编译产物 `i18n/*/LC_MESSAGES/ok.mo` 提交到仓库。
- **Commit 信息与 PR 标题**：必须遵循 Conventional Commits 规范，PR
  标题也须保持一致（英文半角括号，scope 仅允许英文字母、数字、`-`、`_`，英文半角冒号后必须加空格），例如
  `feat(home): ...`、`fix(route): ...`、`chore(deps): ...`。
- **PR 说明**：写清改动背景、主要变更与验证方式（单元测试或实机验证结果）。

### 2. 构建开发环境

#### 环境要求

- 操作系统：Windows x64（涉及游戏键鼠模拟时，请以**管理员权限**启动终端或 IDE）。
- Python：**仅支持 Python 3.12**（`>=3.12,<3.13`）。
- 依赖管理：[uv](https://docs.astral.sh/uv/)。

#### 初始化仓库与依赖

```powershell
git clone -b dev https://github.com/longer-sausage/ok-ap.git
cd ok-ap

# 创建 .venv 并安装项目与开发依赖
uv sync

# 安装本地提交前检查钩子（强烈推荐）
uv run pre-commit install
```

#### 从源码运行

```powershell
# Release 模式
uv run python main.py

# Debug 模式（输出更多识别与调试信息）
uv run python main_debug.py

# 官方云游戏入口
.\start_cloud.cmd
```

#### 依赖锁与 `requirements.txt`

- `pyproject.toml` + `uv.lock` 为唯一依赖来源，框架版本锁定为
  `ok-script==3.0.36`。
- **禁止手改 `requirements.txt`**。它是由发布脚本派生的产物；修改依赖后请运行：

```powershell
uv run --locked python scripts/release/gen_release_requirements.py
```

CI 会执行 `--check` 校验两者是否一致。

### 3. 运行测试与提交前检查

#### 单元测试

```powershell
# 方式一：逐文件运行 tests/ 下全部测试
./run_tests.ps1

# 方式二：直接运行测试发现（与 CI 一致）
uv run python -m unittest discover -s tests -p "test_*.py" -v

# 仅运行单个测试文件
uv run python -m unittest discover -s tests -p test_<name>.py
```

> ⚠️ **不要使用 `python -m ok.test.RunTests`**：跑完测试后会在 `ok.quit()`
> 处崩溃并返回非 0 退出码。

#### 代码与文档门禁（与 CI 一致）

CI 只对本次 PR 改动的文件执行检查，提交前请在本地验证受影响的文件：

```powershell
# Python 代码检查、格式化、禁 Any（ANN401）与静态类型检查
uv run --locked --no-sync ruff check <file.py>
uv run --locked --no-sync ruff format --check <file.py>
uv run --locked --no-sync ruff check --select ANN401 <file.py>
uv run --locked --no-sync ty check <file.py>

# Markdown 检查（改动 .md 文件时）
uvx rumdl check <file.md>

# UI 翻译源格式化与严格校验（改动 i18n_src/*.json 时）
uv run --locked --no-sync python tools/i18n.py format
uv run --locked --no-sync python tools/i18n.py check --strict-format

# 模板回归测试（改动内置模板时）
uv run --locked python -m unittest discover -s tests -p test_template_sources.py
```

更多架构与编码规范请参阅 [AGENTS.md](AGENTS.md) 和
[开发指南](docs/dev/development.md)。

---

## English

Thank you for your interest in contributing to `ok-ap`. Before opening a Pull
Request, please review the branching policy, local setup, and test checks below.

### 1. Branching & PR Guidelines

- **Never open a PR against `main`**: `main` is reserved for releases.
- **Develop off `dev`**: Always branch from the latest `dev` branch (e.g.,
  `feat/...`, `fix/...`) and set the PR base branch to `dev`.
- **Keep PRs focused**: Address one topic per PR and avoid unrelated refactors.
- **Do not commit local runtime data**: Keep `configs/`, `user_data/`, `logs/`,
  `screenshots/`, and compiled `i18n/*/LC_MESSAGES/ok.mo` files out of Git.
- **Commit messages & PR titles**: Both commit messages and PR titles **must**
  follow Conventional Commits—use ASCII parentheses with `[A-Za-z0-9_-]` scopes
  and an ASCII colon followed by a space (e.g., `feat(home): ...`,
  `fix(route): ...`, `chore(deps): ...`).
- **PR description**: Briefly explain the motivation, what changed, and how you
  verified it (unit tests and/or in-game testing).

### 2. Development Setup

#### Requirements

- OS: Windows x64 (launch your terminal or IDE **as Administrator** when running
  in-game automation).
- Python: **Python 3.12 only** (`>=3.12,<3.13`).
- Package manager: [uv](https://docs.astral.sh/uv/).

#### Clone, sync dependencies, and install hooks

```powershell
git clone -b dev https://github.com/longer-sausage/ok-ap.git
cd ok-ap

# Create .venv and install runtime + dev dependencies
uv sync

# Install pre-commit hooks (strongly recommended)
uv run pre-commit install
```

#### Run from source

```powershell
# Release build
uv run python main.py

# Debug build (extra recognition and diagnostic output)
uv run python main_debug.py

# Official Cloud Game entry point
.\start_cloud.cmd
```

#### Dependency lock & `requirements.txt`

- `pyproject.toml` and `uv.lock` are the single source of truth; the framework
  is pinned to `ok-script==3.0.36`.
- **Never edit `requirements.txt` by hand.** Regenerate it after any dependency
  change:

```powershell
uv run --locked python scripts/release/gen_release_requirements.py
```

CI verifies reproducibility via `--check`.

### 3. Testing & Pre-PR Checks

#### Unit tests

```powershell
# Option 1: run every test file in tests/ via PowerShell script
./run_tests.ps1

# Option 2: unittest discovery (matches CI)
uv run python -m unittest discover -s tests -p "test_*.py" -v

# Run a single test file
uv run python -m unittest discover -s tests -p test_<name>.py
```

> ⚠️ **Do not use `python -m ok.test.RunTests`**: it crashes in `ok.quit()`
> after tests finish and exits with a non-zero status.

#### Lint, type, and asset checks (matches CI)

CI checks changed files on every PR. Run these locally before pushing:

```powershell
# Python lint, formatting, no-Any (ANN401), and static type check
uv run --locked --no-sync ruff check <file.py>
uv run --locked --no-sync ruff format --check <file.py>
uv run --locked --no-sync ruff check --select ANN401 <file.py>
uv run --locked --no-sync ty check <file.py>

# Markdown lint (when editing .md files)
uvx rumdl check <file.md>

# UI translation format & strict validation (when editing i18n_src/*.json)
uv run --locked --no-sync python tools/i18n.py format
uv run --locked --no-sync python tools/i18n.py check --strict-format

# Template regression tests (when modifying built-in templates)
uv run --locked python -m unittest discover -s tests -p test_template_sources.py
```

For architecture and coding conventions, refer to [AGENTS.md](AGENTS.md) and
the [Development Guide (Chinese)](docs/dev/development.md).
