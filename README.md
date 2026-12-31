# codex-usage-meter

Codex 桌面端右侧「模型用量」侧边栏增强插件（MCP App）。纯本地只读解析 Codex rollout JSONL 与本地 SQLite，无外发网络请求、无遥测上传、无额外常驻进程。

## 核心功能与指标口径

1. **兼容侧边栏插件形态**：兼容 `codex-usage-panel` 的 MCP stdio 服务与 `ui://codex-usage-panel/conversation` 加载方式，可直接替换现有插件目录中的脚本与界面文件。
2. **输出速度（tok/s）双口径并列**：
   - **整轮平均速度** = 本轮 `output_tokens` ÷ 整轮真实时长（已完成轮次取 `task_complete.duration_ms`；运行中取 `now - task_started.started_at * 1000`）。
   - **活跃平均速度** = 本轮 `output_tokens` ÷（整轮真实时长 − 非模型等待 item 的时长并集，如 `CommandExecution` / `ContextCompaction` / `FileChange` / `ImageView`）。
   - 不使用零碎展示片段（如 `Reasoning` / `AgentMessage` / `Plan`）的并集作为分母，避免分母过小导致速度虚高。
3. **防爆表拦截**：
   - 当有效时长 `< 1000 ms`、缺少整轮起止时间、时长小于已知 `time_to_first_token_ms`（TTFT）、或仅存在 `0 ms` 片段时，速度统一显示为 `—`，避免输出误导性数值。
4. **本轮 / 会话累计用量、推理 token 与分模型明细**：
   - 明确区分**本轮**与**会话累计**统计，并提示累计输入 token 包含每步重复发送的上下文。
   - 单列 **`reasoning_output_tokens`**（推理 token）。
   - 支持**可折叠分模型用量明细**与缓存命中率统计，兼容 OpenAI 风格缓存计数及 Anthropic 风格的 `cache_write_input_tokens`。
5. **闲置休眠节能**：面板隐藏或持续无活动时自动降低刷新并进入休眠状态，点击、聚焦或恢复可见时自动唤醒。

## 安装、替换与备份说明

1. **先备份原插件目录**：在覆盖文件前，请先将原有 `codex-usage-panel` 插件目录完整备份一份，以便随时回滚。
2. **定位目标插件目录**：在你的 Codex 本地插件目录（通常位于 `~/.codex/plugins/` 或 `$CODEX_HOME/plugins/` 下的 `codex-usage-panel` 对应版本目录）中执行替换。
3. **复制所需文件**：将本仓库中的以下文件与目录复制到插件目录并覆盖：
   - `plugin.json`
   - `mcp.json`
   - `package.json`
   - `server/`
   - `ui/`
   - `README.md`
   - `LICENSE`
4. **保留与忽略项**：
   - **务必保留**目标目录原有的 `runtime/` 目录（Windows 宿主内置的 Node 运行时位于其中，本仓库不包含该目录）。
   - **无需复制** `test/` 与 `fixtures/`（仅用于本地自动化测试与脱敏样本回放）。
5. **重启或重新加载插件**：保存后重启 Codex 桌面端或重新加载侧边栏插件使更改生效。

## 跨平台与运行环境说明

- **Node.js 版本要求**：需 Node.js `>= 22.12.0`（用于 `node:sqlite` 的 `{ readOnly: true }` 只读打开能力）。
- **Windows 默认配置**：`mcp.json` 默认通过 `./runtime/node.exe` 启动本地 MCP 服务（依赖原插件目录内置的 `runtime/`）。
- **macOS / Linux 或无内置 runtime 环境**：可将 `mcp.json` 中的 `"command": "./runtime/node.exe"` 修改为系统可用的 `"node"`（或你的 Node `>= 22.12.0` 可执行路径），其余 `args` 与 `cwd` 保持不变。
- **Codex 数据目录**：默认读取 `~/.codex`；如设置了环境变量 `CODEX_HOME`，则优先使用 `$CODEX_HOME`。

## 本地预览与测试

- **离线界面预览**：可直接用浏览器打开 `ui/preview.html`，切换多种样本状态、侧边栏宽度与浅色/深色主题。
- **运行自动化测试**：在仓库根目录执行 `node --test`（零外部依赖，仅使用 Node 内置测试框架）。

## 隐私说明

- 纯本地只读解析 Codex 本地会话日志（rollout JSONL）与本地 SQLite 数据库。
- 无任何外发网络请求、无遥测或统计上报，也不修改任何本地会话数据。
- 仓库内测试样本均已脱敏，不含 API Key、个人路径或私有对话内容。

## 开源许可

本仓库为公开仓库，采用 **PolyForm Noncommercial License 1.0.0** 协议发布：

- 允许用于**非商业目的**的下载、学习、使用、修改与再分发（再分发时须保留协议文本与 `Required Notice`）。
- **禁止任何商业用途**。

完整条款请参见 [LICENSE](LICENSE)。
