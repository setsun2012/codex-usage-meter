# codex-usage-meter

重做 Codex 桌面端右侧「模型用量」侧边栏插件（MCP App，纯本地只读解析 Codex rollout JSONL / 本地 SQLite，无网络请求、无额外常驻进程）。

## 已确认的核心口径与设计目标

1. **产品形态**：重做原侧边栏插件（兼容现有 `codex-usage-panel` MCP stdio 服务与 `ui://codex-usage-panel/conversation` 加载方式，不破坏原安装路径）。
2. **输出速度（tok/s）双口径并列**：
   - **整轮平均速度** = 本轮 `output_tokens` ÷ 整轮真实时长（`task_complete.duration_ms`；运行中用 `now - task_started.started_at * 1000`）。样本参考：`64,399 / 3,147,478 ms ≈ 20.5 tok/s`。
   - **活跃平均速度** = 本轮 `output_tokens` ÷（整轮真实时长 − 非模型等待 item 的时长并集，如 `CommandExecution` / `ContextCompaction` / `FileChange` / `ImageView`）。样本参考：`64,399 / (3,147,478 - 1,097,818) ms ≈ 31.4 tok/s`。
   - 严禁继续用 `Reasoning/AgentMessage/Plan` 零碎显示片段并集当分母（原 v0.2.1 仅覆盖整轮 1.6%，导致 1,277.8 tok/s 爆表）。
3. **防爆表严格拦截**：
   - 有效时长 `< 1000 ms`、缺少整轮起止时间、时长小于已知 `time_to_first_token_ms`（TTFT）、或仅存在 `0 ms` 片段时，速度一律显示 `—`，不输出误导性数值。
4. **缓存命中率与累计用量**：
   - 明确**区分「本轮」与「会话累计」**两组统计。
   - 明确标注**「累计含每步重复发送的上下文」**（不是对话本身字数）。
   - 单列 **`reasoning_output_tokens`（推理 token，模型打草稿消耗）**。
   - 兼容 **`cache_write_input_tokens`（缓存写入字段）**，若未来接入 Anthropic 风格 provider 也能正确提示或处理，不无声出错。
5. **隐私与安全**：
   - 纯本地只读，不发送网络请求。
   - 仓库内测试样本全部脱敏（不包含 API Key、令牌、真实用户名路径或私有对话正文）。
   - 当前为**私有仓库**，协议为 **All Rights Reserved（保留所有权利）**，详见 `LICENSE`；公开前需经隐私/密钥安检与开源协议确认。

## 运行环境与依赖说明

- **`./runtime/node.exe`**：`mcp.json` 通过 `./runtime/node.exe --disable-warning=ExperimentalWarning ${PLUGIN_ROOT}/server/index.mjs` 启动本地 MCP 服务。该可执行文件由原 Codex 插件宿主/安装包提供，不包含在本仓库内；替换插件文件时请**务必保留原目录的 `runtime/`**。
- **Node 版本要求**：需 Node.js `>= 22.12.0`（`node:sqlite` 的 `{ readOnly: true }` 选项要求，本机原插件内置 `v22.23.5`）。
- **日志目录变量**：默认读取 `~/.codex`；若设置了环境变量 `CODEX_HOME`，则优先使用 `$CODEX_HOME`。
- **离线预览界面**：可直接用浏览器双击打开 `ui/preview.html` 切换 11 种样本状态、宽度（260–420px）与浅色/深色主题。
- **运行测试**：在仓库根目录执行 `node --test`（零外部依赖，仅使用 Node 内置测试框架）。
