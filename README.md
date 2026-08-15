# 哈基米 web2api（hajimiweb2api）

> 把 Google Gemini 网页版（Chrome 浏览器里的「Gemini 助手」，本质就是 `gemini.google.com`）
> 反代为 **OpenAI / Anthropic 兼容 API**。无需 API Key、无需官方额度，用浏览器 Cookie 当凭证。

原理参考 [HanaokaYuzu/Gemini-API](https://github.com/HanaokaYuzu/Gemini-API)（逆向库已内置于
`gemini-api-ref/`，本项目在其之上做了 OpenAI 兼容层、可视化面板与大量工程化增强）。

---

## 特性

- 🚀 **一键启动**，自动拉起服务并打开可视化控制面板
- 🔌 **三种协议**：OpenAI Chat Completions、OpenAI Responses、Anthropic Messages（Claude Code 兼容），流式/非流式都支持
- 🧠 **思考开关 + 思考等级**：`thinking: true/false`，`thinking_level: high/medium/low`
- 🛠 **工具调用**：function calling + `tool_choice`（none/auto/required/指定函数）+ 内置 `web_search` / `fetch_web_page`
- 💬 **真正的多轮会话保持**：用 Gemini 服务端 ChatSession 元数据续接，**代理重启后仍能续上**
- 🔐 **多账号轮询**、Cookie 自动续期（`RotateCookies`）、Cookie 过期自动检测 + 重新登录横幅
- 🔍 **一键接入**：自动从本机浏览器读取 Cookie，免手动复制（Firefox 推荐）
- 📊 控制面板：账号管理、连通性测试、模型列表（点击复制）、按日期统计 token 用量
- 🌐 中文请求编码容错（UTF-8 / GBK）

---

## 环境要求

- Python **3.10+**
- Windows / macOS / Linux

## 安装

```bash
pip install -r requirements.txt
```

## 快速开始

1. 双击 **`start.bat`**（Windows）或运行 **`bash start.sh`**（macOS/Linux）
2. 脚本会在后台启动服务，健康检查通过后**自动打开浏览器**到控制面板：
   `http://localhost:12305/admin`（默认密码 `admin / admin`）
3. 按面板引导添加你的 Google 账号 Cookie（见下文「获取 Cookie」）
4. 客户端填 API Base `http://localhost:12305/v1`，API Key 任意填，即可调用

手动命令：`python launcher.py [start|stop|status|open]`。
端口可用环境变量 `PROXY_PORT` 覆盖（默认 `12305`）。

---

## 获取 Cookie（只需做一次）

Gemini 没有「邮箱 + 密码」登录接口，**真正的凭证是浏览器 Cookie**。

### 方式 A：Firefox 一键接入（推荐）

1. 安装并用 **Firefox** 登录 <https://gemini.google.com>（保持登录状态）
2. 回面板点 **🔥 一键接入** —— 一次点击完成「读 Cookie → 验证 → 添加」

首次打开面板（还没有账号）时，顶部会出现**首次使用向导**，三步引导：
「1 安装 Firefox（附下载链接）→ 2 登录 Gemini（一键在本机启动 Firefox 打开登录页）→ 3 一键接入」，
每步自动检测、通过后自动前进。

> ⚠️ **Chrome / Edge 127+ 的 Cookie 被 App-Bound 加密，`browser-cookie3` 无法解密**，
> 一键接入读不到。所以一键接入推荐用 **Firefox**（走 DPAPI，可正常解密）。
> 面板会逐浏览器扫描，未装 Firefox / 未登录都会给出明确提示。

### 方式 B：手动复制（万能）

1. 用 Chrome 登录 <https://gemini.google.com>
2. `F12` 打开开发者工具 → **Network（网络）** 标签 → `F5` 刷新
3. 点任意一条请求，找到 **Cookies**（部分版本在 Headers → Request Headers 里）
4. 复制这两个值（在筛选框输入 `1PSID` 可快速定位）：

| Cookie 名 | 说明 |
|---|---|
| `__Secure-1PSID` | 必填，主凭证 |
| `__Secure-1PSIDTS` | 可选，部分账号需要 |

粘贴进面板「① 添加 Google 账号」，点 **验证并添加**，通过后显示「✓ 添加成功，发现 N 个模型」。
可添加多个账号，请求会自动轮询。

---

## 接入客户端

| 配置项 | 值 |
|---|---|
| API Base URL | `http://localhost:12305/v1` |
| API Key | 任意（如 `sk-gemini`） |
| 模型 | 面板「④ 可用模型」里的 id（点击复制），如 `gemini-3-flash` |

基础调用：

```bash
curl http://localhost:12305/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-gemini" \
  -d '{"model":"gemini-3-flash","messages":[{"role":"user","content":"你好"}]}'
```

Claude Code 指向 `/v1/messages`：

```bash
export ANTHROPIC_BASE_URL=http://localhost:12305/v1
export ANTHROPIC_AUTH_TOKEN=sk-gemini
export ANTHROPIC_MODEL=gemini-3-flash
```

---

## API 参考

| 端点 | 说明 |
|---|---|
| `/v1/chat/completions` | OpenAI Chat Completions（流式 / 非流式） |
| `/v1/responses` | OpenAI Responses API（流式 / 非流式） |
| `/v1/messages` | Anthropic Messages（Claude Code 兼容） |
| `/v1/models` | 模型列表（随账号套餐动态发现） |
| `/health` | 健康检查 |
| `/admin` | 可视化控制面板 |

### 流式输出

```bash
curl -N http://localhost:12305/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemini-3-flash","stream":true,"messages":[{"role":"user","content":"写一首短诗"}]}'
```

### 思考开关 + 思考等级

```json
{
  "model": "gemini-3-flash",
  "thinking": true,
  "thinking_level": "high",
  "messages": [{"role": "user", "content": "9.11 和 9.9 哪个大？"}]
}
```

- `thinking: true` 会把 flash 模型自动路由到 thinking 变体（`gemini-3-flash` → `gemini-3-flash-thinking`）
- `thinking_level` 可选 `high` / `medium` / `low`，映射网页协议 think_mode（0=最深 / 2=中等 / 4=最浅），仅 thinking 模型生效
- 显式请求 `-thinking` 模型时自动视为开启思考

### 工具调用（function calling）

Gemini 网页协议不原生支持，代理用「提示词注入 + JSON 解析」实现。自定义函数：

```json
{
  "model": "gemini-3-flash",
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "查询指定城市天气",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
      }
    }
  ],
  "messages": [{"role": "user", "content": "北京天气怎么样？"}]
}
```

- 代理回传标准 OpenAI `tool_calls`（`finish_reason:"tool_calls"`），客户端执行后把 `role:"tool"` 结果发回来继续生成
- **内置工具** `web_search`（DuckDuckGo 搜索）、`fetch_web_page`（抓取网页）由服务端自动执行后回填
- **`tool_choice`**：`none`（不调用）/ `auto`（默认）/ `required`（必须调用）/ `{"type":"function","function":{"name":"xxx"}}`（强制只调该函数）

### Responses API

```bash
curl http://localhost:12305/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"gemini-3-flash","input":"介绍一下你自己"}'
```

支持 `input`（字符串或条目列表）、`instructions`、`tools`、`stream`、`reasoning.effort`。

---

## 配置说明

配置保存在 `gemini_config.json`（首次运行自动生成，面板也可修改）：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `accounts` | `[]` | 账号列表（含 Cookie），由面板管理 |
| `admin_password` | `admin` | 面板登录密码 |
| `default_model` | `gemini-3-flash` | 未指定模型时的默认模型 |
| `default_temporary` | `false` | 无痕模式（不保持会话、不留 Gemini 历史） |
| `default_thinking` | `false` | 思考开关默认值 |
| `default_thinking_level` | `high` | 思考等级默认值 |
| `cookie_refresh_interval` | `600` | Cookie 自动续期间隔（秒，≥60） |

---

## 多轮对话（会话保持）

代理**不把历史消息拼成一条大 prompt**，而是用 Gemini 网页协议原生的
**ChatSession 元数据**（`cid` / `rid` / `rcid`）在服务端续接对话：

- 每轮只发送最新一条用户消息，上下文由服务端按元数据自动携带
- 元数据持久化在 `gemini_sessions.json`，**重启后仍能续上同一条对话**
- 会话键优先级：`session_id` / `chat_id` > `user` > 首个用户消息指纹（绝大多数客户端每轮发完整历史，首条消息不变，能自动对上号）
- 元数据丢失时，用历史里的用户消息重放重建上下文

注意：默认模式会话会出现在你的 Gemini 历史里（网页协议续接的代价）；勾选面板「无痕模式」
可不留历史，但无法跨请求保持上下文。想开新对话，换个开头或换 `session_id`，或点面板「清空会话」。

---

## 原理（简要）

1. **凭证**：`__Secure-1PSID` / `__Secure-1PSIDTS` Cookie 冒充浏览器会话
2. **握手**：GET `gemini.google.com/app` 抠出反 CSRF token `SNlM0e`（未登录也会返回，故需再校验账号状态）
3. **生成**：POST 到 `StreamGenerate`，body 为 `f.req` 内层数组，模型走 `x-goog-ext-*` 请求头；全程 `curl_cffi` 伪装 Chrome TLS 指纹
4. **解析**：按 Google 的「长度前缀流」拆帧，取出文本 / 思考过程

逆向逻辑在 `gemini-api-ref/src/gemini_webapi/`，`gemini_proxy.py` 只做转发 + 兼容层。

---

## 项目结构

```
├── gemini_proxy.py      # 代理主程序（OpenAI/Anthropic 兼容层 + 面板 + 管理 API）
├── launcher.py          # 一键启动器（start/stop/status/open）
├── start.bat / stop.bat # Windows 一键启停
├── start.sh             # macOS / Linux 一键启停
├── requirements.txt     # 依赖清单
├── gemini-api-ref/      # 逆向库（HanaokaYuzu/Gemini-API，含思考等级补丁）
├── gemini_config.json   # 配置（运行时生成，含你的 Cookie，勿提交）
└── gemini_sessions.json # 会话元数据（运行时生成，勿提交）
```

---

## 常见问题 & 风险

- **添加账号报「账号未通过验证」**：Cookie 已过期或未登录 gemini.google.com，重新获取
- **账号卡片出现黄色「Cookie 已过期」横幅**：重新登录后点「重新读取 Cookie」就地更新，无需重新添加
- **模型报「用量已达上限」**：免费档有频率限制，等几分钟或换模型
- **IP 被限流（1060/429）**：Google 风控，换网络或代理
- token 统计为**估算值**（网页协议不返回真实 token 数，按 1 token ≈ 4 字符估算）

> ⚠️ **重要风险**：走的是网页非公开接口，**违反 Google 服务条款，存在封号可能**。
> 请用小号 / 仅自用学习。

---

## 致谢 & 许可

- 逆向库基于 [HanaokaYuzu/Gemini-API](https://github.com/HanaokaYuzu/Gemini-API)（MIT License）
- 本项目采用 **MIT License**
