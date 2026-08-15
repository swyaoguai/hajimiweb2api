#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemini 网页版（Chrome 里的 Gemini 助手）→ OpenAI 兼容 API 代理
================================================================
原理（参考 HanaokaYuzu/Gemini-API，源码在 ./gemini-api-ref/）：
  1. 用浏览器 Cookie（__Secure-1PSID / __Secure-1PSIDTS）当凭证
  2. GET gemini.google.com/app 拿到反 CSRF token "SNlM0e"
  3. POST 到 StreamGenerate，body 是 f.req 的内层数组，模型走 x-goog-ext 头
  4. 解析 Google 的长度前缀流，得到文本/思考/图片

对外暴露：
  - /v1/chat/completions   OpenAI Chat Completions（流式/非流式）
  - /v1/models             模型列表
  - /v1/messages           Anthropic Messages（Claude Code 兼容）
  - /admin                 可视化控制面板

本文件只做「转发 + 兼容层」，真正的逆向逻辑由 gemini_webapi 提供。
"""
import asyncio
import base64
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# 引用已克隆的逆向库（不依赖 pip 安装）
sys.path.insert(0, str(ROOT / "gemini-api-ref" / "src"))

from gemini_webapi import GeminiClient, ChatSession  # noqa: E402
from gemini_webapi.constants import AccountStatus, Model  # noqa: E402
from gemini_webapi.exceptions import (  # noqa: E402
    AuthError,
    UsageLimitExceeded,
    ModelInvalid,
    TemporarilyBlocked,
    GeminiError,
)

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import (  # noqa: E402
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
    Response,
)

PORT = int(os.environ.get("PROXY_PORT", "12305"))
CONFIG_FILE = ROOT / "gemini_config.json"

DEFAULT_CONFIG = {
    "accounts": [],
    "admin_password": "admin",
    "default_model": "gemini-3-flash",  # 免费档默认模型
    # 会话模式：False = 真正的多轮会话保持（会话会出现在 Gemini 历史里）；
    # True = 无痕模式（不留历史，但 Gemini 不会跨请求保持上下文）。
    "default_temporary": False,
    # Cookie 自动续期间隔（秒），后台用 RotateCookies 刷新 __Secure-1PSIDTS。
    "cookie_refresh_interval": 600,
    # 思考开关：True 时自动把请求路由到 thinking 变体模型（仅 flash 系列有）
    "default_thinking": False,
    # 思考等级：high(0)/medium(2)/low(4)，只对 thinking 模型生效
    "default_thinking_level": "high",
}

# 常见别名 → 库内规范模型名
MODEL_ALIASES = {
    "gemini": "gemini-3-flash",
    "gemini-flash": "gemini-3-flash",
    "gemini-pro": "gemini-3-pro",
    "gemini-2.0-flash": "gemini-3-flash",
    "gemini-2.0-pro": "gemini-3-pro",
    "gemini-1.5-pro": "gemini-3-pro",
    "gemini-1.5-flash": "gemini-3-flash",
    "gemini-pro-1.5": "gemini-3-pro",
    "gemini-flash-1.5": "gemini-3-flash",
    "gemini-thinking": "gemini-3-flash-thinking",
}

# 有 thinking 变体的基础模型（Gemini 只有 flash 系列提供 thinking 版本）
THINKING_VARIANTS = {
    "gemini-3-flash": "gemini-3-flash-thinking",
    "gemini-3-flash-plus": "gemini-3-flash-thinking-plus",
    "gemini-3-flash-advanced": "gemini-3-flash-thinking-advanced",
}
THINKING_BASE = {v: k for k, v in THINKING_VARIANTS.items()}

# 思考等级 → 网页协议 think_mode（inner[17]）：0=最深(high), 2=中等(medium), 4=最浅(low)
THINKING_LEVELS = {
    "high": 0,
    "medium": 2,
    "low": 4,
    "minimal": 4,
    "none": 4,
}


def _thinking_enabled(body: dict, cfg: dict) -> bool:
    """解析一次请求的思考开关：body.thinking > Responses 的 reasoning.effort > 配置默认。"""
    if "thinking" in body and body["thinking"] is not None:
        return bool(body["thinking"])
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        return True
    return bool(cfg.get("default_thinking", False))


def _apply_thinking(model_name: str, enabled: bool) -> str:
    """按思考开关切换模型：开 → 切到 thinking 变体；关 → 去掉 -thinking 后缀。
    只有 flash 系列有 thinking 变体，其余模型原样返回。"""
    name = (model_name or "").strip().lower()
    if name in MODEL_ALIASES:
        name = MODEL_ALIASES[name]
    if enabled:
        return THINKING_VARIANTS.get(name, name)
    # 关思考时回到对应的非 thinking 模型（保持 plus/advanced 档位）
    return THINKING_BASE.get(name, name)


def _thinking_level(body: dict, cfg: dict) -> int:
    """思考等级 → think_mode 数值。优先级：thinking_level > reasoning.effort > 配置默认。"""
    level = body.get("thinking_level")
    if not level:
        reasoning = body.get("reasoning")
        if isinstance(reasoning, dict):
            level = reasoning.get("effort")
    if not level:
        level = cfg.get("default_thinking_level", "high")
    return THINKING_LEVELS.get(str(level).lower(), 0)


def _resolve_thinking(raw_model, body: dict, cfg: dict):
    """一次请求的「思考开关 + 等级」统一解析，返回 (最终模型名, think_mode)。
    显式指定 thinking 模型时视为开启思考；think_mode 仅在 thinking 模型上生效。"""
    name = (raw_model or "").strip().lower()
    if name in MODEL_ALIASES:
        name = MODEL_ALIASES[name]
    explicit_thinking = name in THINKING_BASE
    if "thinking" in body and body["thinking"] is not None:
        enabled = bool(body["thinking"])
    elif explicit_thinking:
        enabled = True
    else:
        reasoning = body.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("effort"):
            enabled = True
        else:
            enabled = bool(cfg.get("default_thinking", False))
    model_name = _apply_thinking(name, enabled)
    if model_name in THINKING_BASE:
        return model_name, _thinking_level(body, cfg)
    return model_name, 0


# --------------------------------------------------------------------------
# 配置读写（原子写入；加载失败绝不覆盖原文件）
# --------------------------------------------------------------------------
def load_config() -> dict:
    if CONFIG_FILE.is_file():
        try:
            cfg = json.loads(CONFIG_FILE.read_text("utf-8"))
            merged = dict(DEFAULT_CONFIG)
            merged.update(cfg)
            return merged
        except Exception:
            pass
    return dict(DEFAULT_CONFIG)


def save_config(cfg: dict) -> None:
    tmp = CONFIG_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf-8")
    os.replace(tmp, CONFIG_FILE)


def mask(value: str) -> str:
    if not value:
        return "***"
    if len(value) <= 12:
        return value[:4] + "***"
    return value[:8] + "…" + value[-4:]


# --------------------------------------------------------------------------
# 运行态：每个账号一个 GeminiClient + 一把锁
# --------------------------------------------------------------------------
class AccountRuntime:
    def __init__(self):
        self.client: GeminiClient | None = None
        self.lock = asyncio.Lock()
        self.ready = False
        self.error = ""
        self.models: list[dict] = []
        self.expired = False          # Cookie 已过期/失效（需重新登录）
        self.status_checked_at = 0.0  # 上次健康检查时间戳


RUNTIME: dict[str, AccountRuntime] = {}
ROUND_ROBIN = 0

# --------------------------------------------------------------------------
# 会话保持：ChatSession 元数据（cid/rid/rcid）缓存 + 持久化
# Gemini 网页协议靠 metadata=[cid, rid, rcid, ...] 在服务端续接会话，
# 因此只要记住这三个 id，就能跨请求、甚至跨重启续接同一条对话。
# --------------------------------------------------------------------------
SESSION_FILE = ROOT / "gemini_sessions.json"
# 内存缓存：完整键 "acc_id::conv_key" -> ChatSession
SESSIONS: dict[str, ChatSession] = {}


def _load_sessions() -> dict:
    if SESSION_FILE.is_file():
        try:
            return json.loads(SESSION_FILE.read_text("utf-8"))
        except Exception:
            pass
    return {}


def _save_sessions(data: dict) -> None:
    tmp = SESSION_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    os.replace(tmp, SESSION_FILE)


def _runtime_for(acc_id: str) -> AccountRuntime:
    if acc_id not in RUNTIME:
        RUNTIME[acc_id] = AccountRuntime()
    return RUNTIME[acc_id]


async def _init_account(acc: dict) -> AccountRuntime:
    """懒初始化一个账号的 GeminiClient（首次使用时调用）。"""
    rt = _runtime_for(acc["id"])
    if rt.ready and rt.client:
        return rt
    async with rt.lock:
        if rt.ready and rt.client:
            return rt
        psid = (acc.get("secure_1psid") or "").strip()
        psidts = (acc.get("secure_1psidts") or "").strip()
        if not psid:
            rt.error = "缺少 __Secure-1PSID Cookie"
            return rt
        # 重初始化（Cookie 过期后）前，先关掉旧客户端，避免连接泄漏
        if rt.client is not None:
            old = rt.client
            rt.client = None
            rt.ready = False
            try:
                await old.close()
            except Exception:
                pass
        proxy = (acc.get("proxy") or "").strip() or None
        client = GeminiClient(psid, psidts, proxy=proxy)
        try:
            refresh_interval = max(60, int(load_config().get("cookie_refresh_interval", 600) or 600))
            await client.init(
                timeout=120,
                auto_close=False,
                auto_refresh=True,
                refresh_interval=refresh_interval,
                verbose=False,
            )
            # 仅 init 成功不够：未登录时初始化页也返回 SNlM0e。
            # 必须确认账号状态为 AVAILABLE(1000)，否则 Cookie 是无效/过期的。
            if client.account_status != AccountStatus.AVAILABLE:
                desc = getattr(client.account_status, "description", "")
                rt.error = f"账号未通过验证：{desc or client.account_status}"
                rt.ready = False
                rt.expired = client.account_status == AccountStatus.UNAUTHENTICATED
                try:
                    await client.close()
                except Exception:
                    pass
                return rt
            rt.client = client
            rt.ready = True
            rt.error = ""
            rt.expired = False
            rt.models = _serialize_models(client)
        except Exception as e:
            rt.ready = False
            rt.error = _friendly_error(e)
            try:
                await client.close()
            except Exception:
                pass
        return rt


def _context_window(model_name: str):
    """返回已知模型的公开上下文窗口（token 数）；未知返回 None。
    注意：Gemini 网页协议不返回这个值，这里只是静态参考。"""
    name = (model_name or "").lower()
    base = name.split("-plus")[0].split("-advanced")[0]
    if base.startswith("gemini-3"):
        return 1_000_000
    return None


def _serialize_models(client: GeminiClient) -> list[dict]:
    try:
        models = client.list_models() or []
    except Exception:
        models = []
    out = []
    for m in models:
        name = m.model_name or m.model_id
        out.append({
            "id": name,
            "object": "model",
            "owned_by": "google",
            "display_name": m.display_name or "",
            "description": m.description or "",
            "advanced_only": getattr(m, "advanced_only", False),
            "context_window": _context_window(name),
        })
    # 库内硬编码的规范名兜底（动态发现失败时也能选模型）
    known = {m["id"] for m in out}
    for member in Model:
        if member is Model.UNSPECIFIED:
            continue
        if member.model_name not in known:
            out.append({
                "id": member.model_name,
                "object": "model",
                "owned_by": "google",
                "display_name": member.model_name,
                "description": "",
                "advanced_only": member.advanced_only,
                "context_window": _context_window(member.model_name),
            })
    return out


def _friendly_error(e: Exception) -> str:
    if isinstance(e, AuthError):
        return "认证失败：Cookie 无效或已过期，请重新从浏览器复制"
    if isinstance(e, UsageLimitExceeded):
        return "该模型用量已达上限，请稍后再试或换模型"
    if isinstance(e, ModelInvalid):
        return "模型不可用或请求结构过期"
    if isinstance(e, TemporarilyBlocked):
        return "IP 被 Google 临时限流，请稍后再试"
    if isinstance(e, GeminiError):
        return f"Gemini 错误：{e}"
    return f"{type(e).__name__}: {e}"


def _resolve_model(client: GeminiClient, name: str, default: str):
    """把客户端传的模型名解析成库可用的 Model/AvailableModel/字符串。"""
    name = (name or "").strip().lower() or default
    if name in MODEL_ALIASES:
        name = MODEL_ALIASES[name]
    # 1) 库内枚举名
    try:
        return Model.from_name(name)
    except ValueError:
        pass
    # 2) 动态发现的模型
    try:
        for m in client.list_models() or []:
            if (m.model_name or "").lower() == name or (m.display_name or "").lower() == name:
                return m
    except Exception:
        pass
    # 3) 回退默认
    try:
        return Model.from_name(default)
    except ValueError:
        return Model.UNSPECIFIED


def _est_tokens(text: str) -> int:
    """Gemini 网页协议不返回 token 数，按字符数粗估（约 1 token ≈ 4 字符）。"""
    return max(1, len(text or "") // 4)


# --------------------------------------------------------------------------
# 账号选择：轮询所有就绪账号
# --------------------------------------------------------------------------
async def _pick_runtime(cfg: dict):
    """返回 (账号 dict, 运行时)；无可用账号时返回 (None, 带错误的运行时)。"""
    global ROUND_ROBIN
    accounts = cfg.get("accounts", [])
    ready = []
    for acc in accounts:
        rt = _runtime_for(acc["id"])
        if rt.ready and rt.client:
            ready.append((acc, rt))
    if not ready:
        # 尝试初始化有 Cookie 的账号，并记住第一个失败原因（避免把真实错误吞掉）
        first_err = None
        for acc in accounts:
            if (acc.get("secure_1psid") or "").strip():
                rt = await _init_account(acc)
                if rt.ready:
                    ready.append((acc, rt))
                elif first_err is None:
                    first_err = rt.error
    if not ready:
        rt = AccountRuntime()
        rt.error = first_err or "没有可用账号，请先在控制面板添加 Cookie"
        return None, rt
    ROUND_ROBIN = (ROUND_ROBIN + 1) % len(ready)
    return ready[ROUND_ROBIN]


# --------------------------------------------------------------------------
# Cookie 过期检测：主动健康检查 + 请求失败时被动标记
# --------------------------------------------------------------------------
HEALTH_CHECK_INTERVAL = 300  # 后台每 5 分钟探测一次各账号 Cookie 是否仍有效


def _mark_expired(acc_id: str, message: str = "Cookie 已过期，请重新登录"):
    rt = _runtime_for(acc_id)
    rt.expired = True
    rt.ready = False
    rt.error = message


async def _check_account_health(acc_id: str, rt: AccountRuntime):
    """主动探测账号 Cookie 是否已失效（走 Gemini 的 GetUserStatus RPC）。
    网络/瞬时错误不判定为过期，只保留原状态。"""
    if not rt.client:
        return
    try:
        async with rt.lock:
            await rt.client._fetch_user_status()
            status = rt.client.account_status
        rt.status_checked_at = time.time()
        if status == AccountStatus.UNAUTHENTICATED:
            rt.expired = True
            rt.ready = False
            rt.error = "Cookie 已过期，请重新登录"
        elif status != AccountStatus.AVAILABLE:
            rt.expired = False
            rt.ready = False
            rt.error = f"账号异常：{getattr(status, 'description', '') or status}"
        else:
            rt.expired = False
            rt.ready = True
            rt.error = ""
    except AuthError:
        rt.status_checked_at = time.time()
        rt.expired = True
        rt.ready = False
        rt.error = "Cookie 已过期，请重新登录"
    except Exception:
        # 网络抖动等瞬时错误：不算过期
        rt.status_checked_at = time.time()


async def _health_loop():
    """后台循环：定期探测各账号 Cookie 是否过期。"""
    while True:
        await asyncio.sleep(HEALTH_CHECK_INTERVAL)
        cfg = load_config()
        for acc in cfg.get("accounts", []):
            rt = _runtime_for(acc["id"])
            if rt.client:
                try:
                    await _check_account_health(acc["id"], rt)
                except Exception:
                    pass


# --------------------------------------------------------------------------
# FastAPI 应用
# --------------------------------------------------------------------------
app = FastAPI(title="Gemini Proxy", docs_url=None, redoc_url=None)


@app.on_event("startup")
async def _startup_tasks():
    asyncio.create_task(_health_loop())


def _admin_authorized(request: Request) -> bool:
    cfg = load_config()
    pwd = cfg.get("admin_password", "admin")
    auth = request.headers.get("authorization", "")
    if auth.startswith("Basic "):
        try:
            user, _, got = base64.b64decode(auth[6:]).decode("utf-8").partition(":")
        except Exception:
            return False
        if user == "admin" and got == pwd:
            return True
    return False


@app.get("/health")
async def health():
    return {"status": "ok", "service": "gemini-proxy"}


@app.get("/")
async def root():
    return Response(status_code=302, headers={"Location": "/admin"})


# --------------------------------------------------------------------------
# OpenAI 兼容端点
# --------------------------------------------------------------------------
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    cfg = load_config()
    body = await _read_json(request)
    stream = bool(body.get("stream", False))
    model_name, think_mode = _resolve_thinking(body.get("model") or cfg.get("default_model", "gemini-3-flash"), body, cfg)
    messages = body.get("messages", [])
    tools = _extract_tools(body)
    tool_choice = body.get("tool_choice", "auto")
    if not _messages_have_content(messages):
        return JSONResponse({"error": {"message": "请求内容为空：messages 没有可发送的文本", "type": "invalid_request_error", "code": 400}}, status_code=400)
    effective_tools, _mode, _forced = _normalize_tool_choice(tool_choice, tools)

    acc, rt = await _pick_runtime(cfg)
    if not rt.ready:
        return JSONResponse(
            {"error": {"message": rt.error, "type": "auth_error", "code": 401}},
            status_code=401,
        )
    acc_id = acc["id"] if acc else None
    temporary = bool(body.get("temporary", cfg.get("default_temporary", False)))

    # 无工具的流式：走原生增量流
    if stream and not effective_tools:
        system_text, turns, last_user = _parse_messages(messages)
        fallback_prompt = _build_prompt(messages)
        return StreamingResponse(
            _stream_chat(acc_id, rt, model_name, system_text, turns, last_user, body, fallback_prompt, think_mode),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # 非流式；或带工具的流式（内部跑完工具循环后按流式事件吐出）
    try:
        async with rt.lock:
            result = await _generate_once(rt, acc_id, model_name, messages, tools, temporary, tool_choice, think_mode, body)
        text = result["text"]
        thoughts = result["thoughts"]
        tool_calls = result["tool_calls"]
        prompt_tokens = result["prompt_tokens_est"]
        completion_tokens = _est_tokens(text)

        if stream:
            async def _gen():
                rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                if tool_calls:
                    yield _sse({
                        "id": rid, "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": model_name,
                        "choices": [{"index": 0, "delta": {"tool_calls": [
                            {"index": i, "id": tc["id"], "type": "function",
                             "function": {"name": tc["name"], "arguments": tc["arguments_json"]}}
                            for i, tc in enumerate(tool_calls)
                        ]}, "finish_reason": "tool_calls"}],
                    })
                else:
                    if text:
                        yield _sse({
                            "id": rid, "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                        })
                    yield _sse({
                        "id": rid, "object": "chat.completion.chunk",
                        "created": int(time.time()), "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    })
                _bump_usage(acc_id, prompt_tokens, completion_tokens)
                yield "data: [DONE]\n\n"
            return StreamingResponse(
                _gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # 非流式
        _bump_usage(acc_id, prompt_tokens, completion_tokens)
        if tool_calls:
            message = {"role": "assistant", "content": None, "tool_calls": _to_openai_tool_calls(tool_calls)}
            finish_reason = "tool_calls"
        else:
            message = {"role": "assistant", "content": text}
            if thoughts:
                message["reasoning_content"] = thoughts
            finish_reason = "stop"
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    except Exception as e:
        if isinstance(e, AuthError) and acc_id:
            _mark_expired(acc_id)
        return JSONResponse(
            {"error": {"message": _friendly_error(e), "type": "api_error", "code": 500}},
            status_code=500,
        )


async def _stream_chat(acc_id, rt, model_name, system_text, turns, last_user, body, fallback_prompt, think_mode=0):
    rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    done = 0
    sent = fallback_prompt
    try:
        async with rt.lock:
            if last_user:
                sess, prior, temporary, full_key = _prepare_session(rt, acc_id, model_name, system_text, turns, last_user, body)
                prompts = _build_turn_prompts(sess, prior, last_user, system_text)
                await _replay_turns(sess, prompts, temporary, think_mode)
                sent = "".join(prompts)
                async for chunk in sess.send_message_stream(prompts[-1], temporary=temporary, think_mode=think_mode):
                    delta = chunk.text_delta or ""
                    if delta:
                        done += len(delta)
                        yield _sse({
                            "id": rid, "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        })
                    if chunk.thoughts_delta:
                        yield _sse({
                            "id": rid, "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model_name,
                            "choices": [{"index": 0, "delta": {"reasoning_content": chunk.thoughts_delta}, "finish_reason": None}],
                        })
                _persist_session_meta(full_key, sess)
            else:
                temporary = bool(body.get("temporary", load_config().get("default_temporary", False)))
                async for chunk in rt.client.generate_content_stream(fallback_prompt, model=model_name, temporary=temporary, think_mode=think_mode):
                    delta = chunk.text_delta or ""
                    if delta:
                        done += len(delta)
                        yield _sse({
                            "id": rid, "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        })
                    if chunk.thoughts_delta:
                        yield _sse({
                            "id": rid, "object": "chat.completion.chunk",
                            "created": int(time.time()), "model": model_name,
                            "choices": [{"index": 0, "delta": {"reasoning_content": chunk.thoughts_delta}, "finish_reason": None}],
                        })
        yield _sse({
            "id": rid, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        })
        _bump_usage(acc_id, _est_tokens(sent), _est_tokens("x" * done))
    except Exception as e:
        if isinstance(e, AuthError) and acc_id:
            _mark_expired(acc_id)
        yield _sse({
            "id": rid, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_name,
            "choices": [{"index": 0, "delta": {"content": f"\n[错误] {_friendly_error(e)}"}, "finish_reason": "stop"}],
        })
    yield "data: [DONE]\n\n"


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _build_prompt(messages: list) -> str:
    parts = []
    for m in messages or []:
        role = m.get("role", "user")
        content = _content_to_text(m.get("content"))
        if not content:
            continue
        if role == "system":
            parts.append(f"[系统指令]\n{content}")
        elif role == "assistant":
            parts.append(f"[助手]\n{content}")
        else:
            parts.append(content)
    return "\n\n".join(parts)


def _messages_have_content(messages: list) -> bool:
    """判断 messages 里是否存在任何可发送的非空文本。"""
    return any(_content_to_text(m.get("content")) for m in messages or [])


def _content_to_text(content) -> str:
    """把 OpenAI / Anthropic 的 content（字符串、多模态数组、或单个文本块）提取为纯文本。"""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = [
            c.get("text", "")
            for c in content
            if isinstance(c, dict) and c.get("type") == "text"
        ]
        return "\n".join(t for t in texts if t).strip()
    if isinstance(content, dict) and content.get("type") == "text":
        return str(content.get("text") or "").strip()
    return str(content or "").strip()


def _parse_messages(messages: list):
    """把 messages 解析成 (system_text, turns, last_user_text)。
    turns 是 [(role, text)]，只保留 user/assistant。"""
    system_parts = []
    turns = []
    for m in messages or []:
        role = (m.get("role") or "").lower()
        text = _content_to_text(m.get("content"))
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        elif role in ("user", "assistant"):
            turns.append((role, text))
    last_user = None
    for role, text in reversed(turns):
        if role == "user":
            last_user = text
            break
    return "\n\n".join(system_parts), turns, last_user


def _conv_key(model_name: str, system_text: str, turns: list, body: dict) -> str:
    """为一条对话计算稳定键（跨请求、跨重启一致）。
    优先级：session_id/chat_id > user 字段 > 首个用户消息指纹。"""
    sid = (body.get("session_id") or body.get("chat_id") or "").strip()
    if sid:
        return f"sid:{sid}"
    user = (body.get("user") or "").strip()
    if user:
        return f"user:{user}"
    first_user = next((t for r, t in turns if r == "user"), "")
    seed = f"{model_name}\x00{system_text}\x00{first_user}"
    return "fp:" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def _prepare_session(rt, acc_id, model_name, system_text, turns, last_user, body):
    """在 rt.lock 内调用：解析/恢复 ChatSession。
    返回 (session, prior_user_msgs, temporary, full_key)。
    prior_user_msgs = 需要重放的历史用户消息（仅当会话元数据丢失时非空）。"""
    temporary = bool(body.get("temporary", load_config().get("default_temporary", False)))
    key = _conv_key(model_name, system_text, turns, body)
    full_key = f"{acc_id}::{key}"
    sess = SESSIONS.get(full_key)
    if sess is None:
        sess = rt.client.start_chat(model=model_name)
        persisted = _load_sessions().get(full_key)
        if persisted and persisted.get("cid"):
            # 跨重启续接：用上次记住的 metadata 恢复服务端会话
            sess.metadata = [persisted.get("cid"), persisted.get("rid"), persisted.get("rcid")]
        SESSIONS[full_key] = sess
    else:
        sess.geminiclient = rt.client  # 账号 client 若被重新初始化，刷新引用
    prior = []
    if not sess.cid:
        # 元数据缺失（全新会话或记录丢失）：重放本轮之前的历史用户消息以重建上下文
        user_msgs = [t for r, t in turns if r == "user"]
        prior = user_msgs[:-1]
    return sess, prior, temporary, full_key


def _build_turn_prompts(sess: ChatSession, prior: list, last_user: str, system_text: str) -> list:
    """返回需要按顺序发送的 prompt 列表；最后一个为正式返回，其余为重放。"""
    if prior:
        prompts = list(prior)
        if system_text:
            prompts[0] = system_text + "\n\n" + prompts[0]
        prompts.append(last_user)
        return prompts
    if not sess.cid and system_text:
        # 全新会话首轮：系统指令并入第一条消息
        return [system_text + "\n\n" + last_user]
    return [last_user]


async def _replay_turns(sess: ChatSession, prompts: list, temporary: bool, think_mode: int = 0):
    """非流式重放 prompts 中除最后一条外的所有消息，用于重建上下文。"""
    for p in prompts[:-1]:
        try:
            await sess.send_message(p, temporary=temporary, think_mode=think_mode)
        except Exception:
            break  # 重放失败不致命：丢弃历史，继续本轮


def _persist_session_meta(full_key: str, sess: ChatSession):
    if not sess.cid:
        return
    data = _load_sessions()
    data[full_key] = {
        "cid": sess.cid,
        "rid": sess.rid,
        "rcid": sess.rcid,
        "updated": int(time.time()),
    }
    _save_sessions(data)


def _drop_account_sessions(acc_id: str):
    """删除某账号的所有会话（内存 + 持久化）。"""
    prefix = f"{acc_id}::"
    for k in [k for k in SESSIONS if k.startswith(prefix)]:
        SESSIONS.pop(k, None)
    data = _load_sessions()
    for k in [k for k in data if k.startswith(prefix)]:
        data.pop(k, None)
    _save_sessions(data)


# --------------------------------------------------------------------------
# 工具调用（function calling）
# Gemini 网页协议不原生支持 function calling，这里用「提示词注入 + JSON 解析」
# 实现：模型输出 {"name":...,"arguments":{...}} 时识别为工具调用。
#   - 内置工具（web_search / fetch_web_page）：服务端执行后回填，自动多轮。
#   - 通用工具：回传给客户端执行（OpenAI tool_calls 格式），客户端把结果以
#     role="tool" 消息发回来，再继续生成。
# --------------------------------------------------------------------------
BUILTIN_TOOLS = {"web_search", "fetch_web_page"}
MAX_TOOL_ITERATIONS = 5
MAX_TOOL_RETRIES = 2  # tool_choice=required 时，模型未调用工具的重试次数


def _extract_tools(body: dict) -> list:
    """从请求体提取 OpenAI 格式的 tools 列表。"""
    out = []
    for t in body.get("tools") or []:
        if isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
    return out


def _tool_names(tools: list) -> set:
    names = set()
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict) and fn.get("name"):
            names.add(fn["name"])
    return names


def _normalize_tool_choice(tool_choice, tools: list):
    """解析 OpenAI tool_choice，返回 (effective_tools, mode, forced_name)。
    mode ∈ {"none", "auto", "required"}；
    指定具体函数时只保留该函数并强制调用（mode=required + forced_name）。"""
    if not tools:
        return [], "none", None
    tc = tool_choice
    if tc is None:
        return tools, "auto", None
    if isinstance(tc, str):
        if tc == "none":
            return [], "none", None
        if tc == "required":
            return tools, "required", None
        return tools, "auto", None
    if isinstance(tc, dict):
        fn = tc.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if name:
            filtered = [t for t in tools if (t.get("function", t) or {}).get("name") == name]
            if filtered:
                return filtered, "required", name
    return tools, "auto", None


def _tool_prompt(tools: list, mode: str = "auto", forced_name: str | None = None) -> str:
    """把工具定义注入为系统指令。mode: auto / required；forced_name 强制指定函数。"""
    desc = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        params = fn.get("parameters") or {}
        try:
            params_s = json.dumps(params, ensure_ascii=False)
        except Exception:
            params_s = "{}"
        desc.append(f"- {fn['name']}: {fn.get('description', '')}\n  参数 JSON Schema: {params_s}")
    if not desc:
        return ""
    if mode == "required" and forced_name:
        return (
            f"你必须调用函数「{forced_name}」。只输出一个 JSON 对象，不要输出任何解释或其他文字：\n"
            f'{{"name": "{forced_name}", "arguments": {{...}}}}\n\n'
            "函数定义：\n" + "\n".join(desc)
        )
    if mode == "required":
        return (
            "你必须调用以下工具之一。只输出一个 JSON 对象，不要输出任何解释或其他文字：\n"
            '{"name": "工具名", "arguments": {...}}\n\n'
            "可用工具：\n" + "\n".join(desc)
        )
    return (
        "你可以调用以下工具。需要调用工具时，只输出一个 JSON 对象，不要输出任何解释或其他文字：\n"
        '{"name": "工具名", "arguments": {...}}\n\n'
        "可用工具：\n" + "\n".join(desc)
    )


def _parse_tool_call(text: str, tools: list | None):
    """从模型输出解析工具调用，返回 {id,name,arguments,arguments_json} 或 None。"""
    text = (text or "").strip()
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = m.group(1) if m else text
    obj = None
    try:
        obj = json.loads(candidate)
    except Exception:
        m2 = re.search(r"\{.*\}", candidate, re.S)
        if m2:
            try:
                obj = json.loads(m2.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function")
    name = obj.get("name") or obj.get("tool") or (fn.get("name") if isinstance(fn, dict) else None)
    if "arguments" in obj:
        args = obj["arguments"]
    else:
        args = obj.get("parameters") or obj.get("args")
    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}
    if not name:
        return None
    names = _tool_names(tools) if tools is not None else None
    if names is not None and name not in names:
        return None
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "name": name,
        "arguments": args,
        "arguments_json": json.dumps(args, ensure_ascii=False),
    }


def _to_openai_tool_calls(tcs: list) -> list:
    return [
        {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments_json"]}}
        for tc in tcs
    ]


async def _web_search(query: str, max_results: int = 5) -> str:
    """DuckDuckGo HTML 网页搜索（无需 key）。"""
    if not query:
        return "缺少 query 参数"
    try:
        from curl_cffi import requests as creq
        resp = await asyncio.to_thread(
            creq.get,
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=15,
            impersonate="chrome",
        )
        page = resp.text
    except Exception as e:
        return f"搜索失败：{e}"
    titles = re.findall(r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]*)"[^>]*>(.*?)</a>', page, re.S)
    snippets = re.findall(r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', page, re.S)
    results = []
    for i, (href, raw_title) in enumerate(titles[:max_results]):
        title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        if not title:
            continue
        url = href
        if "uddg=" in href:
            url = urllib.parse.unquote(href.split("uddg=", 1)[1].split("&", 1)[0])
        url = html.unescape(url)
        snippet = ""
        if i < len(snippets):
            snippet = html.unescape(re.sub(r"<[^>]+>", "", snippets[i])).strip()
        line = f"- {title}\n  {url}"
        if snippet:
            line += f"\n  {snippet}"
        results.append(line)
    if not results:
        return "未找到相关结果"
    return "\n".join(results[:max_results])


async def _fetch_web_page(url: str) -> str:
    if not url or not url.startswith(("http://", "https://")):
        return "无效 URL"
    try:
        from curl_cffi import requests as creq
        resp = await asyncio.to_thread(creq.get, url, timeout=15, impersonate="chrome")
        text = resp.text
    except Exception as e:
        return f"抓取失败：{e}"
    text = re.sub(r"<script.*?</script>", "", text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:6000]


async def _run_builtin_tool(name: str, args: dict) -> str:
    if name == "web_search":
        return await _web_search(str(args.get("query") or args.get("q") or ""))
    if name == "fetch_web_page":
        return await _fetch_web_page(str(args.get("url") or args.get("link") or ""))
    return f"未知工具：{name}"


def _build_full_prompt_with_tools(messages: list, tools: list, mode: str = "auto", forced_name: str | None = None) -> str:
    """把 messages（含 tool / tool_calls 角色）+ 工具说明拼成完整提示词。"""
    parts = []
    tp = _tool_prompt(tools, mode, forced_name)
    if tp:
        parts.append(tp)
    for m in messages or []:
        role = (m.get("role") or "").lower()
        content = _content_to_text(m.get("content"))
        if role == "system":
            if content:
                parts.append(content)
        elif role == "user":
            if content:
                parts.append(content)
        elif role == "assistant":
            tcs = m.get("tool_calls")
            if tcs:
                for tc in tcs:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    parts.append(f"[工具调用] {fn.get('name', '')} {fn.get('arguments', '')}")
            elif content:
                parts.append(content)
        elif role == "tool":
            parts.append(f"[工具结果] {m.get('name') or m.get('tool_call_id') or ''}: {content}")
    return "\n\n".join(p for p in parts if p)


async def _run_tool_loop(rt, model_name, messages, tools, temporary, mode="auto", forced_name=None, think_mode=0):
    """内置工具服务端循环；通用工具回传客户端。返回 {text, thoughts, tool_calls}。
    mode=required 时若模型没调用工具，会追加提醒重试最多 MAX_TOOL_RETRIES 次。"""
    prompt = _build_full_prompt_with_tools(messages, tools, mode, forced_name)
    resp = await rt.client.generate_content(prompt, model=model_name, temporary=temporary, think_mode=think_mode)
    iterations = 0
    retries = 0
    while iterations < MAX_TOOL_ITERATIONS:
        tc = _parse_tool_call(resp.text, tools)
        if not tc:
            if mode == "required" and retries < MAX_TOOL_RETRIES:
                retries += 1
                iterations += 1
                prompt = prompt + "\n\n[系统] 你刚才没有调用工具。请务必只输出一个工具调用的 JSON 对象。"
                resp = await rt.client.generate_content(prompt, model=model_name, temporary=temporary, think_mode=think_mode)
                continue
            break
        retries = 0
        if tc["name"] in BUILTIN_TOOLS:
            iterations += 1
            result = await _run_builtin_tool(tc["name"], tc["arguments"])
            prompt = prompt + "\n\n[工具结果] " + tc["name"] + ": " + result
            resp = await rt.client.generate_content(prompt, model=model_name, temporary=temporary, think_mode=think_mode)
            continue
        return {"text": "", "thoughts": resp.thoughts or "", "tool_calls": [tc]}
    return {"text": resp.text or "", "thoughts": resp.thoughts or "", "tool_calls": None}


async def _generate_once(rt, acc_id, model_name, messages, tools, temporary, tool_choice=None, think_mode=0, conv_body=None):
    """统一非流式生成。返回 {text, thoughts, tool_calls, prompt_tokens_est}。
    tool_choice 支持 none/auto/required 及指定函数；think_mode 为思考等级；
    conv_body 传原始请求体，用于解析 session_id/chat_id/user 会话键。"""
    effective_tools, mode, forced_name = _normalize_tool_choice(tool_choice, tools)
    if effective_tools:
        out = await _run_tool_loop(rt, model_name, messages, effective_tools, temporary, mode, forced_name, think_mode)
        return {**out, "prompt_tokens_est": _est_tokens(_build_full_prompt_with_tools(messages, effective_tools, mode, forced_name))}
    system_text, turns, last_user = _parse_messages(messages)
    fallback = _build_prompt(messages)
    if not last_user:
        resp = await rt.client.generate_content(fallback, model=model_name, temporary=temporary, think_mode=think_mode)
        return {"text": resp.text or "", "thoughts": resp.thoughts or "", "tool_calls": None, "prompt_tokens_est": _est_tokens(fallback)}
    sess, prior, _, full_key = _prepare_session(rt, acc_id, model_name, system_text, turns, last_user, conv_body or {"temporary": temporary})
    prompts = _build_turn_prompts(sess, prior, last_user, system_text)
    await _replay_turns(sess, prompts, temporary, think_mode)
    resp = await sess.send_message(prompts[-1], temporary=temporary, think_mode=think_mode)
    _persist_session_meta(full_key, sess)
    return {"text": resp.text or "", "thoughts": resp.thoughts or "", "tool_calls": None, "prompt_tokens_est": _est_tokens(fallback)}


@app.get("/v1/models")
@app.post("/v1/models")
async def list_models(request: Request):
    cfg = load_config()
    acc, rt = await _pick_runtime(cfg)
    if not rt.ready:
        return {"object": "list", "data": []}
    return {"object": "list", "data": rt.models}


# --------------------------------------------------------------------------
# Anthropic Messages 兼容端点（Claude Code 等）
# --------------------------------------------------------------------------
@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    cfg = load_config()
    body = await _read_json(request)
    model_name, think_mode = _resolve_thinking(body.get("model") or cfg.get("default_model", "gemini-3-flash"), body, cfg)
    stream = bool(body.get("stream", False))
    system = body.get("system", "")
    if isinstance(system, list):
        system = "\n".join(_content_to_text(b) for b in system)
    messages = body.get("messages", [])

    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(messages)
    if not _messages_have_content(msgs):
        return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": "请求内容为空：messages 没有可发送的文本"}}, status_code=400)
    system_text, turns, last_user = _parse_messages(msgs)
    fallback_prompt = _build_prompt(msgs)

    acc, rt = await _pick_runtime(cfg)
    if not rt.ready:
        return JSONResponse({"type": "error", "error": {"type": "auth_error", "message": rt.error}}, status_code=401)
    acc_id = acc["id"] if acc else None

    if stream:
        return StreamingResponse(
            _stream_anthropic(acc_id, rt, model_name, system_text, turns, last_user, body, fallback_prompt, think_mode),
            media_type="text/event-stream",
        )

    try:
        async with rt.lock:
            if last_user:
                sess, prior, temporary, full_key = _prepare_session(rt, acc_id, model_name, system_text, turns, last_user, body)
                prompts = _build_turn_prompts(sess, prior, last_user, system_text)
                await _replay_turns(sess, prompts, temporary, think_mode)
                resp = await sess.send_message(prompts[-1], temporary=temporary, think_mode=think_mode)
                _persist_session_meta(full_key, sess)
            else:
                temporary = bool(body.get("temporary", cfg.get("default_temporary", False)))
                resp = await rt.client.generate_content(fallback_prompt, model=model_name, temporary=temporary, think_mode=think_mode)
        text = resp.text or ""
        _bump_usage(acc_id, _est_tokens(fallback_prompt), _est_tokens(text))
        return {
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": _est_tokens(fallback_prompt), "output_tokens": _est_tokens(text)},
        }
    except Exception as e:
        if isinstance(e, AuthError) and acc_id:
            _mark_expired(acc_id)
        return JSONResponse({"type": "error", "error": {"type": "api_error", "message": _friendly_error(e)}}, status_code=500)


async def _stream_anthropic(acc_id, rt, model_name, system_text, turns, last_user, body, fallback_prompt, think_mode=0):
    mid = f"msg_{uuid.uuid4().hex[:24]}"
    done = 0
    sent = fallback_prompt
    yield _sse({"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant", "model": model_name, "content": []}})
    yield _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
    try:
        async with rt.lock:
            if last_user:
                sess, prior, temporary, full_key = _prepare_session(rt, acc_id, model_name, system_text, turns, last_user, body)
                prompts = _build_turn_prompts(sess, prior, last_user, system_text)
                await _replay_turns(sess, prompts, temporary, think_mode)
                sent = "".join(prompts)
                async for chunk in sess.send_message_stream(prompts[-1], temporary=temporary, think_mode=think_mode):
                    if chunk.text_delta:
                        done += len(chunk.text_delta)
                        yield _sse({
                            "type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": chunk.text_delta},
                        })
                _persist_session_meta(full_key, sess)
            else:
                temporary = bool(body.get("temporary", load_config().get("default_temporary", False)))
                async for chunk in rt.client.generate_content_stream(fallback_prompt, model=model_name, temporary=temporary, think_mode=think_mode):
                    if chunk.text_delta:
                        done += len(chunk.text_delta)
                        yield _sse({
                            "type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": chunk.text_delta},
                        })
        yield _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": _est_tokens("x" * done)}})
        yield _sse({"type": "message_stop"})
        _bump_usage(acc_id, _est_tokens(sent), _est_tokens("x" * done))
    except Exception as e:
        if isinstance(e, AuthError) and acc_id:
            _mark_expired(acc_id)
        yield _sse({"type": "error", "error": {"type": "api_error", "message": _friendly_error(e)}})


# --------------------------------------------------------------------------
# OpenAI Responses API（/v1/responses）
# --------------------------------------------------------------------------
def _responses_input_to_messages(body: dict) -> list:
    """把 Responses API 的 input（字符串或条目列表）转成内部 messages 格式。"""
    inp = body.get("input", [])
    if isinstance(inp, str):
        messages = [{"role": "user", "content": inp}]
    else:
        messages = []
        for item in inp or []:
            if not isinstance(item, dict):
                continue
            t = item.get("type")
            if t == "message":
                role = item.get("role", "user")
                content = item.get("content", "")
                if isinstance(content, list):
                    text = "\n".join(
                        c.get("text", "")
                        for c in content
                        if isinstance(c, dict) and c.get("type") in ("input_text", "output_text", "text")
                    )
                    content = text
                messages.append({"role": role, "content": content})
            elif t == "function_call":
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.get("call_id", ""),
                        "type": "function",
                        "function": {"name": item.get("name", ""), "arguments": item.get("arguments", "{}")},
                    }],
                })
            elif t == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item.get("call_id", ""), "content": item.get("output", "")})
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages = [{"role": "system", "content": instructions}] + messages
    return messages


def _responses_tools(body: dict) -> list:
    """把 Responses API 的 tools 转成内部 OpenAI 格式。"""
    out = []
    for t in body.get("tools") or []:
        if isinstance(t, dict) and t.get("type") == "function":
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name"),
                    "description": t.get("description"),
                    "parameters": t.get("parameters", {}),
                },
            })
    return out


def _responses_error(message: str, err_type: str = "server_error") -> dict:
    return {"error": {"message": message, "type": err_type}}


def _build_response_object(model_name: str, text: str, tool_calls, body: dict, result: dict) -> dict:
    created = int(time.time())
    rid = f"resp_{uuid.uuid4().hex[:24]}"
    output = []
    if tool_calls:
        for tc in tool_calls:
            output.append({
                "id": f"fc_{uuid.uuid4().hex[:24]}",
                "type": "function_call",
                "call_id": tc["id"],
                "name": tc["name"],
                "arguments": tc["arguments_json"],
                "status": "completed",
            })
    else:
        output.append({
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    in_tokens = result.get("prompt_tokens_est", 0)
    out_tokens = _est_tokens(text)
    reasoning = None
    if isinstance(body.get("reasoning"), dict) and body["reasoning"].get("effort"):
        reasoning = {"effort": body["reasoning"]["effort"]}
    return {
        "id": rid,
        "object": "response",
        "created_at": created,
        "completed_at": created,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": body.get("instructions"),
        "max_output_tokens": body.get("max_output_tokens"),
        "model": model_name,
        "output": output,
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": reasoning,
        "store": bool(body.get("store", True)),
        "temperature": body.get("temperature"),
        "text": {"format": {"type": "text"}},
        "tool_choice": body.get("tool_choice", "auto"),
        "tools": body.get("tools", []),
        "top_p": body.get("top_p"),
        "truncation": body.get("truncation", "disabled"),
        "usage": {
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "total_tokens": in_tokens + out_tokens,
        },
        "user": body.get("user"),
        "metadata": body.get("metadata", {}),
    }


async def _responses_stream(acc_id, rt, model_name, messages, tools, temporary, body, think_mode=0):
    try:
        async with rt.lock:
            result = await _generate_once(rt, acc_id, model_name, messages, tools, temporary, body.get("tool_choice", "auto"), think_mode, body)
    except Exception as e:
        if isinstance(e, AuthError) and acc_id:
            _mark_expired(acc_id)
        yield _sse({"type": "error", "error": {"type": "api_error", "message": _friendly_error(e)}})
        return
    text = result["text"]
    tool_calls = result["tool_calls"]
    _bump_usage(acc_id, result["prompt_tokens_est"], _est_tokens(text))
    payload = _build_response_object(model_name, text, tool_calls, body, result)
    seq = 0

    def ev(p):
        nonlocal seq
        seq += 1
        p["sequence_number"] = seq
        return _sse(p)

    in_progress = {**payload, "status": "in_progress", "completed_at": None, "usage": None}
    yield ev({"type": "response.created", "response": in_progress})
    yield ev({"type": "response.in_progress", "response": in_progress})
    for i, item in enumerate(payload["output"]):
        yield ev({"type": "response.output_item.added", "output_index": i, "item": item})
        if item["type"] == "function_call":
            yield ev({"type": "response.function_call_arguments.delta", "item_id": item["id"], "output_index": i, "delta": item["arguments"]})
            yield ev({"type": "response.function_call_arguments.done", "item_id": item["id"], "output_index": i, "arguments": item["arguments"]})
        else:
            for ci, part in enumerate(item.get("content", [])):
                yield ev({"type": "response.content_part.added", "item_id": item["id"], "output_index": i, "content_index": ci, "part": part})
                t = part.get("text", "") or ""
                if t:
                    yield ev({"type": "response.output_text.delta", "item_id": item["id"], "output_index": i, "content_index": ci, "delta": t})
                    yield ev({"type": "response.output_text.done", "item_id": item["id"], "output_index": i, "content_index": ci, "text": t})
                yield ev({"type": "response.content_part.done", "item_id": item["id"], "output_index": i, "content_index": ci, "part": part})
        yield ev({"type": "response.output_item.done", "output_index": i, "item": item})
    yield ev({"type": "response.completed", "response": payload})
    yield "data: [DONE]\n\n"


@app.post("/v1/responses")
async def responses(request: Request):
    cfg = load_config()
    body = await _read_json(request)
    model_name, think_mode = _resolve_thinking(body.get("model") or cfg.get("default_model", "gemini-3-flash"), body, cfg)
    stream = bool(body.get("stream", False))
    messages = _responses_input_to_messages(body)
    tools = _responses_tools(body)
    tool_choice = body.get("tool_choice", "auto")
    if not _messages_have_content(messages):
        return JSONResponse(_responses_error("请求内容为空：input 没有可发送的文本", "invalid_request_error"), status_code=400)

    acc, rt = await _pick_runtime(cfg)
    if not rt.ready:
        return JSONResponse(_responses_error(rt.error, "auth_error"), status_code=401)
    acc_id = acc["id"] if acc else None
    temporary = bool(body.get("temporary", cfg.get("default_temporary", False)))

    if stream:
        return StreamingResponse(
            _responses_stream(acc_id, rt, model_name, messages, tools, temporary, body, think_mode),
            media_type="text/event-stream",
        )

    try:
        async with rt.lock:
            result = await _generate_once(rt, acc_id, model_name, messages, tools, temporary, tool_choice, think_mode, body)
        _bump_usage(acc_id, result["prompt_tokens_est"], _est_tokens(result["text"]))
        return _build_response_object(model_name, result["text"], result["tool_calls"], body, result)
    except Exception as e:
        if isinstance(e, AuthError) and acc_id:
            _mark_expired(acc_id)
        return JSONResponse(_responses_error(_friendly_error(e)), status_code=500)


# --------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------
def _read_browser_cookies():
    """
    从本机已安装的浏览器里读取 gemini.google.com 的登录 Cookie。
    返回 (结果, 详情)：结果 = {"secure_1psid", "secure_1psidts", "browser"} 或 None。
    说明：Chrome 127+ 用 App-Bound Encryption，browser-cookie3 无法解密，
    会抛出 PermissionError（shadowcopy 的 RequiresAdminError），在此降级提示。
    """
    try:
        import browser_cookie3 as bc3
    except ImportError:
        raise RuntimeError("未安装 browser-cookie3，请运行: pip install browser-cookie3")

    browsers = [
        ("firefox", bc3.firefox),   # 优先：走 DPAPI，无 App-Bound 加密，一键接入最稳
        ("edge", bc3.edge),
        ("chrome", bc3.chrome),
        ("chromium", bc3.chromium),
        ("brave", bc3.brave),
        ("opera", bc3.opera),
        ("librewolf", bc3.librewolf),
    ]
    details = []
    result = None
    for name, fn in browsers:
        try:
            jar = fn(domain_name="google.com")
            psid = psidts = None
            for c in jar:
                if c.name == "__Secure-1PSID":
                    psid = c.value
                elif c.name == "__Secure-1PSIDTS":
                    psidts = c.value
            if psid:
                details.append({"browser": name, "status": "ok", "message": "已找到登录 Cookie"})
                if result is None:
                    result = {"secure_1psid": psid, "secure_1psidts": psidts or "", "browser": name}
            else:
                details.append({"browser": name, "status": "empty", "message": "未登录 gemini.google.com"})
        except PermissionError:
            details.append({
                "browser": name, "status": "ab",
                "message": "Chrome/Edge 127+ 的 App-Bound 加密无法自动读取，请改用 Firefox 登录后一键读取，或手动复制",
            })
        except bc3.BrowserCookieError:
            details.append({"browser": name, "status": "notfound", "message": "未安装此浏览器"})
        except Exception as e:
            details.append({"browser": name, "status": "error", "message": type(e).__name__})
    return result, details


def _browser_scan_error(details: list) -> str:
    """根据逐浏览器扫描结果，给出可操作的失败提示。"""
    ff = next((d for d in details if d["browser"] == "firefox"), None)
    if ff and ff["status"] == "notfound":
        return "未检测到 Firefox：请先安装 Firefox，用它登录 gemini.google.com，再点一键接入。"
    if ff and ff["status"] == "empty":
        return "Firefox 已安装但未登录 gemini.google.com：请先在 Firefox 里登录，再点一键接入。"
    if any(d["status"] == "ab" for d in details):
        return "Chrome 的 Cookie 被 App-Bound 加密，一键接入读不到：请改用 Firefox 登录后重试，或手动复制。"
    return "未在本机浏览器找到 gemini.google.com 的登录 Cookie，请先在浏览器登录。"


def _detect_firefox() -> dict:
    """检测 Firefox 是否已安装。返回 {installed, path}。"""
    candidates = []
    if os.name == "nt":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            os.path.join(pf, "Mozilla Firefox", "firefox.exe"),
            os.path.join(pf86, "Mozilla Firefox", "firefox.exe"),
        ]
        if local:
            candidates.append(os.path.join(local, "Mozilla Firefox", "firefox.exe"))
    else:
        candidates = [
            "/Applications/Firefox.app/Contents/MacOS/firefox",
            "/Applications/Firefox.app",
            "/usr/bin/firefox",
            "/usr/local/bin/firefox",
            "/snap/bin/firefox",
            "/opt/firefox/firefox",
        ]
    for p in candidates:
        if os.path.exists(p):
            return {"installed": True, "path": p}
    return {"installed": False, "path": ""}


def _read_firefox_cookie() -> dict:
    """只读 Firefox 的 Gemini Cookie（轻量、供向导轮询用）。
    返回 {"status": "ok"|"empty"|"notfound"|"error", ...}。"""
    try:
        import browser_cookie3 as bc3
    except ImportError:
        return {"status": "error", "message": "未安装 browser-cookie3"}
    try:
        jar = bc3.firefox(domain_name="google.com")
    except bc3.BrowserCookieError:
        return {"status": "notfound", "message": "未找到 Firefox 配置目录"}
    except Exception as e:
        return {"status": "error", "message": type(e).__name__}
    psid = psidts = None
    for c in jar:
        if c.name == "__Secure-1PSID":
            psid = c.value
        elif c.name == "__Secure-1PSIDTS":
            psidts = c.value
    if psid:
        return {"status": "ok", "secure_1psid": psid, "secure_1psidts": psidts or ""}
    return {"status": "empty", "message": "未登录 gemini.google.com"}


async def _read_json(request: Request) -> dict:
    raw = await request.body()
    if not raw:
        return {}
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return json.loads(raw.decode(enc))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return {}


def _bump_usage(acc_id: str, prompt_tokens: int, completion_tokens: int):
    cfg = load_config()
    day = time.strftime("%Y-%m-%d")
    for a in cfg.get("accounts", []):
        if a.get("id") == acc_id:
            a["requests"] = int(a.get("requests", 0)) + 1
            a["prompt_tokens"] = int(a.get("prompt_tokens", 0)) + prompt_tokens
            a["completion_tokens"] = int(a.get("completion_tokens", 0)) + completion_tokens
            du = a.setdefault("daily_usage", {})
            d = du.setdefault(day, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0})
            d["requests"] = int(d.get("requests", 0)) + 1
            d["prompt_tokens"] = int(d.get("prompt_tokens", 0)) + prompt_tokens
            d["completion_tokens"] = int(d.get("completion_tokens", 0)) + completion_tokens
            break
    save_config(cfg)


# --------------------------------------------------------------------------
# 管理 API
# --------------------------------------------------------------------------
async def _do_add_account(psid: str, psidts: str, label: str, proxy: str):
    """验证并添加账号。返回 (ok, payload)，payload 含 id/models/duplicate/error 等。"""
    cfg = load_config()
    dup = next((a for a in cfg.get("accounts", []) if a.get("secure_1psid") == psid), None)
    if dup:
        return True, {"id": dup["id"], "models": None, "duplicate": True}
    acc = {
        "id": uuid.uuid4().hex[:12],
        "label": (label or "").strip() or "Google 账号",
        "secure_1psid": psid,
        "secure_1psidts": (psidts or "").strip(),
        "proxy": (proxy or "").strip(),
        "requests": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "daily_usage": {},
    }
    rt = await _init_account(acc)
    if not rt.ready:
        return False, {"error": rt.error}
    cfg = load_config()
    cfg["accounts"].append(acc)
    save_config(cfg)
    return True, {"id": acc["id"], "models": len(rt.models)}


@app.post("/api/add_account")
async def add_account(request: Request):
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    psid = (body.get("secure_1psid") or "").strip()
    if not psid:
        return {"ok": False, "error": "请填写 __Secure-1PSID"}
    ok, payload = await _do_add_account(
        psid,
        (body.get("secure_1psidts") or "").strip(),
        (body.get("label") or "").strip(),
        (body.get("proxy") or "").strip(),
    )
    return {"ok": ok, **payload}


@app.post("/api/oneclick_connect")
async def oneclick_connect(request: Request):
    """一键接入：读本机浏览器 Cookie → 验证 → 添加，一次请求完成。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    try:
        result, details = await asyncio.to_thread(_read_browser_cookies)
    except Exception as e:
        return {"ok": False, "error": str(e), "details": []}
    if not result:
        return {"ok": False, "error": _browser_scan_error(details), "details": details}
    ok, payload = await _do_add_account(
        result["secure_1psid"],
        result.get("secure_1psidts", ""),
        (body.get("label") or "").strip() or f"我的 {result['browser']} 账号",
        (body.get("proxy") or "").strip(),
    )
    return {"ok": ok, "browser": result["browser"], "details": details, **payload}


@app.get("/api/accounts")
async def list_accounts(request: Request):
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    cfg = load_config()
    out = []
    for acc in cfg.get("accounts", []):
        rt = _runtime_for(acc["id"])
        out.append({
            "id": acc["id"],
            "label": acc.get("label", ""),
            "psid_masked": mask(acc.get("secure_1psid", "")),
            "proxy": acc.get("proxy", ""),
            "requests": acc.get("requests", 0),
            "prompt_tokens": acc.get("prompt_tokens", 0),
            "completion_tokens": acc.get("completion_tokens", 0),
            "ready": rt.ready,
            "expired": rt.expired,
            "error": rt.error,
            "model_count": len(rt.models),
        })
    return {"ok": True, "accounts": out}


@app.post("/api/delete_account")
async def delete_account(request: Request):
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    acc_id = body.get("id", "")
    cfg = load_config()
    cfg["accounts"] = [a for a in cfg.get("accounts", []) if a.get("id") != acc_id]
    save_config(cfg)
    _drop_account_sessions(acc_id)
    rt = RUNTIME.pop(acc_id, None)
    if rt and rt.client:
        try:
            await rt.client.close()
        except Exception:
            pass
    return {"ok": True}


@app.post("/api/test_account")
async def test_account(request: Request):
    """真实调用一次网关，验证账号可用。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    acc_id = body.get("id", "")
    cfg = load_config()
    acc = next((a for a in cfg.get("accounts", []) if a.get("id") == acc_id), None)
    if not acc:
        return {"ok": False, "error": "账号不存在"}
    model_name = body.get("model") or cfg.get("default_model", "gemini-3-flash")
    rt = await _init_account(acc)
    if not rt.ready:
        return {"ok": False, "error": rt.error}
    t0 = time.time()
    try:
        async with rt.lock:
            resp = await rt.client.generate_content("你好，请只回复：Pong！", model=model_name, temporary=True)
        elapsed = int((time.time() - t0) * 1000)
        text = (resp.text or "").strip()
        return {"ok": True, "elapsed_ms": elapsed, "model": model_name, "reply": text[:500]}
    except Exception as e:
        elapsed = int((time.time() - t0) * 1000)
        return {"ok": False, "error": _friendly_error(e), "elapsed_ms": elapsed}


@app.post("/api/recheck_account")
async def api_recheck_account(request: Request):
    """立即重新探测某账号 Cookie 是否过期。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    acc_id = body.get("id", "")
    cfg = load_config()
    acc = next((a for a in cfg.get("accounts", []) if a.get("id") == acc_id), None)
    if not acc:
        return {"ok": False, "error": "账号不存在"}
    rt = await _init_account(acc)
    if not rt.ready:
        return {"ok": True, "ready": False, "expired": rt.expired, "error": rt.error}
    await _check_account_health(acc_id, rt)
    return {"ok": True, "ready": rt.ready, "expired": rt.expired, "error": rt.error}


@app.post("/api/refresh_cookie")
async def api_refresh_cookie(request: Request):
    """Cookie 过期后：从浏览器重读 Cookie 并就地更新该账号，重新验证。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    acc_id = body.get("id", "")
    cfg = load_config()
    acc = next((a for a in cfg.get("accounts", []) if a.get("id") == acc_id), None)
    if not acc:
        return {"ok": False, "error": "账号不存在"}
    try:
        result, details = await asyncio.to_thread(_read_browser_cookies)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    if not result:
        return {"ok": False, "error": _browser_scan_error(details)}
    # 就地更新 Cookie，丢弃旧运行时并强制重新初始化
    acc["secure_1psid"] = result["secure_1psid"]
    acc["secure_1psidts"] = result.get("secure_1psidts", "")
    old = RUNTIME.pop(acc_id, None)
    if old and old.client:
        try:
            await old.client.close()
        except Exception:
            pass
    save_config(cfg)
    rt = await _init_account(acc)
    if not rt.ready:
        return {"ok": False, "error": rt.error}
    return {"ok": True, "browser": result["browser"], "models": len(rt.models)}


@app.get("/api/models")
async def api_models(request: Request):
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    cfg = load_config()
    acc, rt = await _pick_runtime(cfg)
    if not rt.ready:
        return {"ok": False, "error": rt.error, "models": []}
    return {"ok": True, "models": rt.models}


@app.get("/api/browser_cookies")
async def api_browser_cookies(request: Request):
    """读取本机浏览器里的 Gemini Cookie（免手动复制）。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    try:
        result, details = await asyncio.to_thread(_read_browser_cookies)
    except Exception as e:
        return {"ok": False, "error": str(e), "details": []}
    if result:
        return {"ok": True, "cookies": result, "details": details}
    return {"ok": False, "error": _browser_scan_error(details), "details": details}


@app.get("/api/wizard_status")
async def api_wizard_status(request: Request):
    """首运行向导：检测 Firefox 安装/登录状态，返回分步引导数据。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    firefox = await asyncio.to_thread(_detect_firefox)
    cfg = load_config()
    if not firefox["installed"]:
        ff_status = "not_installed"
    else:
        ff_cookie = await asyncio.to_thread(_read_firefox_cookie)
        ff_status = ff_cookie.get("status", "unknown")

    if not firefox["installed"]:
        step = "install"
    elif ff_status == "ok":
        step = "connect"
    else:
        step = "login"

    return {
        "ok": True,
        "step": step,
        "firefox_installed": firefox["installed"],
        "firefox_path": firefox["path"],
        "firefox_status": ff_status,
        "has_accounts": len(cfg.get("accounts", [])) > 0,
        "download_url": "https://www.mozilla.org/firefox/new/",
        "login_url": "https://gemini.google.com",
    }


@app.post("/api/launch_firefox")
async def api_launch_firefox(request: Request):
    """在本机打开 Gemini 页面（默认 gemini.google.com）。
    优先启动 Firefox 应用；未安装则退回系统默认浏览器（跨平台兜底）。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    url = (body.get("url") or "https://gemini.google.com").strip()
    if not url.startswith(("http://", "https://")):
        return {"ok": False, "error": "URL 不合法"}
    firefox = await asyncio.to_thread(_detect_firefox)
    try:
        if firefox["installed"]:
            if sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "Firefox", url])
            else:
                subprocess.Popen([firefox["path"], url])
            return {"ok": True, "browser": "firefox", "path": firefox["path"]}
        # Firefox 未安装：用系统默认浏览器兜底
        if sys.platform == "darwin":
            subprocess.Popen(["open", url])
        elif os.name == "nt":
            os.startfile(url)
        else:
            subprocess.Popen(["xdg-open", url])
        return {"ok": True, "browser": "default"}
    except Exception as e:
        return {"ok": False, "error": f"启动失败：{e}"}


@app.post("/api/settings")
async def api_settings(request: Request):
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    cfg = load_config()
    if body.get("admin_password"):
        cfg["admin_password"] = str(body["admin_password"])
    if body.get("default_model"):
        cfg["default_model"] = str(body["default_model"])
    if "default_temporary" in body:
        cfg["default_temporary"] = bool(body["default_temporary"])
    if "default_thinking" in body:
        cfg["default_thinking"] = bool(body["default_thinking"])
    if body.get("default_thinking_level"):
        lvl = str(body["default_thinking_level"]).lower()
        if lvl in THINKING_LEVELS:
            cfg["default_thinking_level"] = lvl
    if body.get("cookie_refresh_interval"):
        try:
            cfg["cookie_refresh_interval"] = max(60, int(body["cookie_refresh_interval"]))
        except (TypeError, ValueError):
            pass
    save_config(cfg)
    return {"ok": True}


@app.get("/api/config")
async def api_config(request: Request):
    """返回非敏感配置，供面板初始化设置项。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    cfg = load_config()
    return {
        "ok": True,
        "default_model": cfg.get("default_model", "gemini-3-flash"),
        "default_temporary": cfg.get("default_temporary", False),
        "default_thinking": cfg.get("default_thinking", False),
        "default_thinking_level": cfg.get("default_thinking_level", "high"),
        "cookie_refresh_interval": cfg.get("cookie_refresh_interval", 600),
        "session_count": len(_load_sessions()),
    }


@app.get("/api/usage")
async def api_usage(request: Request):
    """按日期分组的 token 用量明细。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    cfg = load_config()
    rows = []
    for acc in cfg.get("accounts", []):
        du = acc.get("daily_usage", {}) or {}
        for day, d in sorted(du.items(), reverse=True):
            prompt_tokens = int(d.get("prompt_tokens", 0))
            completion_tokens = int(d.get("completion_tokens", 0))
            rows.append({
                "date": day,
                "account": acc.get("label", ""),
                "account_id": acc.get("id", ""),
                "requests": int(d.get("requests", 0)),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            })
    return {"ok": True, "rows": rows}


@app.get("/api/sessions")
async def api_sessions(request: Request):
    """列出已保持的会话（调试/清空用）。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    data = _load_sessions()
    items = []
    for k, v in data.items():
        acc_id, _, conv = k.partition("::")
        items.append({
            "key": k,
            "account_id": acc_id,
            "conv": conv,
            "cid": v.get("cid", ""),
            "updated": v.get("updated", 0),
        })
    items.sort(key=lambda x: x["updated"], reverse=True)
    return {"ok": True, "count": len(items), "sessions": items}


@app.post("/api/sessions/clear")
async def api_sessions_clear(request: Request):
    """清空会话保持（不传 account_id 则清全部）。"""
    if not _admin_authorized(request):
        return JSONResponse({"ok": False, "error": "未授权"}, status_code=401)
    body = await _read_json(request)
    acc_id = (body.get("account_id") or "").strip()
    if acc_id:
        _drop_account_sessions(acc_id)
    else:
        SESSIONS.clear()
        _save_sessions({})
    return {"ok": True}


# --------------------------------------------------------------------------
# 控制面板
# --------------------------------------------------------------------------
ADMIN_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemini 代理控制面板</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--border:#30363d;--fg:#e6edf3;--dim:#8b949e;--accent:#7ee787;--blue:#58a6ff;--red:#f85149;--amber:#d29922}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--fg);font-family:-apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;font-size:14px;line-height:1.6;padding-bottom:60px}
a{color:var(--blue);text-decoration:none}
.sticky{position:sticky;top:0;background:linear-gradient(180deg,#0d1117 60%,rgba(13,17,23,0));z-index:10;padding:18px 20px 6px}
.wrap{max-width:1080px;margin:0 auto;padding:0 20px}
h1{font-size:20px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1 span{color:var(--dim);font-size:12px;font-weight:normal}
.banner{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-top:10px}
.banner .base{font-family:ui-monospace,Consolas,monospace;background:#010409;border:1px solid var(--accent);padding:8px 14px;border-radius:8px;color:var(--accent);font-size:16px;font-weight:600;cursor:pointer;transition:box-shadow .15s}
.banner .base:hover{box-shadow:0 0 0 2px rgba(126,231,135,.4)}
.banner .lbl{color:var(--dim);font-size:11px;margin-bottom:3px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;margin-top:16px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px}
.card h2{font-size:15px;margin-bottom:12px;display:flex;align-items:center;justify-content:space-between}
.card h2 .small{font-size:12px;color:var(--dim);font-weight:normal}
label{display:block;color:var(--dim);font-size:12px;margin:10px 0 4px}
input,select{width:100%;background:#010409;border:1px solid var(--border);color:var(--fg);border-radius:6px;padding:8px 10px;font-size:14px}
input:focus{outline:none;border-color:var(--blue)}
button{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:8px 14px;cursor:pointer;font-size:13px}
button:hover{border-color:var(--blue)}
button.primary{background:#238636;border-color:#2ea043;color:#fff}
button.danger{color:var(--red)}
button.ghost{background:transparent}
.mono{font-family:ui-monospace,Consolas,monospace}
.hint{color:var(--dim);font-size:12px;margin-top:8px}
.msg{margin-top:8px;font-size:13px;min-height:18px}
.ok{color:var(--accent)}.err{color:var(--red)}.warn{color:var(--amber)}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--border)}
th{color:var(--dim);font-weight:normal}
.scroll{max-height:420px;overflow:auto}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11px;border:1px solid var(--border)}
.tag.free{color:var(--accent);border-color:var(--accent)}
.tag.paid{color:var(--amber);border-color:var(--amber)}
.tag.ok{color:var(--accent);border-color:var(--accent)}
.tag.err{color:var(--red);border-color:var(--red)}
.statrow{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px;text-align:center}
.stat b{font-size:20px;display:block}
.stat i{font-style:normal;color:var(--dim);font-size:12px}
.copy{cursor:pointer;color:var(--blue);text-decoration:underline dotted}
.copy:hover{color:var(--accent)}
#toast{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);background:#238636;color:#fff;padding:8px 18px;border-radius:20px;font-size:13px;opacity:0;transition:opacity .3s;pointer-events:none}
#toast.show{opacity:1}
.acc{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:10px 0;border-bottom:1px solid var(--border);flex-wrap:wrap}
.acc .meta{flex:1;min-width:200px}
.acc .btns{display:flex;gap:6px;flex-wrap:wrap}
.renew{flex-basis:100%;background:rgba(210,153,34,.1);border:1px solid var(--amber);color:var(--amber);border-radius:6px;padding:8px 10px;font-size:12px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:6px}
.renew button{font-size:12px;padding:4px 10px}
.qr{border:1px dashed var(--border);border-radius:6px;padding:10px;margin-top:12px}
.wizard{margin-top:16px;border-color:var(--accent)!important;background:linear-gradient(180deg,rgba(126,231,135,.06),rgba(22,27,34,0))}
.wsteps{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:12px;font-size:12px;color:var(--dim)}
.wsteps .arrow{color:var(--dim)}
.wstep{display:inline-flex;align-items:center;gap:6px;padding:2px 10px;border-radius:12px;border:1px solid var(--border)}
.wstep.done{color:var(--accent);border-color:var(--accent)}
.wstep.now{color:var(--amber);border-color:var(--amber);background:rgba(210,153,34,.08)}
pre{background:#010409;border:1px solid var(--border);border-radius:6px;padding:10px;overflow:auto;font-size:12px;white-space:pre-wrap}
</style>
</head>
<body>
<div class="sticky">
  <div class="wrap">
    <h1>✨ Gemini 代理控制面板 <span>Chrome 里的 Gemini 助手 → OpenAI 兼容 API</span></h1>
    <div class="banner">
      <div>
        <div class="lbl">API Base URL（点击复制）</div>
        <span class="base" id="apiBase" onclick="copyText(this.textContent)" title="点击复制"></span>
      </div>
      <div>
        <div class="lbl">控制面板（点击复制）</div>
        <span class="base" id="adminUrl" onclick="copyText(this.textContent)" title="点击复制"></span>
      </div>
      <span style="color:var(--dim)">Key 任意填（如 sk-gemini）</span>
    </div>
  </div>
</div>
<div class="wrap">
  <div class="card wizard" id="wizardCard" style="display:none">
    <h2>🚀 首次使用向导 <span class="small">三步把 Gemini 接进来</span></h2>
    <div id="wizardBody"></div>
  </div>

  <div class="statrow">
    <div class="stat"><b id="stAcc">0</b><i>账号</i></div>
    <div class="stat"><b id="stReq">0</b><i>请求</i></div>
    <div class="stat"><b id="stIn">0</b><i>输入 tokens*</i></div>
    <div class="stat"><b id="stOut">0</b><i>输出 tokens*</i></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>① 添加 Google 账号</h2>
      <label>备注名</label>
      <input id="label" placeholder="我的 Google 账号" autocomplete="off">
      <label>__Secure-1PSID</label>
      <input id="psid" placeholder="粘贴 Cookie 值" autocomplete="off">
      <label>__Secure-1PSIDTS <span style="color:var(--dim)">（可选，部分账号需要）</span></label>
      <input id="psidts" placeholder="粘贴 Cookie 值" autocomplete="off">
      <label>代理地址 <span style="color:var(--dim)">（可选，如 http://127.0.0.1:7890）</span></label>
      <input id="proxy" placeholder="留空则不使用代理" autocomplete="off">
      <div style="margin-top:14px">
        <button class="primary" onclick="oneclickConnect()" id="oneBtn">🔥 一键接入（读 Cookie + 验证）</button>
      </div>
      <div style="margin-top:8px">
        <button onclick="readBrowserCookies()" id="readBtn">🔍 读取并填入</button>
        <button onclick="addAccount()" id="addBtn" style="margin-left:6px">验证并添加</button>
      </div>
      <div class="msg" id="addMsg"></div>
      <div class="hint">首次添加会真实请求 Gemini 验证 Cookie（约几秒）。Cookie 缓存在本地 gemini_config.json，服务会自动刷新有效期。</div>
      <div class="qr">
        <b>⚡ 最快：Firefox 一键接入</b>
        <ol style="margin-left:18px;color:var(--dim);font-size:12px">
          <li>安装并用 <b>Firefox</b> 登录 <a href="https://gemini.google.com" target="_blank">gemini.google.com</a></li>
          <li>回来点上面的「🔥 一键接入」→ 自动读 Cookie、验证并添加</li>
        </ol>
        <div style="color:var(--dim);font-size:12px;margin-top:6px">Chrome/Edge 127+ 的 Cookie 被 App-Bound 加密，一键接入读不到，需走下面手动复制。</div>
        <b style="display:block;margin-top:10px">手动复制（万能）</b>
        <ol style="margin-left:18px;color:var(--dim);font-size:12px">
          <li>Chrome 登录 gemini.google.com → F12 → 顶部 <b>Network</b> → 刷新</li>
          <li>点任意请求 → 找 <b>Cookies</b> 栏里的 <span class="mono">__Secure-1PSID</span> / <span class="mono">__Secure-1PSIDTS</span></li>
          <li>粘贴到上面输入框，点「验证并添加」</li>
        </ol>
      </div>
    </div>

    <div class="card">
      <h2>② 账号列表</h2>
      <div id="accounts"><div class="hint">暂无账号，先在左侧添加</div></div>
    </div>

    <div class="card">
      <h2>③ 客户端配置</h2>
      <pre id="curlExample"></pre>
      <div class="hint">多轮对话为<b>真正的会话保持</b>：利用 ChatSession 元数据在 Gemini 服务端续接。支持流式（stream:true）、<b>工具调用</b>（内置 web_search / fetch_web_page 服务端自动执行，自定义函数回传客户端）、Claude Code 的 <span class="mono">/v1/messages</span>、OpenAI 的 <span class="mono">/v1/responses</span>。* token 为估算值。</div>
    </div>

    <div class="card">
      <h2>④ 可用模型 <button class="ghost" onclick="loadModels()">刷新</button></h2>
      <div class="scroll">
        <table><thead><tr><th>模型 ID</th><th>显示名</th><th>档位</th><th>上下文</th></tr></thead>
        <tbody id="modelRows"></tbody></table>
      </div>
      <div class="hint">点击模型 ID 一键复制。上下文为公开规格参考（Gemini 网页协议不返回该值）。</div>
    </div>

    <div class="card">
      <h2>⑤ 设置</h2>
      <label>默认模型</label>
      <input id="defaultModel" placeholder="gemini-3-flash">
      <label style="display:flex;align-items:center;gap:8px;margin-top:14px">
        <input id="defaultTemporary" type="checkbox" style="width:auto"> 无痕模式（不保持多轮会话、不留 Gemini 历史）
      </label>
      <label style="display:flex;align-items:center;gap:8px;margin-top:10px">
        <input id="defaultThinking" type="checkbox" style="width:auto"> 思考开关（自动把模型路由到 thinking 变体）
      </label>
      <label>思考等级（仅 thinking 模型生效）</label>
      <select id="defaultThinkingLevel">
        <option value="high">high · 深度思考（最深）</option>
        <option value="medium">medium · 中等</option>
        <option value="low">low · 浅度（最快）</option>
      </select>
      <div class="hint" style="margin-top:4px">仅 flash 系列有 thinking 变体（gemini-3-flash → gemini-3-flash-thinking）。等级映射网页协议 think_mode：high=0 / medium=2 / low=4。Gemini 3 网页协议不暴露原始思考链，故 reasoning_content 可能为空；开关的实际效果是模型先思考再作答。</div>
      <label>Cookie 自动续期间隔（秒，≥60）</label>
      <input id="cookieRefresh" type="number" min="60" step="60" placeholder="600">
      <label>新管理员密码</label>
      <input id="newPwd" type="password" placeholder="留空则不修改">
      <div style="margin-top:12px">
        <button onclick="saveSettings()">保存</button>
        <button class="danger" onclick="clearSessions()" style="margin-left:6px">清空会话</button>
      </div>
      <div class="msg" id="setMsg"></div>
      <div class="hint">「清空会话」会丢掉所有已记住的 Gemini 会话元数据，下次对话从头开始。</div>
    </div>

    <div class="card">
      <h2>⑥ 用量统计（按日期） <button class="ghost" onclick="loadUsage()">刷新</button></h2>
      <div class="scroll">
        <table><thead><tr><th>日期</th><th>账号</th><th>请求</th><th>输入*</th><th>输出*</th><th>合计*</th></tr></thead>
        <tbody id="usageRows"></tbody></table>
      </div>
      <div class="hint">* token 为估算值（Gemini 网页协议不返回 token 数）。按本机时区日期统计，重启不丢失。</div>
    </div>
  </div>
</div>
<div id="toast"></div>
<script>
function toast(t){const e=document.getElementById('toast');e.textContent=t;e.classList.add('show');setTimeout(()=>e.classList.remove('show'),1600)}
function copyText(t){navigator.clipboard.writeText(t).then(()=>toast('已复制')).catch(()=>toast('复制失败'))}
async function api(path, body){
  // 不显式带 Authorization：浏览器会对同源请求自动附带 Basic 认证（改密码后也无需改前端）
  const r = await fetch(path, {method: body?'POST':'GET', headers:{'Content-Type':'application/json'}, body: body?JSON.stringify(body):undefined});
  if(r.status===401){throw new Error('认证失败，请刷新页面重新登录');}
  return r.json();
}
function fmtTokens(n){n=Number(n||0);if(n>=1e6)return (n/1e6).toFixed(1)+'M';if(n>=1e3)return (n/1e3).toFixed(1)+'K';return String(n)}

async function addAccount(){
  const b=document.getElementById('addBtn');b.disabled=true;
  const m=document.getElementById('addMsg');
  m.innerHTML='<span class="warn">验证中…</span>';
  const r=await api('/api/add_account',{
    label:document.getElementById('label').value,
    secure_1psid:document.getElementById('psid').value.trim(),
    secure_1psidts:document.getElementById('psidts').value.trim(),
    proxy:document.getElementById('proxy').value.trim(),
  });
  b.disabled=false;
  if(r.ok){if(r.duplicate){m.innerHTML='<span class="warn">该 Cookie 已添加过（账号 #'+r.id+'）</span>';}else{m.innerHTML='<span class="ok">✓ 添加成功，发现 '+r.models+' 个模型</span>';document.getElementById('psid').value='';document.getElementById('psidts').value='';}loadAccounts();loadModels();}
  else{m.innerHTML='<span class="err">✗ '+escapeHtml(r.error)+'</span>';}
}

async function oneclickConnect(){
  const b=document.getElementById('oneBtn');b.disabled=true;
  const m=document.getElementById('addMsg');
  m.innerHTML='<span class="warn">正在读取浏览器并验证…（约几秒）</span>';
  let r;
  try{r=await api('/api/oneclick_connect',{
    label:document.getElementById('label').value.trim(),
    proxy:document.getElementById('proxy').value.trim(),
  });}catch(e){b.disabled=false;m.innerHTML='<span class="err">✗ '+escapeHtml(e.message)+'</span>';return}
  b.disabled=false;
  if(r.ok){
    if(r.duplicate){
      m.innerHTML='<span class="warn">该 Cookie 已添加过（账号 #'+r.id+'），无需重复</span>';
    }else{
      m.innerHTML='<span class="ok">✓ 已从 '+escapeHtml(r.browser)+' 一键接入，发现 '+r.models+' 个模型</span>';
    }
    loadAccounts();loadModels();
  }else{
    let html='<span class="err">✗ '+escapeHtml(r.error)+'</span>';
    if(r.details&&r.details.length){
      html+='<div style="margin-top:6px;font-size:12px;color:var(--dim)">'+r.details.map(d=>'· '+escapeHtml(d.browser)+'：'+escapeHtml(d.message)).join('<br>')+'</div>';
    }
    m.innerHTML=html;
  }
}

async function readBrowserCookies(){
  const b=document.getElementById('readBtn');b.disabled=true;
  const m=document.getElementById('addMsg');
  m.innerHTML='<span class="warn">正在读取本机浏览器…</span>';
  let r;
  try{r=await api('/api/browser_cookies');}catch(e){b.disabled=false;m.innerHTML='<span class="err">✗ '+escapeHtml(e.message)+'</span>';return}
  b.disabled=false;
  if(r.ok){
    document.getElementById('psid').value=r.cookies.secure_1psid;
    document.getElementById('psidts').value=r.cookies.secure_1psidts||'';
    if(!document.getElementById('label').value){document.getElementById('label').value='我的 '+r.cookies.browser+' 账号';}
    m.innerHTML='<span class="ok">✓ 已从 '+escapeHtml(r.cookies.browser)+' 读取，点「验证并添加」完成</span>';
  }else{
    let html='<span class="err">✗ '+escapeHtml(r.error)+'</span>';
    if(r.details&&r.details.length){
      html+='<div style="margin-top:6px;font-size:12px;color:var(--dim)">'+r.details.map(d=>'· '+escapeHtml(d.browser)+'：'+escapeHtml(d.message)).join('<br>')+'</div>';
    }
    m.innerHTML=html;
  }
}

async function loadAccounts(){
  loadWizard();
  const r=await api('/api/accounts');
  const box=document.getElementById('accounts');
  if(!r.accounts||!r.accounts.length){box.innerHTML='<div class="hint">暂无账号，先在左侧添加</div>';return}
  let html='';let req=0,p=0,c=0;
  for(const a of r.accounts){
    req+=a.requests;p+=a.prompt_tokens;c+=a.completion_tokens;
    const st=a.ready?'<span class="tag ok">就绪</span>':('<span class="tag err">'+escapeHtml(a.error||'未就绪')+'</span>');
    const renew=a.expired?'<div class="renew">⚠️ Cookie 已过期，请重新登录'
      +'<button onclick="launchFirefox()">打开 Gemini 登录</button>'
      +'<button class="primary" onclick="refreshCookie(\''+a.id+'\')">重新读取 Cookie</button>'
      +'<button class="ghost" onclick="recheckAccount(\''+a.id+'\')">重新验证</button>'
      +'</div>':'';
    html+='<div class="acc"><div class="meta"><b>'+escapeHtml(a.label)+'</b> <span class="mono" style="color:var(--dim)">'+a.psid_masked+'</span><br>'
      +'<span style="color:var(--dim)">'+a.requests+' 请求 · '+fmtTokens(a.prompt_tokens)+' / '+fmtTokens(a.completion_tokens)+' tokens · '+a.model_count+' 模型</span><br>'+st+'</div>'
      +'<div class="btns"><button onclick="launchFirefox()">打开 Gemini</button>'
      +'<button onclick="testAccount(\''+a.id+'\')">测试</button>'
      +'<button class="danger" onclick="delAccount(\''+a.id+'\')">删除</button></div>'
      +renew+'</div>';
  }
  box.innerHTML=html;
  document.getElementById('stAcc').textContent=r.accounts.length;
  document.getElementById('stReq').textContent=req;
  document.getElementById('stIn').textContent=fmtTokens(p);
  document.getElementById('stOut').textContent=fmtTokens(c);
}

async function loadWizard(){
  const card=document.getElementById('wizardCard');
  let r;
  try{r=await api('/api/wizard_status');}catch(e){return}
  if(!r.ok||r.has_accounts){card.style.display='none';return}
  card.style.display='block';
  const b=document.getElementById('wizardBody');
  let steps=[],body='';
  if(r.step==='install'){
    steps=['<span class="wstep now">1 安装 Firefox</span>','<span class="wstep">2 登录 Gemini</span>','<span class="wstep">3 一键接入</span>'];
    body='<p style="margin:6px 0 12px">检测到这台机器<b>还没装 Firefox</b>。Chrome/Edge 127+ 的 Cookie 被 App-Bound 加密、一键接入读不到，所以推荐用 Firefox。</p>'
      +'<div style="display:flex;gap:8px;flex-wrap:wrap">'
      +'<button class="primary" onclick="window.open(\''+r.download_url+'\',\'_blank\')">⬇ 下载 Firefox</button>'
      +'<button onclick="loadWizard()">装好了？重新检测</button>'
      +'</div>';
  }else if(r.step==='login'){
    steps=['<span class="wstep done">✓ 1 安装 Firefox</span>','<span class="wstep now">2 登录 Gemini</span>','<span class="wstep">3 一键接入</span>'];
    body='<p style="margin:6px 0 12px">Firefox 已装，但<b>还没登录</b> gemini.google.com。请在 Firefox 里登录后回来继续。</p>'
      +'<div style="display:flex;gap:8px;flex-wrap:wrap">'
      +'<button class="primary" onclick="launchFirefox()">🚀 启动 Firefox 并打开 Gemini 登录</button>'
      +'<button onclick="loadWizard()">我已登录，重新检测</button>'
      +'</div>';
  }else{
    steps=['<span class="wstep done">✓ 1 安装 Firefox</span>','<span class="wstep done">✓ 2 登录 Gemini</span>','<span class="wstep now">3 一键接入</span>'];
    body='<p style="margin:6px 0 12px">已在 Firefox 检测到 gemini.google.com 的登录 Cookie，点下面按钮一键接入：</p>'
      +'<button class="primary" onclick="oneclickConnect();setTimeout(loadWizard,1500);">🔥 一键接入</button>';
  }
  b.innerHTML='<div class="wsteps">'+steps.join('<span class="arrow">→</span>')+'</div>'+body;
}

async function launchFirefox(){
  let r;
  try{r=await api('/api/launch_firefox',{url:'https://gemini.google.com'});}catch(e){toast('✗ '+e.message);return}
  if(r.ok){toast(r.browser==='firefox'?'已在 Firefox 中打开 Gemini':'已在默认浏览器中打开 Gemini');setTimeout(loadWizard,2000);}
  else{toast('✗ '+r.error);}
}

async function testAccount(id){
  const r=await api('/api/test_account',{id:id});
  if(r.ok){toast('✓ 连接成功 '+r.elapsed_ms+'ms：'+r.reply.slice(0,20))}
  else{toast('✗ '+r.error)}
  loadAccounts();
}
async function delAccount(id){
  if(!confirm('确认删除该账号？'))return;
  await api('/api/delete_account',{id:id});
  loadAccounts();loadModels();
}
async function refreshCookie(id){
  let r;
  try{r=await api('/api/refresh_cookie',{id:id});}catch(e){toast('✗ '+e.message);return}
  if(r.ok){toast('已从 '+r.browser+' 重读 Cookie 并验证通过');}
  else{toast('✗ '+r.error);}
  loadAccounts();loadModels();
}
async function recheckAccount(id){
  let r;
  try{r=await api('/api/recheck_account',{id:id});}catch(e){toast('✗ '+e.message);return}
  if(r.ok){toast(r.expired?'⚠️ Cookie 已过期':(r.ready?'✓ 账号正常':'⚠️ '+r.error));}
  else{toast('✗ '+r.error);}
  loadAccounts();
}

async function loadModels(){
  const r=await api('/api/models');
  const tb=document.getElementById('modelRows');
  if(!r.models||!r.models.length){tb.innerHTML='<tr><td colspan="4" class="hint">暂无账号或模型未发现</td></tr>';return}
  let html='';
  for(const m of r.models){
    const tier=m.advanced_only?'<span class="tag paid">付费</span>':'<span class="tag free">免费</span>';
    const ctx=m.context_window?(m.context_window>=1e6?(m.context_window/1e6)+'M':'1M'):'—';
    html+='<tr><td><span class="copy" onclick="copyText(\''+m.id+'\')">'+escapeHtml(m.id)+'</span></td>'
      +'<td style="color:var(--dim)">'+escapeHtml(m.display_name||m.id)+'</td><td>'+tier+'</td>'
      +'<td style="color:var(--dim)">'+ctx+'</td></tr>';
  }
  tb.innerHTML=html;
  document.getElementById('curlExample').textContent=
    'curl http://'+window.location.host+'/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer sk-gemini" \\\n  -d \'{"model":"gemini-3-flash","messages":[{"role":"user","content":"你好"}]}\'';
}
function escapeHtml(s){return String(s||'').replace(/[&<>"']/g,function(c){return{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]})}

async function saveSettings(){
  const r=await api('/api/settings',{
    default_model:document.getElementById('defaultModel').value.trim(),
    default_temporary:document.getElementById('defaultTemporary').checked,
    default_thinking:document.getElementById('defaultThinking').checked,
    default_thinking_level:document.getElementById('defaultThinkingLevel').value,
    cookie_refresh_interval:document.getElementById('cookieRefresh').value.trim(),
    admin_password:document.getElementById('newPwd').value
  });
  const m=document.getElementById('setMsg');
  if(r.ok){m.innerHTML='<span class="ok">✓ 已保存</span>';document.getElementById('newPwd').value='';toast('设置已保存')}
  else{m.innerHTML='<span class="err">✗ 保存失败</span>';}
}
async function clearSessions(){
  if(!confirm('清空所有已保持的会话？清空后下一轮对话将从头开始。'))return;
  const r=await api('/api/sessions/clear',{});
  if(r.ok)toast('已清空会话');else toast('清空失败');
}
async function loadSettings(){
  try{
    const r=await api('/api/config');
    if(r.ok){
      document.getElementById('defaultModel').value=r.default_model||'';
      document.getElementById('defaultTemporary').checked=!!r.default_temporary;
      document.getElementById('defaultThinking').checked=!!r.default_thinking;
      const tl=document.getElementById('defaultThinkingLevel');
      if(tl)tl.value=r.default_thinking_level||'high';
      document.getElementById('cookieRefresh').value=r.cookie_refresh_interval||600;
    }
  }catch(e){}
}
async function loadUsage(){
  let r;
  try{r=await api('/api/usage');}catch(e){return}
  const tb=document.getElementById('usageRows');
  if(!r.rows||!r.rows.length){tb.innerHTML='<tr><td colspan="6" class="hint">暂无用量记录</td></tr>';return}
  let html='';
  for(const d of r.rows){
    html+='<tr><td>'+escapeHtml(d.date)+'</td><td>'+escapeHtml(d.account)+'</td>'
      +'<td>'+d.requests+'</td><td>'+fmtTokens(d.prompt_tokens)+'</td>'
      +'<td>'+fmtTokens(d.completion_tokens)+'</td><td>'+fmtTokens(d.total_tokens)+'</td></tr>';
  }
  tb.innerHTML=html;
}

var HOST=window.location.host;
document.getElementById('apiBase').textContent='http://'+HOST+'/v1';
document.getElementById('adminUrl').textContent='http://'+HOST+'/admin';
loadSettings();loadAccounts();loadModels();loadUsage();
setInterval(loadAccounts,15000);
setInterval(loadUsage,15000);
</script>
</body>
</html>
"""


@app.get("/admin")
async def admin(request: Request):
    if not _admin_authorized(request):
        return Response(
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="admin"'},
            content="需要认证",
        )
    return HTMLResponse(ADMIN_HTML)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
