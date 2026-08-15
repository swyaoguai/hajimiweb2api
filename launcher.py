#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemini 代理 — 一键启动器
========================
用法:
    python launcher.py start    # 启动服务，并自动打开管理面板（默认动作）
    python launcher.py stop     # 停止服务
    python launcher.py status   # 查看运行状态
    python launcher.py open     # 服务已运行时，仅打开管理面板

说明:
    - 服务端代码为 ./gemini_proxy.py（Gemini 网页版 → OpenAI 兼容 API）。
    - 启动后自动在浏览器打开管理面板 http://localhost:12305/admin
      （默认账号密码 admin / admin，可在管理面板中修改）。
    - 按 Ctrl+C 停止服务并退出；或另开窗口运行 stop.bat / python launcher.py stop。
    - 环境变量 PROXY_PORT 可修改端口（默认 12305）。
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("PROXY_PORT", "12305"))
PID_FILE = ROOT / "proxy.pid"
LOG_FILE = ROOT / "gemini.log"
SERVER_FILE = "gemini_proxy.py"
ADMIN_URL = f"http://localhost:{PORT}/admin"
HEALTH_URL = f"http://localhost:{PORT}/health"
PYTHON = sys.executable

RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
BOLD = "\033[1m"
NC = "\033[0m"


def out(msg: str = "", color: str = ""):
    try:
        sys.stdout.write(f"{color}{msg}{NC}\n")
        sys.stdout.flush()
    except Exception:
        pass


def find_source_dir() -> Path | None:
    """定位 gemini_proxy.py 所在目录。"""
    candidates: list[Path] = [ROOT]
    env_dir = os.environ.get("GEMINI_PROXY_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    for cand in candidates:
        if (cand / SERVER_FILE).is_file():
            return cand
    return None


def is_healthy() -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def read_pid_file() -> dict | None:
    try:
        data = json.loads(PID_FILE.read_text("utf-8"))
        if isinstance(data, dict) and data.get("pid"):
            return data
    except Exception:
        pass
    return None


def write_pid_file(pid: int):
    PID_FILE.write_text(json.dumps({"pid": pid, "port": PORT}), "utf-8")


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            ctypes.windll.kernel32.CloseHandle(handle)
            return bool(ok) and exit_code.value == 259  # STILL_ACTIVE
        except Exception:
            return True  # 无法判断时保守返回 True，交给健康检查兜底
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def kill_tree(pid: int):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True)
    else:
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def port_pid() -> int | None:
    """根据监听端口反查进程 PID（兜底方案）。"""
    if os.name == "nt":
        try:
            proc = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=10)
            for line in proc.stdout.splitlines():
                if f":{PORT}" in line and "LISTENING" in line:
                    parts = line.split()
                    if parts and parts[-1].isdigit():
                        return int(parts[-1])
        except Exception:
            pass
    else:
        lsof = shutil.which("lsof")
        if lsof:
            try:
                proc = subprocess.run([lsof, "-ti", f":{PORT}"], capture_output=True, text=True, timeout=10)
                pids = [p.strip() for p in proc.stdout.splitlines() if p.strip().isdigit()]
                if pids:
                    return int(pids[0])
            except Exception:
                pass
    return None


def spawn_server(src: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["PROXY_PORT"] = str(PORT)
    # 每次启动截断旧日志，避免播放历史内容
    log_handle = open(LOG_FILE, "wb", buffering=0)
    kwargs: dict = {}
    if os.name == "nt":
        # 分离进程：关闭启动器窗口也不会停掉服务
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(
        [PYTHON, SERVER_FILE],
        cwd=str(src),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        **kwargs,
    )


def do_start():
    src = find_source_dir()
    if src is None:
        out("未找到 gemini_proxy.py，请确认文件存在。", RED)
        return 1

    out("╔══════════════════════════════════════════════╗", BLUE + BOLD)
    out("║   Gemini 代理  一键启动                      ║", BLUE + BOLD)
    out("╚══════════════════════════════════════════════╝", BLUE + BOLD)

    if is_healthy():
        out(f"服务已在运行：{HEALTH_URL}", GREEN)
        do_open()
        if sys.stdin and sys.stdin.isatty():
            try:
                input("按回车键关闭窗口...")
            except Exception:
                pass
        return 0

    # 清理残留 PID 文件
    stale = read_pid_file()
    if stale and not pid_alive(int(stale["pid"])):
        PID_FILE.unlink(missing_ok=True)

    out(f"启动服务 (端口 {PORT}) ...")
    proc = spawn_server(src)
    write_pid_file(proc.pid)
    out(f"进程 PID: {proc.pid}")

    deadline = time.time() + 90
    ok = False
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        if is_healthy():
            ok = True
            break
        time.sleep(1)

    if not ok:
        out("服务启动失败，最近日志：", RED)
        tail = ""
        try:
            tail = LOG_FILE.read_text("utf-8", errors="replace")[-1500:]
        except Exception:
            pass
        out(tail or "(无日志)")
        return 1

    out("服务启动成功 ✓", GREEN)
    out("")
    out(f"  管理面板: {ADMIN_URL}", BOLD)
    out(f"  API 地址: http://localhost:{PORT}/v1", BOLD)
    out(f"  健康检查: {HEALTH_URL}", BOLD)
    out(f"  日志文件: {LOG_FILE}", BOLD)
    out("")
    out("面板默认密码: admin / admin（可在管理面板中修改）", YELLOW)
    out("首次使用：在面板里粘贴 Chrome 的 __Secure-1PSID Cookie 即可", YELLOW)
    out("")
    time.sleep(0.5)
    do_open()
    out("")
    out("正在显示实时日志… 按 Ctrl+C 停止服务。", YELLOW)
    try:
        pos = 0
        while True:
            try:
                with open(LOG_FILE, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
                if chunk:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
            except Exception:
                pass
            time.sleep(0.5)
    except KeyboardInterrupt:
        out("\n正在停止服务 ...")
        do_stop(silent=True)
        out("已停止，按任意键关闭窗口。")
        try:
            input()
        except Exception:
            pass
    return 0


def do_stop(silent: bool = False):
    stopped = False
    info = read_pid_file()
    if info and pid_alive(int(info["pid"])):
        kill_tree(int(info["pid"]))
        stopped = True
    PID_FILE.unlink(missing_ok=True)

    # 兜底：端口仍被占用则按端口清理
    for _ in range(10):
        if not is_healthy():
            break
        time.sleep(0.5)
    if is_healthy():
        pid = port_pid()
        if pid:
            kill_tree(pid)
            stopped = True
            time.sleep(1)

    if stopped:
        if not silent:
            out("服务已停止。", GREEN)
    else:
        if not silent:
            out("没有正在运行的服务。", YELLOW)
    return 0


def do_status():
    info = read_pid_file()
    alive = bool(info and pid_alive(int(info["pid"])))
    healthy = is_healthy()
    if healthy:
        out("状态: 运行中 ✓", GREEN)
        if info:
            out(f"  PID: {info['pid']}   端口: {info.get('port', PORT)}")
        out(f"  管理面板: {ADMIN_URL}")
        out(f"  API 地址: http://localhost:{PORT}/v1")
    elif alive:
        out("状态: 进程存在但健康检查失败（可能正在启动）", YELLOW)
    else:
        out("状态: 未运行", RED)
    return 0


def do_open():
    if not is_healthy():
        out(f"服务未运行，请先执行 start。", YELLOW)
        return 1
    out(f"正在打开管理面板: {ADMIN_URL} ...")
    try:
        webbrowser.open(ADMIN_URL)
        return 0
    except Exception as e:
        out(f"自动打开浏览器失败: {e}", RED)
        out(f"请手动访问: {ADMIN_URL}")
        return 0


def main():
    # 保证控制台与日志文件均为 UTF-8，避免中文乱码
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    action = sys.argv[1] if len(sys.argv) > 1 else "start"
    if action == "start":
        return do_start()
    if action == "stop":
        return do_stop()
    if action == "status":
        return do_status()
    if action == "open":
        return do_open()
    out(f"未知参数: {action}", RED)
    out("用法: python launcher.py [start|stop|status|open]")
    return 1


if __name__ == "__main__":
    sys.exit(main())
