#!/bin/bash
# Gemini Proxy — 一键启动 (Linux / macOS / Git Bash)
# 用法: bash start.sh [start|stop|status|open]
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then
        PY="$c"
        break
    fi
done

if [ -z "$PY" ]; then
    echo "[错误] 未检测到 Python，请先安装 Python 3.10+ : https://www.python.org/downloads/"
    exit 1
fi

exec "$PY" launcher.py "$@"
