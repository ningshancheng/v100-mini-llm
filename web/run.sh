#!/usr/bin/env bash
# 启动本地测试页面（在激活的训练环境中）：
#   bash web/run.sh                    # 默认 127.0.0.1:8770
#   PYTHON=/path/to/venv/bin/python bash web/run.sh
# 警告：不要直接把 --host 0.0.0.0 暴露到公网；服务没有鉴权。
cd "$(dirname "$0")/.." || exit 1
PYTHON="${PYTHON:-python3}"
exec "$PYTHON" web/server.py "$@"
