#!/usr/bin/env bash
# 本机 GPU 机检查/准备：llm-web 服务、P2b 默认、Tailscale、8770 绑定。
# 仓库根目录 = 本脚本上一级；默认服务来自 /mnt/models/v100-mini-llm/web/server.py。
# 用法：bash deploy/setup-local.sh [--local-ts-ip 100.73.158.39]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON_BIN:-/mnt/models/venv-llm/bin/python3}"
[ -x "$PY" ] || PY=python3
LOCAL_TS_IP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --local-ts-ip) LOCAL_TS_IP="${2:?}"; shift 2 ;;
    -h|--help) sed -n '1,8p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
cd "$ROOT"

echo "== 1) llm-web 服务（目标仓库 $ROOT） =="
if ! systemctl --user is-active --quiet llm-web; then
  echo "llm-web 未运行；尝试启动..."
  systemctl --user enable --now llm-web
fi
systemctl --user --no-pager status llm-web | sed -n '1,8p'
echo "enabled: $(systemctl --user is-enabled llm-web 2>/dev/null || true)"
echo "Linger:  $(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)"
if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)" = "no" ]; then
  echo "提示：要让本机重启/登出后仍自动启动，请执行：sudo loginctl enable-linger $USER"
fi

echo "== 2) 本机健康与默认模型 =="
curl -fsS --max-time 5 http://127.0.0.1:8770/healthz; echo
curl -fsS --max-time 5 http://127.0.0.1:8770/app.js | grep -m1 'DEFAULT_MODEL' || true
curl -fsS --max-time 5 http://127.0.0.1:8770/api/models | "$PY" -c "import sys,json; d=json.load(sys.stdin); print('models:', len(d)); print('p2b:', [m['id'] for m in d if 'p2b' in m['id']])"
echo "checkpoint 链接（权重不随仓库）："
ls -ld checkpoints_* 2>/dev/null | sed -n '1,12p' || echo "（没有 checkpoints_*；按 README 创建软链或复制权重）"

echo "== 3) Tailscale =="
command -v tailscale >/dev/null || { echo "未安装 tailscale"; exit 1; }
TSIP=$(tailscale ip -4 2>/dev/null | head -1 || true)
echo "tailscale ip: ${TSIP:-none}"
[ -n "$TSIP" ] || { echo "tailscale 未登录/未连接"; exit 1; }
[ -z "$LOCAL_TS_IP" ] || [ "$TSIP" = "$LOCAL_TS_IP" ] || echo "警告：实际 Tailscale IP($TSIP) != 参数($LOCAL_TS_IP)；网关脚本请使用实际 IP"
echo "经 Tailscale IP 访问本机："
curl -fsS --max-time 5 "http://${TSIP}:8770/healthz" && echo
echo "tailscale serve（可选，仅 tailnet 临时访问；自定义域名走 ECS Nginx）："
tailscale serve status 2>&1 | sed -n '1,6p' || true

echo "== 4) 端口/防火墙 =="
ss -ltnp 2>/dev/null | grep ':8770' || true
echo "安全要求：ECS 安全组只放行 80/443（和限制来源的 22）；不要把 8770 暴露公网，也不要在路由器上做 8770 端口转发。"
echo "OK"
