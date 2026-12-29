#!/usr/bin/env bash
# 在阿里云 ECS 上配置：Tailscale + Nginx + Let's Encrypt + Basic Auth + SSE 反代。
# 仅支持 Ubuntu/Debian（apt）；需要 root；需要 ECS 已在同一 Tailscale tailnet。
#
# 用法（在 ECS 上）：
#   sudo bash deploy/setup-aliyun-gateway.sh \
#     --domain llm.example.com --email you@example.com \
#     --local-ts-ip 100.73.158.39 --auth-user admin
# 密码不传参时交互输入；也可 --auth-pass（会短暂出现在进程表，不建议）。
#
# 前置：
#   1) 阿里云 DNS 已添加 A 记录：llm.<domain> -> 本 ECS 公网 IP（TTL 600）
#   2) ECS 安全组入方向放行 80/443；22 仅放行你的 IP
#   3) 本机 GPU 的 llm-web 在 8770 运行，P2b 为默认；本机 Tailscale 在线
#   4) ECS 已安装 tailscale 并加入同一 tailnet（脚本可尝试自动安装）
# 脚本不会修改阿里云安全组/DNS（控制台操作），只配置 ECS 本机 Nginx。
set -euo pipefail
DOMAIN=""; EMAIL=""; LOCAL_TS_IP="100.73.158.39"; AUTH_USER="admin"; AUTH_PASS=""
AUTH_FILE="/etc/nginx/llm-testbench.htpasswd"; FORCE_AUTH=0; SKIP_DNS=0; STAGING=0
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="${2:?}"; shift 2 ;;
    --email) EMAIL="${2:?}"; shift 2 ;;
    --local-ts-ip) LOCAL_TS_IP="${2:?}"; shift 2 ;;
    --auth-user) AUTH_USER="${2:?}"; shift 2 ;;
    --auth-pass) AUTH_PASS="${2:?}"; shift 2 ;;
    --force-auth) FORCE_AUTH=1; shift ;;
    --skip-dns-check) SKIP_DNS=1; shift ;;
    --staging) STAGING=1; shift ;;
    -h|--help) sed -n '1,26p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ "$(id -u)" = "0" ] || { echo "请用 root 运行（sudo）"; exit 1; }
[ -n "$DOMAIN" ] || { echo "--domain 必填，例如 llm.example.com"; exit 1; }
[[ "$DOMAIN" =~ ^[A-Za-z0-9.-]+\.[A-Za-z]{2,}$ ]] || { echo "域名格式不对: $DOMAIN"; exit 1; }
[ -n "$EMAIL" ] || { read -rp "Let's Encrypt 邮箱: " EMAIL; }
[ -n "$EMAIL" ] || { echo "需要 --email"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
TPL="$HERE/nginx/llm-testbench.conf.template"
BOOT="$HERE/nginx/llm-testbench-bootstrap.conf.template"
[ -f "$TPL" ] && [ -f "$BOOT" ] || { echo "缺少 nginx 模板（应在 deploy/nginx/）"; exit 1; }
command -v apt-get >/dev/null || { echo "此脚本仅支持 Ubuntu/Debian（apt）"; exit 1; }

echo "== 1) 安装依赖 =="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq nginx certbot apache2-utils curl ca-certificates >/dev/null
if ! command -v tailscale >/dev/null; then
  echo "安装 Tailscale..."
  curl -fsSL https://tailscale.com/install.sh | sh
fi
systemctl enable --now tailscaled >/dev/null 2>&1 || true

echo "== 2) 检查 ECS 的 Tailscale =="
TSIP_ECS=$(tailscale ip -4 2>/dev/null | head -1 || true)
if [ -z "$TSIP_ECS" ]; then
  cat <<'MSG'
ECS 尚未加入 tailnet。请先执行：
  sudo tailscale up --hostname=aliyun-llm-gw
按提示在浏览器登录与你的账号同一 tailnet，然后重新运行本脚本。
MSG
  exit 1
fi
echo "ECS tailscale ip: $TSIP_ECS"

echo "== 3) 检查 ECS → 本机 GPU web（Tailscale） =="
if ! curl -fsS --max-time 10 "http://${LOCAL_TS_IP}:8770/healthz"; then
  echo; echo "无法从 ECS 访问 http://${LOCAL_TS_IP}:8770/healthz"
  echo "请检查：本机 llm-web active；本机 Tailscale 在线；IP 是否正确（本机 tailscale ip -4）；"
  echo "      本机防火墙是否允许 tailscale 接口访问 8770。"
  exit 1
fi
echo

echo "== 4) 检查 DNS =="
IPS=$(getent ahostsv4 "$DOMAIN" 2>/dev/null | awk '{print $1}' | sort -u || true)
if [ -z "$IPS" ]; then
  echo "DNS 未解析到 $DOMAIN。请先在阿里云解析添加 A 记录 -> ECS 公网 IP，等待 TTL 后重试。"
  exit 1
fi
echo "DNS A: $IPS"
PUBIP=$(curl -fsS --max-time 8 https://api.ipify.org 2>/dev/null || true)
if [ "$SKIP_DNS" = "0" ] && [ -n "$PUBIP" ] && ! printf '%s\n' "$IPS" | grep -qx "$PUBIP"; then
  echo "警告：DNS 解析($IPS) 与本机公网 IP($PUBIP) 不一致；HTTP-01 可能失败。"
  echo "如果是 CDN/代理，请改用 DNS-01 或修正 DNS；确认无误可加 --skip-dns-check 强制继续。"
  exit 1
fi

echo "== 5) Basic Auth =="
if [ -f "$AUTH_FILE" ] && [ "$FORCE_AUTH" = "0" ]; then
  echo "保留已有 auth 文件：$AUTH_FILE（如需重置加 --force-auth）"
else
  [ -n "$AUTH_PASS" ] || read -rsp "设置 Basic Auth 用户 ${AUTH_USER} 的密码: " AUTH_PASS; echo
  [ -n "$AUTH_PASS" ] || { echo "密码不能为空"; exit 1; }
  printf '%s\n' "$AUTH_PASS" | htpasswd -B -i -c "$AUTH_FILE" "$AUTH_USER" 2>/dev/null \
    || htpasswd -B -b -c "$AUTH_FILE" "$AUTH_USER" "$AUTH_PASS"
  chmod 640 "$AUTH_FILE"; chgrp www-data "$AUTH_FILE" 2>/dev/null || true
fi
unset AUTH_PASS

echo "== 6) 临时 HTTP 配置 + 签发证书 =="
mkdir -p /var/www/certbot
sed -e "s|__DOMAIN__|$DOMAIN|g" "$BOOT" > /etc/nginx/sites-available/llm-testbench.conf
ln -sf /etc/nginx/sites-available/llm-testbench.conf /etc/nginx/sites-enabled/llm-testbench.conf
nginx -t
systemctl reload nginx
if [ -f "/etc/letsencrypt/live/$DOMAIN/fullchain.pem" ]; then
  echo "已存在证书：/etc/letsencrypt/live/$DOMAIN/"
else
  CERTBOT_ARGS=(certonly --webroot -w /var/www/certbot -d "$DOMAIN" --non-interactive --agree-tos -m "$EMAIL" --keep-until-expiring)
  [ "$STAGING" = "1" ] && CERTBOT_ARGS+=(--staging)
  certbot "${CERTBOT_ARGS[@]}"
fi

echo "== 7) 最终 HTTPS 配置 =="
sed -e "s|__DOMAIN__|$DOMAIN|g" -e "s|__LOCAL_TS_IP__|$LOCAL_TS_IP|g" -e "s|__AUTH_FILE__|$AUTH_FILE|g" "$TPL" \
  > /etc/nginx/sites-available/llm-testbench.conf
nginx -t
systemctl enable nginx >/dev/null
systemctl reload nginx
certbot renew --dry-run >/dev/null && echo "certbot renew --dry-run OK"

echo "== 8) 本机冒烟 =="
if curl -fsS --max-time 15 --resolve "$DOMAIN:443:127.0.0.1" "https://$DOMAIN/healthz"; then
  echo; echo "HTTPS /healthz OK"
else
  echo "HTTPS 冒烟失败；检查 nginx error.log / 证书 / 安全组 / DNS"; exit 1
fi
echo
echo "完成。下一步："
echo "  - 无鉴权访问应 401：curl -I https://$DOMAIN/"
echo "  - 带鉴权：curl -u $AUTH_USER:'***' https://$DOMAIN/api/models"
echo "  - 详情见 deploy/verify.sh 与 deploy/README.md"
