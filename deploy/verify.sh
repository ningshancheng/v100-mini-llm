#!/usr/bin/env bash
# 从任意能访问公网的机器验证部署（DNS/TLS/鉴权/模型/SSE）。
# 用法：
#   LLM_AUTH_USER=admin LLM_AUTH_PASS='***' bash deploy/verify.sh llm.example.com
set -euo pipefail
DOMAIN="${1:-${DOMAIN:-}}"
[ -n "$DOMAIN" ] || { echo "用法: LLM_AUTH_USER=... LLM_AUTH_PASS=... $0 <domain>"; exit 2; }
AUTH_USER="${LLM_AUTH_USER:-}"; AUTH_PASS="${LLM_AUTH_PASS:-}"
pass=0; fail=0
ok(){ echo "PASS: $*"; pass=$((pass+1)); }
bad(){ echo "FAIL: $*"; fail=$((fail+1)); }

echo "== DNS =="
IPS=$(getent ahostsv4 "$DOMAIN" 2>/dev/null | awk '{print $1}' | sort -u || true)
[ -n "$IPS" ] && ok "DNS A: $IPS" || bad "DNS 未解析到 IPv4（检查阿里云解析 A 记录/TTL/propagation）"

echo "== HTTP→HTTPS =="
CODE=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 10 "http://$DOMAIN/" || true)
case "$CODE" in 301|302|307|308) ok "HTTP $CODE 跳转" ;; *) bad "HTTP 返回 $CODE（期望 301/308；检查 80 放行/ICP/证书）" ;; esac

echo "== 无鉴权应为 401 =="
CODE=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 10 "https://$DOMAIN/" || true)
[ "$CODE" = "401" ] && ok "无鉴权 401" || bad "无鉴权返回 $CODE（期望 401；检查 auth_basic）"

echo "== 健康检查（无鉴权） =="
if curl -fsS --max-time 10 "https://$DOMAIN/healthz" | tee /tmp/llm_healthz.out; then echo; ok "/healthz"; else bad "/healthz 失败（检查 ECS→本机 8770/Tailscale/Nginx 502）"; fi

if [ -n "$AUTH_USER" ] && [ -n "$AUTH_PASS" ]; then
  echo "== 鉴权访问 =="
  if curl -fsS --max-time 10 -u "$AUTH_USER:$AUTH_PASS" "https://$DOMAIN/healthz" >/dev/null; then ok "Basic Auth"; else bad "Basic Auth 失败（检查 htpasswd）"; fi
  if curl -fsS --max-time 10 -u "$AUTH_USER:$AUTH_PASS" "https://$DOMAIN/app.js" | grep -q 'DEFAULT_MODEL'; then
    ok "app.js 可访问；默认模型：$(curl -fsS -u "$AUTH_USER:$AUTH_PASS" "https://$DOMAIN/app.js" | grep -m1 'DEFAULT_MODEL' | tr -d ' ;')"
  else bad "app.js 访问失败"; fi
  if curl -fsS --max-time 10 -u "$AUTH_USER:$AUTH_PASS" "https://$DOMAIN/api/models" | grep -q 'p2b'; then ok "模型列表包含 P2b"; else bad "模型列表不含 P2b"; fi
  echo "== SSE 生成冒烟 =="
  OUT=$(curl -sS -N --max-time 40 -u "$AUTH_USER:$AUTH_PASS" -H 'Content-Type: application/json' \
    -d '{"model":"checkpoints_sft_p2b_mix_32k/sft_step55114.pt","prompt":"你好，请用一句话介绍你自己。","max_tokens":12,"temperature":0.7,"top_k":50,"mode":"chat"}' \
    "https://$DOMAIN/api/generate" 2>&1 || true)
  if printf '%s' "$OUT" | grep -q 'data:'; then ok "SSE 流式返回（见下）"; printf '%s\n' "$OUT" | head -4; else bad "SSE 没有 data: 返回（检查 proxy_buffering/超时/模型路径）"; printf '%s\n' "$OUT" | head -5; fi
else
  echo "未提供 LLM_AUTH_USER/LLM_AUTH_PASS，跳过鉴权、模型与 SSE 检查。"
fi

echo "== 证书 =="
echo | openssl s_client -servername "$DOMAIN" -connect "$DOMAIN:443" 2>/dev/null | openssl x509 -noout -subject -issuer -dates 2>/dev/null || echo "（未能读取证书）"

echo; echo "结果：PASS=$pass FAIL=$fail"; [ "$fail" -eq 0 ]
