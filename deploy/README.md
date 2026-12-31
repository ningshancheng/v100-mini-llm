# 本地小模型测试台 → 自己的域名（阿里云 ECS + Nginx + Tailscale）部署方案

> 目标：把当前 `llm-web`（P2b，`0.0.0.0:8770`）挂到 `https://llm.<你的域名>`；
> 模型仍然跑在本机 2×V100 上，阿里云 ECS 只做网关（TLS、Basic Auth、限流、反代），
> 不把 8770 暴露公网，也不在路由器上做端口转发。
>
> **部署工作台与训练代码同仓：`/mnt/models/v100-mini-llm`（本目录 `deploy/`）。**
>
> **2026-12-31 线上状态**：<https://ningshancheng.top> 已上线（Cloudflare 前置，Let's Encrypt 证书）；`/healthz` 返回 `models:8`；
> 当前线上为**公开访问**（`/api/models` 200、无 Basic Auth；P2b 生成正常）；训练结果页 <https://ningshancheng.top/results.html>。
> 如需限制访问，可在 Nginx 重新启用 `auth_basic` 或使用 Cloudflare Access；不要同时暴露 8770。
>
> 当前本机信息（2026-12-29）：
> - 本机 Tailscale IP：`100.73.158.39`（主机 `ningshanchengubuntu-1`，tailnet `tail432855.ts.net`）
> - 本机 web：`http://127.0.0.1:8770`，运行 **本仓库** 的 `web/server.py`；默认模型 **P2b** `checkpoints_sft_p2b_mix_32k/sft_step55114.pt`
> - 根目录 `checkpoints_*` 是指向训练仓/权重目录的符号链接（`/mnt/models/LLMs-Zero-to-Hero/src/video/checkpoints_*`），
>   **权重不随 Git 分发**；`web/server.py` 扫描根目录 `checkpoints*/*.pt`，当前列出 8 个模型
> - 已加 `/healthz`（无鉴权，返回 `{"ok":true,"models":N}`）；`/api/*` 仍无内置鉴权，必须由 Nginx 保护
> - 已有 tailnet-only 测试入口：`https://ningshanchengubuntu-1.tail432855.ts.net/`（仅 Tailscale 内可访问）
> - 本机服务：`systemctl --user status llm-web`（单位文件 `deploy/systemd/llm-web.service`）；日志：`journalctl --user -u llm-web -f`

## 0. 架构

```
Mac/手机浏览器
   │ HTTPS 443（你自己的域名，Let's Encrypt 证书 + Basic Auth）
   ▼
阿里云 ECS（Nginx；公网只开 80/443；安全组不放 8770）
   │ Tailscale 加密内网（ECS 与 GPU 机同一 tailnet，100.x）
   ▼
本机 GPU（2×V100）：llm-web 0.0.0.0:8770 → P2b（冻结版）
```

- 为什么不让 ECS 直接跑模型：模型在本机 GPU；ECS 只做反代，迁移/换 base 只改本机，不改域名。
- 为什么用 Tailscale 而不是公开 8770/反向 SSH：加密、无需公网入站、无需路由器端口转发、配置简单；
  本机已经在用 Tailscale（你的 Mac 也在 tailnet）。
- 为什么必须加鉴权：`llm-web` 默认无登录；直接挂公网等于把 GPU 测试台开放给所有人。
  Nginx 做 Basic Auth + 限流；HTTPS 保证凭据不明文传输。

## 1. 你需要准备/确认的（填好我就能直接执行）

| 项 | 示例 | 说明 |
|---|---|---|
| 域名/子域名 | `llm.example.com` | 建议子域名；根域名也行（A 记录用 `@`） |
| ECS 公网 IPv4 | `47.x.x.x` | 阿里云 ECS 控制台实例详情 |
| ECS 登录方式 | `ssh root@47.x.x.x`（或 ubuntu 用户 + 密钥） | 需要你允许我从本机 SSH，或你在 ECS 上执行脚本 |
| ECS 系统/地域 | Ubuntu 22.04 / 杭州 | 脚本目前支持 Ubuntu/Debian（apt） |
| 是否已备案 | 是/否 | **中国大陆 ECS 的域名必须 ICP 备案**，否则 80/443 可能被阿里云拦截；香港/新加坡等无需备案 |
| ECS 是否有 GPU | 无/有 | 无 GPU 走本方案；有 GPU 可另评估直接部署 |
| Tailscale | 能否把 ECS 加入同一 tailnet | 需要在 ECS 上 `tailscale up`（浏览器登录同一账号） |
| Basic Auth 用户名 | `admin` | 密码在 ECS 上交互输入，**不要发到聊天里** |

## 2. 阿里云 DNS：添加 A 记录

打开你给的云解析控制台：<https://dnsnext.console.aliyun.com/authoritative>  
（或 阿里云控制台 → 云解析 DNS → 域名 → 解析设置）

1. 选择你的域名 → **添加记录**；
2. 记录类型：**A**；
3. 主机记录：`llm`（若用根域名则 `@`）；
4. 记录值：**ECS 公网 IPv4**（不是本机公网 IP，也不是 100.x 的 Tailscale IP）；
5. 解析线路：默认；TTL：600（10 分钟）；
6. 保存；等待生效；验证：
   ```bash
   dig +short llm.example.com @223.5.5.5
   # 应返回 ECS 公网 IP
   ```
   - 不要 CNAME 到本机；本机在 NAT 后，没有公网入站。
   - 若后续 ECS 换 IP，更新这里即可。

## 3. ECS 侧：Tailscale + Nginx + 证书 + Basic Auth

> 前提：安全组入方向放行 **80/tcp、443/tcp**；22/tcp 只放行你的 IP。不要放行 8770。
> 中国内地 ECS 请先确认备案；备案未完成时 80/443 可能无法从公网访问。

把本目录（`deploy/`）拷到 ECS，或用 git 拉仓库；然后：

```bash
# 1) 安装 Tailscale 并登录同一 tailnet（浏览器打开登录链接）
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up --hostname=aliyun-llm-gw
tailscale status          # 应能看到 ningshanchengubuntu-1

# 2) 验证 ECS → 本机 8770（经 Tailscale；不需要公网）
curl -fsS http://100.73.158.39:8770/healthz

# 3) 一键配置 Nginx/证书/Basic Auth（密码交互输入）
sudo bash deploy/setup-aliyun-gateway.sh \
  --domain llm.example.com --email you@example.com \
  --local-ts-ip 100.73.158.39 --auth-user admin
```

脚本会做：安装 nginx/certbot/apache2-utils；写临时 HTTP 配置 → `certbot certonly --webroot` 签证书
→ 写最终 HTTPS 配置（Basic Auth、限流、SSE 反代、安全头）→ `nginx -t` → reload → `certbot renew --dry-run`。

> 首次如需演练证书流程可加 `--staging`（会得到不受信任的测试证书）；正式使用去掉。
> 若 Tailscale 安装脚本在你所在网络不可达，可先手动装好 Tailscale 再运行脚本（脚本检测到已有则跳过安装）。
> 若 ECS 是 Alibaba Cloud Linux/CentOS 而非 Ubuntu/Debian，告诉我，我改 `dnf` 版本。

**手工配置（不用脚本时）**：
- 临时 HTTP：`deploy/nginx/llm-testbench-bootstrap.conf.template` → 替换 `__DOMAIN__`；
- `certbot certonly --webroot -w /var/www/certbot -d <域名> --agree-tos -m <邮箱>`；
- 最终：`deploy/nginx/llm-testbench.conf.template` → 替换 `__DOMAIN__`、`__LOCAL_TS_IP__`、`__AUTH_FILE__`；
- `htpasswd -B -c /etc/nginx/llm-testbench.htpasswd <用户>`；
- `nginx -t && systemctl reload nginx`。

## 4. 本机 GPU 侧：确认服务与默认模型

```bash
bash deploy/setup-local.sh --local-ts-ip 100.73.158.39
```

它会检查：`llm-web` active/enabled；`/healthz`；`DEFAULT_MODEL` 是 P2b；`/api/models` 含 P2b；
本机 Tailscale IP；8770 监听；Linger 提示。本机侧**不需要**把 8770 开放给公网。

- 本机重启后自动起服务：`sudo loginctl enable-linger $USER`，并 `systemctl --user enable llm-web`（当前已是 user 服务）。
- 单位文件示例：`deploy/systemd/llm-web.service`（实际在 `~/.config/systemd/user/llm-web.service`）。
- 若本机 Tailscale IP 变了：改网关 Nginx 的 `proxy_pass`（重跑脚本并传新 `--local-ts-ip`），或改用 MagicDNS 名。
- 不启动训练时（已冻结）不要运行 `restore_web_after_train`/训练单元；保持 `llm-web` 在线即可。

## 5. 验证

在 Mac 或任意公网机器：

```bash
# 无鉴权应 401；带鉴权 200；模型列表含 P2b；SSE 有 data:
LLM_AUTH_USER=admin LLM_AUTH_PASS='***' bash deploy/verify.sh llm.example.com
```

预期：
- `http://llm.example.com` → 301/308 跳 HTTPS；
- `https://llm.example.com` 无鉴权 → 401；
- `/healthz` 无鉴权 → `{"ok":true,"models":14}`；
- 带 Basic Auth 访问页面 / `/api/models` 正常；
- 生成时逐 token 流式出现（不是等全部生成完才显示）；
- 从公网访问 `http://<ECS公网IP>:8770` 超时/拒绝（安全组未放行）。

## 6. 安全清单（上线前逐项过）

- [ ] ECS 安全组只放行 80/443 + 限制来源的 22；**不放行 8770**。
- [ ] 本机路由器未做 8770 端口转发；`llm-web` 仅本机/Tailscale 可达。
- [ ] Nginx 强制 HTTPS（80→443）；启用 HSTS；TLS 1.2/1.3。
- [ ] Basic Auth 强密码；`.htpasswd` 权限 640、不进 Git、不写进脚本/聊天。
- [ ] `/api/generate` 限流（当前 30 次/分钟/IP，burst 5）与并发限制（4/IP）；按需调整。
- [ ] 测试台没有用户系统、不处理敏感数据；不要放真实隐私/密钥；不要当生产服务。
- [ ] 日志：`/var/log/nginx/{access,error}.log`；本机 `journalctl --user -u llm-web`。
- [ ] 如暴露面扩大，考虑 fail2ban / 阿里云 WAF / IP 白名单。
- [ ] 不在仓库/聊天出现密码、AccessKey、SSH 私钥；ECS 仅开放必要端口。

## 7. 运维与模型切换

**换 base / 换 checkpoint 时**：
1. 新模型放本机权重目录并在仓库根建立 `checkpoints_*/` 软链；确认 `/api/models` 能列出；
2. 改 `web/static/app.js` 的 `DEFAULT_MODEL`（目标仓库约定 `checkpoints_<name>/...`）或 URL `?model=...`，重启 `systemctl --user restart llm-web`；
3. `/healthz` 正常、`/api/models` 含新模型；用 P2b 记录做同轮评测；
4. 有问题回退：`DEFAULT_MODEL` 改回 `checkpoints_sft_p2b_mix_32k/sft_step55114.pt`，重启。
   Nginx/域名/证书不需要改（只是反代）。
5. 换 base 不影响本部署；P2b 保持冻结与回退。

**日常**：
- 证书续期：`certbot.timer` 自动；`certbot renew --dry-run` 检查。
- 服务来自本仓库：`deploy/systemd/llm-web.service` 的 `WorkingDirectory=/mnt/models/v100-mini-llm`、`ExecStart=.../web/server.py`；修改后 `systemctl --user daemon-reload && systemctl --user restart llm-web`。
- Nginx 配置测试：`sudo nginx -t`；重载 `sudo systemctl reload nginx`；日志 `sudo tail -f /var/log/nginx/error.log`。
- 本机服务：`journalctl --user -u llm-web -f`；GPU：`nvidia-smi`；显存/温度；单卡 16GB。
- 备份：ECS 快照 / 备份 Nginx 配置与 `.htpasswd`（不要提交）；本机模型与 P2b hash 见 `FREEZE.md`（目标仓库）。

## 8. 常见问题

| 现象 | 排查 |
|---|---|
| 502 Bad Gateway | ECS→本机 8770 不通：ECS 上 `tailscale status`、`curl http://100.73.158.39:8770/healthz`；本机 `llm-web` 是否 active；本机 Tailscale 是否在线；IP 是否变了 |
| 401 循环/一直要密码 | 用户名/密码错；`htpasswd` 文件；`sudo nginx -t`；检查 `.htpasswd` 权限与 `www-data` 可读 |
| 证书签发失败 | 80 未放行 / DNS 未指向 ECS / 备案未完成 / CAA；`dig`；`certbot` 日志 `/var/log/letsencrypt/`；可先 `--staging` |
| 页面正常但生成卡住 | SSE 缓冲/超时：检查 `proxy_buffering off`、`proxy_read_timeout`、`X-Accel-Buffering no`；Nginx error log |
| 504/卡很久 | 本机 GPU 忙/模型生成慢；看 `journalctl`；/api/generate 有 900s 超时；单卡 2×V100 并发有限 |
| 417/413 | 请求体过大；`client_max_body_size`；`/api/generate` 只带 prompt + max_tokens |
| 公网能访问 8770 | 安全组/路由有问题：立刻关闭 8770 入站；仅保留 80/443 |
| 中国内地 80/443 不通 | 检查 ICP 备案；未备案用香港/新加坡 ECS，或完成备案后再用 |

## 9. 备选方案（如果 Tailscale 不能装/不能用）

- **反向 SSH 隧道**：本机 `autossh -M 0 -N -R 127.0.0.1:8770:127.0.0.1:8770 <user>@<ECS>`，
  Nginx 改为 `proxy_pass http://127.0.0.1:8770`；需要 SSH 密钥 + autossh/systemd；不如 Tailscale 稳。
- **Tailscale Funnel**：只能给 `*.ts.net` 公网入口，不能直接绑定自定义域名；仅适合临时演示，
  仍建议用 ECS Nginx 做域名和鉴权。
- **ECS 有 GPU**：可把模型/权重迁到 ECS 直接跑；但需重装环境、传 checkpoint、另做询价/带宽评估；当前不建议。

## 10. 费用

- 域名/ECS 已购；本方案不新增机器费用。
- Let's Encrypt 证书免费；Tailscale 个人/小团队免费；ECS 带宽按你现有规格。
- 模型推理在本机，ECS 只承载反向代理流量（SSE token 流很小）；GPU 电费不变。

---

**对外口径**：这是“本地 2×V100 上从零训练的 436M/10B 中文 mini-LLM（P2b）的内部测试台”，
不是公开产品；请不要在页面上承诺可靠性/事实准确性；公开前确认 ICP、模型来源与 NOTICE/许可。
