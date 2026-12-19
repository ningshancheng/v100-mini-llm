# 审核说明（REVIEW）

> 这份文件是给仓库所有者审核用的，**正式公开前可以删除**。
> 当前交付：`/mnt/models/v100-mini-llm`，与 `LLMs-Zero-to-Hero` 同级。
> 目标仓库：<https://github.com/ningshancheng/v100-mini-llm.git>（用户提供；GitHub 用户名已改为 `ningshancheng`）。
> 已做本地 git 初始化与提交，提交作者已改为 `ningshancheng <ningshancheng@users.noreply.github.com>`；
> **没有添加远端、没有 push**。是否需要推送、推到哪个分支，请审核后明确指示（AGENTS.md 的红线仍然有效）。

## 1. 这次剥离的边界

**核心工作 = 在 2×V100 上从零做中文 mini-LLM 的“预训练 → SFT → 评测 → 本地服务”主线。**
只保留自研代码、可复现脚本、实验报告/图/精选日志和审计结论；**不是整仓复制**。

### 纳入

- 训练/评测代码：`src/train_gpt_ddp.py`、`src/train_gpt_sft.py`、`src/gpu_metrics.py`、
  `src/thermal_supervisor.py`。
- 数据/评测脚本：`build_sft_v3_mix.py`、`clean_sft_mix.py`、`build_sft_clean.py`、
  `eval_final.py`、`eval_sft.py`、`score_sft.py`、`sft_eval_prompts*.jsonl`。
- 分析/启动脚本：`run_pretrain.sh`、`run_pretrain_thermal.sh`、`run_sft.sh`、
  `compare_pretrain_runs.py`、`compare_12l_pilot.py`、`plot_pretrain_curve.py`。
- 本地 Web 测试台：`web/`（纯标准库；已做安全加固与品牌替换）。
- 文档：`README.md`、`docs/01`–`08`、`NOTICE.md`、本文件。
- 精选产物：`results/figures`、`results/reports`、`results/eval`、`results/logs`、`results/data`；
  见 [results/README.md](results/README.md)。

### 排除（及理由）

| 排除项 | 理由 |
|---|---|
| `src/video/build_gpt.ipynb`、`build_moe_model.ipynb`、`deepseek-mla-part*.ipynb`、`Hands-on-Agents/` | 上游教程；`build_gpt` 的模型结构已改写进 `train_gpt_ddp.py`，优化结果提炼到 `docs/02`；不复制 notebook/内嵌图/本机输出 |
| `src/chapter1/`、`train_2gpu.sh`、`check_train_env.py`、`src/config/qwen_0.12B.config` | 早期 HF Trainer 基线，被 DDP 链路取代；本仓库核心模型从命令行配置 GPTConfig，不依赖该 config |
| `gpt2_learing/`、`notes/` | 学习笔记；图片版权/来源不明 |
| `AGENTS.md`、`sync.sh`、`docs/remote-workflow-mac.md` | 内部协作规则/私仓地址/个人 SSH 工作流；部署说明已重写为通用 runbook |
| `infer_gpt.py` | 只支持早期 gpt2/tiktoken 权重，不能用于 Qwen 的 6L/16L/SFT 权重 |
| `progress.py`、`sft_progress.py`、`plot_loss.py`、`nvlink_probe.py`、`gpu_forensics.sh`、`set_gpu_power.sh`、`ddp_pcie_guard.sh` | 一次性/本机运维工具；`nvlink_probe` 产物含 GPU UUID；`ddp_pcie_guard` 有进程组/Xid 实现问题，且最终未采用 PCIe 绕行 |
| `web_qr_tailscale.png` | 可能是内网/Tailscale 入口二维码，按凭据处理 |
| 全部 `checkpoints*/`、`cache/`、原始数据、`*.pt`、`src/video/src/`、`src/video/test.py`、`.iotest` | 权重/缓存/数据/空文件/重复目录；体积大且可能含第三方数据 |
| `src/video/runs/` 整目录 | 只精选结果；避免整目录带出过时图、QR、无关调试输出 |

数据未入库；`sft_t2t_mini` 来自 minimind，`mobvoi` 语料、外部 SFT 数据均未复制。

## 2. 相对原仓库的重要修正

原文档/报告有若干口径问题，已在新文档中修正（历史报告保留原样，作为证据）：

| 项 | 原表述/问题 | 新文档处理 |
|---|---|---|
| 6L 重启原因 | 旧文档写“2 次 Xid 崩溃”；实际日志是 3 次 SIGTERM 重启、无 Xid 证据 | 写“3 次 SIGTERM 重启，原因未记录”；不再归因 Xid |
| 6L cosine | 被当作从头到尾 305k | 注明首次 302.5k，172k 后重启才延长到 305k |
| 6L 时长 | 48h10m / 45.6h | 墙钟按日志写 48h12m；纯训练约 45–46h（无整轮汇总） |
| 16L 墙钟拆解 | “72.2h（含 2.1h 断点+eval/存盘）” | 72h14m；非训练约 4.6h = 断点 2.14h + eval/存盘约 2.46h；纯训练 67.65h |
| v3 val_loss | 1.6952 易被与 v1/v2 比较 | 标明是新 val（3,862 条）的 30-batch 抽评，不可与旧 val 全量值比 |
| SFT v2 AI 分 | 目录 `sft_eval_v2_160` 易误读为 SFT v2 | 明确“v2 是题集 v2，不是 SFT v2”；SFT v2 只有自动指标、无盲评 |
| SFT token 口径 | v1/v2 的“token”实为 padded 位置；v3 是内容 token | 文档区分 padded / 内容 token；v3 标明 477.5M padded、约 1 sample epoch |
| AI 盲评 | 易被当作人工复评或跨轮比较 | 全部标“AI 初评”；38/160 题轮单 AI、v3 四 AI；只能比同轮 |
| 6L 训练 eval vs 独立 | 易被当作同一批样本 | 写明 1,200 窗口 vs 960 窗口、同 val split 不同子样本 |
| 120M 提速 | 10.6× 的最终档只有 6 步冒烟 | 文档标明非完整训练；正式模型未开 compile |
| v1 训练日志 | 缺失；中途换 batch/卡数 | 文档标明不可复核，仅 checkpoint args/报告口径 |

## 3. 做了哪些改造（不是复制粘贴）

- `src/video/*` 拍平为 `src/`；`web`、`eval_*`、`compare_*`、启动器全部改为仓库根相对路径；
  去掉 `/mnt/models`、`venv-llm`、`src/video` 等主机路径默认值（原始日志保留旧路径作为历史证据）。
- 启动脚本重写：`run_pretrain.sh`（16L 默认，Xid 熔断/续训/stop-step）、
  `run_pretrain_thermal.sh`（6L 热守护）、`run_sft.sh`（v3 默认，含 `NPROC`/`BASE`/`DATA_PREFIX`）；
  不写死解释器/虚拟环境路径。
- Web：品牌替换；`checkpoint` 扫描改为根 `checkpoints*`；**安全修复**——模型 id 白名单、
  `torch.load(weights_only=True)`、`Path.is_relative_to` 校验静态文件、限制采样参数、
  chat 模式拒绝 tiktoken 模型；默认仅监听 `127.0.0.1`。
- 评测：`eval_final.py` 改用分块 CE、读取 checkpoint 的 `val_ratio`；
  `eval_sft.py` 去掉不存在的 `--score` 说法、统一 tokenizer 推断、明确需要 GPU；
  `score_sft.py` 重写为任意模型两两对比（`--pair`）、支持 >3 模型槽位、输出配对表。
- 数据脚本：`build_sft_v3_mix.py` 去掉绝对路径/未用常量；`build_sft_clean.py` 支持自动 val；
  依赖补充 `pyarrow`、`matplotlib`。
- 机器可读的 attribution：`train_gpt_ddp.py` 补上游来源/修改声明；`train_gpt_sft.py`
  补 minimind 方法参考与独立实现声明；新建 `NOTICE.md`。
- 修正生成报告：`compare_pretrain_runs.py` / `compare_12l_pilot.py` 默认路径、标题、
  6L schedule/重启说明、16L 时间拆解、SFT 后续状态。
- 文档重写：按“硬件 → 工程 → 预训练 → SFT → 评测 → 数据 → v4 → 复现”合并原 9 篇文档；
  不保留重复/过时表述；README 将“来源与致谢/参考 GitHub”放在标题后的第一节，便于读者先看到上游贡献。

## 4. 验证情况

**已做（本次）**

- 全部 Python 文件 `py_compile`、全部 shell `bash -n`。
- 新仓库的 `train_gpt_ddp` / `train_gpt_sft` / `gpu_metrics` / `eval_*` 等模块在离线、
  `CUDA_VISIBLE_DEVICES=""` 下 import（见 §6 的验证记录）。
- CPU 单测：分块 CE、TokenDataset（.bin/.npy）、SFT `build_sample`/`make_collate`/
  `weighted_sft_loss`、`score_sft` 复算。
- 用新脚本从 `results/logs/` 重生成 6L 曲线、6L/12L/16L 对比图与报告、12L 对比图与报告。
- 用新 `score_sft.py` 重算 v3 的 160 题盲评：11.49 / 8.13 / 7.62、82.5% / 83.4% / 54.7%
  与历史报告一致；v1 160 题 8.06 / 7.07 / 6.33、68.4% 也一致。
- 用 `torch.load(weights_only=True)` 读 16L/SFT v3 checkpoint 元数据成功（未在 GPU 上训练）。
- Web 新服务启动/接口/生成的安全与功能冒烟（仅本机临时端口，未触碰原 `llm-web`；见 §6）。
- 敏感信息扫描：新仓库代码/文档/精选结果中无 API key/密码/邮箱/SSH 私钥；
  未纳入 QR、GPU UUID、AGENTS 私仓地址。
- 大文件检查：没有 >10 MB 文件；无 checkpoint/数据。

**未做 / 不能声称**

- 没有重跑 6L/12L/16L/SFT 的 GPU 训练；没有重跑完整 160 题 GPU 评测；
  没有做多 seed、人工复评、数据许可的逐一联网复核。
- 没有实际验证 `journalctl` Xid 熔断在无权限环境的行为（已在文档提示会静默失效）。
- 没有测试浏览器端交互/SSE 的全部边界；没有测试热守护的暂停-冷却-续训全流程。
- 没有验证新 `build_sft_v3_mix.py` 在完整 1.17M 数据上的运行（只做静态/接口检查；
  完整运行读约 36 亿 token 级数据、写 GB 级缓存，超出本次范围）。
- 原始日志保留旧绝对路径；若希望公开时完全干净，可再做一次路径替换（当前无 PII）。

## 5. 需要你确认的问题

1. **可见性**：目标仓库已提供为 <https://github.com/ningshancheng/v100-mini-llm.git>；公有还是私有？
2. **版权署名**：本地提交作者已改为 `ningshancheng <ningshancheng@users.noreply.github.com>`（见 `git log`），
   避免暴露个人邮箱；`NOTICE.md` 仍写“the v100-mini-llm authors”。是否把版权也改成 `ningshancheng`？
3. **是否保留 `build_gpt.ipynb`**：当前排除，只在 `NOTICE`/`docs/02` 保留来源与优化表。
   若希望公开教学 notebook，请确认（需脱敏、加归属、清内嵌图/本机路径）。
4. **原始 AI 评测输出**：`results/eval` 含 minimind 身份残留、错误事实等模型输出；
   作为“能力边界证据”保留。是否介意公开？可改为只保留汇总。
5. **SFT v4 P1 并行工作**：提取期间检测到另一个会话在写原仓库
   `scripts/build_sft_v4_filtered.py` 并运行 `--only math/code/leetcode` 过滤
   （`/mnt/models/data/sft_v4`），**不是本轮提取操作，也不是本仓库团队成员**。
   本轮未触碰、未纳入；若希望合并进 v4 数据/文档，请告知。
6. **数据许可**：Aya/RefGPT/CodeFeedback/MathInstruct 的许可目前只有本地 `MANIFEST` 记录；
   公开前请复核数据集卡。`sft_t2t_mini` 与 `mobvoi` 不随仓库分发。
7. **是否推送**：本地已提交但**未添加远端、未推送**；目标仓库和分支（默认 `main`）已明确，但需要你在当前对话明确说“推”后我才执行；你也可以按我给出的命令自己执行。
8. **是否保留 `REVIEW.md`**：建议公开前删除；`NOTICE.md` 保留。
9. **SFT 图**：当前只有预训练图；若需要，我可以从现有 CSV 补 2–3 张 SFT 指标/错误分类图。
10. **实验复跑**：是否要我补跑一次小规模 smoke（例如 6L/16L 1–2 步）来验证启动脚本？
    当前为了不污染原环境，没有启动任何训练。

## 6. 验证记录（本次）

> 具体命令/输出见最终回复的验证摘要；以下为结论。

- `python -m py_compile`：新仓库全部 `.py` 通过。
- `bash -n`：新仓库全部 `.sh` 通过。
- 图像/报告重生成：`plot_pretrain_curve.py`、`compare_pretrain_runs.py`、`compare_12l_pilot.py`
  使用 `results/logs/` 运行成功（matplotlib 来自本机原仓库 `.plotlibs`；新仓库依赖已在
  `requirements-v100.txt` 列出）。
- `score_sft.py`：v3/v1 重算与历史报告一致；`--pair`、自动枚举、`--boot-seed` 已验证。
- Web 安全加固后的启动与接口（本机、临时端口、CPU）已验证；生成的 4GB 模型不随仓库分发。
- 原仓库未被本轮提取修改；`llm-web`（8770）未被停止/重启，只做了只读 GET。
- 并行会话的 `build_sft_v4_filtered.py` 进程不在本仓库交付范围内。

---

**审核建议**：先看 [README.md](README.md) 的结果与边界，再看本文件的 §2（修正点）和 §5（待确认）；
最后看 `results/` 与 `docs/`。确认后再决定是否删除本文件、加远端、推送。
