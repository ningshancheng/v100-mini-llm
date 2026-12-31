# 审核说明（REVIEW）

> 这份文件是给仓库所有者审核用的，**正式公开前可以删除**。
> 当前交付：`/mnt/models/v100-mini-llm`，与 `LLMs-Zero-to-Hero` 同级。
> 目标仓库：<https://github.com/ningshancheng/v100-mini-llm.git>（用户提供；GitHub 用户名已改为 `ningshancheng`）。
> 已做本地 git 初始化与提交，提交作者为 `ningshancheng <ningshancheng@users.noreply.github.com>`；
> `origin` 指向目标仓库。**2026-12-19 的首次交付没有 push**；**2026-12-27 用户明确要求把近期工作同步到
> 这个仓库后，已追加提交并 push 到 `origin/main`**（见 §7）；**2026-12-29 用户要求“冻结 + 同步 GitHub”，
> 已追加提交并 push 到 `origin/main`**（见 §8）；**2026-12-29 晚用户要求“部署工作台放到同一个代码仓”，
> 部署文件已移入本仓库并本地提交（见 §9）；**2026-12-31 用户要求“同步到 GitHub、训练结果供他人访问”，
> 已 push 并把结果页/汇总文档上线（见 §10）。**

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
5. **SFT v4 P1 并行工作**：已解决——P1/P2 与 v4 训练/评测都已完成，相关内容已按 §7 纳入；
   v4b 数据修复完成但训练被中断，结论见 `docs/07-sft-v4-next.md`。
6. **数据许可**：Aya/RefGPT/CodeFeedback/MathInstruct 的许可目前只有本地 `MANIFEST` 记录；
   公开前请复核数据集卡。`sft_t2t_mini` 与 `mobvoi` 不随仓库分发。
7. **是否推送**：2026-12-27 用户要求“把近期工作同步到这里”，已追加提交并 push 到 `origin/main`；
   此前 2026-12-19 的首次交付未推送。后续如需再推送，仍需新的明确指示。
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

## 7. 2026-12-27 增补同步：32k/32L 预训练与 SFT v4

**用户指示**：2026-12-27 “把近期工作同步到 `ningshancheng/v100-mini-llm`”，“补充一下，在这个仓库里”，
并实测了 32L base 的 Web 续写；因此本轮除补齐内容外，还执行了本地提交与 `git push origin main`。

### 7.1 纳入

| 类别 | 内容 |
|---|---|
| 新文档 | `docs/09-32k-tokenizer-fineweb.md`（新 32k 词表、FineWeb v2 质检/过滤、10B 混合 cache）、`docs/10-32k-32l-pretraining.md`（容量探针、形状 A/B、32L×1024 400k 全量、独立复评与口径） |
| 新脚本 | `train_zh32k_mix.py`、`mix_data_utils.py`、`build_mix_cache.py`、`probe_tie_memory.py`；`build_sft_v4_filtered.py`、`build_sft_v4_chat_mix.py`、`build_sft_v4_cont_cache.py`、`build_sft_v4_local_clean.py`、`gen_sft_v4_*.py` |
| 代码改动 | `src/train_gpt_ddp.py` 合并 `--tie-embeddings`；`scripts/run_pretrain.sh` 支持 `TIE_EMBEDDINGS=1`；`web/static/app.js` 支持 `?model=` 指定模型；`scripts/plot_pretrain_curve.py` 支持通用标题/ylim |
| 结果 | 32k 线训练/eval 日志、SFT v4 训练/评测日志与 `results/eval/sft-v4-160/`、`results/figures/pretrain_32k_32l_mix.png`、`results/reports/pretrain_32l_mix_report.md` |
| 文档更新 | README（32k/32L 结果、SFT v4、边界/下一步）、03/04/05/06/08；`07-sft-v4-next.md` 从“v4 未训练”改写为 v4 实际结果 + v4b 修复/中断 |

### 7.2 关键修正/口径

- SFT v4 已训练（46,848 步）并评测：v4 相对 v3 回退（同轮 11.26 vs 12.01；A/B 46.6%）；
  根因是 `local_550k` 含 20,677 行空 assistant。v4b 修数据后训练在 step 400 被 SIGTERM 中断、无 checkpoint。
- 32L 混合线训练日志快速 eval 3.0867 与独立复评 3.2654 的差异已解释：快速 eval 只覆盖最前 122,880 token；
  245,760 token 为 3.1329、491,520 token 为 3.2654。**最终以 3.2654 为准**。
- 32L×1024 与 6L/12L/16L 不可直接比 val_loss（词表、数据、步数都不同）；README 已明确
  没有“32L 比 16L 好”的证据。
- FineWeb 数据集卡为 **Apache-2.0**（hf-mirror 2026-12-27 核对；已标注 deprecated，推荐 v2.1）。
- 180W 上限相对 210W 吞吐约降 4–5%；温度保护 0 次、Xid 0。

### 7.3 排除（及理由）

| 排除项 | 理由 |
|---|---|
| `checkpoints*/`、`cache/`、原始数据、`*.pt` | 体积大、可能含第三方数据，仓库约定不收录 |
| `download_fineweb_resume.sh`、`gpu_temp_guard*.sh`、`start_pretrain_32k_32l_mix.sh`、`check_32l_mix_status.sh`、`restore_web_after_train.sh`、`run_ab_32k.sh`、`run_pretrain_32k_32l*.sh`、`run_pretrain_32k_64l.sh` | 本机 systemd/aria2/温度守护等一次性运维脚本；关键配方已写进 docs/08–10 的复现命令（`run_pretrain.sh` 已支持 32k/tied/bs6×accum4） |
| `train_zh32k_final.py`、`tokenizer_compare.py` | 早期中间实验（单源 `zh32k_final` 与 32k/48k/64k 选型）；最终词表配方是 `train_zh32k_mix.py` |
| v4/v4b 原始数据、`cache/sft_v4b`、ad-hoc 过滤中间 JSON | 体积大/含第三方数据；脚本与计数已保留 |
| `run_pretrain_32k_32l_mix.sh` 的原 systemd wrapper | 由 `run_pretrain.sh` 环境变量方案替代，避免把主机名/venv 路径带进仓库 |
| `src/video/build_gpt.ipynb`、`AGENTS.md` 等 | 与 12-19 首次交付相同，继续排除（上游 notebook/内部规则） |

### 7.4 验证（本轮）

- `python -m py_compile`：全部 `.py`（含新增脚本）通过；`bash -n`：全部 `.sh` 通过。
- `scripts/build_sft_v4_local_clean.py` 在原始 `sft_t2t_mini.jsonl` 上实跑：
  905,718 → 28,042 → 33,161 → 10 → 844,505 → 写 550,000，与 v4b 文档计数一致；
  与 v4b 实际 55 万条抽样重叠 532,028 条（当时 seed 未记录，重跑固定 seed=20261219，属抽样差异）。
- 32L 曲线用 `plot_pretrain_curve.py` 从新日志重绘成功（8,000 个记录点，val 最终 3.0867）。
- 新增脚本均无 `/mnt/models`、`/mnt/data2`、`venv-llm`、`src/video` 绝对路径（`grep` 检查为空）。
- 日志/评测产物无 API key、密码、SSH key 等模式（grep 检查）；新文件均 < 1MB；无权重/缓存/原始数据。
- 未在本轮重跑 32k 词表/cache/32L 训练/v4 训练（已在 12-19~12-27 实际跑过，日志为证）；
  未在无 GPU 环境下独立验证 v4b 训练脚本（v4b 训练被中断，无结果）。

### 7.5 待确认/后续

1. `REVIEW.md` 是否公开前删除（沿用 12-19 建议）；`NOTICE.md`/`LICENSE` 保留。
2. SFT v4b 是否重跑；32k base 上的 SFT（需用 `zh32k_mix_v1` 重新 tokenize）是否启动。
3. 32L vs 16L 的同数据/同词表对照是否需要补做；验证区异质性的根因（分块来源/顺序）可进一步查。
4. Aya/RefGPT/CodeFeedback/MathInstruct 的许可以及 FineWeb 内部 8 个来源的许可建议公开前再核。

---

**审核建议**：先看 [README.md](README.md) 的结果与边界，再看本文件的 §2（修正点）、§7（本轮增补）和 §5（待确认）；
最后看 `results/` 与 `docs/`。本文件建议正式公开前删除。


## 8. 2026-12-29 增补同步：P0–P2b、公开 benchmark、RFT 试点与 436M 冻结

**用户指示**：2026-12-29 “1 冻结 + `/mnt/models/v100-mini-llm` + 同步 github；2 帮我打开 web”。
因此本轮：冻结 436M 训练线（不再训练）；把 P0–P2b 结果、公开 benchmark、RFT 试点、上限/成本分析同步到目标仓库；
更新默认模型与文档；本地提交并 `git push origin main`。

### 8.1 纳入

| 类别 | 内容 |
|---|---|
| 冻结记录 | `FREEZE.md`：P2b 最终 checkpoint、SHA-256、步数/loss、冻结状态、回退项、下一步 |
| 新文档 | `docs/11`（32k SFT 重编码）、`12`（v4b 32k 基线）、`13`（能力报告与方案）、`14`（P0/P1）、`15`（P1 结果）、`16`（P2）、`17`（P2b）、`18`（公开 benchmark）、`19`（RFT 试点）、`20`（上限/同类对比）、`21`（租卡成本） |
| 新脚本 | `eval_public_bench.py`（公开基准；目标仓库路径/数据目录适配）、`rft_math_pilot.py`（RFT acceptance 试点；输入路径参数化） |
| 结果 | `results/eval/sft-p2b-160/`、`sft-p2b-hidden/`、`sft-p2b-final/`（逐题/汇总/分类/A-B）、`public-benchmark/`、`rft-pilot/`、`eval/hidden_prompts.jsonl`；5 个 32k 训练日志（v4b/P1/P2/P2b） |
| 代码/界面 | `web/static/app.js` 增加 `DEFAULT_MODEL = checkpoints_sft_p2b_mix_32k/sft_step55114.pt`；`README.md` 增加“2026-12-29 最新状态”、更新结构/许可/边界；`results/README.md` 增补产物索引 |
| 文档修正 | 新文档中的链接改到目标仓库已有文档（09/10/06/07）；P2b/P2 等结果路径改到 `results/eval/...`；历史绝对路径仍保留在旧报告文本中 |

### 8.2 关键状态/修正

- **冻结**：436M / 10B / 512 线不再追加预训练、SFT、RFT；P2b（`sft_step55114.pt`，SHA-256 `fbbc32ac…`）为最终默认；
  训练/评测单元无运行；定时进度任务已删除；未租卡；未启动 RFT SFT。
- **P2b 结果**（同轮 400 题 AI 初评）：合并 **12.55/20**（160 13.81 / 隐藏 11.72）；P2 12.40、mix 12.38、16L 11.50；
  A/B vs 16L **62.4%**，vs P2 51.9%、vs mix 53.1%（后两者统计打平/仅略优）；stop 70.0%、续写 stop 100%、minimind 残留 0。
- **公开 benchmark**（自写脚本，非官方 harness）：C-Eval 26.15/24.67%、CMMLU 24.0/27.0%、MMLU 23.0/23.4%、
  GSM8K 0.67–2.0%、HumanEval 0/80（base/P2b）；选择题随机 25%；512 导致 MMLU 约 1 shot、GSM8K 0–1 shot，偏保守；
  **公开知识/数学/代码在地板，SFT 未增加知识**；内部 160 与公开分不可互推。
- **RFT 试点**：MathInstruct 选择题 n=120、N=4，candidate acceptance 13.3%、at-least-one 32.5%、全错题 67.5%；
  0–400 题交叉验证 14.4%/35.5%；仅导出 accepted 样本，未做 SFT；结论是不建议在 436M 上大规模 RFT。
- **口径**：相对 12-27 的“v3 默认”已过时；当前默认 P2b。16L v3 仅作历史参照；32k 线与 16L 线不可直接比 val_loss；
  不同 AI 评判轮次绝对分不可比；`tokens`/步数/数据配比见 docs/16–17。
- **目标仓库 vs 源仓库**：只同步目标仓库（用户指定路径）；源仓库 `LLMs-Zero-to-Hero` 未 push。

### 8.3 排除（及理由）

| 排除项 | 理由 |
|---|---|
| `checkpoints*/`、`cache/`、原始数据、`*.pt` | 体积大；含权重/第三方数据 |
| P2/P2b 数据构建与训练启动脚本（`build_p2b_*`、`build_p2_*`、`gen_sft_cont_eos_mix10b.py`、`build_sft_cont_cache_eos.py`、`build_sft_p2*_mix.py`、`gen_identity_p2*.py` 等） | 强依赖本地 `/mnt/models/data`、`src/video/cache` 与本机实验目录；配方/计数已写进 docs/16–17；为避免把主机绝对路径带入公开仓库未纳入 |
| 公开 benchmark 原始数据（C-Eval/CMMLU/MMLU/GSM8K/HumanEval parquet/CSV） | 体积/许可/再分发问题；下载与放置方式见 docs/18 |
| `blind_chunks/`、逐评判员原始 CSV、`rft_math_pilot_accepted.jsonl`（n=500 大样本未完成） | 中间产物；最终 `scoring_blind.csv`、`rft_math_pilot_n120.json` 已保留 |
| 旧 16L 线中间结果、源仓库 AGENTS.md/运维脚本 | 与 12-19/12-27 相同；继续排除 |
| 未完成/空的 `moss_p2b_multi` 等中间数据 | 无结果/无价值 |

### 8.4 验证

- `python -m py_compile scripts/eval_public_bench.py scripts/rft_math_pilot.py` 通过；`--help` 可打印；
  新脚本无 `/mnt/models`、`src/video` 绝对路径；`bash -n` 未新增 shell 脚本。
- 文档链接检查：README + docs 全部 `.md` 相对链接 0 断链；新文档中的结果路径指向 `results/eval/...`。
- `find` 无 >5 MB 文件；无 `.pt/.bin/.safetensors` 权重；无 API key/密码模式（沿用前轮扫描）。
- 本轮未重跑 P2b 训练/公开 benchmark/RFT（结果与日志来自实际运行，见 docs/17–19 与 results/）；
  未在目标仓库内实跑 `eval_public_bench.py`（缺少 `data/bench` 与权重，且权重不随仓库分发）；只在原机运行过同名脚本并产出已收录结果。
- 提交：`1a5ddba feat(sft): 同步 P2b、公开 benchmark 与 436M 冻结记录`，已 push 到
  `git@github.com:ningshancheng/v100-mini-llm.git` 的 `main`（`07297cb..1a5ddba`）。
- `llm-web` 保持 active（0.0.0.0:8770），默认模型 P2b；未重启/停止服务；本轮未改运行时服务。

### 8.5 待确认/后续

1. `REVIEW.md` 是否公开前删除（沿用前轮建议）；`FREEZE.md` 是否保留在公开仓库（当前保留，作为冻结声明）。
2. 是否启动“Qwen2.5-0.5B/0.6B 同题对照”（本地、不租卡）；若启动，需新增 HF/transformers 推理/评测适配与 P2b 数据重分词。
3. 是否把 P2/P2b 数据构建脚本整理成去绝对路径的“可复现版”再补入目标仓库；当前仅文档记录配方。
4. 公开 benchmark 若要对标官方榜单，需换 lm-evaluation-harness/官方 prompt 与 5-shot 设置；当前分数只作定位。


## 9. 2026-12-29 部署工作台并入：域名测试台（阿里云 ECS + Tailscale + Nginx）

**用户指示**：2026-12-29 晚 “把部署工作台放到跟训练模型同一个代码仓 `/mnt/models/v100-mini-llm`”。
此前部署方案写在源仓库 `LLMs-Zero-to-Hero/deploy/`；本轮把它并入目标仓库并切到本仓库的 web 服务。

### 9.1 改动

| 类别 | 内容 |
|---|---|
| 部署工作台 | 源仓库 `deploy/` → 本仓库 `deploy/`：`README.md`（架构/DNS/ECS/Tailscale/Nginx/证书/Basic Auth/SSE/验证/运维/排障/备选/费用）、`setup-aliyun-gateway.sh`、`setup-local.sh`、`verify.sh`、`nginx/*.template`、`systemd/llm-web.service` |
| web | `web/server.py` 增加 `/healthz`（无鉴权，`{"ok":true,"models":N}`；不加载模型）；默认模型已为 P2b（`checkpoints_sft_p2b_mix_32k/sft_step55114.pt`） |
| 运行方式 | 本机 `llm-web` 的 systemd 用户单位改为 `WorkingDirectory=/mnt/models/v100-mini-llm`、`ExecStart=.../web/server.py --host 0.0.0.0 --port 8770`；已 `daemon-reload` + 重启并验证 |
| 权重 | 根目录 `checkpoints_*` 软链指向训练仓库 `src/video/checkpoints_*`（不进 Git）；`.gitignore` 由 `/checkpoints*/` 改为 `/checkpoints*` 以忽略软链；当前列出 8 个模型 |
| 文档 | README 增加“部署到自己的域名”小节；FREEZE 更新运行方式；`deploy/README.md` 为目标仓库定制（仓库路径、模型 id、软链、8 模型、`/healthz`） |
| 脚本适配 | `setup-local.sh`/`verify.sh` 的模型 id 改为目标仓库约定；`setup-aliyun-gateway.sh` 仍用同一套 Nginx/Tailscale 方案；域名/ECS 待用户提供信息后执行 |

### 9.2 验证（本机侧）

- `py_compile web/server.py` 通过；`bash -n deploy/*.sh` 通过；文档链接 0 断链（沿用检查）。
- 本机 `llm-web` active，`WorkingDirectory=/mnt/models/v100-mini-llm`；`/healthz` 返回 `{"ok":true,"models":8}`；
  `/api/models` 含 `checkpoints_sft_p2b_mix_32k/sft_step55114.pt`；`/app.js` 的 `DEFAULT_MODEL` 为目标仓库路径；
  `/api/generate`（P2b，chat，SSE）实测返回正常；`tailscale serve` 仍代理 8770，tailnet 入口正常。
- 未在阿里云 ECS 上执行任何操作（没有 ECS IP/SSH/域名信息）；DNS/安全组/证书/网关配置需下一步执行。
- 本轮部署文件只做本地提交，**未 push**（用户本轮未要求推送；按 AGENTS 规则等待明确指令）。

### 9.3 待用户提供/下一步

1. 域名/子域名（如 `llm.example.com`）、ECS 公网 IP、SSH 登录方式（或由用户在 ECS 上执行脚本）、ECS 系统/地域/ICP 备案情况、Tailscale 是否已加入同一 tailnet、Basic Auth 用户名。
2. 确认后：阿里云 DNS 添加 A 记录 → ECS 运行 `deploy/setup-aliyun-gateway.sh` → `deploy/verify.sh` 验证 → 可切换/新增 `llm.<域名>`。
3. 是否把本轮 `deploy/` 变更 push 到 GitHub（需用户明确指令）。


## 10. 2026-12-31 上线同步：域名测试台 + 训练结果公开

**用户指示**：“https://ningshancheng.top 我已经部署上了。你同步到 github 吧。训练结果供他人访问”。

### 10.1 本轮改动

| 类别 | 内容 |
|---|---|
| 部署提交 | `8584d69 feat(deploy): 将部署工作台并入 v100-mini-llm 并切换本机 web`（§9）推送到 `origin/main` |
| 训练结果汇总 | 新增 `RESULTS.md`（内部 400/公开 benchmark/RFT/数据配方/文件入口/边界） |
| 站点结果页 | 新增 `web/static/results.html`（`/results.html`）；`index.html` 侧栏增加“训练结果 / 报告”“GitHub 仓库”链接 |
| README/部署文档 | README 增加“在线测试台与训练结果”；`deploy/README.md` 记录 2026-12-31 线上状态（Cloudflare 前置、公开访问、P2b 默认、`/results.html`） |
| 提交 | `25bc522 docs(results): 增加训练结果页与在线访问入口`；随后本 REVIEW 提交；均已 push `origin/main` |

### 10.2 线上验证（2026-12-31，UTC）

- DNS：`ningshancheng.top` 解析到 Cloudflare（104.21.43.189 / 172.67.184.77），`www` 也返回 200；TLS 证书 Let's Encrypt（CN=ningshancheng.top，至 2027-03-29）。
- `GET https://ningshancheng.top/` 200（标题 V100 Mini-LLM — 本地模型测试台）；`/healthz` 200 `{"ok":true,"models":8}`；
  `/api/models` 200（含 P2b）；`/app.js` 的 `DEFAULT_MODEL` 为 `checkpoints_sft_p2b_mix_32k/sft_step55114.pt`；
  `/api/status` 显示 P2b 已加载在 cuda；公开 `/api/generate` P2b chat 冒烟正常；`/results.html` 200。
- **当前线上为公开访问（无 Basic Auth）**：`/api/models`、`/api/generate` 未鉴权即可访问；这是“供他人访问”的当前状态。
  如需限制：在 Nginx 重新启用 `auth_basic` 或 Cloudflare Access；不要暴露 8770。`HEAD /` 由 Python 服务返回 501（浏览器 GET 正常）。
- GitHub：仓库公开可读（`https://github.com/ningshancheng/v100-mini-llm` 200）；`raw` 的 `RESULTS.md`、`deploy/README.md`、
  `web/static/results.html` 均 200；`origin/main` 已到 `25bc522`（随后 REVIEW 提交继续 push）。
- 权重仍不随仓库分发；`checkpoints_*` 软链仅本机存在，已被 `.gitignore` 忽略。

### 10.3 待确认

1. 线上是否保持公开（当前是）或加回 Basic Auth / Cloudflare Access；如需加到 `deploy/README` 已有方案，但线上 Nginx 配置不在本机，需 ECS 侧执行。
2. GitHub 仓库公开范围是否合适（`REVIEW.md` 建议公开前删除；`FREEZE.md`/`RESULTS.md` 当前保留）。
3. 训练结果页是否要加更多内容（如训练曲线、逐题输出）；目前链接到 GitHub `results/`。
