# results/ 说明

这里是**精选的历史产物**，不是原仓库 `runs/` 的整目录复制。原始报告、日志、CSV 保留当时的
目录名与绝对路径（`/mnt/models/LLMs-Zero-to-Hero/...`）；新的复现命令使用 `results/` 下的路径。
`results/` 中的模型输出/评测文本为实验证据，部分含复读、事实错误或旧身份模板，不代表真实观点。

## 1. 目录

| 路径 | 内容 | 来源（原仓库） |
|---|---|---|
| `figures/pretrain_6l_full.png` | 6L 全量训练/验证曲线（含 3 次重启） | `runs/loss_final_305k.png`，**已用新脚本重绘** |
| `figures/pretrain_6l_12l_16l_full.png` | 6L/12L/16L 全量对比 | `runs/pretrain_6l_12l_16l_full.png`，**已重绘** |
| `figures/pretrain_12l_vs_6l.png` | 12L 2h pilot vs 6L 同 token/同墙钟 | `runs/pretrain_12l_vs_6l.png`，**已重绘** |
| `figures/pretrain_6l_12l_16l_8h.png` | 16L 8h pilot 历史快照（标题为原品牌） | `runs/pretrain_6l_12l_16l.png` |
| `figures/pretrain_32k_32l_mix.png` | 32L×1024 混合语料 400k 步训练/验证曲线 | 由 `scripts/plot_pretrain_curve.py` 从 32L 日志重绘 |
| `reports/pretrain_16l_full_report.md` | 6L/12L/16L 汇总表与结论 | 由 `scripts/compare_pretrain_runs.py` 从日志重生成 |
| `reports/pretrain_12l_pilot_report.md` | 12L 2h 对比报告 | 由 `scripts/compare_12l_pilot.py` 重生成 |
| `reports/pretrain_16l_pilot_report.md` | 16L 8h pilot 报告（历史） | `runs/pretrain_16l_pilot_report.md` |
| `reports/pretrain_32l_mix_report.md` | 32L×1024 混合语料 400k 步结果与口径 | 本轮整理 |
| `reports/sft_v2_summary.md` | SFT v2 重训记录与结论 | `runs/sft_v2_summary.md` |
| `reports/sft_penalty_summary.md` | v1 推理侧 penalty/eos 扫描与 A/B | `runs/sft_penalty_summary.md` |
| `reports/sft_penalty_ab_report.md` / `_gen_report.md` | penalty A/B 汇总 | `runs/sft_penalty_ab*_report.md` |
| `eval/sft-v1-38/` | SFT v1 / 旧SFT / 6L base，38 题轮 | `runs/sft_eval_full/` |
| `eval/sft-v1-160/` | SFT v1 / 旧SFT / 6L base，160 题轮 | `runs/sft_eval_v2_160/`（“v2”是题集 v2，不是 SFT v2） |
| `eval/sft-v2-auto/` | SFT v2 自动评测（无盲评） | `runs/sftv2_baseline/` |
| `eval/sft-v3-160/` | 16L-SFT-v3 / 6L-SFT-v1 / 16L-base | `runs/sft_v3_eval_160/` |
| `eval/sft-v4-160/` | 16L-SFT-v3 / 16L-SFT-v4 / 6L-SFT-v1（v4 轮） | `runs/sft_v4_eval_160/` |
| `eval/sft-p2b-160/` | P2b / P2 / mix / 16L，160 题（同轮；640 行） | `runs/p2b_eval_160_all/` |
| `eval/sft-p2b-hidden/` | P2b / P2 / mix / 16L，隐藏 240 题（同轮；960 行） | `runs/p2b_eval_hidden_all/` |
| `eval/sft-p2b-final/` | P2b 合并 400 题汇总/分类/配对胜率/逐题分（4 个 CSV） | `runs/p2b_final_analysis/` |
| `eval/hidden_prompts.jsonl` | 隐藏 240 题（8 类 × 30；0 泄漏） | `runs/sft_hidden_set/hidden_prompts.jsonl` |
| `eval/public-benchmark/` | base/P2b 的 C-Eval/CMMLU/MMLU/GSM8K/HumanEval 结果 JSON 与日志 | `runs/bench_public_*.json`、`bench_gsm1_*.json`、`bench_*.log` |
| `eval/rft-pilot/` | MathInstruct 选择题 RFT 试点 summary + accepted 样本 | `runs/rft_math_pilot_n120.json` 等 |
| `logs/pretrain_6l.log` | 6L 全量原始训练日志 | `checkpoints_full_1x/train.log` |
| `logs/pretrain_12l.log` | 12L pilot 原始训练日志 | `checkpoints_12l_pilot/train.log` |
| `logs/pretrain_16l.log` | 16L 8h pilot + 续训日志 | `checkpoints_16l_pilot/train.log` |
| `logs/gpu_6l.csv` | 6L 训练期间 GPU 采样 | `runs/gpu_checkpoints_full_1x.csv` |
| `logs/pretrain_*_eval.log` | 6L/12L/16L 独立复评与生成样例 | `runs/pretrain_*_eval.log` |
| `logs/sft_v3_train.log` | SFT v3 训练日志 | `runs/sft_v3_train.log` |
| `logs/sft_v3_eval_160.log` | SFT v3 160 题评测日志 | `runs/sft_v3_eval_160.log` |
| `logs/sft_v3_probe.log` | SFT v3 50 步探针 | `runs/sft_v3_probe.log` |
| `logs/pretrain_32k_32l_mix.log` | 32L×1024 混合语料 400k 步原始训练日志 | `runs/pretrain_32k_32l_mix.log` |
| `logs/eval_final_32k_32l_mix.log` | 32L 混合线独立复评 + 生成样例 | `runs/eval_final_32k_32l_mix.log` |
| `logs/pretrain_32k_64l.log` / `logs/pretrain_32k_32l_8h.log` | 32k 线 64L×768 8h、32L×1024 8h 试跑日志 | `runs/pretrain_32k_64l.log` 等 |
| `logs/ab_32k_32l_36l.log` | 32L×1024 vs 36L×1024 2k 步 A/B | `runs/ab_32k_32l_36l.log` |
| `logs/tok32k_mix_train.log` / `logs/build_mix10b_cache.log` | 新 32k 词表训练、10B 混合 cache 构建日志 | `runs/tok32k_mix_train.log` 等 |
| `logs/sft_v4_train.log` / `logs/sft_v4_eval_160.log` | SFT v4 训练与 160 题评测日志 | `runs/sft_v4_train.log` 等 |
| `logs/sft_v4b_probe.log` / `logs/sft_v4b_train.log` | 16L 线 SFT v4b 50 步探针与被 SIGTERM 中断的训练日志 | `runs/sft_v4b_*.log` |
| `logs/sft_v4b_32k_train.log` | 32k 线 SFT v4b 基线（P1-1）训练日志 | `runs/sft_v4b_32k_train.log` |
| `logs/sft_v3_32k_train.log` / `sft_v3v4mix_32k_train.log` | P1 的 v3 重编码 / mix 对照训练日志 | `runs/sft_*_32k_train.log` |
| `logs/sft_p2_mix_32k_train.log` / `sft_p2b_mix_32k_train.log` | P2 / P2b 训练日志 | `runs/sft_p2*_mix_32k_train.log` |
| `data/sft_v4_data_inventory.csv` | v4 数据清单/目标 | `runs/sft_v4_data_inventory.csv` |
| `data/sft_v4_error_taxonomy.csv` | v3 错误分类 | `runs/sft_v4_error_taxonomy.csv` |

> 历史报告中的部分表述（例如 SFT v2 的 epoch 估算、6L 的 Xid/时长、16L 的 72.2h 拆解）
> 已被 `docs/` 修正；以 `docs/` 和本目录 §4 的口径为准。

未纳入：`web_qr_tailscale.png`（可能含内网访问入口）、含 GPU UUID 的 `nvlink_probe_hot.log`、
`loss_curve_checkpoints_full_1x.png`（只到 step 125,600/302,500，已过时）、
`review.md`（AI 评判员长文本，最终报告已汇总）、`checkpoints*`、`cache`、原始数据。

## 2. 各 eval 目录内容

- `outputs.csv`：每条 prompt × 模型的原始输出 + 自动指标（`rep4`、`echo`、`stop_hit`、`chars`、`tps`）。
- `report.md`：自动指标汇总（按模型/类别）。
- `scoring.csv`：未盲的评分模板（列名与 `scoring_blind.csv` 不同，注意别混）。
- `scoring_blind.csv`：A/B/C 匿名盲评表；`blind_mapping.json` 是槽位→模型映射。
- `final_report.md`：原实验的盲评汇总/结论（历史文本）；v3 的 A/B 可由新 `score_sft.py` 复算。

> `sft-v1-160/final_report.md` 的模型名是 `新SFT / 旧SFT / 基座`；`sft-v3-160/final_report.md`
> 的模型名是 `16L-SFT-v3 / 6L-SFT-v1 / 16L-base`；`sft-v4-160/final_report.md` 的模型名是
> `16L-SFT-v4 / 16L-SFT-v3 / 6L-SFT-v1`。不要把不同轮次的绝对分横向比较：v4 轮的 v3 是 12.01，
> v3 轮的 v3 是 11.49（不同评判轮次，不能读成“v3 变好”）。

## 3. 重算/重绘

```bash
# 图 + 报告（需要 matplotlib；此仓库 requirements 已含）
python scripts/plot_pretrain_curve.py
python scripts/compare_pretrain_runs.py
python scripts/compare_12l_pilot.py

# 盲评重算（不覆盖历史 final_report 的话先复制目录）
cp -r results/eval/sft-v3-160 /tmp/sft-v3-160
python scripts/score_sft.py --analyze /tmp/sft-v3-160 \
  --pair "16L-SFT-v3,6L-SFT-v1" --pair "16L-SFT-v3,16L-base" --pair "6L-SFT-v1,16L-base"
```

`score_sft.py` 的 `--boot-seed` 默认 0，可复现原报告的 95% CI（v3 的 82.5%：76.9–87.5）。

## 4. 日志口径提示

- 6L 的 `train.log` 是 3 次 SIGTERM 重启后串起来的；`completion` 行里的 116.6 分钟/319M token
  只是最后一段（292k–305k），不是整轮。整轮 token 数按 305k×24,576 计。
- 6L 首次启动是 302,500 步；172k 后重启才改成 305,000。
- 16L 日志含 8h pilot（37k）+ 续训（268k）两段；纯训练 67.65h。
- SFT v1 没有训练日志；v2 的训练耗时/显存来自总结报告，没有原始日志。
- 独立复评的 “960 样本” 是 960 个 512-token 窗口（491,520 token），不是 960 条对话。
- 训练 eval 是 1,200 个窗口；与独立复评是同一 val split、不同子样本。
- **32L 混合线：训练 eval 与独立复评差异较大**（3.0867 vs 3.2654）。原因不是 bug：
  训练 20-batch 快速 eval 只覆盖最前面 122,880 token（即 240 个窗口，复算精确等于 3.0867）；
  同一模型在 245,760 token 上为 3.1329、491,520 token 上为 3.2654。验证区（最后 200M token）
  内容异质性大；**最终质量以 3.2654 为准**。图仍按训练日志的 3.0867 画。
- SFT v4 的 160 题中出现 16 条空输出，根因是本地数据 20,677 行空 assistant；v4b 已重建数据
  （过滤计数见 `docs/07-sft-v4-next.md`），但训练在 step 400 被 SIGTERM 中断，无 checkpoint；
  `sft-v4-160` 只对应 v4，不代表 v4b。


## 5. 2026-12-29 增补（P2b / 公开 benchmark / RFT）

- `eval/sft-p2b-160/`、`eval/sft-p2b-hidden/`：P2b 轮同轮对比（P2b、P2、mix、16L）；
  `final_report.md` 为 `score_sft.py --analyze` 生成；`scoring_blind.csv` 已合并 4/8 个 AI 评判员；
  `blind_mapping.json` 是槽位→模型映射。**不同轮次绝对分不可比**（P2b 轮 vs P2 轮 vs P1 轮）。
- `eval/sft-p2b-final/`：合并 160 + 隐藏 240（n=400）的逐题分、模型汇总、分类、A/B 配对；`p2b_ab_pairs.csv` 含 bootstrap 95% CI。
- `eval/public-benchmark/`：base 与 P2b 的 C-Eval（1,346）、CMMLU（500）、MMLU（500）、GSM8K（150，0-shot 与 1-shot）、
  HumanEval（80）结果；**自写脚本，非官方 harness；512 上下文导致 MMLU 约 1 shot、GSM8K 0–1 shot**；
  只是定位，不是榜单分数；数据不随仓库分发。
- `eval/rft-pilot/`：MathInstruct 选择题 n=120、N=4 的 acceptance 试点；accepted 样本仅用于分析，未做 RFT SFT。
- 权重不随仓库分发；checkpoint 只在原机 `src/video/checkpoints_sft_p2b_mix_32k/sft_step55114.pt`（hash 见 [FREEZE.md](../FREEZE.md)）。
- 历史报告中的绝对路径以原仓库为准；本目录保留原报告文本与 CSV 文件名，不做重写。
