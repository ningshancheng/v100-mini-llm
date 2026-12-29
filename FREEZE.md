# 436M 训练线冻结记录（2026-12-29）

**状态：已冻结。** 不再在 436M / 10B token / 512 上下文的 base 上追加预训练、SFT 或 RFT。
P2b 为这条线的最终版本，`llm-web` 默认模型为 P2b；后续若要提升公开知识/数学/代码，走“换强 base / 换更大 GPU”，不再堆 436M。

## 最终模型

| 项 | 值 |
|---|---|
| 模型 | 32L×1024（436.2M），`zh32k_mix_v1`，512 上下文，基础模型 10B token |
| 最终 checkpoint | `checkpoints_sft_p2b_mix_32k/sft_step55114.pt`（原实验目录 `src/video/checkpoints_sft_p2b_mix_32k/`） |
| 大小 / 步数 | 4.9 GB / 55,114 步（1 epoch） |
| SHA-256 | `fbbc32acb4dbc9d1667d930c52c2b484bcd9daece675ae5b622f3c8abf915a8b` |
| 训练结束 | 2026-12-29 05:05:30 UTC（北京时间 13:05），rc=0，纯训练 5h23m，Xid 0 |
| 最终训练 loss / 训练 eval | 1.8554 / 54k eval **1.6427** |
| 默认位置 | `web/static/app.js` 的 `DEFAULT_MODEL` = `checkpoints_sft_p2b_mix_32k/sft_step55114.pt`；`llm-web` 由本仓库 `web/server.py` 提供（8770） |

> 权重不随本仓库分发；checkpoint 只保留在本机 `src/video/checkpoints_sft_p2b_mix_32k/`（`sft_step55114.pt` + `sft_latest.pt`），
> 中间 20k/40k 已清理。已在 2026-12-28/29 切换为默认；浏览器若缓存旧选择，请刷新或在模型下拉选 P2b。
> 回退：`checkpoints_sft_v3/sft_step58291.pt`（16L-SFT-v3，历史最强 16L）或本线 `P2`（`checkpoints_sft_p2_mix_32k/sft_step51422.pt`）。

## 冻结时状态

- 训练/eval 单元：无 `llm-sft-*`、`bench-*`、`rft-*` 在运行；`llm-web` active（由本仓库 `web/server.py` 提供）；定时进度任务已删除。
- 未启动新的 RFT SFT：MathInstruct 试点的 candidate acceptance 仅 13.3%、全错题 67.5%，产出效率低（见 [19-rft-pilot.md](docs/19-rft-pilot.md)）。
- 未租 GPU；未把 436M 继续扩预训练；未换 base（换 base 的对照尚未开始）。
- 部署工作台已放入本仓库 `deploy/`；本机 `checkpoints_*` 软链指向权重（不进 Git）；域名/ECS 部分待你提供信息后执行。

## 最终结果（同轮口径）

- 内部 400 题（160 固定 + 240 隐藏）：P2b **12.55/20**（P2 12.40 / mix 12.38 / 16L 11.50）；A/B vs 16L **62.4%**，vs P2 51.9%、vs mix 53.1%（后两者统计打平/仅略优）。
- 160 题：**13.81**；隐藏 240：**11.72**；stop 70.0%（160 72% / 隐藏 68%）；续写 stop 100%；minimind 身份残留 0。
- 公开 benchmark（自写脚本，非官方 harness）：C-Eval **26.15% / 24.67%**、CMMLU **24.0% / 27.0%**、MMLU **23.0% / 23.4%**、GSM8K **0.67–2.0%**、HumanEval **0/80**（base / P2b）。
  → 公开知识/数学/代码在随机/地板附近；SFT 只改善短对话/格式/stop/续写，不增加知识。
- 天花板结论：[20-model-ceiling.md](docs/20-model-ceiling.md)；租卡费用：[21-rental-cost-estimate.md](docs/21-rental-cost-estimate.md)。

## 下一步（未执行，待决定）

1. **推荐**：用 Qwen2.5-0.5B-Instruct / Qwen3-0.6B 做同题对照（本地 2×V100，不租卡）；若明显更好，再用 P2b 数据给强 base 做 SFT/继续预训练。
2. 若要从零训更强一代：1.5B/300B token 预算约 ¥6–13 万（3–5 周，8 卡），且需数据/配方/评测投入；不要为复现 436M 或追平 18T 数据租卡。
3. 不再做的事：436M 上大规模 RFT/SFT、为“再涨一点内部 160”租卡、从零追平 Qwen2.5-0.5B 的 18T 数据。
