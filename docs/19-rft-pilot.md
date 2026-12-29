# RFT 验证器小试点：MathInstruct 选择题（2026-12-29）

> 目的：在 P2b 上实测“采样 N 个候选 → 验证器按标准选项字母判对 → 只保留正确”的 acceptance，判断是否值得做 RFT SFT。
> 结论：**candidate acceptance 仅 13.3%，67.5% 的题 4 个候选全错；at-least-one 32.5%。在这版 436M/10B base 上，RFT 产出效率低，
> 不建议现在投入大规模 RFT SFT；公开 benchmark 的 near-chance 也说明数学基础太弱。**

## 1. 设置

- 模型：P2b（`checkpoints_sft_p2b_mix_32k/sft_step55114.pt`）。
- 题目池：MathInstruct 中文选择题（题干含 (A)(B)、标准答案可抽出 A–E 字母的题；共 56,848 题可用）；
  **排除 P2b 训练用过的 45k MathInstruct 样本**、排除 160+隐藏题 prompt；随机抽 120 题（另一次 500 题跑到 400 题时被手动停止，用于交叉验证）。
- 采样：每题 N=4 个候选；temperature 0.8，top-k 50，max_new 64；chat template；prompt 要求只输出选项字母。
- 验证器：从输出中取第一个 A–E 字母，与标准答案字母比较（准确率口径；未检查推理过程/解释质量）。
- 脚本：`scripts/rft_math_pilot.py`；结果：`results/eval/rft-pilot/rft_math_pilot_n120.json`、`rft_math_pilot_accepted_n120.jsonl`；
  大样本进度日志：400/500 时 at-least-one 35.5%、candidate acceptance 14.4%（未落盘 summary，终止于 400/500）。

## 2. 结果（n=120，N=4，共 480 候选）

| 指标 | 值 |
|---|---:|
| candidate acceptance | **13.33%**（64/480） |
| at-least-one correct | **32.5%**（39/120） |
| 4 个候选全错 | **67.5%**（81/120） |
| 正确候选数分布 0/1/2/3/4 | 81 / 23 / 9 / 5 / 2 |
| 标准答案分布 A/B/C/D/E | 22/21/37/24/16 |
| 生成耗时 | 120 题 ×4 候选 ≈ 6.9 分钟（单卡；4090 级） |
| 大样本交叉验证（0–400 题） | at-least-one 35.5%，candidate acceptance 14.4% |

- 约 **2/3 的题连 4 个候选都没有一个正确**；每题平均只能筛出 0.53 个正确候选。
- 想凑 1 万条 accepted，需要约 4.8 万个候选生成（约 75k 题 ×N? 实际：10k/0.133≈75k 候选；按每题 4 个约 19k 题），
  按实测 ~0.17s/候选（单卡竞争下）约 3.5h 生成；若用 2 卡并行约 2h，但还要验证/清洗/训练；收益不明确。
- 验证器只查字母：accepted 里仍有“蒙对/表述差”的样本；RFT 后还需过滤；不能保证推理质量。
- 与公开 benchmark 吻合：GSM8K 0.7–2%、MMLU 23%、C-Eval/CMMLU 24–27%；**base 数学/知识本身接近随机**。

## 3. 判断

- **RFT 方法本身可行**（采样→验证→筛选流程已跑通，accepted JSONL 可导出）；
  但在当前 base 上 **candidate acceptance 低、全错题多、收益上限小**；如果做，只能作为小规模验证/数据增补（1–2k 条），
  不足以把 hidden 数学从 9.7 拉到 11+ 或让 public 上台阶。
- 公开 benchmark + RFT pilot 合起来说明：**再在 436M/10B 上做 SFT/RFT 的边际收益已经很低**；
  把时间花在“换强数据 base / 换更大 GPU + 1.5–3B”更划算。
- 若仍要 RFT：
  - 优先用 **MathInstruct 选择题 + 简单数值题**；N=8、只保留 1 个；接受率 13% → 目标 2–3k 条；
  - 验证器加“输出必须含一个字母且只含一个字母/格式”过滤，减少蒙对；
  - 与 P2b 数据混合时控制占比（如 3–5%），避免风格偏移；
  - 训练后重点看隐藏数学/代码与 public benchmark（预期小幅，不期待翻盘）。

## 4. 目标仓库复现

数据不随仓库分发；需准备 `data/p2/mathinstruct/mathinstruct-zh.parquet`、排除清单
`data/p2/p2b_mathinstruct.jsonl`（P2b 训练用过的 45k 题）与 `results/eval/hidden_prompts.jsonl`：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/rft_math_pilot.py \
  --model "checkpoints_sft_p2b_mix_32k/sft_step55114.pt" \
  --n 120 --num 4 --max-new 64 --temp 0.8 \
  --out runs/rft_math_pilot_accepted.jsonl --summary runs/rft_math_pilot.json
```

- 该脚本只做 acceptance 测量与 accepted 样本导出，不启动 SFT；验证器只比选项字母，不审查推理质量。
- n=500 的大样本可继续运行；本次在 400/500 时因耗时被手动停止，结果与 n=120 一致（14.4% / 35.5%）。
