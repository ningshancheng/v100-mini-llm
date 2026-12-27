# 评测：固定题集、自动指标与 AI 盲评

> 这条工作线的评测分两层：**预训练**看独立验证集 loss/ppl 与生成样例；
> **SFT**看固定 160 题的自动指标、A/B/C 盲评分与配对胜率。
> 所有 SFT 评分都是 **AI 初评，不是人工复评**。

## 1. 预训练评测

- **独立复评**：`scripts/eval_final.py`。验证集取 token 流的最后 2%（`val_ratio`，默认 0.02），
  取前 `240 batch × bs4 × 512` = **960 个窗口 / 491,520 token**；loss 为 token 平均交叉熵，
  `ppl = exp(loss)`，`bits/token = loss / ln2`。
- **训练中 eval**：每 2,000 步抽 1,200 个窗口（6L 50×12×2×512；12L/16L 75×8×2×512）。
  与独立复评是同一 val split、不同子样本，数值差 0.001–0.002 属于抽样差异。
- **生成样例**：6 个 prompt × 2 次采样，temp 0.8 / top-k 50 / 120 token；仅作能力边界展示，
  不是质量指标。
- 结果见 [03-pretraining.md](03-pretraining.md)；原始日志见 `results/logs/pretrain_*`。

## 2. SFT 评测设计

固定题集 `scripts/sft_eval_prompts.jsonl`：**160 条 = 8 类 × 20 条**：

| 类别 | 条数 | 目的 |
|---|---:|---|
| 自我介绍 | 20 | 是否知道“自己是助手”，是否残留旧身份 |
| 中文常识 | 20 | 事实类（允许错，主要看是否胡说） |
| 中文写作 | 20 | 诗/文案/邮件/改写等体裁 |
| 代码 | 20 | 写函数、解释概念、SQL |
| 数学推理 | 20 | 简单算术/代数，是否有步骤 |
| 指令遵循 | 20 | 翻译、JSON、表格、分步、拒绝有害请求 |
| 多轮对话 | 20 | 是否记得上下文 |
| 续写退化 | 20 | 纯续写，检查 SFT 是否伤害 base 能力 |

首轮 38 条题集保留在 `scripts/sft_eval_prompts_v1_38.jsonl`；160 条用于 v2/v3 轮。

### 自动指标

`scripts/eval_sft.py`：temp=0.7、top_k=50、max_tokens=120、每题 1 次、seed 1024、单卡。

| 指标 | 定义 | 方向 |
|---|---|---|
| `rep4` | 字符 4-gram 重复率 = 1 − 不同 4-gram / 总数 | 越低越好 |
| `echo%` | 是否回显用户提问 | 越低越好 |
| `stop%` | 是否生成到 `<|im_end|>` 结束（而非撞 max_tokens） | 越高越好 |
| `chars` | 平均输出字数 | 看是否合理 |
| `tps` | 生成速度 | 稳定性参考 |

自动指标只能筛掉明显退化（复读、不回显、不结束）；**正确性/相关性必须人工或 AI 评分**。

### 盲评与 A/B

- `eval_sft.py` 产出 `outputs.csv` 与空的 `scoring.csv`；`score_sft.py --make-blind` 生成
  `scoring_blind.csv`（A/B/C 槽位每题随机，隐藏模型名）与 `blind_mapping.json`。
- 评分 4 维、1–5 分：`rel`（相关性）、`flu`（流畅度）、`corr`（正确性）、`fmt`（格式）；
  总分 20。评分时看盲表，评完用 `--analyze` 还原并统计。
- A/B 胜率：按每题 4 维总分比较，胜=1、平=0.5、负=0；bootstrap 95% CI。
  脚本默认使用与历史报告一致的 `--boot-seed 0`；可用 `--pair A,B` 指定方向。
- **不要把 `winner` 列单独读**：槽位是随机打乱的，`winner=A` 不等于某个模型赢；
  用 `penalty_won` 等已还原列或汇总表。

## 3. 盲评轮次与可比性

| 轮次 | 题集 | 模型 | 评判员 | 总分/20 |
|---|---|---:|---|---|
| 38 题轮 | 38 | 6L-SFT-v1 / 旧SFT / 6L base | 1 个 AI | 8.05 / 7.34 / 6.16 |
| 160 题轮（SFT v1 评测） | 160 | 6L-SFT-v1 / 旧SFT / 6L base | 1 个 AI | 8.06 / 7.07 / 6.33 |
| 160 题轮（v3 轮） | 160 | **16L-SFT-v3 / 6L-SFT-v1 / 16L-base** | **4 个 AI** | **11.49 / 8.13 / 7.62** |
| 160 题轮（v4 轮） | 160 | **16L-SFT-v3 / 16L-SFT-v4 / 6L-SFT-v1** | **4 个 AI** | **12.01 / 11.26 / 8.97** |

**可比性规则：**

- 只能比**同轮**的模型：同一题集、同一评判员/轮次。
- 同一模型跨轮也会漂移：6L-SFT-v1 在 160 题轮 8.06、v3 轮 8.13；不能拿 11.49 去和 8.06 比。
- 6L base（6.33）与 16L base（7.62）是不同基座，不能当“同模型跨轮”。
- 38 题轮与 160 题轮的模型集合相同，但题集不同；A/B 也不可直接比样本量不同的 CI。
- v4 轮（2026-12-19）：v4 vs v3 A/B **46.6%**（39.7–53.4%，55 胜/39 平/66 负），
  v4 vs 6L-SFT-v1 72.2%，v3 vs 6L-SFT-v1 80.0%；v4 未能超过 v3，**v3 仍是默认候选**。
  v4 在中文常识回退（7.70 vs 13.40），根因是空 assistant 数据；详见
  [07-sft-v4-next.md](07-sft-v4-next.md)。v4 轮与 v3 轮的绝对分不可跨轮比较（12.01 vs 11.49
  是不同轮次/评判员的结果，不能读成“v3 变好了”）。

## 4. 推理侧惩罚（只在 6L-SFT-v1 上验证）

推理时加重复惩罚/结束偏置，不改模型权重：

| 配置 | rep4 | stop% |
|---|---:|---:|
| baseline | 0.212 | 33% |
| penalty 1.10 + eos_bias 2.0 | 0.096 | 43% |
| penalty 1.15 | 0.055 | 24% |

160 题盲 A/B（v1+penalty vs v1 baseline）：

| 配置 | 胜/负/平 | 胜率 | 95% CI | 结论 |
|---|---:|---:|---|---|
| scope=all（连 prompt token 一起罚） | 83 / 64 / 13 | 55.9% | 48.4–63.1% | 不显著 |
| **scope=gen（只罚生成 token）** | 97 / 49 / 14 | **65.0%** | 57.8–71.9% | 显著 |

结论：`repetition_penalty=1.10, eos_bias=2.0, penalty_scope=gen` 是当前最佳推理默认，
已部署到 Web（`web/server.py`）。**这不是 v3 的评测配置**：v3 的 160 题用
`penalty=1.0, eos_bias=0.0`（无惩罚）；v3 没有做惩罚扫描。

## 5. 主要结果与限制

**结果：**

- 16L-SFT-v3 对同轮 6L-SFT-v1：rep4 0.212→0.088、stop 33%→73%、AI 8.13→11.49、
  A/B 82.5%（76.9–87.5%）。
- 提升主要在流畅度、格式、对话结构、指令遵循；相对 16L base，续写退化是 SFT 的代价。
- 正确性仍是短板：v3 的 corr 均分 2.00/5，代码 7.90/20；v4 错误分类见
  [07-sft-v4-next.md](07-sft-v4-next.md)。

**限制（必须一并阅读）：**

1. **AI 初评 ≠ 人工**：v1/v2 单 AI、v3 四 AI；没有人工复评、没有 rater 一致性统计；
   不同轮次绝对分不可比。
2. **单次采样**：每题 1 次、max_tokens=120；stop% 受截断影响（v2 在 300 时 stop 69%，
   v3 没有 300 复测）；没有多 seed/多温度稳定性测试。
3. **题集污染未审计**：160 题是固定自编题集，未记录与 SFT 数据的去重/污染检查；
   无法完全排除“见过类似题”。
4. **正确性受容量限制**：0.28–0.35B 总参数、约 42–113M 块参数、512 上下文，
   事实/数学/代码错误是系统性的；SFT 不能解决容量上限。
5. **身份残留**：18/20 自我介绍仍出现 minimind；属于训练数据问题，不是评测误差。
6. **数据质量**：外部 SFT 数据只做 token 级截断/复读过滤，未逐条人工质检；
   512 上下文导致长代码/长答案被截断丢弃（CodeFeedback 93.4% >512）。
7. **SFT v1 无训练日志**；v2 无 AI 盲评；v3 的 val_loss 是新 val、30-batch 抽评，
   不能与 v1/v2 的旧 val 全量值比较。
8. **6L 的 3 次重启原因未记录**；训练 eval 与独立复评的窗口抽样不同。
9. **SFT v4 已训练但回退，v4b 训练被中断**：v4 只完成一轮 160 题评测；v4b 数据已重建但无 checkpoint、
   无评测，因此无法回答“修掉空 assistant 后是否能超过 v3”。

## 6. 复现

```bash
# SFT 自动指标（多模型）
python scripts/eval_sft.py \
  --ckpt "16L-SFT-v3=checkpoints_sft_v3/sft_step58291.pt" \
  --ckpt "6L-SFT-v1=checkpoints_sft_full/sft_step12000.pt" \
  --ckpt "16L-base=checkpoints_pretrain_16l/ckpt_step305000.pt" \
  --out runs/sft_v3_eval_160

# 盲评表
python scripts/score_sft.py --make-blind runs/sft_v3_eval_160
# 填分后汇总（复现 v3 的主对比）
python scripts/score_sft.py --analyze runs/sft_v3_eval_160 \
  --pair "16L-SFT-v3,6L-SFT-v1" --pair "16L-SFT-v3,16L-base" --pair "6L-SFT-v1,16L-base"
```

历史产物：`results/eval/sft-v3-160/`、`results/eval/sft-v4-160/`、`results/eval/sft-v1-160/`、`results/eval/sft-v1-38/`。
其中 `sft-v1-160` 对应原目录 `sft_eval_v2_160`（目录名的“v2”指**题集** v2，不是 SFT v2）。
`results/eval/sft-v2-auto/` 是 SFT v2 的自动评测，没有盲评。

> 数字交叉核对、矛盾点与不可验证项见 [REVIEW.md](../REVIEW.md) §2；各产物口径见
> [results/README.md](../results/README.md) §4。
