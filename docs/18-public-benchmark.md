# 公开 benchmark 实测定位（2026-12-29）

> 目标：用公开基准给 436M/10B/512 的 base 与 P2b 一个外部坐标，回答“能力上限在哪里”。
> 结论：**C-Eval/CMMLU/MMLU 都接近随机（25%）；GSM8K 0.7–2%；HumanEval 0/80。base 与 P2b 在公开知识/数学上都在“地板”附近，
> SFT 没有增加知识；内部 160 的 13.81 只反映短中文对话/格式能力，不能外推到公开知识。**
> 详细数据：`results/eval/public-benchmark/bench_public_base.json`、`bench_public_p2b.json`、`bench_gsm1_base.json`、`bench_gsm1_p2b.json`；
> 脚本：`scripts/eval_public_bench.py`；原始数据：`/mnt/models/data/bench/`。

## 1. 结果

| 基准 | 本模型 base | 本模型 P2b | 随机/参考 | 对比：SmolLM2-360M-Instruct | 对比：Qwen2.5-0.5B-Instruct |
|---|---:|---:|---:|---:|---:|
| C-Eval（中文，val 1,346） | **26.15%** | **24.67%** | 25% | — | — |
| CMMLU（中文，500 抽样） | **24.0%** | **27.0%** | 25% | — | — |
| MMLU（英文，500 抽样） | **23.0%** | **23.4%** | 25% | **32.8%**（instruct）/35.8%（base） | **31.7%**（instruct）/33.7%（base） |
| GSM8K（150 抽样，0-shot） | **0.67%**（1/150） | **0.67%**（1/150） | — | **7.43%** | **26.8%** |
| GSM8K（150 抽样，1-shot） | **2.0%**（3/150） | **1.33%**（2/150） | — | — | — |
| HumanEval（80 抽样，pass@1） | **0.0%**（0/80） | **0.0%**（0/80） | — | — | — |

- MC 基准随机 = 25%；C-Eval 4.2/4.0 shots、CMMLU 4.94/4.89 shots、MMLU 1.22/1.10 shots（512 上下文放不下 5-shot MMLU，自动减 shot）。
- GSM8K 受 512 限制基本只能 0-shot（P2b 1-shot 平均 shots=0，base=0.21）；strict exact-match、greedy、max_new=160。
- 与 P2b 相比，base 的 C-Eval +1.5pp、P2b 的 CMMLU +3.0pp、MMLU +0.4pp、GSM 互有 1 题之差、HumanEval 同为 0；
  **均在抽样噪声范围内**；SFT 没有带来公开知识/数学/代码的可见提升。

## 2. 口径与局限（必读）

- 自写评测脚本，不是 lm-evaluation-harness / 官方 harness；**不能与榜单数字严格对齐**。
- 512 上下文导致 MMLU 只能约 1 shot（公开数多为 5-shot）；GSM8K 只能 0–1 shot（公开数 5-shot）；
  因此我们的公开分是“偏保守”的；但 C-Eval/CMMLU 已经 4–5 shot 仍近随机，说明知识/推理短板是真实的。
- base 用 raw few-shot prompt；P2b 用 chat template（system 无）；MC 用选项字母 log-likelihood 选最大；
  GSM8K 用 exact numeric；HumanEval 80/164 子集、greedy 200 token、5s 超时执行测试。
- 参考数字来自 SmolLM2-360M 模型卡对比表（base/instruct 的 MMLU cloze 与 GSM8K 5-shot）、Qwen2.5 blog（18T token）。
- 样本量：C-Eval 1,346（±~2.5pp）、CMMLU/MMLU 各 500（±~3.7pp）、GSM 150（±~2–3pp）、HumanEval 80。
  所以 base 与 P2b 的差异不可过度解读；“都在随机线附近”是稳健结论。

## 3. 结论：上限被实测确认

1. **公开知识 = 地板**：C-Eval 26.2/24.7、CMMLU 24.0/27.0、MMLU 23.0/23.4，全部与 25% 随机不可区分；
   比 SmolLM2-360M-Instruct（MMLU 32.8）和 Qwen2.5-0.5B-Instruct（31.7）低约 8–10 个百分点。
   这与“预训练 10B vs 4T–18T token”的差距一致；**MMLU 1-shot vs 5-shot 只能解释一部分，不能解释全部差距**。
2. **数学/代码 = 地板**：GSM8K 0.7–2%（SmolLM2 7.43、Qwen 26.8）；HumanEval 0/80；模型在生成式数学/代码上
   基本没有可用的泛化能力；内部 160 的数学/代码分（12.8/12.2）只是短题/模板化任务上的“看起来会一点”。
3. **SFT 的作用边界**：P2b 相对 base 提升的是内部 160（13.81 vs base 内部约 7.8）、stop/续写/格式/身份/短对话；
   公开知识/数学/代码几乎不变（甚至噪声内略降）。这再次说明：**SFT 改行为，不创造知识**。
4. **RFT 的预期**：在公开数学/代码近乎随机、内部数学也只有 9.7–12.8 的 base 上，self-sampling 的 acceptance 会很低
   （数学选择题可能仅个位数到十几个百分点；开放数学/代码更低），能筛出的样本很少，**RFT 小试点的上限收益有限**。
   若仍要做，只能验证“verification/接受率”流程，不宜期待 public benchmark 大幅提升。

## 4. 建议（按目标分叉）

- **目标 A：继续做“小模型/本地中文短助手”**：接受公开知识/数学/代码在地板的事实；保留 P2b 为默认；
  后续只做写作/身份/续写/stop 这类“行为”优化，不再为“知识/数学”堆 SFT 或 RFT；内部 160/隐藏继续作为体验指标。
- **目标 B：要公开 benchmark 上一个台阶**：
  1. 换强数据 base：Qwen2.5-0.5B/1.5B、Qwen3-0.6B/1.7B 等（同样的 SFT/数据/评测流程，效果高一个档）；
  2. 或租/买大显存 GPU，从零训 1.5–3B、100B–1T token、4K+ 上下文；
  3. 436M/10B + 2×V100 的组合，**公开知识/数学/代码上限就是现在这个地板**，不是再调 SFT 能解决的。
- **目标 C：只想验证 RFT 方法**：我可以做一个极小 pilot（如 MathInstruct 选择题 1,000 题 × N=4，先测 acceptance 与验证器）；
  但基于本次公开结果，**建议把 RFT 放到“换 base/换硬件”之后**，而不是现在。
- **RFT 试点实测**（详见 [19-rft-pilot.md](19-rft-pilot.md)）：MathInstruct 选择题 n=120、N=4，**candidate acceptance 13.3%、at-least-one 32.5%、67.5% 的题 4 个候选全错**；
  大样本 0–400 题交叉验证 14.4%/35.5%。流程跑通，但在这版 base 上产出效率低，**不建议现在投入大规模 RFT SFT**。
- **下一步最有价值的事**：如果你愿意，我可以：
  - 用 Qwen2.5-0.5B 或 Qwen3-0.6B 作为新 base，套用现有 SFT/RFT/eval 流程做一次对照（预计公开 MMLU 30+ / GSM8K 显著高于现在）；
  - 或先停在这里，把 P2b 作为当前最佳 436M 版本交付/记录。

## 5. 在目标仓库复现（数据不随仓库分发）

把以下 parquet/CSV 放到 `data/bench/`（`BENCH_DIR` 可覆盖）：

| 目标文件 | 来源 |
|---|---|
| `ceval_val.parquet` / `ceval_dev.parquet` | `liyucheng/ceval_all` 的 `data/val-*`、`data/dev-*` |
| `cmmlu/`（`test/*.csv`、`dev/*.csv`） | `lmlmcat/cmmlu` 的 `cmmlu_v1_0_1.zip` 解压 |
| `mmlu_test.parquet` / `mmlu_dev.parquet` | `cais/mmlu` 的 `all/test-*`、`all/dev-*` |
| `gsm8k_test.parquet` / `gsm8k_train.parquet` | `openai/gsm8k` 的 `main/test-*`、`main/train-*` |
| `humaneval_test.parquet` | `openai/openai_humaneval` 的 `openai_humaneval/test-*` |

```bash
# 示例：P2b 公开基准（单卡即可；base 与 P2b 各起一个进程，分卡并行）
CUDA_VISIBLE_DEVICES=0 python scripts/eval_public_bench.py \
  --model "32k-base=checkpoints_32k_32l_mix/ckpt_step400000.pt" --mode base \
  --ceval 0 --mmlu 500 --cmmlu 500 --gsm8k 150 --humaneval 80 --out runs/bench_base.json
CUDA_VISIBLE_DEVICES=1 python scripts/eval_public_bench.py \
  --model "32k-p2b=checkpoints_sft_p2b_mix_32k/sft_step55114.pt" --mode chat \
  --ceval 0 --mmlu 500 --cmmlu 500 --gsm8k 150 --humaneval 80 --out runs/bench_p2b.json
# 1-shot GSM8K 补测：只跑 gsm8k（脚本内自动取 1 shot）
CUDA_VISIBLE_DEVICES=1 python scripts/eval_public_bench.py \
  --model "32k-p2b=checkpoints_sft_p2b_mix_32k/sft_step55114.pt" --mode chat \
  --tasks gsm8k --gsm8k 150 --out runs/bench_gsm1_p2b.json
```

- 基准脚本的分数受 512 上下文（MMLU 只能约 1 shot、GSM8K 0–1 shot）、prompt 与采样影响，**不是官方 harness 分数**。
- 基准数据只用于评测，不参与训练；请勿把 C-Eval/CMMLU/MMLU/GSM8K/HumanEval 题目加入 SFT/RFT 数据。
