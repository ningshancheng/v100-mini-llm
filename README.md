# V100 Mini-LLM

## 来源与致谢

> **参考 GitHub / 上游项目（请先读）：**
> - [bbruceyuan/LLMs-Zero-to-Hero](https://github.com/bbruceyuan/LLMs-Zero-to-Hero)
>   （Apache-2.0，作者 chaofa）：GPT 模型结构（`GPTConfig` / `CausalSelfAttention` /
>   `FeedForward` / `Block` / `GPT`）改编自其 `src/video/build_gpt.ipynb`；本项目在
>   `src/train_gpt_ddp.py` 中做了大幅重写。
> - [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0）：
>   SFT 做法（assistant-only loss、chat 模板、低学习率）参考，代码为独立实现。

本仓库的 mini-LLM 训练/评测工程由本仓库作者完成；完整来源、修改说明与数据许可见
[NOTICE.md](NOTICE.md)。这里也再次说明：本仓库把原先混在教程仓库
`LLMs-Zero-to-Hero` 里的**个人核心工作**剥离出来，只保留自研的训练/SFT/评测/服务代码、
实验报告与可复现产物，不包含上游教程 notebook、学习笔记、训练权重和原始数据。

> 项目内容：在 **2 × Tesla V100-SXM2-16GB** 上，从零搭起一条可复现的中文 mini-LLM
> 训练/评测链路：预训练（6L → 12L → 16L；以及 32k 词表/混合语料上的 32L×1024）
> → SFT（v1 → v3；v4 训练并回退）→ 固定题集评测 → 本地 Web 测试台。

## 核心结果

- **16L 预训练跑满**：305,000 步 / 7.496B token；独立复评 **val_loss 3.0873 / ppl 21.92**。
- **加深有效**：相对 6L 的 **3.3021 / ppl 27.17**，val 低 **0.2148**、ppl 低约 **19.3%**；
  16L 在 192k 步就低于 6L 最终值。
- **6L 全量**：305k 步 / 7.50B token；墙钟约 **48h12m**（含 3 次 SIGTERM 重启）。
- **12L pilot**：10k 步；同 token 比 6L 低约 0.091，但同墙钟几乎打平；未续训。
- **工程优化**：早期 120M GPT 训练从 1.76 万 → **18.6 万 tok/s**（约 10.6×），
  MFU 10% → **53.5%**（最终档为 6 步冒烟，非完整训练）。
- **32k + 混合语料 + 32L×1024 全量**（2026-12-21 ~ 12-27）：新 32k BPE `zh32k_mix_v1`
  + monkey 5B / FineWeb-Edu-Chinese v2 5B 的 10B cache；**32L×1024（436.2M）400,000 步 /
  9.8304B token**，纯训练 **120h30m**、平均 22,661 tok/s、Xid 0；独立复评 **3.2654 / ppl 26.19**
  （训练日志快速 eval 3.0867 只覆盖偏易的 122,880 token 子集，见 [10](docs/10-32k-32l-pretraining.md)）。
- **SFT v3**：16L 基座 + 936,521 条 / 263.09M token 混合数据，58,291 步；
  160 题上 rep4 **0.212→0.088**、stop **33%→73%**、AI 初评总分 **8.13→11.49/20**、
  A/B 胜率 **82.5%**（同轮 vs 6L SFT v1）。
- **SFT v4 已训练并评测，但回退**：46,848 步，160 题 AI 初评 11.26；同轮 v3 12.01，
  v4 vs v3 A/B **46.6%**。根因是本地数据含 **20,677 行空 assistant**，模型学会直接输出 EOS
  （160 题 16 条空输出、中文常识 12/20）；v4b 已修数据但训练被 SIGTERM 中断，无结果。
  **v3 仍是默认候选**。
- **正确性仍弱**：v3 的 corr 均分 **2.00/5**，代码类 7.90/20；自我介绍 18/20 仍残留
  minimind 身份（v4 已清零但整体回退）。

## 结果速览

### 预训练

| 模型 | 参数 | 步数 / token | 墙钟 | 独立 val / ppl | 训练 eval（同 step） |
|---|---:|---|---:|---:|---:|
| 6L 305k | 275.9M | 305k / 7.50B | 约 48h12m | **3.3021 / 27.17** | 3.3044 @304k |
| 12L 10k | 318.4M | 10k / 245.8M | 122min | **3.9542 / 52.15** | 3.9576 @10k |
| 16L 305k | 346.7M | 305k / 7.496B | 72h14m | **3.0873 / 21.92** | 3.0887 @304k |

- 独立复评：960 个 512-token 窗口 / 491,520 token；训练 eval 1,200 个窗口，同一 val split、
  不同子样本。两者不是同一批样本。
- 6L 首次按 302.5k cosine 跑，172k 后重启才延长到 305k；日志有“余弦曲线会被拉伸”警告。
- 16L 纯训练 67.65h；8h pilot（37k，val 3.6315）后续训到 305k；全程 Xid 0。
- 容量：18L 是 bs8 的显存上限（14.96 GiB），20L OOM；16L 留 1.3 GiB 余量，被采用。

![6L / 12L / 16L val loss](results/figures/pretrain_6l_12l_16l_full.png)

**32k 词表 + 共享 embedding 线（数据、词表、步数都不同，不能与上表直接比）**

| 模型 | 步数 / token | 墙钟 | 独立 val / ppl | 备注 |
|---|---|---:|---:|---|
| 64L×768 8h（monkey 32k） | 14k / 344M | 6h16m 纯训练 | —（训练 eval 4.0794 @14k） | 15,252 tok/s；太慢，放弃深窄 |
| 32L×1024 8h（monkey 32k） | 29k / 712.7M | 约 8h | —（训练 eval 3.8517 @28k） | 23,193 tok/s；2k A/B 选 32L×1024 |
| **32L×1024 全量（混合 10B）** | **400k / 9.8304B** | **120h30m 纯训练**（墙钟 124h17m） | **3.2654 / 26.19** | 22,661 tok/s，MFU 23.7%，Xid 0 |

- 32k 线使用新词表 `zh32k_mix_v1`；全量数据为 monkey 5B + FineWeb-Edu-Chinese v2 5B（清洗/过滤/去重），
  详见 [09](docs/09-32k-tokenizer-fineweb.md)、[10](docs/10-32k-32l-pretraining.md)。
- 全量的训练日志最终 `[eval]` 是 **3.0867**，但它只覆盖最前面 122,880 token（偏易）；同模型在
  245,760 token 上为 3.1329，491,520 token 上为 **3.2654**。**以独立复评 3.2654 为准**。
- 功耗限制：210W → **180W/卡**（2026-12-23 起）；吞吐约降 4–5%；温度保护 0 次触发。

![32L×1024 混合语料训练曲线](results/figures/pretrain_32k_32l_mix.png)

### SFT 与评测

| 模型 | 基座 | 数据 | 160 题 rep4 | stop% | AI 初评总分 | 同轮 A/B |
|---|---|---|---:|---:|---:|---|
| 旧SFT | 6L 17.5k | 200k | 0.305 | 34% | 7.07 | — |
| SFT v1 | 6L 305k | 200k | 0.212 | 33% | 8.06 | vs 旧SFT 68.4% |
| SFT v2 | 6L 305k | 184,675 条清洗 | 0.222 | 34% | 未做盲评 | — |
| **SFT v3** | **16L 305k** | **936,521 条混合** | **0.088** | **73%** | **11.49**（v3 轮） | vs 6L-v1 **82.5%** |
| SFT v4 | 16L 305k | 753,231 条清洗后（原 807,702） | 0.093 | 71% | 11.26（v4 轮；同轮 v3 12.01） | vs v3 **46.6%** |

- 数据量：v3 清洗后 936,521 条 / 263.09M token（train 932,659 / val 3,862）；
  58,291 步 ≈ 1 个 sample epoch；纯训练 277.9min。
- v4 训练 46,848 步（纯 223.2min）；160 题 4 AI 同轮：v3 12.01 / v4 11.26 / 6L-SFT-v1 8.97。
  **v4 回退**，v3 仍为默认；v4b 数据已修（空 assistant 过滤）但训练被中断、无 checkpoint。
- **口径警告**：v1/v2 的 val（旧 `sft_200k` 末尾 3,999 条）与 v3 的 val（新 3,862 条）
  不可直接比；v3 的 1.6952 只是新 val 的 30-batch 抽评。v3 轮的 11.49 与 v4 轮的 12.01
  不是同一评判轮次，不能读成“v3 变好”。
- **AI 初评 ≠ 人工**：38/160 题轮（SFT v1 评测）单 AI，v3 轮与 v4 轮各 4 个 AI；
  不同轮次绝对分不可比，只能比同轮 A/B。
- 正确性低、身份残留、续写退化、代码数据 93.4% 超 512 被截断——这些问题没有 SFT 解决。
  详见 [05-evaluation.md](docs/05-evaluation.md) 与 [07-sft-v4-next.md](docs/07-sft-v4-next.md)。

## 这条链路做了什么

1. **硬件与精度**：实测 V100 只能 fp16（bf16 假支持、慢 8.8×）；只有 1 条 NVLink；
   用 5 步显存探针确定 16L / 346.7M 的容量上限。→ [01-hardware.md](docs/01-hardware.md)
2. **训练工程**：SDPA 融合注意力、fp16 AMP、双卡 DDP、token 缓存 + mmap、分块交叉熵、
   `no_sync` 梯度累积、`--stop-step`、`torch.compile`、断点续训、`--tie-embeddings`；
   早期 120M 从 1.76 万做到 18.6 万 tok/s。→ [02-optimization.md](docs/02-optimization.md)
3. **预训练**：6L/12L/16L 同数据、同分词器、同上下文对比；6L 与 16L 跑满 305k，
   12L 做 2h pilot；16L 在 192k 首次低于 6L 最终。→ [03-pretraining.md](docs/03-pretraining.md)
4. **32k 混合线**：新 32k BPE（monkey + FineWeb 样本）、FineWeb 质检与过滤、10B 混合 cache；
   在 32k + tied 下做容量探针/形状 A/B，选 32L×1024 跑 400k（9.83B token）。→
   [09](docs/09-32k-tokenizer-fineweb.md)、[10](docs/10-32k-32l-pretraining.md)
5. **SFT**：Qwen chat 模板、assistant-only loss、EOS 加权、低 lr；v1→v2（清洗+EOS 加权）
   →v3（16L + 93.6 万条混合数据）；v2 未稳定超过 v1，v3 成为默认候选；v4 数据更偏重事实/数学/
   短代码/身份/格式/续写，但空 assistant 事故导致回退；v4b 修数据未完成训练。→
   [04-sft.md](docs/04-sft.md)、[07-sft-v4-next.md](docs/07-sft-v4-next.md)
6. **评测**：160 题 × 8 类固定题集，自动指标 + A/B/C 盲评 + bootstrap 配对胜率；
   推理侧 penalty/eos_bias 扫描（v1：A/B 65.0%）。→ [05-evaluation.md](docs/05-evaluation.md)
7. **数据**：SFT v3 来源清洗/去重/val 划分；SFT v4 错误分类、身份清洗 28,042 条、
   MathInstruct 审计、CodeFeedback 93.4% >512 的关键发现；FineWeb v2 质检与过滤。→
   [06-data.md](docs/06-data.md)、[09-32k-tokenizer-fineweb.md](docs/09-32k-tokenizer-fineweb.md)
8. **服务与稳定性**：本地 Web 测试台（SSE、chat/continue、模型 LRU、URL 参数指定模型）；
   GPU 指标采样、热守护、Xid 熔断、功率限制。→ [02-optimization.md](docs/02-optimization.md)

## 快速开始

```bash
# 1) 环境（V100 用 cu118/cu121/cu124 wheel；不要用 CUDA 13）
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-v100.txt

# 2) 数据：把语料放到 data/corpus.jsonl 后 tokenize
python src/train_gpt_ddp.py --prepare \
  --data-path data/corpus.jsonl --cache cache/tokens_qwen.bin \
  --tokenizer Qwen/Qwen2.5-0.5B --max-lines 0

# 3) 预训练（默认 16L 全量配方；输出到 checkpoints_pretrain_16l）
OUT_DIR=checkpoints_pretrain_16l bash scripts/run_pretrain.sh

# 3b) 32k 混合线：准备 zh32k_mix_v1 + tokens_mix10b_32k.bin（见 docs/09），然后
TIE_EMBEDDINGS=1 N_LAYER=32 N_EMBD=1024 N_HEAD=16 \
PER_DEVICE_BATCH_SIZE=6 GRAD_ACCUM=4 MAX_STEPS=400000 WARMUP_STEPS=4000 LR=3e-4 \
EVAL_BATCHES=20 CACHE=cache/tokens_mix10b_32k.bin TOKENIZER=data/tokenizers/zh32k_mix_v1 \
OUT_DIR=checkpoints_32k_32l_mix bash scripts/run_pretrain.sh

# 4) SFT v3（需要先有 16L 305k checkpoint 和 cache/sft_mix）
BASE=checkpoints_pretrain_16l/ckpt_step305000.pt \
DATA_PREFIX=cache/sft_mix OUT_DIR=checkpoints_sft_v3 \
bash scripts/run_sft.sh

# 5) 评测（160 题，自动指标）
python scripts/eval_sft.py \
  --ckpt "16L-SFT-v3=checkpoints_sft_v3/sft_step58291.pt" \
  --ckpt "16L-base=checkpoints_pretrain_16l/ckpt_step305000.pt" \
  --out runs/sft_v3_eval_160

# 6) 本地 Web（默认 127.0.0.1:8770，无鉴权，勿暴露公网；?model=... 可指定模型）
bash web/run.sh
```

完整命令、数据准备、历史目录名对照、续训/热守护/Xid 说明见 [08-runbook.md](docs/08-runbook.md)。
不包含权重和原始数据：checkpoint 单文件 3.3–5.4 GB，预训练缓存约 20–30 GB，已用 `.gitignore` 排除。

## 仓库结构

```
v100-mini-llm/
├── README.md
├── LICENSE / NOTICE.md / REVIEW.md
├── requirements-v100.txt
├── docs/                     # 硬件、工程、预训练、SFT、评测、数据、v4、复现、32k 词表与 32L 预训练
├── src/
│   ├── train_gpt_ddp.py      # 预训练：GPT 结构 / DDP / fp16 / 分块 CE / 续训 / tie-embeddings
│   ├── train_gpt_sft.py      # SFT：chat 模板 / assistant-only loss / EOS 加权
│   ├── gpu_metrics.py        # 一次性 nvidia-smi 采样，不常驻 NVML
│   └── thermal_supervisor.py # 温度暂停 → 冷却 → 自动续训
├── scripts/
│   ├── run_pretrain.sh / run_pretrain_thermal.sh / run_sft.sh
│   ├── eval_final.py / eval_sft.py / score_sft.py
│   ├── build_sft_v3_mix.py / clean_sft_mix.py / build_sft_clean.py
│   ├── build_sft_v4_filtered.py / gen_sft_v4_*.py / build_sft_v4_*.py
│   ├── train_zh32k_mix.py / mix_data_utils.py / build_mix_cache.py
│   ├── compare_pretrain_runs.py / compare_12l_pilot.py / plot_pretrain_curve.py
│   └── sft_eval_prompts*.jsonl
├── web/                      # 纯标准库本地模型测试台
└── results/
    ├── figures/              # 预训练曲线（SFT 暂无图）
    ├── reports/              # 自动生成的对比报告、v2/penalty 总结
    ├── eval/                 # 160 题 / 38 题盲评原始输出与评分（含 v4）
    ├── logs/                 # 训练日志、独立复评日志、GPU 采样
    └── data/                 # v4 数据清单与错误分类
```

## 数据与许可

- 本仓库**不再分发**原始数据、token 缓存、checkpoint 或模型权重。
- 预训练语料：Mobvoi 序列猴子开放语料（Apache-2.0）；
  `opencsg/chinese-fineweb-edu-v2`（数据集卡 Apache-2.0；2026-12 已标注 deprecated，推荐 v2.1；
  内部 8 个来源的原始许可建议再核）。
- 新 32k 词表 `zh32k_mix_v1` 用 100MB monkey + 约 96MB FineWeb 训练（规则与计数见 [09](docs/09-32k-tokenizer-fineweb.md)）。
- SFT v3：COIG（Apache-2.0；LeetCode 子集含 CC-BY-SA-4.0 来源）、Aya、RefGPT-Fact、
  CodeFeedback、本地 minimind `sft_t2t_mini`（数据许可需以 minimind 说明为准）。
- SFT v4：在 v3 来源上增加 MathInstruct 中文（许可记录为 MIT，上游子集另核）、合成身份/格式/短代码
  与预训练续写；v4b 只改了本地数据的空 assistant 过滤。
- 数据许可细节、审计数字和再分发提示见 [06-data.md](docs/06-data.md)。
- 不随仓库分发的还有 `build_gpt.ipynb` 等上游教程 notebook；其模型结构贡献与修改说明
  已写入 [NOTICE.md](NOTICE.md)。

## 边界与下一步

**不要把这些结果理解成“一个可用的聊天模型”：**

- 16L / 6L 与 32L×1024 都是 base 模型，只做续写；生成样例仍有复读、主题漂移、事实错误。
  32L×1024 在 Web 测试台调高采样参数后“开始说人话”，是续写层面的进步，不是对话/指令能力。
- SFT v3 的对话流畅度和格式明显改善，但正确性 2.00/5、代码 7.90/20，身份残留 18/20。
- SFT v4 已训练但回退（A/B 46.6%）；v4b 数据修好了但训练被中断，不能作为结果引用。
- 32L×1024 只做了 1 个 seed、约 1 epoch；没有在同数据/同词表下和 16L 做对照，所以
  **“32L 比 16L 好”目前没有证据**。独立复评的 3.2654 也受验证区异质性影响。
- 评测是 **AI 初评**、单次采样、max_tokens=120；没有人工复评、多 seed/多温度稳定性、
  题集污染审计；v3 没有做 max_tokens=300 或 penalty 复测。
- 512 上下文导致长代码/长答案被截断；CodeFeedback 93.4% 超过 512。
- 6L 有 3 次 SIGTERM 重启（原因未记录）与 schedule 改动；12L 未续训；6L/16L 只训了约 1 epoch；
  没有多 seed 方差。

**下一步（按证据优先级）：**

1. 重跑 SFT v4b（数据已就绪）并做同一 160 题盲评；确认能否回到 v3 以上。
2. 32k 新 base 上的 SFT：用 `zh32k_mix_v1` 重新 tokenize SFT 数据、重训 SFT、重评；
   这之前 v3/v4 的 Qwen 词表结论不能直接迁移。
3. 评测：人工抽查 + 多 seed/多温度 + max_tokens=300；补事实/代码/数学专项集。
4. 预训练：若要比较 32L vs 16L，补同数据/同词表/同步数的对照；再决定是否扩数据/更长训练。
5. 代码数据：短代码过滤，或评估 1024/2048 上下文的代价。

## License

[Apache License 2.0](LICENSE)。`results/` 中的模型输出、评测样本与报告仅作为实验证据，
不代表真实人物观点或事实。
