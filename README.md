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
> → SFT（v1 → v3；v4 回退；32k 线的 P0→P2b）→ 内部 160/隐藏 240 与公开 benchmark 评测 → 本地 Web 测试台。
> **2026-12-29 起 436M 线冻结，P2b 为最终模型**；最新结果见下节与 [FREEZE.md](FREEZE.md)。


## 2026-12-29 最新状态（436M 线冻结）

> 12-27 的 SFT v4 之后，在 32k/32L base 上完成了 P0→P2b 的 SFT 迭代与公开 benchmark 定位；
> **436M / 10B token / 512 上下文这条线现已冻结**，不再追加预训练/SFT/RFT；最终默认模型为
> **P2b**（[FREEZE.md](FREEZE.md)）。下一步是换强 base（Qwen2.5-0.5B/1.5B、Qwen3-0.6B/1.7B）
> 做同题对照，而不是继续挖 436M；换 base 对照尚未开始。

### 32k/32L SFT 线（同轮 AI 盲评，n=400；不可跨轮比较）

| 版本 | 步数 | 160 题 | 隐藏 240 | 合并 400 | 自动 stop% | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 16L-SFT-v3 | 58,291 | 12.41 | 10.89 | 11.50 | 76.5% | 16L 历史最强；续写 stop 0% |
| 32k-mix（P1 mix） | 53,742 | 13.68 | 11.51 | 12.38 | 60.2% | 续写 stop 100% |
| 32k-P2（第一批） | 51,422 | 13.56 | 11.63 | 12.40 | 71.0% | 续写 stop 100% |
| **32k-P2b（最终）** | **55,114** | **13.81** | **11.72** | **12.55** | **70.0%** | 写作 160 **13.10**；续写 stop 100%；minimind 残留 0 |

- P2b 合并 400 题 **12.55**（P2 12.40 / mix 12.38 / 16L 11.50）；160 题 **13.81**、隐藏 **11.72**；
  A/B（n=400）：vs 16L **62.4%**（CI 57.8–66.9），vs P2 **51.9%**、vs mix **53.1%**（后两者统计打平/仅略优）。
- P2b 训练：55,114 步 / 1 epoch / 纯 5h23m / 最终 loss 1.8554 / eval 1.6427 / Xid 0；数据 890,744 条、232.27M token：
  v3_nomind 350k + v4b 350k + P2 定向 82.8k + 新写作/数学/身份 79.1k + EOS 续写 20k。详见 [17](docs/17-p2b-data-and-run.md)。

### 公开 benchmark 实测（自写脚本，非官方 harness；base / P2b）

| 基准 | 本模型 base | 本模型 P2b | 参考：SmolLM2-360M-Instruct | 参考：Qwen2.5-0.5B-Instruct |
|---|---:|---:|---:|---:|
| C-Eval（中文，1,346 题） | 26.15% | 24.67% | — | — |
| CMMLU（中文，500 抽样） | 24.0% | 27.0% | — | — |
| MMLU（英文，500 抽样） | 23.0% | 23.4% | 32.8% | 31.7% |
| GSM8K（150 抽样） | 0.67–2.0% | 0.67–1.33% | 7.43% | 26.8% |
| HumanEval（80 抽样） | 0/80 | 0/80 | — | — |

- 选择题随机 = 25%；512 使 MMLU 只能约 1 shot、GSM8K 只能 0–1 shot（公开数多为 5-shot），**偏保守**；
  但 C-Eval/CMMLU 已 4–5 shot 仍近随机，公开知识/数学/代码在**地板**；SFT 没有增加知识。
- 公开知识与内部 160 的 13.81 不能互相换算：内部题是短中文对话/格式任务；公开题接近随机。
- 详情与复现：[18-public-benchmark.md](docs/18-public-benchmark.md)。

### RFT 小试点与天花板/成本结论

- MathInstruct 选择题 n=120、N=4：candidate acceptance **13.3%**、at-least-one **32.5%**、4 候选全错 **67.5%**
  （0–400 题交叉验证 14.4% / 35.5%）。流程跑通，但产出效率低，**不建议在 436M 上做大规模 RFT SFT**。见 [19](docs/19-rft-pilot.md)。
- 上限：436M/10B 约等于 2019–2020 年 0.35–0.4B 档；现代 0.36–0.5B 强数据模型用 4T–18T token（400–1800×）。
  详见 [20-model-ceiling.md](docs/20-model-ceiling.md)。
- 租卡：复现 436M/10B 约 ¥300–800（不值得）；1.5B/300B 单次 ¥3.2–4.4 万、项目 ¥6–13 万（8×H100 约 11 天）；
  追平 Qwen2.5-0.5B 的 18T 数据需 ¥64–88 万起（不划算）。最高性价比是租 1–2×A100 做“强 base 的 SFT/继续预训练”（¥100–3,000）。
  详见 [21-rental-cost-estimate.md](docs/21-rental-cost-estimate.md)。

### 在线测试台与训练结果

- **在线测试台：<https://ningshancheng.top>**（P2b 为默认）
- **训练结果页：<https://ningshancheng.top/results.html>**；汇总文档：[RESULTS.md](RESULTS.md)
- 代码与完整报告：<https://github.com/ningshancheng/v100-mini-llm>

### 部署到自己的域名（阿里云 ECS + Tailscale + Nginx）

**部署工作台与训练代码同仓：见 [deploy/README.md](deploy/README.md)。**
2026-12-31：`https://ningshancheng.top` 已上线（Cloudflare 前置 + Let's Encrypt；当前公开访问）；`/results.html` 为训练结果页。
当前 `llm-web` 由本仓库 `web/server.py` 提供（`WorkingDirectory=/mnt/models/v100-mini-llm`，8770，默认 P2b）；
根目录 `checkpoints_*` 是指向权重目录的符号链接（**权重不进 Git**，`.gitignore` 已忽略）。

- 架构：浏览器 → `https://llm.<你的域名>` → 阿里云 ECS（Nginx：TLS/Basic Auth/限流/SSE 反代）→ Tailscale 内网 → 本机 8770。
- 本机 Tailscale IP `100.73.158.39`；已有 tailnet-only 入口 `https://ningshanchengubuntu-1.tail432855.ts.net/`。
- ECS 侧：DNS A 记录指向 ECS 公网 IP；安全组只开 80/443（+限制来源的 22）；`deploy/setup-aliyun-gateway.sh` 一键装 Tailscale/Nginx/证书/Basic Auth。
- 验证：`LLM_AUTH_USER=... LLM_AUTH_PASS='***' bash deploy/verify.sh llm.<域名>`。
- 仍需你提供：域名/子域名、ECS 公网 IP 与 SSH 登录方式、系统/地域/ICP 备案、Tailscale 加入、Basic Auth 用户名（密码在 ECS 上输入，不要发聊天）。
- 换 base 时只改 `DEFAULT_MODEL` + 重启 `llm-web`；Nginx/域名/证书不动；P2b 保留回退。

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
- **SFT v4 已训练并评测，但回退**（16L 线历史）：46,848 步，160 题 AI 初评 11.26；同轮 v3 12.01，
  v4 vs v3 A/B **46.6%**。根因是本地数据含 **20,677 行空 assistant**；16L 线 v4b 修复后训练被 SIGTERM 中断；32k 线 v4b 基线已完成（见 docs/11–12）。
  **v3 曾是 16L 默认候选；2026-12-29 起当前默认已切为 P2b**（见上节）。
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

### SFT 与评测（16L 线，历史）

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
#    目标仓库默认模型为 P2b：checkpoints_sft_p2b_mix_32k/sft_step55114.pt（权重不随仓库分发）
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
├── FREEZE.md                 # 436M 训练线冻结记录（最终模型、hash、状态、下一步）
├── RESULTS.md                # 训练结果汇总（供访问；在线 /results.html 的同源内容）
├── deploy/                   # 域名部署工作台：Nginx/Tailscale/ECS 脚本、systemd、验证与 runbook
├── docs/                     # 01–10 历史；11–21 为 32k SFT v4b 基线→P0→P2b→公开 benchmark→RFT→上限/成本
├── src/
│   ├── train_gpt_ddp.py      # 预训练：GPT 结构 / DDP / fp16 / 分块 CE / 续训 / tie-embeddings
│   ├── train_gpt_sft.py      # SFT：chat 模板 / assistant-only loss / EOS 加权
│   ├── gpu_metrics.py        # 一次性 nvidia-smi 采样，不常驻 NVML
│   └── thermal_supervisor.py # 温度暂停 → 冷却 → 自动续训
├── scripts/
│   ├── run_pretrain.sh / run_pretrain_thermal.sh / run_sft.sh
│   ├── eval_final.py / eval_sft.py / score_sft.py / eval_public_bench.py / rft_math_pilot.py
│   ├── build_sft_v3_mix.py / clean_sft_mix.py / build_sft_clean.py
│   ├── build_sft_v4_filtered.py / gen_sft_v4_*.py / build_sft_v4_*.py
│   ├── P2/P2b 数据构建与评测脚本（依赖本地 data/p2 与 cache，未全部纳入；配方见 docs/16–17）
│   ├── train_zh32k_mix.py / mix_data_utils.py / build_mix_cache.py
│   ├── compare_pretrain_runs.py / compare_12l_pilot.py / plot_pretrain_curve.py
│   └── sft_eval_prompts*.jsonl
├── web/                      # 纯标准库本地模型测试台（含 /results.html 结果页）
└── results/
    ├── figures/              # 预训练曲线（SFT 暂无图）
    ├── reports/              # 自动生成的对比报告、v2/penalty 总结
    ├── eval/                 # 盲评原始输出与评分（含 v4、P2b 160/隐藏/汇总、公开 benchmark、RFT 试点）
    ├── logs/                 # 训练日志（含 32k v4b/P1/P2/P2b）、独立复评日志、GPU 采样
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
- P2/P2b 新增（许可按上游数据集卡记录）：Gaokao/高考数据（项目整理）、COIG-translated（Apache-2.0）、
  MOSS-003-SFT（CC-BY-4.0）、COIG-Writer（Apache-2.0）、MathInstruct 中文（MIT）、
  R1-distill（Apache-2.0）、OpenScience（CC-BY-4.0）；identity/ending/续写为项目自造。数据与原始 cache 不随仓库分发。
- 公开 benchmark（C-Eval、CMMLU、MMLU、GSM8K、HumanEval）仅用于评测，不参与训练；数据不随仓库分发，
  复现方式见 [18-public-benchmark.md](docs/18-public-benchmark.md)。
- 数据许可细节、审计数字和再分发提示见 [06-data.md](docs/06-data.md)。
- 不随仓库分发的还有 `build_gpt.ipynb` 等上游教程 notebook；其模型结构贡献与修改说明
  已写入 [NOTICE.md](NOTICE.md)。

## 边界与下一步（2026-12-29 冻结后）

**最新边界（取代 12-27 的旧描述）：**

- **436M 线已冻结**：P2b 是最终版本；不再追加预训练/SFT/RFT。冻结记录与 hash 见 [FREEZE.md](FREEZE.md)。
- **内部 160/隐藏 240 不等于公开能力**：P2b 合并 400 题 AI 12.55/20（160 13.81 / 隐藏 11.72），但公开 benchmark
  C-Eval 26.15/24.67%、CMMLU 24.0/27.0%、MMLU 23.0/23.4%、GSM8K 0.7–2.0%、HumanEval 0/80；公开知识/数学/代码在地板。
- **SFT 的边界**：P2b 相对 base 改善短中文对话、stop（70%）、续写 stop（100%）、格式、写作（160 13.10）、身份（minimind 残留 0）；
  但正确性仍低（合并 corr 2.06/5；160 2.34 / 隐藏 1.87），事实/数学/代码不可靠。
- **RFT 不划算**：MathInstruct 试点 candidate acceptance 13.3%、全错题 67.5%；流程可跑但产出低，未启动 RFT SFT。
- **上限判断**：436M/10B/512 的公开知识/数学/代码能力就是当前地板；再堆 SFT/RFT 收益极低。
  换强 base（Qwen2.5-0.5B/1.5B、Qwen3-0.6B/1.7B）或用更大 GPU 从零训 1.5B/300B 才有台阶（见 docs/20、21）。
- **评测口径**：AI 初评、单 seed、单次采样、max_tokens=120；不同轮次绝对分不可比；公开 benchmark 是自写脚本，非官方 harness；
  512 上下文导致 MMLU 约 1 shot、GSM8K 0–1 shot，数字偏保守。
- **不包含**：权重、原始数据、cache、原始 benchmark 数据；`results/` 中的输出/报告为实验证据，可能含错误/复读/旧身份模板。

**下一步（未执行，待决定）：**

1. **推荐**：本地 Qwen2.5-0.5B-Instruct / Qwen3-0.6B 同题对照（160 + 隐藏 + 公开 benchmark，不租卡）；
   若明显更好，再用 P2b 数据对强 base 做 SFT/继续预训练。换 base 对照尚未开始。
2. 若要从零训更强一代：1.5B/300B 预算约 ¥6–13 万、3–5 周（8 卡），并需数据/配方/评测投入。
3. 不建议：为复现 436M 租卡；在 436M 上大规模 RFT/SFT；从零追平 Qwen2.5-0.5B 的 18T 数据。

## License

[Apache License 2.0](LICENSE)。`results/` 中的模型输出、评测样本与报告仅作为实验证据，
不代表真实人物观点或事实。
