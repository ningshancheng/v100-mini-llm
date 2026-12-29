# SFT 数据重编码（32k 新 base，`zh32k_mix_v1`）

> 目标：把已修好空 assistant 的 **SFT v4b** 数据，从 Qwen 151k 词表重新编码成新 32k 词表
> `zh32k_mix_v1` 的 cache，供 32L×1024（`ckpt_step400000.pt`）做 SFT。
> 结果：`src/video/cache/sft_v4b_32k.*`（**709,567 条 / 204.46M token**，train 706,119 / val 3,448），
> 已完成完整性校验与 2 步 SFT smoke。

## 1. 为什么重编码

- 32L×1024 base 的词表是 `zh32k_mix_v1`（32,000 BPE，eos=0、`<|im_start|>`=1、`<|im_end|>`=2）。
- 旧 SFT cache（`sft_v4b.*`、`sft_v3_mix.*`）是 Qwen2.5-0.5B 词表（151,665），无法直接喂给 32k base；
  且 `clean_sft_mix.py` 的 EOS 检查、`train_gpt_sft.py` 的 eos_id/权重都依赖 `<|im_end|>` 的真实 id。
- 选用 **v4b 配方**：本地 `local_550k_clean`（已过滤 33,161 行空 assistant）+ MathInstruct 50k +
  短代码/格式/身份/续写 + 复用 v3 外部数据；这是 v4 回退后修好的数据（见 [07-sft-v4-next.md](07-sft-v4-next.md)）。

## 2. 流程与实际计数

```bash
# 1) 重新拼接 v4b chat 来源（本地 550k_clean + P1 产物 + 复用 v3 外部）
SFT_V4_DIR=/mnt/models/data/sft_v4 python3 scripts/build_sft_v4_chat_mix.py
#    → chat_mix_train.jsonl (783,766) + chat_mix_val.jsonl (3,936)；合计 787,702，去评测重叠 1

# 2) 合并成 train+val 顺序（val 置尾），用新 tokenizer tokenize
cat /mnt/models/data/sft_v4/chat_mix_train.jsonl /mnt/models/data/sft_v4/chat_mix_val.jsonl \
  > /mnt/models/data/sft_v4/chat_mix_all.jsonl
python src/train_gpt_sft.py --prepare --data-path /mnt/models/data/sft_v4/chat_mix_all.jsonl \
  --data-prefix src/video/cache/sft_v4b_chat32k_raw \
  --tokenizer /mnt/models/data/tokenizers/zh32k_mix_v1 --max-samples 0 --workers 8

# 3) 单独 tokenize val 以确定可用 val 数（本例 3,908），再用 --eos-id 2 清洗 train+val
python src/train_gpt_sft.py --prepare --data-path /mnt/models/data/sft_v4/chat_mix_val.jsonl \
  --data-prefix src/video/cache/sft_v4b_chat32k_valonly \
  --tokenizer /mnt/models/data/tokenizers/zh32k_mix_v1 --max-samples 0 --workers 4
python scripts/clean_sft_mix.py --src src/video/cache/sft_v4b_chat32k_raw \
  --dst src/video/cache/sft_v4b_chat32k --val-count 3908 --eos-id 2 --max-rep 0.30

# 4) 续写数据（raw prompt+completion，prompt label=-100）用新 tokenizer 编码
TOKENIZER=/mnt/models/data/tokenizers/zh32k_mix_v1 \
SFT_V4_CONT_OUT=src/video/cache/sft_v4b_cont32k \
SFT_V4_CONT_SRC=/mnt/models/data/sft_v4/continuation_20k.jsonl \
python scripts/build_sft_v4_cont_cache.py

# 5) 合并：chat train → continuation → chat val
python scripts/merge_sft_cont_cache.py \
  --chat src/video/cache/sft_v4b_chat32k \
  --cont src/video/cache/sft_v4b_cont32k \
  --out src/video/cache/sft_v4b_32k
```

### 各阶段计数（新 32k vs Qwen 旧 v4b）

| 阶段 | Qwen v4b | 新 `zh32k_mix_v1` |
|---|---:|---:|
| chat 原始（train+val） | 787,702 | 787,702 |
| chat tokenize 可用 / 丢弃 | 783,046 / 4,656 | 780,625 / 7,077 |
| chat 清洗后（train / val） | 731,673（728,030 / 3,643） | 689,701（686,253 / 3,448） |
| 其中 train_trunc 丢弃 | 41,449 | **73,723** |
| 其中 train_rep 丢弃 | 9,645 | 16,741 |
| 续写保留（rep4>0.30 丢弃） | 19,842（158） | 19,866（134） |
| 最终 samples（train / val） | 751,515（747,872 / 3,643） | **709,567（706,119 / 3,448）** |
| 最终 token | 207,754,259 | **204,459,249** |
| 每条 chat 平均 token | 272.6 | 285.2（+4.6%） |

**结论**：32k 词表对 chat 数据的压缩率不如 Qwen 151k（每条 +4.6% token），512 截断丢弃从
41.4k 增至 **73.7k**（其中长代码/长答案影响最大）；最终样本 709,567，约少 5.6%，token 少 1.6%。
这是 32k 词表 + 512 上下文的真实代价，后续若要减少截断需 1024 上下文或更细的 32k 词表。

## 3. 完整性校验

- `offsets` 长度 709,568，末值 = ids/labels 长度 = 204,459,249 = meta.tokens；
- token id 范围 `[1, 31,999]`；label 范围 `[-100, 31,999]`，无越界；
- 样本长度 max 512、mean 288.1，无 >512；
- 全部 **686,253 条 train chat + 3,448 条 val chat** 的 label 中都含 `<|im_end|>`（id 2）；
- 分区：`chat_train [0, 686252]`、`continuation [686253, 706118]`、`chat_val [706119, 709566]`；
- 续写样本 label 前缀为 `-100`（实测首条 prompt 49 token 全 -100，completion 341 token 有 loss）；
- 解码样例正常：`<|im_start|>user\n…<|im_end|>\n<|im_start|>assistant\n…<|im_end|>\n`，
  中英混排无乱码；assistant 段 label 占比抽样均值约 0.72。
- 机器可读记录：`src/video/runs/sft_v4b_32k_encode_report.json`。

## 4. 下游兼容性修复与 smoke

- `src/video/train_gpt_sft.py`：构建模型时读取 checkpoint 的 `tie_embeddings`（32k base 为 True），
  否则 SFT 会把共享 embedding 拆成两份独立权重，和预训练不一致。
- `scripts/build_sft_v4_cont_cache.py`：支持 `TOKENIZER` / `SFT_V4_CONT_OUT` / `SFT_V4_CONT_SRC` 环境变量；
  `scripts/merge_sft_cont_cache.py`：新增，合并 chat 与 continuation cache（本仓库复现 v4/v4b/32k 共用）。
- **2 步 SFT smoke**（32L×1024 `ckpt_step400000.pt`，bs4×1 卡，新 cache）：
  step1 loss 2.3686 → step2 loss 2.2949，显存峰值 8.27 GiB/卡，load/训练正常、无报错；
  说明 tie 权重、32k tokenizer、`im_end` id 2、eos_weight 路径都通。

## 5. 下一步：SFT 训练建议参数

- 基座：`checkpoints_32k_32l_mix/ckpt_step400000.pt`；数据：`cache/sft_v4b_32k`；tokenizer `zh32k_mix_v1`。
- 2 卡 DDP、bs8/卡（全局 16）→ 706,119 / 16 ≈ **44,132 步 ≈ 1 sample epoch**；lr 1e-5、warmup 50、
  eos_weight 3.0（与 v4/v4b 同配方）；eval 每 2k、save 每 10k、keep-last 2。
- 预计时间：SFT 每步按 batch 内最长样本 pad 到 512，bs8×2 卡 → 每步 16×512 = 8,192 padded token，
  44,132 步 ≈ 3.62 亿 padded token；32L 436M 参考预训练 22.4k tok/s（bs6×accum4），SFT 少一次
  grad-accum 同步、但 batch 更大、pad 更多，粗估 20–22k tok/s → **纯训练约 4.5–5h**，加 160 题 eval/存盘
  约 **5–6h**；以实际 50 步 probe 为准。
- 训练前停 `llm-web`（或确认显存余量），训练后自动恢复；评测用 160 题 + 同采样口径（temp 0.7 /
  top_k 50 / max_tokens 120），并建议加 max_tokens=300 复测与人工抽查。

相关：[SFT v3 数据](06-data.md)、[v4 评测](07-sft-v4-next.md)、[v4b 记录](07-sft-v4-next.md)、
[32L 预训练](10-32k-32l-pretraining.md)、[混合数据](09-32k-tokenizer-fineweb.md)。
