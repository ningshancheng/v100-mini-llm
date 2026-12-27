# 数据：来源、构建、清洗与许可

> 2026-12-21 起预训练语料扩展为 **monkey 5B + FineWeb-Edu-Chinese v2 5B**（新 32k 词表 `zh32k_mix_v1`），
> 过滤规则与统计见 [09-32k-tokenizer-fineweb.md](09-32k-tokenizer-fineweb.md)；本节保留 6L/16L 的 monkey-only
> 数据与 SFT v1–v4 数据说明，FineWeb 许可见 §6。

> 本仓库**不包含**任何原始数据、token 缓存或 checkpoint。这里只记录数据来源、构建方法、
> 审计数字和许可提示；复现时请从原发布方下载并自行遵守其许可。
> 许可信息来自本地 `data/external_sft/MANIFEST.md` 与数据集卡，**公开再分发前请再复核一次**。

## 1. 预训练语料

- **Mobvoi 序列猴子开放语料（中文通用文本）**
  - 来源：<https://github.com/mobvoi/seq-monkey-data>；12,999,999 篇文档左右，
    JSONL `{"text": "..."}`；下载约 11.4 GB 压缩包，解压 32 GB。
  - 许可：数据集整体采用 Apache License 2.0（见上游 README）。
  - 本项目使用 Qwen2.5-0.5B tokenizer 全量 tokenize，得到 **7.435B token**；
    `cache/tokens_qwen.bin`（uint32，约 29.7 GB）不随仓库分发。
  - 训练 7.49568B token，约 **1.008 epoch**。

```bash
# 1) 放到 data/corpus.jsonl 后：jsonl -> token 流缓存（只需一次）
python src/train_gpt_ddp.py --prepare \
  --data-path data/corpus.jsonl --cache cache/tokens_qwen.bin \
  --tokenizer Qwen/Qwen2.5-0.5B --max-lines 0
```

## 2. SFT v1/v2 数据

- 本地 `sft_t2t_mini.jsonl`：905,718 条，约 1.7 GB，**来自 minimind 数据**；
  其数据混合许可需以 minimind 说明为准（代码 Apache-2.0，数据可能含 CC-BY-NC-2.0 等）。
  **不随本仓库分发。**
- 该数据含旧身份模板（minimind / jingyaogong），是 v3 自我介绍残留的直接来源；
  v4 已清理 28,042 条命中行（见 §4）。
- v1（旧 SFT / SFT v1）使用前 **200,000 条**：`cache/sft_200k`，199,998 条 /
  62.96M token。
- v2 清洗后 `cache/sft_clean`：**184,675 条 / 56.09M token**；删除
  - 无 `<|im_end|>`（被 512 截断）9,954 条；
  - token 4-gram 复读率 >0.30 5,369 条；
  - 保留原 3,999 条 val 不变，使 v1/v2 的 val 可比。

```bash
# v1/v2 缓存（先按 SFT 预处理命令 tokenize 200k）
python src/train_gpt_sft.py --prepare --data-path data/sft_t2t_mini.jsonl \
  --data-prefix cache/sft_200k --max-samples 200000 --tokenizer Qwen/Qwen2.5-0.5B
python scripts/build_sft_clean.py --src cache/sft_200k --dst cache/sft_clean
```

## 3. SFT v3 混合数据（93.6 万条）

`scripts/build_sft_v3_mix.py` 把本地全量 + 外部中文数据统一成 conversations JSONL，
按 `crc32(source:index) % 250` 均匀抽 val（约 0.4%），去重；`clean_sft_mix.py` 对
train/val 同步做截断/复读过滤。

### 来源构成（去重后，1,175,046 条）

| 来源 | 保留样本 | 占比 | 说明 |
|---|---:|---:|---|
| 本地 `sft_t2t_mini` | 856,748 | 72.9% | 全量 905,718；丢 48,965 重复 + 5 坏 schema |
| COIG exam | 62,188 | 5.3% | 中文考试题 |
| COIG human value part1 | 2,998 | 0.3% | 中文价值对齐 |
| COIG human value part2 | 18,803 | 1.6% | 实际是 exam schema；按考试题映射 |
| COIG leetcode | 11,737 | 1.0% | 中文代码题解 |
| COIG CCMC | 13,649 | 1.2% | 解压 13,649 个 JSON；抽 Q/A 多轮 |
| **COIG 合计** | **109,375** | **9.3%** | |
| Aya 中文 | 4,701 | 0.4% | 仅 `language_code=zho` |
| RefGPT-Fact 中文 | 49,746 | 4.2% | 从 `<user>/<assistant>` 文本抽多轮 |
| CodeFeedback 中文 | 154,476 | 13.1% | `input` → user，`output` → assistant |
| **外部合计** | **318,298** | **27.1%** | |
| **总计** | **1,175,046** | **100%** | train 1,170,242 / val 4,804 |

排除 COIG `translated_instructions.jsonl`（66,858 条，抽查为英文）。外部数据中的
minimind/jingyaogong 命中为 0。

### 清洗

| 阶段 | 数量 |
|---|---:|
| 来源转换 + 去重 | 1,175,046 条（val 4,804） |
| Qwen chat 模板 tokenize | 保留 1,136,825 条 / 363.32M token；丢 38,221 条截断后无 assistant 目标 |
| 无 `<|im_end|>` | 丢 train 187,055 + val 738 |
| token 4-gram rep4 > 0.30 | 丢 train 12,453 + val 58 |
| **最终** | **936,521 条 / 263.09M token**（train 932,659 / val 3,862） |

v3 相对 v2：样本 5.1×、内容 token 4.7×。512 上下文下，长答案被截断后整条丢弃，
这是 187k 条丢弃的主因；要真正利用长代码/长答案，需要更长上下文/位置编码改造。

```bash
python scripts/build_sft_v3_mix.py \
  --local data/sft_t2t_mini.jsonl \
  --external-dir data/external_sft \
  --out-dir data/sft_mix

python src/train_gpt_sft.py --prepare \
  --data-path data/sft_mix/mixed.jsonl --data-prefix cache/sft_mix_raw \
  --tokenizer Qwen/Qwen2.5-0.5B --max-samples 0

python scripts/clean_sft_mix.py \
  --src cache/sft_mix_raw --dst cache/sft_mix \
  --val-count 3862 --max-rep 0.30
```

> `build_sft_v3_mix.py` 的 `--external-dir` 需要按下列结构放置：
> `COIG/`、`aya/train.parquet`、`RefGPT-Fact/zh.parquet`、
> `CodeFeedback-zh/CodeFeedback-Filtered-Instruction-Chinese.jsonl`。

## 4. SFT v4 P0 审计

目标：先清身份、补可核验事实/数学/短代码、修格式、保留续写能力。

| 项 | 结果 |
|---|---|
| 本地身份清洗 | 905,718 行 → 命中 28,042（minimind 27,297 + jingyaogong 1,509）→ 清理后 **877,676** 行 |
| MathInstruct 中文 | 256,294 条；抽样 7.8% >512、36.5% 多选、均值 238 token；许可记录 MIT（上游子集另核） |
| CodeFeedback 中文 | 155,258 条；97.3% 输出代码、**93.4% >512 token**、16.6% 含占位/拒绝词；均值 855 token |
| COIG leetcode | 约 82% >512；可用约 2 千条 |
| v4 目标 | 约 812,098 条：本地 55 万、MathInstruct 5 万、CodeFeedback 1 万、leetcode 2 千、短代码 2 万、格式 5 千、续写 2 万、统一身份 1 千等 |
| 状态 | P0/P1/P2 均已完成；**SFT v4 已训练并评测（回退）**；v4b 数据已修但训练被 SIGTERM 中断（无 checkpoint） |

关键发现：**512 上下文下 CodeFeedback 只有约 6.6% 可用**，这解释了 v3 代码类只有
7.90/20——大量长代码在进入 cache 时已被截断/丢弃。v4 的代码目标从 8 万改为
“约 1 万短代码 + 短代码补充”，或单独评估 1024/2048 上下文改造。

## 5. SFT v4 实际数据与 v4b 修复（摘要）

- P1/P2 实际落盘：本地 550k、MathInstruct 50k、CodeFeedback 短 7,706、leetcode 短 2,000、
  身份 1k、格式 5k、短代码 19,912、续写 20k，复用 v3 外部 152,084；合计 **807,702**（chat 787,702 + continuation 20,000）。
- `cache/sft_v4`：753,231 条 / 203.87M token（train 749,580 / val 3,651）。
- v4b 修复：原始 905,718 → 清身份 28,042 → 删空 assistant 33,161 → 去评测重叠 10 → 剩余 844,505 →
  抽 550,000；重建 `cache/sft_v4b` = 751,515 条（train 747,872 / val 3,643）/ 207.75M token。
- SFT v4 训练 46,848 步（纯 223.2 分钟）并完成评测：v4 相对 v3 回退（A/B 46.6%），根因是空 assistant；
  v4b 训练于 2026-12-20 00:02 北京时间被 SIGTERM 中断（step 400/46,742，无 checkpoint）。
  详见 [07-sft-v4-next.md](07-sft-v4-next.md)；数据重建脚本 `scripts/build_sft_v4_local_clean.py`。

## 6. 许可与再分发提示

| 数据 | 用途 | 许可线索 | 备注 |
|---|---|---|---|
| Mobvoi 序列猴子 | 预训练（6L/16L 与 32k 混合线） | Apache-2.0（上游 README） | 不随仓库分发 |
| `opencsg/chinese-fineweb-edu-v2` | 32k 混合预训练（5B token） | 数据集卡 **apache-2.0**（2026-12-27 核对 hf-mirror；卡上已标注 deprecated，推荐 v2.1） | 不随仓库分发；内部 8 个来源的原始许可建议再核 |
| BAAI/COIG | SFT v3 | 数据集卡 Apache-2.0；**LeetCode 子集源自 CC-BY-SA-4.0 的 doocs/leetcode** | 混合许可；如再分发需遵循对应子集 |
| CohereLabs/aya_dataset（中文） | SFT v3 | 本地记录 Apache-2.0 | 使用前复核数据集卡 |
| Mutonix/RefGPT-Fact（中文） | SFT v3 | 本地记录 Apache-2.0 | 使用前复核 |
| dlface/CodeFeedback-Filtered-Instruction-Chinese | SFT v3 | 本地记录 Apache-2.0 | 使用前复核 |
| ALmonster/MathInstruct-Chinese | SFT v4 训练 | 本地记录 MIT；上游子集另核 | 使用前复核 |
| minimind `sft_t2t_mini.jsonl` | SFT v1–v3 | 来源 minimind；数据混合许可以其说明为准 | **不随仓库分发** |
| 160/38 题评测集 | 评测 | 本项目自编，随仓库分发 | 未记录污染审计，见 [05-evaluation.md](05-evaluation.md) |

> 标“本地记录”的许可是根据下载时的 `MANIFEST.md` 记录，未逐一联网复核；
> 公开仓库前请以数据集卡为准。本仓库只提供数据处理/训练/评测脚本，不再分发原始数据。

相关：[SFT](04-sft.md)、[评测](05-evaluation.md)、[下一步](07-sft-v4-next.md)。
