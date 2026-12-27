# 新 32k 词表、FineWeb-Edu-Chinese v2 与 10B 混合语料

> 主线结论：为把预训练语料从单一 monkey 扩展到 **monkey + FineWeb-Edu-Chinese v2（各 5B token）**，
> 重新训练了 32k BPE 词表 `zh32k_mix_v1`，并构建了 10B token 的 `uint16` 混合 cache。
> 词表、数据与过滤口径对齐后，才能和下一轮的 32L×1024 预训练（[10-32k-32l-pretraining.md](10-32k-32l-pretraining.md)）一起看。
> 本仓库不分发原始数据、tokenizer 文件、cache 或权重；这里给出规则、脚本、统计与可复现命令。

## 1. 产物与配比

| 项 | 值 |
|---|---|
| 预训练语料 A | Mobvoi 序列猴子开放语料（Apache-2.0），5.0B token，保持原样（只读 `text`） |
| 预训练语料 B | `opencsg/chinese-fineweb-edu-v2`（625 parquet shard，约 566GB），5.0B token，清洗/过滤/去重后 |
| 混合 cache | `cache/tokens_mix10b_32k.bin`（uint16，10,000,000,000 token / 20GB）+ `.meta.json` |
| 词表 | `zh32k_mix_v1`：32,000 BPE，ByteLevel，`<|endoftext|>`=0（eos/pad）、`<|im_start|>`=1、`<|im_end|>`=2 + chat template |
| 验证集 | 最后 2% = 200M token，因两路按 100M token 交替写入，val 同时含 monkey 与 FineWeb |
| 训练用量 | 400k 步 × 24,576 = 9.8304B token ≈ 1.00 epoch（尾部约 0.3% 进第 2 epoch） |

FineWeb-Edu-Chinese v2 本身混合了 8 个来源：IndustryCorpus2、CCI3、TeleChat、SkyPile、wanjuan、
ChineseWebText、WuDao、MiChao。本轮没有额外引入 ChineseWebText2.0/IndustryCorpus/中文 Wikipedia。

## 2. FineWeb 抽样质检（2026-12-21）

在下载进行中的 9 个完整 shard 上抽样 1,500 篇（3 shard × 500，seed `20261221`），报告要点：

- `score` 均值 0.7003、中位 0.6863、p10 0.6143（下限截在 0.60 附近，不是绝对质量分）；
  `score < 0.62` 占 13.8%，`< 0.65` 占 31.1%，`< 0.70` 占 56.3%。
- 字符数中位 1,202、p99 8,301；无空文本；`< 200` 字占 1.07%；汉字占比均值 0.828、`< 0.30` 占 0.80%。
- 噪声集中在**图片/URL**：Markdown 图片 2.00%、裸 URL 2.87%，几乎都来自 MiChao
  （MiChao 内图片率 50.9%、URL 率 47.5%）；空白不整洁占 26.3%（可归一化，不必丢）。
- 来源构成差异大（分片间波动明显）：抽样中 IndustryCorpus2 20.0%、TeleChat 17.9%、CCI3 17.6%、
  SkyPile 14.4%、wanjuan 12.9%、ChineseWebText 7.1%、WuDao 6.1%、MiChao 3.9%。
- 评测 prompt 污染：长度 ≥8 字的精确包含命中 0；≥20 字的 10-gram 近似匹配（包含率 ≥0.5）命中 0。
- 分片 token 估算：旧 32k 词表下约 0.6065 token/字、单 shard ≈ 3.05 亿 token；625 shard 全量约
  **190.6B token**（约为官方宣称 420B 的 0.45 倍，不要用 420B 规划容量）。

结论：按照“**score ≥ 0.62 + 清图片/URL/HTML + 去 MiChao + TeleChat 降权 50% + 精确去重**”构建
混合 cache，在保量与降噪之间取平衡。

## 3. 新 32k 词表 `zh32k_mix_v1`

- 训练脚本：`scripts/train_zh32k_mix.py`（BPE，`vocab_size=32000`，`min_frequency=2`，ByteLevel）。
- 训练样本：**100MB monkey + 约 96MB FineWeb**（从 10 个 FineWeb shard 取头部文档并清洗过滤，
  47,778 篇），合计约 196MB；训练耗时 BPE 853s，峰值 RSS 约 42GB。
- 旧词表 `zh32k_final` 只用 100MB monkey 训练（单源）；新词表补了 FineWeb 与更完整的
  特殊 token/chat template，供混合预训练与后续 SFT 使用。
- 留出集 tokens/字符（不含 special token）：

| 留出集 | 旧 `zh32k_final` | 新 `zh32k_mix_v1` |
|---|---:|---:|
| monkey 留出 200 篇 | 0.6106 | 0.6161 |
| FineWeb 留出 5,092 篇 | 0.6217 | 0.6072 |

- **口径说明**：tokenizer 训练样本采集于 FineWeb 质检定稿之前（`score≥0.6`、全部来源，仍做
  图片/URL 清洗）；随后 cache 用更严格的 `score≥0.62` + 去 MiChao + TeleChat 降权。
  两者分布差异很小，FineWeb 压缩率还略好；因此**没有重训 tokenizer**，在此明确记录。

## 4. FineWeb 过滤规则

实现见 `scripts/mix_data_utils.py`（`FineWebConfig` / `clean_fineweb_text` / `accept_fineweb` / `iter_fineweb_docs`）。

清洗（不丢文档）：去 Markdown 图片、HTML 标签、裸 URL、控制字符；行内空白归一、行首尾 strip、
3+ 连续换行折成 2 个。

| 规则 | 阈值 | 依据 |
|---|---|---|
| `score` | `>= 0.62` | 质检推荐 0.62（丢约 13.8%）或 0.65（丢约 31.1%）；选 0.62 保量 |
| 长度 | `200 <= chars <= 1,000,000` | <200 字约 1.1%；超长不丢，由 512 滑窗切分 |
| 汉字数 | `CJK >= 50` | 去掉几乎无中文的文档 |
| 汉字占比 | `CJK / 非空白字符 >= 0.30` | 抽样约 0.8% 低于 0.3 |
| 来源 `MiChao` | 整源丢弃 | 图片率 50.9%、URL 率 47.5%，score 均值最低（0.6679） |
| 来源 `TeleChat` | 确定性保留 50%（文本 hash `% 1000 < 500`） | 政策/党建模板文多，score 均值 0.6809；降权不整源丢 |
| 去重 | clean 后全文 `blake2b-64` 精确去重 | 抽样内重复为 0；仅做精确去重，未做 MinHash |

monkey 不做上述过滤（保持与旧 16L/32k 实验一致），只跳过 JSON 解析失败行。

## 5. 混合 cache 构建结果

- 构建脚本：`scripts/build_mix_cache.py`；两路各按 **100M token 一块交替写入**，每篇文档末尾追加
  `<|endoftext|>`；主进程读 parquet/JSONL、清洗过滤/去重，多进程 tokenize（本轮 24 worker，
  `inflight=64`）；超出目标的部分在末尾截断，保证整数目标。
- 实测：2026-12-21 17:14–18:17 UTC，**3,733.3s（62.2 分钟）**；起始时可用 24 个完整 shard、
  实际使用 **21 个**；峰值约 2.67M token/s。
- 产物精确为 **10,000,000,000 token / 20,000,000,000 bytes**；monkey 5,000,000,000 token
  （9,413,000 篇）+ FineWeb 5,000,000,000 token（4,560,000 篇）。
- FineWeb 过滤统计（共读 6,380,390 篇）：

| 原因 | 篇数 |
|---|---:|
| low_score | 822,081 |
| low_cjk | 446,772 |
| downweight（TeleChat） | 393,742 |
| drop_source（MiChao） | 107,716 |
| short | 31,187 |
| low_cjk_ratio | 17,044 |
| dup | 1,845 |
| long | 3 |
| **保留 `docs_kept`** | **4,560,000** |

- 保留来源（实际 21 个 shard）：CCI3 1,058,534（23.2%）、IndustryCorpus2 995,506（21.8%）、
  ChineseWebText 658,748（14.4%）、wanjuan 604,518（13.3%）、SkyPile 559,458（12.3%）、
  TeleChat 394,016（8.6%）、WuDao 289,220（6.3%）、MiChao 0。
- 校验：`vocab=32000`、抽样 token 最大值 31,968、抽样解码正常；EOS 比例约 0.14%/token；
  train/val 窗口数 = 19,103,313 / 389,863。
- 原始构建日志：`results/logs/build_mix10b_cache.log`；tokenizer 训练日志：`results/logs/tok32k_mix_train.log`。

## 6. 复现命令

> 需要自行准备原始数据与 tokenizer 环境；以下命令在仓库根目录执行，默认路径可用环境变量/参数覆盖。
> 原始数据不随仓库分发：`data/mobvoi_seq_monkey_general_open_corpus.jsonl`、FineWeb parquet
> 放到 `data/chinese-fineweb-edu-v2/`（可用 `HF_ENDPOINT=https://hf-mirror.com` 下载
> `opencsg/chinese-fineweb-edu-v2`）。

```bash
# 1) 新 32k 混合 tokenizer（monkey 100MB + FineWeb ~96MB；旧词表仅用于压缩率对比，可省略）
python scripts/train_zh32k_mix.py \
  --monkey data/mobvoi_seq_monkey_general_open_corpus.jsonl \
  --fineweb-dir data/chinese-fineweb-edu-v2 \
  --out data/tokenizers/zh32k_mix_v1

# 2) 构建 10B 混合 cache（5B monkey + 5B FineWeb；约 60 分钟、需约 20GB 磁盘）
python scripts/build_mix_cache.py \
  --tokenizer data/tokenizers/zh32k_mix_v1 \
  --monkey data/mobvoi_seq_monkey_general_open_corpus.jsonl \
  --fineweb-dir data/chinese-fineweb-edu-v2 \
  --out cache/tokens_mix10b_32k.bin
```

依赖：`tokenizers`、`transformers`、`pyarrow`、`numpy`（`requirements-v100.txt` 已包含）。

## 7. 限制

- FineWeb 只抽样了 1,500 篇做质检；token 总量、来源结构随 shard 变化，全量无法逐一复核。
- 精确去重只去掉完全相同的 clean 后文本；近似重复未处理。
- 本轮只使用 21 个 shard 即凑满 5B token；其余 604 个 shard（约 184B token）留作后续扩容。
- 混合比例只有 50/50 一档，没有做配比消融。

相关：[预训练](03-pretraining.md)、[32k/32L 预训练](10-32k-32l-pretraining.md)、[数据许可](06-data.md)。
