# 32k + tied 的 32L×1024 预训练：容量探针、8h 试跑与 400k 全量

> 主线结论：在 32k 词表 + 共享 embedding 下，**32L×1024（436.2M）** 是 2×V100 上速度与
> 容量最平衡的形状；2026-12-21 ~ 12-27 用它跑了 **400,000 步 / 9.8304B token** 的
> monkey + FineWeb 混合语料全量预训练，最终独立复评 **val_loss 3.2654 / ppl 26.19**。
> 这是 **base 模型**，不具备对话/指令能力；与 6L/12L/16L 的数据、词表、步数都不同，不能直接横比。

## 1. 为什么从 16L/768 换到 32L/1024 + 32k

- 32k BPE + shared embedding 把 151k 词表的大 logits 与 embedding 显存省了下来：
  同一个 16L/bs8 从 14.46 GiB 降到 5.87 GiB，因此可以在 16 GiB 卡上显著加深。
- 旧主线 16L/768 在 305k 步、7.5B token 上到 3.0873（独立复评）；继续用 16L 加数据收益有限，
  但直接上 64L×768 太慢（见下），且块参数并不比 32L×1024 多多少。
- 32k 词表也更贴近中文（旧 Qwen 151k 词表对中文过于细碎）；词表训练与混合语料见
  [09-32k-tokenizer-fineweb.md](09-32k-tokenizer-fineweb.md)。

## 2. 显存上限：`--tie-embeddings` 的 1 步探针

条件：2×V100 16GB，fp16，DDP，`vocab=32000`、`tie_embeddings=True`、block 512、每步 24,576 token；
用 `scripts/probe_tie_memory.py` 单卡模拟（随机 token、临时 cache，吞吐仅作粗估；显存/层数结论可用）。

| 层数 | 总参数 | bs8×accum3 显存/卡 | bs4×accum6 显存/卡 | 结果 |
|---:|---:|---:|---:|---|
| 16 | 138.3M | 5.87 GiB | — | 可跑 |
| 24 | 195.0M | 6.46 GiB | — | 可跑 |
| 32 | 251.7M* | 8.07 GiB | 5.84 GiB | 可跑 |
| 40 | 308.4M | 9.69 GiB | 7.08 GiB | 可跑 |
| 48 | 365.0M | 11.32 GiB | 8.35 GiB | 可跑 |
| 56 | 421.7M | 12.93 GiB | 9.63 GiB | 可跑 |
| 64 | 478.4M | **14.55 GiB** | 10.90 GiB | bs8 上限附近 |
| 68 | — | OOM | — | 失败 |
| 72 | 535.1M | — | 12.18 GiB | 可跑 |
| 80 | 591.8M | — | **13.46 GiB** | bs4 上限附近 |
| 88+ | — | — | OOM | 失败 |

\* 探针表用 `n_embd=768`、`n_head=12`（32L/768 = 251.7M）；正式 32L×1024 为 436.2M（块参数约 403M）。
结论：bs8 最大可到 64L；bs4 可到 80L。但深度收益未知、训练时间线性增长，先按 32L/1024～40L 档选。

显存实现：`src/train_gpt_ddp.py` 新增 `GPTConfig.tie_embeddings` 与 `--tie-embeddings`
（`lm_head.weight = token_embedding.weight`，默认关闭，旧 checkpoint 兼容）。

## 3. 64L×768 8h 试跑（为什么放弃深窄）

配置：32k 词表 + tied、block 512、每步 24,576 token、lr 3e-4、warmup 4000、`stop_step=14,000`。
- bs8×accum3 与 bs6×accum4 都在真实数据上 OOM（峰值 >15.77 GiB），最终定 **bs4×accum6**，显存 14.21 GiB/卡。
- 结果：14,000 步 / 344,064,000 token，纯训练 **376.0 分钟**，平均 **15,252 tok/s**，最终 loss 3.9831，
  step 14k eval **4.0794**；温度保护未触发、Xid 0。
- 提速：`--compile` 探针约 16.9k tok/s（+11%），但 bs6×accum4+compile 仍 OOM；bs8/bs6 均过不了。
- 结论：64L×768 太慢（305k 步粗估 6+ 天），且块参数只比 32L×1024 多约 11%，不是首轮好选择。

## 4. 2k 步形状 A/B（同 32k/tied cache、24,576 token/步、lr 3e-4）

| 模型 | 每卡显存 | 纯训练 | 平均 tok/s | 最终 loss | step 2k val_loss |
|---|---:|---:|---:|---:|---:|
| 64L×768（bs4×accum6） | 14.21 GiB | 53.7 min | 15,252 | — | 6.4748 |
| **32L×1024（bs6×accum4）** | **13.45 GiB** | **35.0 min** | **23,435** | 6.3171 | **6.3209** |
| 36L×1024（bs4×accum6） | 13.35 GiB | 47.5 min | 17,242 | 6.3053 | 6.3232 |

- 32L×1024 的 step 2k val 最低，同时快 35%；36L×1024 val 几乎一样但慢 12.5 分钟。
- 32L×1024 bs6×accum4 稳定步吞吐约 **24.6k tok/s**；bs8×accum3 OOM。→ 选 **32L×1024**。
- 原始日志：`results/logs/pretrain_32k_64l.log`、`results/logs/ab_32k_32l_36l.log`。

## 5. 32L×1024 的 8h monkey 验证

- 从 2k 续到 **29,000 步**；本段 27,000 步 / 663,552,000 token，纯训练 476.8 分钟，
  平均 **23,193 tok/s**，显存峰值 13.46 GiB/卡，MFU 24.3%。
- 最终训练 loss **3.8015**（step 29,000）；最后 eval 在 step 28,000：**val_loss 3.8517**。
- 同 step 14,000：32L **4.0706** vs 64L **4.0794**；32L 略低且吞吐高约 52%。
- 结论：32L×1024 + bs6×accum4 通过 8h 验证，改为新词表/混合数据的长期全量训练。
- 原始日志：`results/logs/pretrain_32k_32l_8h.log`。

## 6. 400k 全量训练配置与结果

| 项 | 值 |
|---|---|
| 模型 | 32L × 1024d，16 头，tied embedding，block 512，32k 词表；**436.2M 参数**（块参数约 403M） |
| 并行 / 精度 | 2× Tesla V100-SXM2-16GB，DDP，fp16；bs6/卡 × accum4 × 2 卡 = **24,576 token/步** |
| 优化器 / 调度 | AdamW，lr 3e-4，cosine 到 400k，warmup 4,000，wd 0.1，grad clip 1.0，dropout 0.1，seed 1024 |
| 数据 | `cache/tokens_mix10b_32k.bin`（10B token：monkey 5B + FineWeb 5B；val=最后 2%） |
| 步数 / token | **400,000 步 / 9,830,400,000 token**（≈ 1 epoch；尾部约 0.3% 进第 2 epoch） |
| 评估 / 存盘 | 每 2k 步 eval（20 batches/卡）、每 2k 步保存，keep-last 2；共 200 次 eval、200 次保存 |
| 功耗上限 | 210W/卡（70%）→ **180W/卡（60%）**（2026-12-23 14:24 北京时间起，天气变热后下调） |

**运行记录**

- 启动：2026-12-21T18:17:22Z；结束：2026-12-26T22:34:32Z（exit 0，日志 `=== 32L mix 预训练结束 rc=0 ===`）。
- 墙钟 **124h17m10s（5.18 天）**；纯训练 **7,229.9 分钟 = 120h29m54s**；eval/存盘等开销约 3h47m。
- 吞吐：全程平均 **22,661 tok/s**，末段约 22.4k（1,095–1,097 ms/步）；MFU ≈ **23.7%**。
- 显存：训练时 nvidia-smi 显示 14.77 GiB/卡（含缓存/碎片），日志记录显存峰值 13.45 GiB/卡。
- 最终训练 loss **3.2409**（step 400,000，单步采样）；训练日志最终 `[eval]` **3.0867**。

**独立复评（`scripts/eval_final.py`，step 400000，491,520 token）**

```
val loss   : 3.2654   （ppl 26.19，bits/token 4.711）
验证集     : 200M token 中取 960 个 512-token 窗口（240 batch × bs4）
```

> **重要口径**：末段 200M token 的验证区内容异质性大。训练日志里的 20-batch 快速 eval 只覆盖
> 最前面的 122,880 token，恰好偏易（复算 = 3.0867）；同一模型在 245,760 token 上为 3.1329、
> 491,520 token 上为 **3.2654**。所以训练曲线里的 val_loss 只适合同口径看趋势，
> **最终质量以 491,520 token 的独立复评 3.2654 为准**（曲线图仍按训练日志的 3.0867 画）。
> 这一点与 6L/12L/16L 时“训练 eval 与独立复评只差 0.001–0.002”的经验不同，是本轮的新发现。

- 完整训练/eval 日志：`results/logs/pretrain_32k_32l_mix.log`、`results/logs/eval_final_32k_32l_mix.log`；
  曲线：[`results/figures/pretrain_32k_32l_mix.png`](../results/figures/pretrain_32k_32l_mix.png)。

**生成样例与能力边界**（完整见 `results/logs/eval_final_32k_32l_mix.log`）

- 新闻/公文腔、句子通顺度明显好于早期模型；“人工智能的未来是”能写出成段论述，“招聘岗位：”能写出
  完整岗位描述。
- 仍有**重复、主题漂移、事实错误**；“Python 中读取文件的正确方式是”“loss 突然变 NaN”等知识/推理题
  基本答不对。用户实测在 Web 测试台调高采样参数后“开始说人话了”——是续写层面的进步，
  **不是指令遵循/对话能力**，SFT 仍不可省。
- 这是 **base 模型**，不要用对话模式测；Web 测试台请选“续写”。

## 7. 稳定性与功耗

- **零中断**：全程无重启、无温度保护暂停、**Xid 0**；温度保护日志为空。
- 温度大致 50–65°C；功耗上限 180W 生效（偶发瞬时采样尖峰到 230–240W，属采样瞬间）。
- 180W 的影响：相对 210W，吞吐约下降 4–5%（23.4k → 22.3k tok/s，约 1,052 → 1,100 ms/步）。
- 训练期间 `llm-web` 停止以释放显存；训练结束 22:35:12Z 由 watcher 自动恢复。
- checkpoint：`checkpoints_32k_32l_mix/ckpt_step400000.pt`、`ckpt_latest.pt`、`ckpt_step398000.pt`
  （各约 5.2GB；keep-last 2 + latest）。

## 8. 复现命令

```bash
# 数据与 tokenizer 准备见 docs/09
TIE_EMBEDDINGS=1 N_LAYER=32 N_EMBD=1024 N_HEAD=16 \
PER_DEVICE_BATCH_SIZE=6 GRAD_ACCUM=4 \
MAX_STEPS=400000 WARMUP_STEPS=4000 LR=3e-4 EVAL_BATCHES=20 \
CACHE=cache/tokens_mix10b_32k.bin TOKENIZER=data/tokenizers/zh32k_mix_v1 \
OUT_DIR=checkpoints_32k_32l_mix bash scripts/run_pretrain.sh

# 独立复评（需要 GPU；权重与 cache 不随仓库分发）
python scripts/eval_final.py \
  --ckpt checkpoints_32k_32l_mix/ckpt_step400000.pt \
  --cache cache/tokens_mix10b_32k.bin \
  --val-batches 240 --batch-size 4 --gen 120
```

依赖 `--tie-embeddings`（`src/train_gpt_ddp.py`）与 v2 tokenizer（`zh32k_mix_v1`）。
`eval_final.py` 会从 checkpoint 的 `args.tokenizer` 读取词表；若换机器，先用 `TOKENIZER=...`
重新训练或把 tokenizer 放到同一路径/改 `--tokenizer`。

## 9. 限制

- 单 seed、单数据流；没有多 seed 方差；只训了约 1 epoch，多 epoch 收益未验证。
- 32L×1024 与 36L×1024 只比了 2k 步；64L×768 只跑了 14k 步；形状结论是“短程 + 8h 验证”级别。
- 与 6L/12L/16L（Qwen 151k 词表、monkey-only 7.5B token、不同步数）**不可直接比 val_loss**；
  “32L 比 16L 好”需要同数据/同词表的对照，本轮没有做。
- 32L 的独立复评只有 491,520 token 一个抽样口径；验证区异质性说明 3.2654 仍有采样误差。
- 没有做 32L base 上的 SFT；Web 测试台只是续写测试，不能当聊天模型。
- 功耗上限与温度受环境（天气/散热）影响；180W 是用户侧的硬约束，不是硬件最优。

相关：[数据与词表](09-32k-tokenizer-fineweb.md)、[16L 主线预训练](03-pretraining.md)、
[SFT 与评测](04-sft.md)、[复现](08-runbook.md)。
