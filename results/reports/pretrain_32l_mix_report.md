# 32L×1024 混合语料预训练报告（2026-12-21 ~ 12-27）

> 数据：`cache/tokens_mix10b_32k.bin`（monkey 5B + FineWeb-Edu-Chinese v2 5B，32k 词表 `zh32k_mix_v1`）。
> 配置：32L×1024d（16 头，tied，436.2M）、block 512、bs6×accum4×2 卡 = 24,576 token/步、
> lr 3e-4 cosine、warmup 4,000、400,000 步、seed 1024；180W/卡功耗上限（12-23 14:24 起）。
> 原始日志：`results/logs/pretrain_32k_32l_mix.log`、`results/logs/eval_final_32k_32l_mix.log`。
> 曲线：`results/figures/pretrain_32k_32l_mix.png`。

## 1. 运行结果

| 项 | 值 |
|---|---|
| 启动 / 结束（UTC） | 2026-12-21T18:17:22Z / 2026-12-26T22:34:32Z（exit 0） |
| 步数 / token | 400,000 / 9,830,400,000 |
| 墙钟 / 纯训练 | 124h17m10s / 7,229.9 分钟（120h29m54s） |
| 平均吞吐 / MFU | 22,661 tok/s / 23.7% |
| 显存峰值 | 13.45 GiB/卡（日志）；nvidia-smi 约 14.77 GiB/卡 |
| 最终训练 loss | 3.2409（step 400,000 单步） |
| 训练日志最终 `[eval]` | 3.0867（step 400,000；仅 122,880 token 的快速子集） |
| 独立复评 | **3.2654 / ppl 26.19 / 4.711 bits/token**（491,520 token） |
| 稳定性 | 无重启；温度保护 0 次；Xid 0；180W 上限生效 |

## 2. 训练曲线

![32L×1024 mix curve](../figures/pretrain_32k_32l_mix.png)

- 训练 loss 从 step 50 的 10.0119 降到 3.2409；训练 eval 从 step 2,000 的 6.4134 降到 3.0867。
- 每个 eval 点（每 2k 步）数值见原始日志；最后 5k 步训练 loss 均值 3.2230。

## 3. 独立复评与验证集口径

`scripts/eval_final.py`：`--ckpt .../ckpt_step400000.pt --cache cache/tokens_mix10b_32k.bin --val-batches 240 --batch-size 4`
（960 个 512-token 窗口 / 491,520 token，val split 最后 200M token，tokenizer=`zh32k_mix_v1`）。

| 评估 token 数 | 窗口 | val_loss |
|---:|---:|---:|
| 122,880 | 240 | 3.0867（= 训练日志最终快速 eval） |
| 245,760 | 480 | 3.1329 |
| 491,520 | 960 | **3.2654** |

验证区（最后 200M token）内容异质性大，训练日志里的 20-batch 快速 eval 只覆盖最前面
122,880 token、偏易；**最终质量以 491,520-token 独立复评 3.2654 为准**，训练曲线内的 val_loss
只适合同口径看趋势。

生成样例（temp 0.8 / top-k 50 / 120 token，6 个 prompt × 2）显示：新闻/公文腔与句子通顺度可，
但仍有复读、主题漂移、事实错误；知识/推理类 prompt 基本答不对。**base 模型，不是对话模型**；
完整样例见 `results/logs/eval_final_32k_32l_mix.log`。

## 4. 与其它阶段的关系

- 与 6L/12L/16L（Qwen 151k 词表、monkey-only 7.5B token）**不可直接比 val_loss**；
  32L 的 3.2654 与 16L 的 3.0873 是不同词表/数据/评测样本，不能读成“32L 更差”。
- 32k 线内部的同口径数据：64L×768 8h（14k 步，val 4.0794）→ 32L×1024 8h（29k 步，val 3.8517）
  → 32L×1024 全量（400k 步，独立 3.2654）。
- 尚未做 32L base 的 SFT；下一步见 `docs/10-32k-32l-pretraining.md` 与 `docs/07-sft-v4-next.md`。
