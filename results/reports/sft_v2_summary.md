# SFT v2 重训（2026-12-14）

## 改动（相对 v1）

| 项 | v1 | v2 | 理由 |
|---|---|---|---|
| 训练数据 | `cache/sft_200k`（199,998 条） | **`cache/sft_clean`（184,675 条）** | 清洗：去掉 5.1% 被截断、吃不到 `<|im_end|>` 的样本 + 2.7% 高复读样本（token 4-gram rep4>0.30） |
| 验证集 | 原最后 3,999 条 | **完全不变**（`meta.n_val=3999`） | 保证 val_loss 与 v1 同口径可比 |
| `<|im_end|>` 权重 | 1.0（与普通 token 相同） | **3.0**（加权 CE，仅训练；eval 仍用普通 CE） | 针对"正常结束率只有 33~44%"：结束符在 SFT 数据里只占 0.73% token，加权让它更快学会收尾 |
| batch / 卡 | bs10 × 1（后段） | bs8 × 1（GPU1） | 加权 CE 需要同时持有 logits，bs8 留显存余量（实测 10.8/15.8 GiB） |
| 步数 | 12,000 | **14,000**（≈ 57.3M token ≈ 1.05 epoch） | 清洗后训练集变小，补到 ~1 epoch |
| 其它 | lr 1e-5 / warmup 50 / dropout 0 / 单卡 | 同 | 不变 |

## 实现改动

- `scripts/build_sft_clean.py`：从 `cache/sft_200k` 构建清洗缓存（可复现）；
- `src/video/train_gpt_sft.py`：
  - 新增 `--eos-weight`（默认 1.0，v2 用 3.0）与 `weighted_sft_loss`（分块加权 CE，和原 chunked CE 同样的显存策略）；
  - `n_val` 支持读 `meta["n_val"]`（保持 v1/v2 验证集完全一致）。

## 启动

`llm-sft-v2.service`（systemd 用户服务，单卡 GPU1；web 服务继续用 GPU0）：

```
--base checkpoints_full_1x/ckpt_step305000.pt
--data-prefix cache/sft_clean --out-dir checkpoints_sft_v2
--batch-size 8 --max-steps 14000 --eos-weight 3.0
--lr 1e-5 --warmup-steps 50 --eval-interval 1000 --log-interval 50 --save-interval 2000
```

监控：

```bash
python scripts/sft_progress.py --unit llm-sft-v2 --out-dir src/video/checkpoints_sft_v2 --watch 10
```

## 跑完后的验证计划

1. **全量 val 对比**：v1、v2 都在同一 3,999 条验证集上用普通 CE 评一次（训练中的 eval 只是 30 batches 抽样，不够严谨）；
2. **160 题自动评测**（`scripts/eval_sft.py`，penalty 1.10 + eos 2.0 + scope=gen）：看 rep4 / stop% / 字数；
3. **160 题盲 A/B**：v2 vs v1（以及 v2+penalty vs baseline），确认质量没有下滑；
4. 若 stop% 明显提升、rep4 不涨、盲评不输 → 用 v2 替换 web 默认模型。

---

## 结果（2026-12-14 12:14 完成）

- 训练：14,000 步，36.2 分钟，显存峰值 8.67 GiB/卡，结束 loss（加权）2.6219、eval（30 batch）2.6395。
- 产物：`checkpoints_sft_v2/sft_step{2000..14000}.pt` + `sft_latest.pt`。

### 全量验证集（3,999 条，普通 CE，同口径）

| 模型 | val_loss |
|---|---|
| base 305k | 3.9319 |
| **v1 (`sft_step12000`)** | **2.5786** |
| v2 (`sft_step14000`) | 2.6401 |

> 5% 被截断的样本（无 `<|im_end|>`）对 val_loss 影响很大：只在干净子集（3,385 条）上评，
> v1 = **1.8588**、v2 = **1.8745** —— v2 仍略差 0.016。

### 160 题自动指标

| 配置 | 字数 | rep4 | echo% | stop% |
|---|---|---|---|---|
| v1 + 无惩罚 | 156 | 0.212 | 4% | 33% |
| v2 + 无惩罚 | 152 | 0.222 | 3% | 34% |
| v1 + penalty(gen) | 140 | 0.080 | 4% | 44% |
| v2 + penalty(gen) | 137 | 0.077 | 3% | 46% |
| v2 + penalty(gen), **max_tokens=300** | 253 | 0.127 | 3% | **69%** |

### 结论

1. **v2 没有稳定超过 v1**：val_loss 略差（全量 +0.061、干净子集 +0.016），自动指标基本持平
   （rep4 0.077 vs 0.080，stop 46% vs 44%）。数据清洗 + eos_weight=3 这一版的收益不明显。
2. **"正常结束率低"主要是 max_tokens=120 的截断统计**，不是模型不会停：v2 在 max_tokens=300 时
   自然结束率 69%。之前把 stop% 33~44% 当成严重问题，被这个截断口径误导了。
3. v2 训练 token 比 v1 少约 15%（57.3M vs 67.6M），且清洗删掉了困难样本——可能是 val_loss 变差的主因，
   而不是 eos 加权的负作用。
4. **建议**：默认模型继续用 v1（`checkpoints_sft_full/sft_step12000.pt`）——它 val_loss 更低、
   token 预算更大、指标不输。v2 留作备选；如果要继续，可给 v2 补步数（resume）或把 eval 口径改成 max_tokens=300。
