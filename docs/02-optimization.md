# 训练工程：从 1.76 万到 18.6 万 tok/s

> 这一节记录“把 2×V100 吃满”的工程优化，以及为长跑做的稳定性设计。
> 早期优化使用 120M 参数的 GPT-2 词表模型（block 512）；正式中文模型换 Qwen 词表后
> 6L 总参数变为 275.9M（Transformer 块仍 42.5M）。

## 1. 优化曲线

口径：120M 参数、block 512、单机 2×V100 16GB、每步 token 数随配置变化；
MFU 按 6 × 参数量 × token / 时间 / 峰值算力估算。

| 配置 | 吞吐 | 显存/卡 | MFU |
|---|---:|---:|---:|
| 原始版 fp32 · 单卡 · bs=12 | 1.76 万 tok/s | 9.7 GiB | 10% |
| 原始版 fp16 · 单卡 · bs=16 | 3.64 万 tok/s | 12.0 GiB | 21% |
| 融合注意力 fp16 · 单卡 · bs=24 | 7.48 万 tok/s | 10.4 GiB | 43% |
| 融合注意力 fp16 · 双卡 · bs=24 | 13.7 万 tok/s | 11.3 GiB | 39.5% |
| + `torch.compile` · 双卡 · bs=24 | 17.0 万 tok/s | 9.0 GiB | 49% |
| **+ `torch.compile` · 双卡 · bs=40** | **18.6 万 tok/s** | 13.3 GiB | **53.5%** |

累计约 **10.6×**。其中最终一档（18.6 万）只做了 6 步冒烟（原仓库 `src/video/train_ddp.log`），
不是完整训练；前几档同样是小步数探测。正式 6L/12L/16L 用的是 fp16 + 融合注意力 + DDP，
**没有开 `torch.compile`**（16L 的 `chunked_cross_entropy` 里有 `int(...)` 触发 graph break，
实测无收益；见 12L pilot 记录）。

### 为什么 MFU 到不了 80%

算子级 profile（单卡 bs=24）：

- GEMM 约 52% 时间，期间效率约 75%；
- cross-entropy softmax 约 7%；
- 逐元素算子 + LayerNorm 约 20%；
- attention 约 10%。

整体 MFU 被“不产生 FLOP 的访存密集算子”拖住。`torch.compile` 融合逐元素算子后从 43% 提到 53%；
再往上要更大 batch（已到 16 GiB 上限）、融合版 cross-entropy，或者换卡。

## 2. 五个关键改动

1. **fp16 AMP + GradScaler**：V100 的 fp16 Tensor Core 峰值约 125 TFLOPS，fp32 只有 15.7。
2. **融合注意力**：原来 12 个单头各自 matmul（每层 72 个小 kernel），改成一次 QKV 投影 +
   `F.scaled_dot_product_attention`；同时绕开 `float('-inf')` 掩码在 fp16 反传下出 NaN 的坑。
3. **双卡 DDP**：单机 2 卡扩展效率约 1.8×；这台机器只有 1 条 NVLink / 25.8 GB/s，够用。
4. **token 缓存 + mmap**：jsonl 只 tokenize 一次（8 进程约 340 万 token/s），训练时按需读页；
   Qwen 151k 词表用 uint32，GPT-2 用 uint16。
5. **梯度累积 + cosine/warmup**：正式 6L/12L/16L 的全局 batch 为 48 条（6L：12×2×2；12L/16L：8×3×2），24,576 token/步；lr 6e-4，warmup 2,000。早期 120M 优化时用过 96–160 条的全局 batch。

后续正式训练又补了：

- **梯度累积期间 `model.no_sync()`**：只在最后一个 micro-batch 做 DDP allreduce，
  数学上等价，省通信；
- **`--stop-step`**：预算实验到点存盘退出，lr 仍按 `--max-steps` 的余弦曲线，便于同配方对比；
- **分块交叉熵**：Qwen 词表下 `(B*T, 151936)` 整体 upcast 会 OOM，按 2048 行分块；
- **完整 checkpoint + 续训**：模型/优化器/调度器/scaler 全存；`--resume` 时快进数据位置
  （`NO_FAST_FORWARD=1` 可关闭）；config 不一致直接拒绝；
- **`torch.compile` 兼容**：保存时解包 `_orig_mod`，编译首步不计入吞吐。

## 3. 训练循环为什么不放在 notebook

DDP 需要每张卡一个独立进程。Jupyter 里 fork 多进程，只要前面碰过 CUDA，子进程就会报
`Cannot re-initialize CUDA in forked subprocess`。因此训练循环放在
[`src/train_gpt_ddp.py`](../src/train_gpt_ddp.py)，由 `torchrun` 起独立进程；
notebook 只负责传参、启动、看日志（原仓库的 `build_gpt.ipynb` 是教学版起点）。

## 4. 长跑稳定性

这台机器的 NVLink 有过间歇性 Xid 62/74 的历史，且 NVML 有把驱动锁死的病史。长跑设计：

| 机制 | 实现 | 说明 |
|---|---|---|
| Xid 熔断 | `scripts/run_pretrain.sh` 每 5s 看内核日志；新增 Xid 就给训练进程组发 SIGINT | 训练收到 SIGINT 后存盘退出；恢复用 `RESUME=1` |
| 热守护 | `src/thermal_supervisor.py` + `scripts/run_pretrain_thermal.sh` | 任一卡 ≥80°C → 暂停 → 冷却 30min → <75°C 才续训 |
| GPU 指标 | `src/gpu_metrics.py`，每次起一个带超时的 `nvidia-smi` 子进程 | 不常驻 NVML；读不到就丢一行，不拖住训练 |
| 存盘 | 每 2,000 步（SFT v3 每 5,000 步）保存；预训练保留最近 2 个分步 ckpt | 掉电/重启最多损失一个保存间隔 |
| 信号处理 | 预训练脚本捕获 SIGTERM/SIGINT，跑完当前 step 存盘再退出 | 避免半写 checkpoint |
| 功率上限 | 训练中 270W → 240W → 210W 两次下调；210W 下约 30.5k tok/s | 16L 全量实际在 210W 下完成 |

实际运行记录：

- **6L 全量**期间发生 **3 次 SIGTERM 重启**（原因未记录；仓库内没有 Xid 证据；
  supervisor 日志被覆盖）。重启后从 `ckpt_latest` 续训，最终 305k 完成。
  首次启动按 `--max-steps 302500`，step 172k 后重启才延长到 305k；
  日志明确提示“余弦曲线会被拉伸”（lr 差异 <2%，但严格说 schedule 不完全一致）。
- **16L 全量**：8h pilot（37k）→ 续训 268k，在 210W 下完成；全程 Xid 0。
- **12L pilot**：10k 步，Xid 0。

## 5. 本地 Web 测试台

`web/` 是一个纯标准库的本地模型测试台，没有第三方 Web 依赖：

- 流式 SSE 生成；基座模型用“续写”模式，SFT 模型用 Qwen chat 模板；
- 模型列表来自仓库根 `checkpoints*/*.pt`；LRU 缓存最近 2 个模型；
- `auto` 设备在 GPU 空闲 < 5 GiB 时退回 CPU，避免和训练抢显存；
- 推理侧默认 `repetition_penalty=1.10`、`eos_bias=2.0`、`penalty_scope=gen`
  （来自 v1 的 160 题 A/B，见 [05-evaluation.md](05-evaluation.md)）；
- 只监听 `127.0.0.1`（无鉴权，不要直接暴露公网）。

安全加固（相对原仓库）：模型 id 必须来自 checkpoint 列表；`torch.load` 使用
`weights_only=True`；静态文件用 `Path.is_relative_to` 校验；限制 `max_tokens` 等采样参数。

## 6. 证据与边界

- 三张对比图：`results/figures/pretrain_6l_full.png`、
  `pretrain_6l_12l_16l_full.png`、`pretrain_12l_vs_6l.png`，可用
  `scripts/plot_pretrain_curve.py`、`scripts/compare_pretrain_runs.py`、
  `scripts/compare_12l_pilot.py` 从 `results/logs/` 重新生成。
- 早期 120M 的 10.6× 表来自 notebook/commit 记录与 6 步冒烟，不是正式训练曲线；
  不要把它与 6L/12L/16L 的结果混为同一实验。
- 正式模型的吞吐低于 18.6 万是预期：词表从 50k 扩到 151k、块参数/参数总量变大、
  未开 compile、上下文/bs 不同。

来源与许可见 [NOTICE.md](../NOTICE.md)；模型结构改编自上游教学 notebook。
