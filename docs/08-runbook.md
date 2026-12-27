# 复现手册

> 所有命令默认在**仓库根目录**执行。需要 NVIDIA GPU（V100 或更新；本项目在 2×V100 上验证）。
> 权重、数据、缓存不进仓库；请按下面步骤自行准备。
> 历史日志与报告保留原实验的目录名；新命令使用 `checkpoints_pretrain*` / `checkpoints_sft*`。

## 1. 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
# V100 必须用含 sm70 的 wheel：cu118 / cu121 / cu124；不要用 CUDA 13
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-v100.txt
```

`requirements-v100.txt` 只列核心依赖：`transformers`、`numpy`、`tiktoken`、`matplotlib`、
`pyarrow`。`torch` 单独装。训练/评测需要 GPU；`web` 可在 CPU 运行（慢）。

## 2. 数据

预训练语料来自 [Mobvoi 序列猴子开放语料](https://github.com/mobvoi/seq-monkey-data)；
SFT 数据来源与许可见 [06-data.md](06-data.md)。把原始数据放在 `data/`（已被 `.gitignore` 忽略）。

```bash
# 预训练：jsonl -> token 缓存（uint32，约 30GB for 7.4B tokens）
python src/train_gpt_ddp.py --prepare \
  --data-path data/corpus.jsonl --cache cache/tokens_qwen.bin \
  --tokenizer Qwen/Qwen2.5-0.5B --max-lines 0

# 32k 混合线：新词表 + 10B 混合 cache（5B monkey + 5B FineWeb；详见 docs/09）
python scripts/train_zh32k_mix.py \
  --monkey data/mobvoi_seq_monkey_general_open_corpus.jsonl \
  --fineweb-dir data/chinese-fineweb-edu-v2 \
  --out data/tokenizers/zh32k_mix_v1
python scripts/build_mix_cache.py \
  --tokenizer data/tokenizers/zh32k_mix_v1 \
  --monkey data/mobvoi_seq_monkey_general_open_corpus.jsonl \
  --fineweb-dir data/chinese-fineweb-edu-v2 \
  --out cache/tokens_mix10b_32k.bin

# SFT v3 数据：本地 + 外部 -> 去重/切 val -> tokenize -> 清洗
python scripts/build_sft_v3_mix.py \
  --local data/sft_t2t_mini.jsonl --external-dir data/external_sft \
  --out-dir data/sft_mix
python src/train_gpt_sft.py --prepare \
  --data-path data/sft_mix/mixed.jsonl --data-prefix cache/sft_mix_raw \
  --tokenizer Qwen/Qwen2.5-0.5B --max-samples 0
python scripts/clean_sft_mix.py \
  --src cache/sft_mix_raw --dst cache/sft_mix --val-count 3862 --max-rep 0.30
```

## 3. 预训练

### 16L 全量（305k 步 / 7.5B token，纯训练约 67.6h）

```bash
OUT_DIR=checkpoints_pretrain_16l bash scripts/run_pretrain.sh
# 等价超参：N_LAYER=16 PER_DEVICE_BATCH_SIZE=8 GRAD_ACCUM=3 MAX_STEPS=305000
# 默认 2 卡；启动后日志在 checkpoints_pretrain_16l/train.log
```

`run_pretrain.sh` 默认 16L、bs8×accum3、305k、warmup 2000、lr 6e-4、
eval 每 2k、save 每 2k、保留最近 2 个；每 5s 查 Xid，新增即 SIGINT 存盘。
若 `journalctl -k` 无权限，Xid 监控会静默失效（启动日志会显示基线 0；请确认权限）。

### 12L 2 小时 pilot（10k 步）

```bash
OUT_DIR=checkpoints_pretrain_12l N_LAYER=12 STOP_STEP=10000 \
  bash scripts/run_pretrain.sh
```

### 32k 混合线：32L×1024 / 400k 步 / 9.83B token（2026-12 全量，约 120.5h 纯训练）

```bash
TIE_EMBEDDINGS=1 N_LAYER=32 N_EMBD=1024 N_HEAD=16 \
PER_DEVICE_BATCH_SIZE=6 GRAD_ACCUM=4 \
MAX_STEPS=400000 WARMUP_STEPS=4000 LR=3e-4 EVAL_BATCHES=20 \
CACHE=cache/tokens_mix10b_32k.bin TOKENIZER=data/tokenizers/zh32k_mix_v1 \
OUT_DIR=checkpoints_32k_32l_mix bash scripts/run_pretrain.sh
```

实测：墙钟 124h17m、纯训练 120h30m、平均 22,661 tok/s、MFU 23.7%、Xid 0；
180W 功耗上限下约 22.3k tok/s。显存 13.45 GiB/卡（日志峰值），nvidia-smi 约 14.77 GiB/卡。
详见 [10-32k-32l-pretraining.md](10-32k-32l-pretraining.md)。

### 6L 全量（bs12×accum2，带热守护）

```bash
bash scripts/run_pretrain_thermal.sh
# 默认 6L / 2 卡 / bs12×accum2 / 305k；日志 runs/supervisor_checkpoints_pretrain_6l.log
```

> 6L 历史运行中发生过 3 次 SIGTERM 重启（原因未记录），且 172k 后才把 schedule 从 302.5k
> 延长到 305k；上面的脚本默认从头固定 305k。要严格复现历史曲线，需要在 172k 处改 `MAX_STEPS`
> 并 `RESUME=1`——不推荐，除非专门做口径核对。

### 续训

```bash
RESUME=1 OUT_DIR=checkpoints_pretrain_16l bash scripts/run_pretrain.sh
```

`--resume` 会恢复模型/优化器/scheduler/scaler，并快进到数据位置；`NO_FAST_FORWARD=1`
可跳过快进（数据顺序不再完全复原）。`STOP_STEP` 用于预算实验，lr 仍按 `MAX_STEPS` 余弦走。

## 4. SFT

```bash
BASE=checkpoints_pretrain_16l/ckpt_step305000.pt \
DATA_PREFIX=cache/sft_mix OUT_DIR=checkpoints_sft_v3 \
bash scripts/run_sft.sh
```

默认：2 卡、bs8/卡、58,291 步、lr 1e-5、warmup 50、dropout 0、eos_weight 3.0、
eval 2k、save 5k。v3 实测纯训练 277.9min、显存 11.95 GiB/卡。
输出：`checkpoints_sft_v3/train.log`、`sft_step*.pt`、`sft_latest.pt`。

SFT v4 数据（2026-12-19，实际跑过 v4，结果回退，见 [07-sft-v4-next.md](07-sft-v4-next.md)）：

```bash
# v4 过滤/合成（需要外部数据目录 data/external_sft/ 与 data/sft_v4/）
python scripts/build_sft_v4_filtered.py          # MathInstruct / CodeFeedback / leetcode / 本地降采样
python scripts/gen_sft_v4_identity.py            # 1k 统一身份
python scripts/gen_sft_v4_format.py              # 5k 格式任务
python scripts/gen_sft_v4_short_code.py          # 19,912 短代码（带执行校验）
python scripts/gen_sft_v4_continuation.py        # 20k 续写（需要预训练 token cache）
python scripts/build_sft_v4_chat_mix.py          # 合并 chat 来源 -> train/val
# 之后用 train_gpt_sft.py --prepare + clean_sft_mix.py 构 cache/sft_v4；续写 cache 单独：
python scripts/build_sft_v4_cont_cache.py

# v4b 修复空 assistant（从原始 sft_t2t_mini 重建本地 550k；过滤计数见 docs/07）
python scripts/build_sft_v4_local_clean.py \
  --src data/sft_t2t_mini.jsonl --out data/sft_v4/local_550k_clean.jsonl
```

SFT 续训：`RESUME=1 ... bash scripts/run_sft.sh`。注意：**SFT 续训不恢复 sampler 位置**，
只保证权重/优化器/调度连续，数据会从起点重新采样。
v1 的配置中途换过 batch/卡数（前 2k bs8×2 卡、后 10k bs10×1 卡）且没有训练日志，
本仓库不提供 v1 的一键复现；v2 可用 `NPROC=1 BATCH_SIZE=8 DATA_PREFIX=cache/sft_clean ...` 近似复现。

## 5. 评测

### 预训练独立复评

```bash
# 16L（960 窗口 / 491,520 token）；6L/12L 把 ckpt 换掉即可
python scripts/eval_final.py \
  --ckpt checkpoints_pretrain_16l/ckpt_step305000.pt \
  --cache cache/tokens_qwen.bin --batch-size 4 --val-batches 240 --gen 120 \
  > runs/pretrain_16l_final_eval.log 2>&1
```

`--batch-size 4` 是为了 16GB 上留余量；eval loss 用分块 CE。默认 `--samples 2`、
temp 0.8、top-k 50。

### 32L 混合线独立复评

```bash
python scripts/eval_final.py \
  --ckpt checkpoints_32k_32l_mix/ckpt_step400000.pt \
  --cache cache/tokens_mix10b_32k.bin --batch-size 4 --val-batches 240 --gen 120 \
  > runs/pretrain_32l_mix_final_eval.log 2>&1
```

### SFT 160 题自动指标 + 盲评

```bash
python scripts/eval_sft.py \
  --ckpt "16L-SFT-v3=checkpoints_sft_v3/sft_step58291.pt" \
  --ckpt "6L-SFT-v1=checkpoints_sft_full/sft_step12000.pt" \
  --ckpt "16L-base=checkpoints_pretrain_16l/ckpt_step305000.pt" \
  --out runs/sft_v3_eval_160

# 生成盲评表；把 rel/flu/corr/fmt 四列填好后：
python scripts/score_sft.py --make-blind runs/sft_v3_eval_160
python scripts/score_sft.py --analyze runs/sft_v3_eval_160 \
  --pair "16L-SFT-v3,6L-SFT-v1" --pair "16L-SFT-v3,16L-base" --pair "6L-SFT-v1,16L-base"
```

生产报告用 temp 0.7、top_k 50、max_tokens 120、每题 1 次；默认 `--max-tokens=120`。
不做盲评的话，自动指标已足够看 rep4/stop/echo。

### 重画历史图 / 重算报告（需要 matplotlib）

```bash
python scripts/compare_pretrain_runs.py     # 6L/12L/16L 图 + 报告
python scripts/plot_pretrain_curve.py       # 6L 全量曲线（含重启点）
python scripts/compare_12l_pilot.py         # 12L vs 6L 2h 图 + 报告
```

默认读取 `results/logs/` 的历史日志，写回 `results/`。日志来自原始实验，保留了当时的
绝对路径/旧目录名；这是有意保留的证据，不影响解析。

## 6. 本地 Web

```bash
# 在激活的 venv 中；默认只监听 127.0.0.1:8770
bash web/run.sh
# 指定解释器/端口
PYTHON=/path/to/venv/bin/python bash web/run.sh --port 8771
```

模型列表来自根目录 `checkpoints*/*.pt`；SFT 模型用“对话”模式，基座用“续写”。
服务**没有鉴权**；远程访问请走 SSH 隧道，不要直接 `--host 0.0.0.0` 暴露公网。
Web 默认推理参数是 v1 上验证的 `repetition_penalty=1.10, eos_bias=2.0, scope=gen`。

## 7. 目录约定

| 路径 | 内容 | 是否入库 |
|---|---|---|
| `data/` | 原始语料 / SFT JSONL / 外部数据 | ❌ |
| `cache/` | token 缓存、SFT ids/labels | ❌ |
| `checkpoints_pretrain*/` | 预训练 ckpt + train.log | ❌ |
| `checkpoints_sft*/` | SFT ckpt + train.log | ❌ |
| `runs/` | 运行时输出（新的评测/图） | ❌ |
| `results/` | 精选历史报告、图、日志、评测 CSV | ✅ |
| `src/` | 预训练/SFT/监控核心代码 | ✅ |
| `scripts/` | 评测、数据、分析、启动脚本 | ✅ |
| `docs/` | 方法、结果、数据与复现文档 | ✅ |

历史目录名对照：`checkpoints_full_1x` → 6L，`checkpoints_12l_pilot` → 12L，
`checkpoints_16l_pilot` → 16L；`cache/tokens_full_qwen.bin` → `cache/tokens_qwen.bin`；
`cache/sft_v3_mix` → `cache/sft_mix`；`src/video/runs` → `results/`（精选）。

## 8. 常见问题

- **`no kernel image is available`**：torch wheel 不含 sm70（或装了 CUDA 13）→ 重装 cu124 wheel。
- **OOM**：降 micro-batch、加 `--grad-accum`；16L 是 16GB 的较紧配置（14.46 GiB），
  训练时停 web；`--loss-chunk` 降到 1024/512。
- **Xid 熔断不生效**：`journalctl -k` 需要权限；容器/无 journald 环境读不到 Xid。
- **SFT 续训数据看起来重复**：SFT 不恢复 sampler 位置，见 §4；这是已知限制。
- **Web 的 `--device` 参数**：没有全局 `--device`；设备在页面选择（auto/cuda/cpu）。
- **评测 OOM**：`eval_final.py` 用 `--batch-size 4`；`eval_sft.py` 单卡、batch=1。
- **数据许可**：公开前复核 [06-data.md](06-data.md) 的许可表；不要推送原始数据/权重。
