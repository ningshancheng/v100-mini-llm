#!/usr/bin/env bash
# 双卡 SFT 启动器（默认 16L 基座 + SFT v3 混合数据配方）。
#
# 默认配置对应 2026-12-18 的 16L SFT v3：
#   base=checkpoints_pretrain_16l/ckpt_step305000.pt
#   data=cache/sft_mix（936,521 条 / 263.09M token 清洗后）
#   58,291 步 ≈ 1 个 sample epoch；bs8/卡 × 2 卡；lr 1e-5；eos_weight 3.0
#   2×V100 实测纯训练 277.9 分钟，显存峰值 11.95 GiB/卡。
#
# 用法（在仓库根目录）：
#   BASE=checkpoints_pretrain_16l/ckpt_step305000.pt \
#     DATA_PREFIX=cache/sft_mix OUT_DIR=checkpoints_sft_v3 \
#     bash scripts/run_sft.sh
#
# 环境变量：BASE DATA_PREFIX OUT_DIR TOKENIZER BATCH_SIZE MAX_STEPS LR WARMUP
#           EOS_WEIGHT EVAL_INTERVAL EVAL_BATCHES SAVE_INTERVAL LOG_INTERVAL
#           DROPOUT NUM_WORKERS RESUME FORCE COMPILE GPU_LOG TORCHRUN
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

TORCHRUN="${TORCHRUN:-torchrun}"
if ! command -v "$TORCHRUN" >/dev/null 2>&1; then
  echo "❌ 找不到 torchrun：$TORCHRUN。请先激活训练环境，或设置 TORCHRUN=/path/to/torchrun" >&2
  exit 1
fi

BASE="${BASE:-checkpoints_pretrain/ckpt_latest.pt}"
DATA_PREFIX="${DATA_PREFIX:-cache/sft_mix}"
OUT_DIR="${OUT_DIR:-checkpoints_sft}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen2.5-0.5B}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_STEPS="${MAX_STEPS:-58291}"
LR="${LR:-1e-5}"
WARMUP="${WARMUP:-50}"
DROPOUT="${DROPOUT:-0.0}"
EOS_WEIGHT="${EOS_WEIGHT:-3.0}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2000}"
EVAL_BATCHES="${EVAL_BATCHES:-30}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NPROC="${NPROC:-2}"
RESUME="${RESUME:-0}"
FORCE="${FORCE:-0}"
COMPILE="${COMPILE:-0}"
GPU_LOG="${GPU_LOG:-}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

if [[ ! -f "$BASE" ]]; then
  echo "❌ 找不到预训练基座：$BASE" >&2
  echo "   SFT 需要先有预训练 checkpoint；设置 BASE=/path/to/ckpt_stepXXXXXX.pt" >&2
  exit 1
fi
if [[ ! -f "$DATA_PREFIX.meta.json" ]]; then
  echo "❌ 缺少预处理数据 $DATA_PREFIX.*" >&2
  echo "   先跑：python src/train_gpt_sft.py --prepare --data-path <sft.jsonl> \\" >&2
  echo "           --data-prefix $DATA_PREFIX --tokenizer $TOKENIZER --max-samples 0" >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ "$COMPILE" == "1" ]]; then
  EXTRA_ARGS+=(--compile)
fi
if [[ -n "$GPU_LOG" ]]; then
  mkdir -p "$(dirname "$GPU_LOG")"
  EXTRA_ARGS+=(--gpu-log "$GPU_LOG")
fi

if [[ -f "$OUT_DIR/sft_latest.pt" && "$RESUME" != "1" && "$FORCE" != "1" ]]; then
  echo "❌ $OUT_DIR 已有 sft_latest.pt：续训请用 RESUME=1；确认从头覆盖请用 FORCE=1" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/train.log"
RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS=(--resume "$OUT_DIR")
  touch "$LOG"
else
  : > "$LOG"
fi

if pgrep -f "out-dir $OUT_DIR" > /dev/null 2>&1; then
  echo "⚠ 已经有一个 SFT 在跑（out-dir $OUT_DIR），先停掉或换 OUT_DIR"
  exit 1
fi

echo "=== $(date -u +%FT%TZ) sft: base=$BASE data=$DATA_PREFIX out=$OUT_DIR steps=$MAX_STEPS bs=$BATCH_SIZE lr=$LR eos=$EOS_WEIGHT resume=$RESUME ===" >> "$LOG"

setsid "$TORCHRUN" --standalone --nproc_per_node="$NPROC" src/train_gpt_sft.py \
    --base "$BASE" \
    --data-prefix "$DATA_PREFIX" \
    --out-dir "$OUT_DIR" \
    --tokenizer "$TOKENIZER" \
    --batch-size "$BATCH_SIZE" \
    --max-steps "$MAX_STEPS" \
    --lr "$LR" \
    --warmup-steps "$WARMUP" \
    --dropout "$DROPOUT" \
    --eos-weight "$EOS_WEIGHT" \
    --eval-interval "$EVAL_INTERVAL" \
    --eval-batches "$EVAL_BATCHES" \
    --save-interval "$SAVE_INTERVAL" \
    --log-interval "$LOG_INTERVAL" \
    --num-workers "$NUM_WORKERS" \
    "${EXTRA_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    >> "$LOG" 2>&1 &
TPID=$!

echo "SFT 进程组 PID=$TPID（torchrun），训练日志 $LOG"
echo "看进度：tail -f $LOG"
