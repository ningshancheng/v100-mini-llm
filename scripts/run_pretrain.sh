#!/usr/bin/env bash
# 双卡预训练启动器（默认 16L / 305k 步配方；用环境变量覆盖可复跑 12L 试点）。
#
# 行为：
#   - 双卡 DDP（torchrun --standalone --nproc_per_node=2），默认走 NVLink 的 NCCL P2P 路径；
#   - 每 5s 检查内核日志是否有新增 Xid；一旦新增，给训练进程组发 SIGINT，训练会存盘后退出；
#   - 训练 stdout 写到 <out-dir>/train.log；支持 RESUME=1 断点续训；
#   - 到 STOP_STEP 时训练脚本自行存盘退出（lr 仍按 MAX_STEPS 的余弦曲线走）。
#
# 用法（在仓库根目录）：
#   bash scripts/run_pretrain.sh
#   OUT_DIR=checkpoints_pretrain_16l bash scripts/run_pretrain.sh
#   OUT_DIR=checkpoints_pretrain_12l N_LAYER=12 STOP_STEP=10000 bash scripts/run_pretrain.sh
#   RESUME=1 OUT_DIR=checkpoints_pretrain_16l bash scripts/run_pretrain.sh
#
# 主要环境变量：
#   OUT_DIR CACHE TOKENIZER N_LAYER N_EMBD N_HEAD PER_DEVICE_BATCH_SIZE GRAD_ACCUM
#   MAX_STEPS STOP_STEP WARMUP_STEPS LR EVAL_INTERVAL EVAL_BATCHES SAVE_INTERVAL
#   LOG_INTERVAL LOSS_CHUNK RESUME FORCE COMPILE GPU_LOG TIE_EMBEDDINGS
#   TORCHRUN CUDA_VISIBLE_DEVICES XID_POLL STOP_GRACE
#
# 默认配方（16L / 346.7M / bs8×accum3 / 24,576 token/step）即 2026-12 实际全量训练配置：
#   N_LAYER=16 PER_DEVICE_BATCH_SIZE=8 GRAD_ACCUM=3 MAX_STEPS=305000 STOP_STEP=0
# 6L 全量（bs12×accum2）建议用 scripts/run_pretrain_thermal.sh。
# 32k 词表 + tied 的 32L×1024 全量配方（400k 步 / 9.83B token，见 docs/10）：
#   TIE_EMBEDDINGS=1 N_LAYER=32 N_EMBD=1024 N_HEAD=16 PER_DEVICE_BATCH_SIZE=6 \
#   GRAD_ACCUM=4 MAX_STEPS=400000 WARMUP_STEPS=4000 LR=3e-4 EVAL_BATCHES=20 \
#   CACHE=cache/tokens_mix10b_32k.bin TOKENIZER=data/tokenizers/zh32k_mix_v1 \
#   OUT_DIR=checkpoints_32k_32l_mix bash scripts/run_pretrain.sh
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

TORCHRUN="${TORCHRUN:-torchrun}"
if ! command -v "$TORCHRUN" >/dev/null 2>&1; then
  echo "❌ 找不到 torchrun：$TORCHRUN。请先激活训练环境，或设置 TORCHRUN=/path/to/torchrun" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-checkpoints_pretrain}"
CACHE="${CACHE:-cache/tokens_qwen.bin}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen2.5-0.5B}"
N_LAYER="${N_LAYER:-16}"
N_EMBD="${N_EMBD:-768}"
N_HEAD="${N_HEAD:-12}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-3}"
MAX_STEPS="${MAX_STEPS:-305000}"
STOP_STEP="${STOP_STEP:-0}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
LR="${LR:-6e-4}"
EVAL_INTERVAL="${EVAL_INTERVAL:-2000}"
EVAL_BATCHES="${EVAL_BATCHES:-75}"
SAVE_INTERVAL="${SAVE_INTERVAL:-2000}"
LOG_INTERVAL="${LOG_INTERVAL:-100}"
KEEP_LAST="${KEEP_LAST:-2}"
LOSS_CHUNK="${LOSS_CHUNK:-1024}"
RESUME="${RESUME:-0}"
FORCE="${FORCE:-0}"
COMPILE="${COMPILE:-0}"
TIE_EMBEDDINGS="${TIE_EMBEDDINGS:-0}"
GPU_LOG="${GPU_LOG:-}"
NPROC="${NPROC:-2}"
XID_POLL="${XID_POLL:-5}"
STOP_GRACE="${STOP_GRACE:-180}"

# 默认走 NVLink 的 P2P 路径（快一倍）；Xid 由本脚本的熔断逻辑兜底。
# 若想完全绕开 NVLink，显式传 NCCL_P2P_DISABLE=1（代价：吞吐约减半）。
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

if [[ ! -f "$CACHE" ]]; then
  echo "❌ 找不到 token 缓存：$CACHE" >&2
  echo "   先跑：python src/train_gpt_ddp.py --prepare --data-path data/corpus.jsonl \\" >&2
  echo "           --cache $CACHE --tokenizer $TOKENIZER --max-lines 0" >&2
  exit 1
fi
if [[ ! -f "$CACHE.meta.json" ]]; then
  echo "❌ 预处理还没写完（缺少 $CACHE.meta.json），等几分钟再试" >&2
  exit 1
fi

EXTRA_ARGS=()
if [[ "$COMPILE" == "1" ]]; then
  EXTRA_ARGS+=(--compile)
fi
if [[ "$TIE_EMBEDDINGS" == "1" ]]; then
  EXTRA_ARGS+=(--tie-embeddings)
fi
if [[ -n "$GPU_LOG" ]]; then
  mkdir -p "$(dirname "$GPU_LOG")"
  EXTRA_ARGS+=(--gpu-log "$GPU_LOG")
fi

if [[ -f "$OUT_DIR/ckpt_latest.pt" && "$RESUME" != "1" && "$FORCE" != "1" ]]; then
  echo "❌ $OUT_DIR 已有 ckpt_latest.pt：续训请用 RESUME=1；确认从头覆盖请用 FORCE=1" >&2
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

xid_count() { journalctl -k -b 0 --no-pager 2>/dev/null | grep -c 'NVRM: Xid'; }
xid_lines() { journalctl -k -b 0 --no-pager 2>/dev/null | grep 'NVRM: Xid'; }
base_xid=$(xid_count)

echo "=== $(date -u +%FT%TZ) pretrain: out=$OUT_DIR layers=$N_LAYER embd=$N_EMBD heads=$N_HEAD bs=$PER_DEVICE_BATCH_SIZE accum=$GRAD_ACCUM max_steps=$MAX_STEPS stop_step=$STOP_STEP resume=$RESUME 基线 Xid=$base_xid ===" >> "$LOG"

setsid "$TORCHRUN" --standalone --nproc_per_node="$NPROC" src/train_gpt_ddp.py \
    --tokenizer "$TOKENIZER" \
    --cache "$CACHE" \
    --out-dir "$OUT_DIR" \
    --n-layer "$N_LAYER" \
    --n-embd "$N_EMBD" --n-head "$N_HEAD" \
    --per-device-batch-size "$PER_DEVICE_BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-steps "$MAX_STEPS" \
    --stop-step "$STOP_STEP" \
    --lr "$LR" --warmup-steps "$WARMUP_STEPS" \
    --log-interval "$LOG_INTERVAL" \
    --eval-interval "$EVAL_INTERVAL" --eval-batches "$EVAL_BATCHES" \
    --save-interval "$SAVE_INTERVAL" --keep-last "$KEEP_LAST" \
    --loss-chunk "$LOSS_CHUNK" \
    "${EXTRA_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    >> "$LOG" 2>&1 &
TPID=$!
echo "训练进程组 PID=$TPID（torchrun），训练日志 $LOG"

stop_train() {
  local sig=$1
  kill -"$sig" -- -"$TPID" 2>/dev/null || kill -"$sig" "$TPID" 2>/dev/null || true
}

fuse=0
while kill -0 "$TPID" 2>/dev/null; do
  sleep "$XID_POLL"
  cur=$(xid_count)
  if [[ "$cur" -gt "$base_xid" ]]; then
    echo "$(date -u +%FT%TZ) 检测到新增 Xid $((cur - base_xid)) 条，给训练发 SIGINT（存盘后退出），最多等 ${STOP_GRACE}s" | tee -a "$LOG"
    xid_lines | tail -n 6 | tee -a "$LOG"
    fuse=2
    stop_train INT
    for _ in $(seq 1 "$STOP_GRACE"); do
      kill -0 "$TPID" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$TPID" 2>/dev/null; then
      echo "$(date -u +%FT%TZ) 训练未在 ${STOP_GRACE}s 内退出，发 SIGKILL" | tee -a "$LOG"
      stop_train KILL
    fi
    break
  fi
done

wait "$TPID" 2>/dev/null
code=$?
if [[ "$fuse" == "2" ]]; then
  echo "$(date -u +%FT%TZ) 训练被 Xid 熔断停止；最新 checkpoint 见 $OUT_DIR/" | tee -a "$LOG"
  exit 2
fi
echo "$(date -u +%FT%TZ) 训练退出 exit=$code；Xid: $base_xid → $(xid_count)" | tee -a "$LOG"
exit "$code"
