#!/usr/bin/env bash
# 6L 全量预训练（305k 步 / 7.50B token 配方）+ 热守护监督器。
#
# 行为：
#   1. 检查 token 缓存是否已就绪；
#   2. 用 src/thermal_supervisor.py 拉起双卡 DDP 训练；
#   3. 任一卡 ≥ MAX_TEMP 时让训练存盘退出，冷却 COOLDOWN 秒后自动续训；
#   4. 训练正常跑完则监督器退出。
#
# 用法（在仓库根目录）：
#   bash scripts/run_pretrain_thermal.sh
#   MAX_STEPS=2000 bash scripts/run_pretrain_thermal.sh    # 冒烟
#
# 环境变量：OUT_DIR CACHE TOKENIZER MAX_STEPS MAX_TEMP COOLDOWN RESUME FORCE
#           PY TORCHRUN GPU_LOG
set -euo pipefail

cd "$(dirname "$0")/.." || exit 1

PY="${PY:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
if ! command -v "$TORCHRUN" >/dev/null 2>&1; then
  echo "❌ 找不到 torchrun：$TORCHRUN。请先激活训练环境，或设置 TORCHRUN=/path/to/torchrun" >&2
  exit 1
fi

CACHE="${CACHE:-cache/tokens_qwen.bin}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen2.5-0.5B}"
OUT_DIR="${OUT_DIR:-checkpoints_pretrain_6l}"
MAX_STEPS="${MAX_STEPS:-305000}"
NPROC="${NPROC:-2}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
MAX_TEMP="${MAX_TEMP:-80}"
COOLDOWN="${COOLDOWN:-1800}"
GPU_LOG="${GPU_LOG:-runs/gpu_$(basename "$OUT_DIR").csv}"

if [[ ! -f "$CACHE" ]]; then
  echo "❌ 找不到 token 缓存：$CACHE"
  echo "   先跑：python src/train_gpt_ddp.py --prepare --data-path data/corpus.jsonl \\"
  echo "           --tokenizer $TOKENIZER --cache $CACHE --max-lines 0"
  exit 1
fi
if [[ ! -f "$CACHE.meta.json" ]]; then
  echo "❌ 预处理还没写完（缺少 $CACHE.meta.json），等几分钟再试"
  exit 1
fi

# bs=12 必须开 expandable_segments，否则 16 GiB 显存装不下
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs "$OUT_DIR"

# 有 ckpt_latest 就自动续训（RESUME=0 可强制从头开始）
RESUME_ARGS=()
if [[ -f "$OUT_DIR/ckpt_latest.pt" && "${RESUME:-1}" != "0" ]]; then
  RESUME_ARGS=(--resume "$OUT_DIR")
  echo "检测到已有权重，将从 $OUT_DIR/ckpt_latest.pt 续训"
fi

if pgrep -f "out-dir $OUT_DIR" > /dev/null 2>&1; then
  echo "⚠ 已经有一个训练在跑（out-dir $OUT_DIR），先停掉或换 OUT_DIR"
  exit 1
fi

echo "数据集 : $CACHE"
echo "输出   : $OUT_DIR"
echo "步数   : $MAX_STEPS"
echo "温度线 : ${MAX_TEMP}°C（冷却 ${COOLDOWN}s，降到 $((MAX_TEMP-5))°C 以下才续训）"

setsid nohup "$PY" src/thermal_supervisor.py \
    --out-dir "$OUT_DIR" \
    --max-temp "$MAX_TEMP" --cooldown "$COOLDOWN" --interval 30 \
    -- "$TORCHRUN" --standalone --nproc_per_node="$NPROC" src/train_gpt_ddp.py \
         --tokenizer "$TOKENIZER" \
         --cache "$CACHE" \
         --out-dir "$OUT_DIR" \
         --per-device-batch-size "$PER_DEVICE_BATCH_SIZE" \
         --grad-accum "$GRAD_ACCUM" \
         --max-steps "$MAX_STEPS" \
         --lr 6e-4 --warmup-steps 2000 \
         --log-interval 100 --eval-interval 2000 \
         --save-interval 4000 --keep-last 2 \
         --gpu-log "$GPU_LOG" \
         "${RESUME_ARGS[@]}" \
    > "runs/supervisor_$(basename "$OUT_DIR").log" 2>&1 &

echo "已启动，监督日志：runs/supervisor_$(basename "$OUT_DIR").log"
echo "训练日志：$OUT_DIR/train.log    温度轨迹：$OUT_DIR/temp_trace.csv"
echo "看进度：tail -f $OUT_DIR/train.log"
