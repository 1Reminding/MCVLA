#!/usr/bin/env bash
# 状态-动作蒸馏微调的启动脚本（远端）。基座默认是 GROW 官方权重；继续迭代时用 GROW_MODEL_OVERRIDE 指向上一轮的输出。
# 用法：bash scripts/sft/run_rft.sh <data.jsonl> <输出目录> [train_rft.py 的其他参数，如 --lr 3e-6]
set -euo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
source scripts/env.sh
export PATH="$R/.venv-rl/bin:$PATH"
DATA=${1:?data jsonl}; OUT=${2:?output dir}; shift 2
mkdir -p "$OUT"
echo "base model: $GROW_MODEL"
deepspeed --num_gpus "${NGPU:-8}" --master_port "${MASTER_PORT:-29611}" scripts/sft/train_rft.py \
  --data "$DATA" --model "$GROW_MODEL" --out "$OUT" "$@" 2>&1 | tee "$OUT/train.log"
