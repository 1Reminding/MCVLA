#!/usr/bin/env bash
# 把训练框架（FSDP，按训练卡数切分）保存的检查点合并成 HF 格式，供 eval_ckpt_atlas.sh 评测 / 下一轮蒸馏使用。
# 用法：bash scripts/rl/merge_ckpt.sh <实验名> <步数> [基座 HF 目录，补齐处理器 / 对话模板等文件]
# 结果：outputs/rl_runs/<实验名>/hf/step_<步数>/
set -euo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
source scripts/env.sh
export PATH="$R/.venv-rl/bin:$PATH"
EXP=${1:?experiment}; STEP=${2:?step}; BASE=${3:-$GROW_MODEL}
SRC=outputs/rl_runs/$EXP/ckpt/global_step_$STEP/actor
OUT=outputs/rl_runs/$EXP/hf/step_$STEP
[ -d "$SRC" ] || { echo "no checkpoint: $SRC"; exit 1; }
if [ -f "$OUT/model.safetensors.index.json" ] || ls "$OUT"/*.safetensors >/dev/null 2>&1; then echo "already merged: $OUT"; exit 0; fi
mkdir -p "$OUT"
python third_party/GROW/third_party/OpenHA/CrossAgent/MTRL/scripts/model_merger.py merge --backend fsdp \
  --local_dir "$SRC" --target_dir "$OUT"
for f in "$BASE"/*; do
  b=$(basename "$f")
  case "$b" in *.safetensors|model.safetensors.index.json) continue ;; esac
  [ -f "$f" ] && [ ! -e "$OUT/$b" ] && cp "$f" "$OUT/$b"
done
ls "$OUT"
