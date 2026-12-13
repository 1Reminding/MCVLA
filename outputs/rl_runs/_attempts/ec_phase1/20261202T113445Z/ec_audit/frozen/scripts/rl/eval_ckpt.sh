#!/usr/bin/env bash
# 检查点评测：用 val_only 加载训练检查点（步数 0 = 初始模型，不加载检查点），在固定的 (任务, 种子) 上评测，
# 代码路径与训练中验证相同。默认任务：17 个训练任务（分布内）+ 17 个留出任务，每个任务 REPEAT 局。
# 种子 = MCVLA_VAL_SEED_BASE + env_id；同一 SEED_BASE、同一 REPEAT 下各模型面对完全相同的 (任务, 种子)，可逐局配对。
# 用法：CUDA_VISIBLE_DEVICES=0,1,2,3 N_GPUS=4 SEED_BASE=10000019 bash scripts/rl/eval_ckpt.sh <训练实验名> <步数> [REPEAT=2] [标签]
# 结果：outputs/rl_runs/eval_<实验名>_s<步数>_<标签>/episodes.jsonl（split=val）
set -euo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
EXP=${1:?train experiment}; STEP=${2:?global step}; REP=${3:-2}; TAG=${4:-b${SEED_BASE:-10000019}}
EXTRA=()
if [ "$STEP" != "0" ]; then
  CK=$ROOT/outputs/rl_runs/$EXP/ckpt/global_step_$STEP
  [ -d "$CK" ] || { echo "no checkpoint: $CK"; exit 1; }
  EXTRA=(trainer.resume_mode=resume_path trainer.resume_from_path=$CK)
else
  EXTRA=(trainer.resume_mode=disable)
fi
NAME=eval_${EXP}_s${STEP}_${TAG}
export MCVLA_VAL_SEED_BASE=${SEED_BASE:-10000019}
export MCVLA_PLASMA_DIR=/tmp/mcvla_plasma/$NAME MCVLA_OBJ_STORE_GB=${OBJ_STORE_GB:-48}
VAL_TASK_PATH=${EVAL_TASKS:-$ROOT/configs/pilot_eval_tasks.json} VAL_REPEAT=$REP VAL_BEFORE=True \
N_TASKS=32 GROUP_N=1 PPO_MINI=32 N_GPUS=${N_GPUS:-4} EPOCHS=1 SAVE_FREQ=100000 TEST_FREQ=100000 ENFORCE_EAGER=False \
  bash "$ROOT/scripts/rl/train_grow.sh" "$NAME" grow "${EXTRA[@]}" +trainer.val_only=True
