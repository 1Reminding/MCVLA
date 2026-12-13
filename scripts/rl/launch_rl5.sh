#!/usr/bin/env bash
# 大规模 GROW 式强化学习（基准任务池，按能力加权；每次迭代 8 个任务 × 8 局，与 GROW 论文相同）。
# 起点由 GROW_MODEL_OVERRIDE 指定（HF 格式；不设则为 GROW 官方权重）。崩溃后自动从最新检查点恢复（最多 3 次）。
# 任务表 configs/rl5_train_tasks.json：第一轮采集里组内有成有败的任务出现两次，全成功的保留一半，全失败的保留一次。
# 训练中验证：configs/rl5_val_tasks.json（32 个任务 × 2 局，种子与论文评测集不同），每 25 次迭代一次。
# 用法：GROW_MODEL_OVERRIDE=<起点> nohup bash scripts/rl/launch_rl5.sh <实验名> [迭代数 200] [学习率 2e-6] > log 2>&1 &
set -uo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
NAME=${1:?experiment name}; ITERS=${2:-200}; LR_=${3:-2e-6}
export MCVLA_HINT= MCVLA_DUMP_DIR=
export TASK_PATH=$R/configs/rl5_train_tasks.json VAL_TASK_PATH=$R/configs/rl5_val_tasks.json VAL_REPEAT=2
export N_TASKS=8 GROUP_N=8 MAX_STEPS=600 N_GPUS=8 PPO_MINI=256 MAX_UPDATE_ROWS=4096 LR=$LR_
export VAL_BEFORE=True EPOCHS=$ITERS SAVE_FREQ=25 TEST_FREQ=25 ENFORCE_EAGER=False
export MCVLA_PLASMA_DIR=/tmp/mcvla_plasma/$NAME MCVLA_OBJ_STORE_GB=${OBJ_STORE_GB:-64}
done_step() { tr -dc '0-9' < "outputs/rl_runs/$NAME/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }
for try in 1 2 3 4; do
  d=$(done_step); d=${d:-0}
  if [ "$d" -ge "$ITERS" ]; then echo "$(date '+%F %T') $NAME complete (step $d)"; break; fi
  echo "$(date '+%F %T') launch $NAME try $try from step $d (base ${GROW_MODEL_OVERRIDE:-GROW})"
  bash scripts/rl/train_grow.sh "$NAME" grow > "outputs/rl_runs/_launch/$NAME.try$try.log" 2>&1
  sleep 60
done
echo "$(date '+%F %T') $NAME launcher exit (step $(done_step))"
