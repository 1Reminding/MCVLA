#!/usr/bin/env bash
# 闭环实验的强化学习（docs/closed_loop_plan_20261124.md 第 4 节）：干净划分的训练任务池，其余设置与 rl5 完全相同。
# 组别（第二个参数）：
#   base = r5 的配方（固定轮换任务池，无提示）            → R0（起点 GROW）/ R1（起点 v1c）
#   full = 按能力调度 + 循环内特权提示 + 提示词替换 + Δ 加权 → R2
#   sched / hint = 消融（只调度；调度 + 提示但不按 Δ 加权）
# 用法：GROW_MODEL_OVERRIDE=<起点 HF 目录> nohup bash scripts/rl/launch_clean.sh <实验名，≤6 个字符> <组别> [迭代数] [学习率] > log 2>&1 &
set -uo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
NAME=${1:?experiment name}; ARM=${2:?base|full|sched|hint}; ITERS=${3:-150}; LR_=${4:-2e-6}
[ ${#NAME} -le 6 ] || { echo "name too long (Ray socket path limit)"; exit 1; }
stop_if_requested() {
  local marker="outputs/rl_runs/$NAME/STOP_REQUESTED.json"
  if [ -f "$marker" ]; then
    echo "$NAME was intentionally stopped; refusing automatic restart. See $marker"
    exit 125
  fi
}
stop_if_requested
export MCVLA_HINT= MCVLA_DUMP_DIR="${MCVLA_DUMP_DIR_OVERRIDE:-}"
export MCVLA_SCHED= MCVLA_SCHED_HINT= MCVLA_PROMPT_SWAP= MCVLA_DELTA_W=
case "$ARM" in
  base) ;;
  sched) export MCVLA_SCHED=1 ;;
  hint) export MCVLA_SCHED=1 MCVLA_SCHED_HINT=1 MCVLA_PROMPT_SWAP=1 ;;
  full) export MCVLA_SCHED=1 MCVLA_SCHED_HINT=1 MCVLA_PROMPT_SWAP=1 MCVLA_DELTA_W=1 ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
export TASK_PATH=${TASK_PATH_OVERRIDE:-$R/configs/clean_train_pool_tasks.json}
export VAL_TASK_PATH=${VAL_TASK_PATH_OVERRIDE:-$R/configs/clean_val_tasks.json} VAL_REPEAT=2
export N_TASKS=8 GROUP_N=8 MAX_STEPS=${MAX_STEPS_OVERRIDE:-600} N_GPUS=8 PPO_MINI=256 MAX_UPDATE_ROWS=4096 LR=$LR_
export VAL_BEFORE=${VAL_BEFORE_OVERRIDE:-True} EPOCHS=$ITERS SAVE_FREQ=${SAVE_FREQ_OVERRIDE:-25} TEST_FREQ=25 ENFORCE_EAGER=False
export MCVLA_PLASMA_DIR=/tmp/mcvla_plasma/$NAME MCVLA_OBJ_STORE_GB=${OBJ_STORE_GB:-64}
echo "$(date "+%F %T") train_seq=${MCVLA_TRAIN_SEQ:-0} arm=$ARM sched=${MCVLA_SCHED:-0} hint=${MCVLA_SCHED_HINT:-0} swap=${MCVLA_PROMPT_SWAP:-0} deltaw=${MCVLA_DELTA_W:-0} tasks=$TASK_PATH"
done_step() { tr -dc '0-9' < "outputs/rl_runs/$NAME/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }
for ((try=1; try<=${MCVLA_MAX_ATTEMPTS:-4}; try++)); do
  stop_if_requested
  d=$(done_step); d=${d:-0}
  if [ "$d" -ge "$ITERS" ]; then echo "$(date '+%F %T') $NAME complete (step $d)"; break; fi
  echo "$(date '+%F %T') launch $NAME try $try from step $d (base ${GROW_MODEL_OVERRIDE:-GROW})"
  bash scripts/rl/train_grow.sh "$NAME" grow > "outputs/rl_runs/_launch/$NAME.try$try.log" 2>&1
  if [ "$try" -lt "${MCVLA_MAX_ATTEMPTS:-4}" ]; then sleep 60; fi
done
final_step=$(done_step); final_step=${final_step:-0}
echo "$(date '+%F %T') $NAME launcher exit (step $final_step)"
[ "$final_step" -ge "$ITERS" ] || exit 1
