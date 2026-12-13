#!/usr/bin/env bash
# 闭环实验的评测（docs/closed_loop_plan_20261124.md 第 4 节）：一个 HF checkpoint 在两个评测集上，各模型任务、种子、分份完全相同，可逐局配对。
#   未见任务：任务图谱 120 个 + 熔炼 35 个（其中 17 个是测试集，18 个是训练集任务，分析时按 clean_split_meta.json 分开）
#             —— 与 eval_ckpt_atlas.sh 相同（TAG atlas_<名字> / r4probe2_<名字>），GROW 与 v1、r5 的结果直接复用。
#   训练过的任务：configs/clean_eval_trained_nosmelt.json 的 120 个（TAG etr_<名字>，种子基数 60000011，15 份）
#             + 上面 18 个训练集熔炼任务。
# 用法：bash scripts/rl/eval_clean.sh <名字，≤3 个字符> <HF checkpoint 目录 | GROW>
#   GROW 官方权重在训练过的任务上只需要跑一次：bash scripts/rl/eval_clean.sh "" GROW（只跑 etr，TAG = etr）
# 分析：python scripts/rl/analyze_clean.py --name <名字> ...
set -euo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
NAME=${1?name}; CK=${2:?checkpoint dir or GROW}
[ ${#NAME} -le 3 ] || { echo "name too long (${#NAME} > 3 chars, Ray socket path limit): $NAME"; exit 1; }
export MCVLA_HINT= MCVLA_DUMP_DIR= MCVLA_SCHED= MCVLA_SCHED_HINT= MCVLA_PROMPT_SWAP= MCVLA_DELTA_W=
if [ "$CK" = "GROW" ]; then OVR=(); else [ -f "$CK/config.json" ] || { echo "not an HF checkpoint: $CK"; exit 1; }; OVR=(GROW_MODEL_OVERRIDE=$CK); fi
SUF=${NAME:+_$NAME}
slot() {
  local gpus=$1 atlas_ch=$2 smelt_ch=$3 etr_ch=$4
  if [ "$CK" != "GROW" ]; then
    env ${OVR[@]+"${OVR[@]}"} TAG=atlas$SUF SEED_BASE=50000017 NCH=15 REP=8 bash scripts/rl/run_probe_queue.sh "$gpus" configs/atlas_tasks.json "$atlas_ch"
    env ${OVR[@]+"${OVR[@]}"} TAG=r4probe2$SUF SEED_BASE=40000003 NCH=8 REP=8 bash scripts/rl/run_probe_queue.sh "$gpus" configs/r4_probe_tasks.json "$smelt_ch"
  fi
  env ${OVR[@]+"${OVR[@]}"} TAG=etr$SUF SEED_BASE=60000011 NCH=15 REP=8 bash scripts/rl/run_probe_queue.sh "$gpus" configs/clean_eval_trained_nosmelt.json "$etr_ch"
  echo "$(date '+%F %T') eval slot $gpus done"
}
slot 0,1,2,3 "0 2 4 6 8 10 12 14" "0 1 2 3" "0 2 4 6 8 10 12 14" > "outputs/rl_runs/_launch/evalclean_${NAME:-grow}_A.log" 2>&1 &
pid_a=$!
slot 4,5,6,7 "1 3 5 7 9 11 13" "4 5 6 7" "1 3 5 7 9 11 13" > "outputs/rl_runs/_launch/evalclean_${NAME:-grow}_B.log" 2>&1 &
pid_b=$!
status=0
wait "$pid_a" || status=1
wait "$pid_b" || status=1
[ "$status" -eq 0 ] || { echo "eval_clean failed in a slot"; exit 1; }
echo "$(date '+%F %T') eval_clean ${NAME:-grow} done"
