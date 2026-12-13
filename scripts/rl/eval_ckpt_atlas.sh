#!/usr/bin/env bash
# 在论文评测集上评一个 HF 格式的 checkpoint（与任务图谱完全相同的任务、种子、分份，可与 GROW 逐局配对）。
# 两个槽位并行：槽位 A 跑任务图谱的偶数份 + 熔炼前 4 份，槽位 B 跑奇数份 + 熔炼后 4 份。
# 用法：bash scripts/rl/eval_ckpt_atlas.sh <名字，如 v1> <HF checkpoint 目录>
#   训练框架的检查点：EVAL_EXP=<实验名> EVAL_STEP=<步数> bash scripts/rl/eval_ckpt_atlas.sh <名字> <该实验的基座 HF 目录>
# 结果：outputs/rl_runs/eval_r2_grow_s0_atlas_<名字>_c*/ 与 eval_r2_grow_s0_r4probe2_<名字>_c*/，分析用 analyze_ckpt.py --name <名字>
set -euo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
NAME=${1:?name}; CK=${2:?checkpoint dir}
[ -f "$CK/config.json" ] || { echo "not an HF checkpoint: $CK"; exit 1; }
# 名字会进到 Ray 的套接字路径 /tmp/mr_eval_r2_grow_s0_r4probe2_<名字>_c7/ray/session_.../sockets/plasma_store，
# Linux 限制 107 字节，名字最多 3 个字符（v1 是 2 个字符）。
[ ${#NAME} -le 3 ] || { echo "name too long (${#NAME} > 3 chars, Ray socket path limit): $NAME"; exit 1; }
export MCVLA_HINT= MCVLA_DUMP_DIR=   # 标准评测：不带提示，不存画面
slot() {
  local gpus=$1 atlas_ch=$2 smelt_ch=$3
  GROW_MODEL_OVERRIDE=$CK TAG=atlas_$NAME SEED_BASE=50000017 NCH=15 REP=8 \
    bash scripts/rl/run_probe_queue.sh "$gpus" configs/atlas_tasks.json "$atlas_ch"
  GROW_MODEL_OVERRIDE=$CK TAG=r4probe2_$NAME SEED_BASE=40000003 NCH=8 REP=8 \
    bash scripts/rl/run_probe_queue.sh "$gpus" configs/r4_probe_tasks.json "$smelt_ch"
  echo "$(date '+%F %T') eval slot $gpus done"
}
slot 0,1,2,3 "0 2 4 6 8 10 12 14" "0 1 2 3" > "outputs/rl_runs/_launch/evalatlas_${NAME}_A.log" 2>&1 &
slot 4,5,6,7 "1 3 5 7 9 11 13" "4 5 6 7" > "outputs/rl_runs/_launch/evalatlas_${NAME}_B.log" 2>&1 &
wait
echo "$(date '+%F %T') eval $NAME done"
