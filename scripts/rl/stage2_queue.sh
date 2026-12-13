#!/usr/bin/env bash
# 闭环方案阶段 2（docs/closed_loop_plan_20261124.md 第 6 节）：三组 RL，各 150 次迭代，按顺序跑，每组跑完立即合并并评测。
#   c2g = GROW 起点 + 完整方法（按能力调度 + 循环内特权提示 + 提示词替换 + Δ 加权），先验 = GROW 自己的逐任务成功率
#   c0g = GROW 起点 + GROW 原算法（固定轮换、无提示）—— 等算力对照，与 c2g 只差算法
#   c2v = v1c 起点 + 完整方法，先验 = rl5（v1 策略）的逐任务成功率 —— 冷启动（提示蒸馏）是否在完整方法之上还有增益
#   c2gb / c0gb = c2g / c0g 换一条训练序列（MCVLA_TRAIN_SEQ=1：任务顺序、环境种子、调度器随机数都不同）。
#     第三轮里同配置的两次训练在留出任务上差过 23.5 个点；主比较（c2g 对 c0g）每组两次独立训练，取平均再比较。
# 顺序：c2g → c0g → c2gb → c0gb → c2v（主比较的两组先出第一对结果；c2v 最后，主比较不成立时可以不跑）。
# 每一步都可以中断后重跑：训练从最新检查点自动恢复，已合并 / 已评测的部分自动跳过。
# 用法：setsid nohup bash scripts/rl/stage2_queue.sh > outputs/rl_runs/_launch/stage2.log 2>&1 < /dev/null &
set -uo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
ts() { date '+%F %T'; }
GROW_DIR=$R/assets/models/GROW-b7d0a0b886b8
V1C_DIR=$R/outputs/sft/v1c
ITERS=150
echo "$(ts) stage2 start"

run_arm() {  # <实验名> <组别> <起点 HF 目录 | GROW> <调度先验> <评测名> <训练序列号>
  local exp=$1 arm=$2 base=$3 prior=$4 ename=$5 seq=$6 basedir
  export MCVLA_TRAIN_SEQ=$seq
  if [ "$base" = "GROW" ]; then unset GROW_MODEL_OVERRIDE; basedir=$GROW_DIR; else export GROW_MODEL_OVERRIDE=$base; basedir=$base; fi
  echo "$(ts) [$exp] train arm=$arm base=$basedir prior=$prior train_seq=$seq"
  MCVLA_SCHED_PRIOR=$prior bash scripts/rl/launch_clean.sh "$exp" "$arm" "$ITERS" > "outputs/rl_runs/_launch/$exp.log" 2>&1
  local step
  step=$(tr -dc '0-9' < "outputs/rl_runs/$exp/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)
  if [ "${step:-0}" -lt "$ITERS" ]; then
    echo "$(ts) [$exp] STOP: training ended at step ${step:-0} < $ITERS (see outputs/rl_runs/_launch/$exp.log and $exp.try*.log)"
    return 1
  fi
  echo "$(ts) [$exp] merge step $ITERS"
  bash scripts/rl/merge_ckpt.sh "$exp" "$ITERS" "$basedir" > "outputs/rl_runs/_launch/merge_$exp.log" 2>&1 || { echo "$(ts) [$exp] STOP: merge failed"; return 1; }
  unset GROW_MODEL_OVERRIDE
  echo "$(ts) [$exp] eval as $ename"
  for pass in 1 2; do bash scripts/rl/eval_clean.sh "$ename" "$R/outputs/rl_runs/$exp/hf/step_$ITERS"; done
  echo "$(ts) [$exp] done"
}

# Sourcing this file exposes run_arm without resuming the retired queue.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
if [[ -f outputs/rl_runs/_launch/memprobe_audit/STOP_REQUESTED.json ]]; then
  echo "The old stage2 queue was intentionally retired. Do not resume it; see outputs/rl_runs/_launch/memprobe_audit/STOP_REQUESTED.json"
  exit 125
fi
run_arm c2g  full GROW "$R/configs/clean_sched_prior_grow.json" c2g 0 || exit 1
run_arm c0g  base GROW "$R/configs/clean_sched_prior_grow.json" c0g 0 || exit 1
run_arm c2gb full GROW "$R/configs/clean_sched_prior_grow.json" c2b 1 || exit 1
run_arm c0gb base GROW "$R/configs/clean_sched_prior_grow.json" c0b 1 || exit 1
run_arm c2v  full "$V1C_DIR" "$R/configs/clean_sched_prior.json" c2v 0 || exit 1
source scripts/env.sh; export PATH="$R/.venv-rl/bin:$PATH"
python scripts/rl/analyze_clean.py --name c2g c2v v1c --ref c0g
python scripts/rl/analyze_clean.py --name c2b --ref c0b
python scripts/rl/analyze_clean.py --name c0g c2g c0b c2b c2v v1c
python scripts/rl/analyze_seeds.py --arm c2g c2b --base c0g c0b
echo "$(ts) stage2 done"
fi
