#!/usr/bin/env bash
# 强化学习收尾：等训练启动器退出（跑满或重试用尽），把最终检查点合并成 HF 格式，立即在论文评测集上评测（与 GROW / v1 逐局配对）。
# 用法：nohup bash scripts/rl/post_rl.sh <实验名，如 rl5_v1> <评测名，≤3 个字符，如 r5> <基座 HF 目录> > outputs/rl_runs/_launch/post_<实验名>.log 2>&1 &
set -uo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
EXP=${1:?experiment}; NAME=${2:?eval name}; BASE=${3:?base HF dir}
LOG=outputs/rl_runs/_launch/$EXP.log
until grep -q "launcher exit" "$LOG" 2>/dev/null; do sleep 300; done
STEP=$(tr -dc '0-9' < "outputs/rl_runs/$EXP/ckpt/latest_checkpointed_iteration.txt")
echo "$(date '+%F %T') $EXP finished at step $STEP; merging"
bash scripts/rl/merge_ckpt.sh "$EXP" "$STEP" "$BASE" || { echo "merge failed"; exit 1; }
CK=outputs/rl_runs/$EXP/hf/step_$STEP
echo "$(date '+%F %T') evaluating $CK as $NAME"
bash scripts/rl/eval_ckpt_atlas.sh "$NAME" "$R/$CK"
source scripts/env.sh; export PATH="$R/.venv-rl/bin:$PATH"
python scripts/rl/analyze_ckpt.py --name v1 "$NAME"
echo "$(date '+%F %T') post_rl $EXP done"
