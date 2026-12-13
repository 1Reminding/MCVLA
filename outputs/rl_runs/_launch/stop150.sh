#!/usr/bin/env bash
# One-off: stop rl5_v1 at its step-150 checkpoint, then merge and evaluate step 150.
set -uo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
echo "$(date '+%F %T') stopping rl5_v1 (launcher session 1859214) and post_rl (2170386)"
kill 2170386 1859214 2>/dev/null
sleep 1
pkill -TERM -s 1859214
sleep 30
pkill -KILL -s 1859214
sleep 15
echo "left in session: $(ps -eo sid | awk '$1==1859214' | wc -l)"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
bash scripts/rl/merge_ckpt.sh rl5_v1 150 "$R/outputs/sft/rft1_v1" || { echo "merge failed"; exit 1; }
echo "$(date '+%F %T') evaluating step 150"
bash scripts/rl/eval_ckpt_atlas.sh rl5_s150 "$R/outputs/rl_runs/rl5_v1/hf/step_150"
source scripts/env.sh; export PATH="$R/.venv-rl/bin:$PATH"
python scripts/rl/analyze_ckpt.py --name v1 rl5_s150
echo "$(date '+%F %T') stop150 done"
