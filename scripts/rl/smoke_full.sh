#!/usr/bin/env bash
# 工程自检（不是实验）：完整方法（调度 + 循环内提示 + 提示词替换 + Δ 加权）在 GPU 上跑通 2 次迭代。
# 8 个低成功率的合成任务，先验设成 p≈0.1、q≈0.5，保证每组都带提示；每局最多 200 步。
# 检查：[sched] 日志、episodes.jsonl 里组内奇数号局 hinted=True、train.log 里 mc/hint_rows > 0 与 mc/delta_*、mc/w_max，训练步正常结束。
set -uo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
rm -rf outputs/rl_runs/smk
GROW_MODEL_OVERRIDE=${1:-$R/outputs/sft/rft1_v1} MCVLA_SCHED_PRIOR=$R/configs/smoke_prior.json \
TASK_PATH_OVERRIDE=$R/configs/smoke_tasks.json VAL_TASK_PATH_OVERRIDE=$R/configs/smoke_val_tasks.json \
MAX_STEPS_OVERRIDE=200 SAVE_FREQ_OVERRIDE=100000 VAL_BEFORE_OVERRIDE=False \
  bash scripts/rl/launch_clean.sh smk full 2
L=outputs/rl_runs/smk
echo "== sched"; grep -h "\[sched\]" $L/train.log | head -4
echo "== hinted by env parity"; python3 -c "
import json,collections
c=collections.Counter()
for l in open('$L/episodes.jsonl'):
    e=json.loads(l)
    if e['split']=='train': c[(e['env_id']%2, e['hinted'])]+=1
print(dict(c))"
echo "== mc metrics"; grep -o "mc/[a-z_0-9]*:[-0-9.e]*" $L/train.log | sort | uniq | head -20
echo "== steps"; grep -o "step:[0-9]* " $L/train.log | sort -u
echo "== errors"; grep -n -E "Traceback|Error" $L/train.log | grep -v -E "EOFError|dpkg" | head -10
rm -rf $L/ckpt
