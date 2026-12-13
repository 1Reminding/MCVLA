#!/usr/bin/env bash
# 闭环方案阶段 1（docs/closed_loop_plan_20261124.md 第 4 节）。每一步都可以中断后重跑：已完成的部分自动跳过。
#   1. 补采不带提示的局：499 个训练集 GUI 任务各 2 局，GROW 官方权重（与第一轮采集同一个模型）。
#      第一轮每个 GUI 任务 4 局里有 2 局带提示；补齐之后，只用不带提示数据的消融（rftc）也有每任务 4 局，采集量与 v1c 相同。
#   2. rftc 的数据：第一轮不带提示的局 + 补采的局（剔除测试任务）。v1c 的数据已经生成（outputs/sft/rft_clean_data.jsonl）。
#   3. 两个 SFT：与 v1 完全相同的配方（学习率 3e-6，1 个 epoch，有效批 64，冻结视觉编码器），起点 GROW 官方权重。
#   4. GROW 在训练过的任务上评测一次（未见任务上的结果已有）；v1c 在两个评测集上评测。
#      rftc 的评测是消融，排在 RL 之后，不在这里跑。
#   5. 新机器上 RL 训练链路的 2 次迭代自检。
set -euo pipefail
R=/mnt/liyang/xingqinghua/MCVLA
cd "$R"
ts() { date '+%F %T'; }
echo "$(ts) stage1 start"
# 1. 补采
export MCVLA_HINT= MCVLA_SCHED= MCVLA_SCHED_HINT= MCVLA_PROMPT_SWAP= MCVLA_DELTA_W=
collect() {
  MCVLA_DUMP_DIR=$R/outputs/rl_runs/rftpx_frames MCVLA_DUMP_MOD=1 TAG=rftpx SEED_BASE=72000001 NCH=16 REP=2 \
    bash scripts/rl/run_probe_queue.sh "$1" configs/clean_gui_train_tasks.json "$2"
}
for pass in 1 2; do  # 第二遍补跑第一遍失败的份
  collect 0,1,2,3 "0 2 4 6 8 10 12 14" > outputs/rl_runs/_launch/rftpx_A.log 2>&1 &
  collect 4,5,6,7 "1 3 5 7 9 11 13 15" > outputs/rl_runs/_launch/rftpx_B.log 2>&1 &
  wait
done
n=$(cat outputs/rl_runs/eval_r2_grow_s0_rftpx_c*/episodes.jsonl 2>/dev/null | grep -c '"split": "val"')
echo "$(ts) extra plain collection: $n / 998 episodes, $(ls outputs/rl_runs/rftpx_frames | wc -l) frame dirs"
source scripts/env.sh; export PATH="$R/.venv-rl/bin:$PATH"
python3 - <<'PY'
import json, glob, collections
c = collections.defaultdict(lambda: [0, 0]); r1 = collections.defaultdict(lambda: [0, 0])
expected_tasks = set(json.load(open("configs/clean_gui_train_tasks.json")))
seen = set()
for f in glob.glob("outputs/rl_runs/eval_r2_grow_s0_rftpx_c*/episodes.jsonl"):
    for l in open(f):
        e = json.loads(l)
        if e["split"] != "val":
            continue
        pair = (e["task"], e["seed"])
        if pair in seen or e.get("hinted"):
            raise SystemExit(f"invalid plain collection episode: {pair}")
        seen.add(pair)
        c[e["task"]][0] += e["won"] > .5
        c[e["task"]][1] += 1
if set(c) != expected_tasks or any(c[t][1] != 2 for t in expected_tasks):
    raise SystemExit(f"plain collection incomplete: {len(seen)}/{2 * len(expected_tasks)} episodes")
for f in glob.glob("outputs/rl_runs/rft1_frames/*/meta.json"):
    m = json.load(open(f))
    if not m.get("hinted"): r1[m["task"]][0] += bool(m["won"]); r1[m["task"]][1] += 1
ks = [t for t in c if t in r1]
a = sum(c[t][0] for t in ks) / max(1, sum(c[t][1] for t in ks)); b = sum(r1[t][0] for t in ks) / max(1, sum(r1[t][1] for t in ks))
print(f"sanity (same tasks, GROW, no hint): new machine {a:.3f} vs round-1 collection {b:.3f} over {len(ks)} tasks")
PY
# 2. rftc 数据
[ -s outputs/sft/rft_clean_plain4_data.jsonl ] || python scripts/sft/build_rft_data.py \
  --frames outputs/rl_runs/rft1_frames outputs/rl_runs/rftpx_frames --out outputs/sft/rft_clean_plain4_data.jsonl \
  --exclude-tasks configs/clean_test_tasks.json --plain-only | tail -25
# 3. SFT（起点 GROW 官方权重：不设 GROW_MODEL_OVERRIDE）
unset GROW_MODEL_OVERRIDE
[ -f outputs/sft/v1c/config.json ] || bash scripts/sft/run_rft.sh outputs/sft/rft_clean_data.jsonl outputs/sft/v1c --save-steps 0 > outputs/rl_runs/_launch/sft_v1c.log 2>&1
echo "$(ts) sft v1c: $(grep -o "train_runtime[^,]*" outputs/sft/v1c/train.log | tail -1)"
[ -f outputs/sft/rftc/config.json ] || bash scripts/sft/run_rft.sh outputs/sft/rft_clean_plain4_data.jsonl outputs/sft/rftc --save-steps 0 > outputs/rl_runs/_launch/sft_rftc.log 2>&1
echo "$(ts) sft rftc: $(grep -o "train_runtime[^,]*" outputs/sft/rftc/train.log | tail -1)"
# 4. 评测（各跑两遍：第二遍只补失败的份）
for pass in 1 2; do bash scripts/rl/eval_clean.sh "" GROW; done
for pass in 1 2; do bash scripts/rl/eval_clean.sh v1c "$R/outputs/sft/v1c"; done
python scripts/rl/analyze_clean.py --name v1c v1 r5
# 5. 新机器上 RL 训练链路（FSDP 更新 + Δ 计算）的工程自检，2 次迭代，约 20 分钟；阶段 2 的长训练之前必须通过
if [ ! -f outputs/rl_runs/_launch/smoke_full_newhost.done ]; then
  bash scripts/rl/smoke_full.sh > outputs/rl_runs/_launch/smoke_full_newhost.log 2>&1
  python3 - <<'CHECK'
import re
from pathlib import Path
log = Path("outputs/rl_runs/smk/train.log").read_text()
steps = {int(n) for n in re.findall(r"step:(\d+) ", log)}
if not {1, 2}.issubset(steps):
    raise SystemExit("new-host RL smoke test did not complete two training steps")
Path("outputs/rl_runs/_launch/smoke_full_newhost.done").touch()
CHECK
fi
tail -25 outputs/rl_runs/_launch/smoke_full_newhost.log
echo "$(ts) stage1 done"
