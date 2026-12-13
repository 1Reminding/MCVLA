#!/usr/bin/env bash
# 第四轮任务探测：初始模型（GROW 官方权重，第 0 步）在候选任务上各跑 REP 局，记录成败与里程碑序列
# （episodes.jsonl 的 ms 字段），用来按事先定好的规则挑训练 / 留出任务（scripts/rl/analyze_probe.py）。
# 任务表按 i::NCH 切成 NCH 份，每份最多 8 个任务 × 8 局 = 64 局并发（与检查点评测的 68 局相当）。
# 每份一个评测，没写满则重试一次。两个槽位各跑一半份号即可并行。
# 用法：nohup bash scripts/rl/run_probe_queue.sh <GPU，如 0,1,2,3> <任务表 json> "<份号，如 0 2 4 6>" \
#         > outputs/rl_runs/_launch/r4probe_A.log 2>&1 &
set -uo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
cd "$ROOT"
GPUS=${1:?gpus}; LIST=${2:?task list json}; CHUNKS=${3:?chunk ids}
REP=${REP:-8}; NCH=${NCH:-8}; BASE=${SEED_BASE:-30000001}; TAG=${TAG:-r4probe}
# 评训练框架保存的检查点：EVAL_EXP=<实验名> EVAL_STEP=<步数>（默认 r2_grow 0 = 初始模型或 GROW_MODEL_OVERRIDE 指定的 HF 权重）
EXP=${EVAL_EXP:-r2_grow}; STEP=${EVAL_STEP:-0}
D=outputs/rl_runs/_launch/$TAG
mkdir -p "$D"
for k in $CHUNKS; do
  f=$ROOT/$D/c$k.json
  python3 -c "import json,sys; t=json.load(open(sys.argv[1])); json.dump(t[int(sys.argv[2])::int(sys.argv[3])], open(sys.argv[4],'w'), indent=0)" \
    "$LIST" "$k" "$NCH" "$f"
  NVAL=$(( $(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$f") * REP ))
  name=eval_${EXP}_s${STEP}_${TAG}_c$k
  for try in 1 2; do
    n=$(cat "outputs/rl_runs/$name/episodes.jsonl" 2>/dev/null | grep -c '"split": "val"')
    if [ "$n" -ge "$NVAL" ]; then echo "$(date '+%F %T') $name done ($n episodes)"; break; fi
    # Preserve incomplete results and frames before retrying; never delete experiment data.
    python3 - "$name" "$f" "$REP" "$BASE" <<'ARCHIVE'
import datetime, json, os, shutil, sys
from pathlib import Path
name, task_file, rep, base = sys.argv[1:]
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
archive = Path('outputs/rl_runs/_attempts') / name / stamp
run = Path('outputs/rl_runs') / name
log = Path('outputs/rl_runs/_launch') / (name + '.log')
if run.exists() or log.exists():
    archive.mkdir(parents=True, exist_ok=False)
    if run.exists(): shutil.move(str(run), str(archive / 'run'))
    if log.exists(): shutil.move(str(log), str(archive / 'launch.log'))
frames = os.environ.get('MCVLA_DUMP_DIR')
if frames:
    for j, task in enumerate(json.load(open(task_file))):
        for k in range(int(rep)):
            d = Path(frames) / (task.replace(':', '__') + '_s' + str(int(base) + j * int(rep) + k))
            if d.exists():
                (archive / 'frames').mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(archive / 'frames' / d.name))
ARCHIVE
    echo "$(date '+%F %T') start $name ($NVAL episodes, try $try)"
    CUDA_VISIBLE_DEVICES=$GPUS N_GPUS=4 SEED_BASE=$BASE EVAL_TASKS=$f bash scripts/rl/eval_ckpt.sh "$EXP" "$STEP" "$REP" "${TAG}_c$k" \
      > "outputs/rl_runs/_launch/$name.log" 2>&1
    n=$(cat "outputs/rl_runs/$name/episodes.jsonl" 2>/dev/null | grep -c '"split": "val"')
    echo "$(date '+%F %T') $name exited with $n/$NVAL val episodes"
    [ "$n" -ge "$NVAL" ] && break
    sleep 30
  done
  if [ "${n:-0}" -ne "$NVAL" ]; then
    echo "$(date '+%F %T') STOP: $name has ${n:-0}/$NVAL episodes after retries"
    exit 1
  fi
done
echo "$(date '+%F %T') probe queue done"
