#!/usr/bin/env bash
# 扩大诊断数据：88 个分层抽样任务 × 4 次，16 个进程（每张卡 2 个）。
set -euo pipefail
cd /mnt/liyang/xingqinghua/MCVLA
source scripts/env.sh
O=outputs/probe_v3
mkdir -p "$O"
python scripts/probe/sample_tasks.py --out "$O/shards.json" --shards 16 --seed 0
for i in $(seq 0 15); do
  g=$((i % 8))
  tasks=$(python -c "import json;print(','.join(json.load(open('$O/shards.json'))['shards'][$i]))")
  mkdir -p "$O/w$i"
  CUDA_VISIBLE_DEVICES=$g setsid nohup python -u scripts/probe/probe_info.py \
    --tasks "$tasks" --out "$O/w$i" --repeat 4 --gui-every-step --max-steps 600 \
    --gpu-mem 0.3 --voxel-box "-8,8,-4,4,-8,8" > "$O/w$i/run.log" 2>&1 < /dev/null &
  sleep 3
done
echo "launched 16 workers"
