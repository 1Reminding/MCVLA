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
  # vLLM 的 gpu_memory_utilization 按整卡总占用计算：同卡第二个进程要把第一个进程的占用也算进去
  mem=0.3; [ "$i" -ge 8 ] && mem=0.65
  tasks=$(python -c "import json;print(','.join(json.load(open('$O/shards.json'))['shards'][$i]))")
  mkdir -p "$O/w$i"
  CUDA_VISIBLE_DEVICES=$g setsid nohup python -u scripts/probe/probe_info.py \
    --tasks "$tasks" --out "$O/w$i" --repeat 4 --gui-every-step --max-steps 600 \
    --gpu-mem $mem --voxel-box=-8,8,-4,4,-8,8 > "$O/w$i/run.log" 2>&1 < /dev/null &
  # 同卡的第二个进程要等第一个进程把显存占上再启动
  [ "$i" -eq 7 ] && sleep 150
  sleep 3
done
echo "launched 16 workers"
