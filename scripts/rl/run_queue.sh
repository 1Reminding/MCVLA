#!/usr/bin/env bash
# 在一组 GPU（一个「槽位」）上依次运行若干试点组：前一组的训练进程退出后才启动下一组。
# 两个槽位各起一个队列即可同时用满 8 张卡（线程预算见 docs/rl_pilot_experiments_20261119.md）。
# 已有检查点的组会自动从检查点恢复（train_grow.sh 的 resume_mode=auto + MCVLA_START_ROUND）。
# 用法：nohup bash scripts/rl/run_queue.sh <GPU，如 0,1,2,3> <组...> > outputs/rl_runs/_launch/queue_<槽位>.log 2>&1 &
set -uo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
cd "$ROOT"
GPUS=${1:?gpus}; shift
for arm in "$@"; do
  echo "$(date '+%F %T') start $arm on $GPUS"
  out=$(bash scripts/rl/launch_pilot.sh "$arm" "$GPUS")
  echo "$out"
  pid=$(echo "$out" | sed -n 's/.*pid \([0-9]*\).*/\1/p')
  while kill -0 "$pid" 2>/dev/null; do sleep 60; done
  echo "$(date '+%F %T') $arm exited; last log line: $(tail -1 outputs/rl_runs/pilot_$arm/train.log | cut -c1-150)"
  sleep 30
done
echo "$(date '+%F %T') queue on $GPUS done"
