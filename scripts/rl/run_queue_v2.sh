#!/usr/bin/env bash
# 在一组 GPU（一个「槽位」）上依次完成若干试点组。对每一组：
#   - 已完成（最新检查点 = 总步数）→ 跳过；
#   - 正在运行（例如之前手动启动的）→ 等它退出；
#   - 退出时没跑完（崩溃）→ 重新启动，自动从最新检查点恢复（最多重试 MAX_TRY 次），不会悄悄跳到下一组。
# 用法：nohup bash scripts/rl/run_queue_v2.sh <GPU> <组...> > outputs/rl_runs/_launch/queue_<槽位>.log 2>&1 &
set -uo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
cd "$ROOT"
GPUS=${1:?gpus}; shift
STEPS=${STEPS:-60}; MAX_TRY=${MAX_TRY:-3}; P=${PREFIX:-pilot}
done_step() { tr -dc '0-9' < "outputs/rl_runs/${P}_$1/ckpt/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }
running() { pgrep -f "scripts/rl/train_grow.s[h] ${P}_$1 " > /dev/null; }
for arm in "$@"; do
  tries=0
  while true; do
    d=$(done_step "$arm"); d=${d:-0}
    if [ "$d" -ge "$STEPS" ]; then echo "$(date '+%F %T') $arm complete (step $d)"; break; fi
    if running "$arm"; then
      echo "$(date '+%F %T') $arm running (ckpt step $d); waiting"
      while running "$arm"; do sleep 60; done
      continue
    fi
    tries=$((tries + 1))
    if [ "$tries" -gt "$MAX_TRY" ]; then echo "$(date '+%F %T') $arm: giving up after $MAX_TRY launches (ckpt step $d)"; break; fi
    echo "$(date '+%F %T') launch $arm on $GPUS (try $tries, ckpt step $d)"
    bash scripts/rl/launch_pilot.sh "$arm" "$GPUS" "$P" "$STEPS"
    sleep 120
  done
  sleep 30
done
echo "$(date '+%F %T') queue on $GPUS done"
