#!/usr/bin/env bash
# 第一轮采集：一个槽位依次跑 GUI 任务的若干份，再跑挖掘/击杀的若干份
R=/mnt/liyang/xingqinghua/MCVLA; cd $R
GPUS=$1; GUI_CH=$2; MK_CH=$3
export REP=4 MCVLA_DUMP_DIR=$R/outputs/rl_runs/rft1_frames MCVLA_DUMP_MOD=1
TAG=rft1gui SEED_BASE=70000001 NCH=37 MCVLA_HINT=half bash scripts/rl/run_probe_queue.sh $GPUS configs/rft1_gui_tasks.json "$GUI_CH"
TAG=rft1mk SEED_BASE=71000001 NCH=13 MCVLA_HINT= bash scripts/rl/run_probe_queue.sh $GPUS configs/rft1_mk_tasks.json "$MK_CH"
echo "$(date '+%F %T') slot $GPUS all done"
