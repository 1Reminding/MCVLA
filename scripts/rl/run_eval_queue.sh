#!/usr/bin/env bash
# 依次运行检查点评测（一次一个：单个评测 68 局并发，线程数接近单组训练）。
# 每个 (模型, 种子组) 一次；失败（没写出 68 局验证结果）则重试一次。
# 用法：nohup bash scripts/rl/run_eval_queue.sh <GPU> "<实验:步数> ..." "<种子基数 ...>" > outputs/rl_runs/_launch/eval_queue.log 2>&1 &
# 第四轮：EVAL_TASKS=$ROOT/configs/r4_eval_tasks.json TAGP=r4b（结果目录 eval_<实验>_s<步数>_r4b<种子基数>）
set -uo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
cd "$ROOT"
GPUS=${1:?gpus}; MODELS=${2:?models}; BASES=${3:-"10000019 20000033"}; REP=${REP:-2}
EVAL_TASKS=${EVAL_TASKS:-$ROOT/configs/pilot_eval_tasks.json}; TAGP=${TAGP:-b}
NVAL=$(( $(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$EVAL_TASKS") * REP ))
for base in $BASES; do
  for m in $MODELS; do
    exp=${m%%:*}; step=${m##*:}; name=eval_${exp}_s${step}_${TAGP}${base}
    for try in 1 2; do
      n=$(cat "outputs/rl_runs/$name/episodes.jsonl" 2>/dev/null | grep -c '"split": "val"')
      if [ "$n" -ge "$NVAL" ]; then echo "$(date '+%F %T') $name done ($n episodes)"; break; fi
      rm -rf "outputs/rl_runs/$name" "/tmp/mr_$name"
      echo "$(date '+%F %T') start $name (try $try)"
      CUDA_VISIBLE_DEVICES=$GPUS N_GPUS=4 SEED_BASE=$base REP=$REP EVAL_TASKS=$EVAL_TASKS \
        bash scripts/rl/eval_ckpt.sh "$exp" "$step" "$REP" "${TAGP}${base}" \
        > "outputs/rl_runs/_launch/$name.log" 2>&1
      n=$(cat "outputs/rl_runs/$name/episodes.jsonl" 2>/dev/null | grep -c '"split": "val"')
      echo "$(date '+%F %T') $name exited with $n/$NVAL val episodes"
      [ "$n" -ge "$NVAL" ] && break
      sleep 30
    done
  done
done
echo "$(date '+%F %T') eval queue done"
