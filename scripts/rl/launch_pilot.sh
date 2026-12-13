#!/usr/bin/env bash
# 试点：四个对照组，除优势估计外全部设置相同（见 docs/rl_pilot_experiments_20261119.md）。
# 每组 4 张卡；容器的 CPU 配额（96 核）和线程数上限决定了同时能跑几组，由调用者按实测决定。
# 所有组用完全相同的任务与种子序列（配对设计），先后运行不影响比较。
# 用法：bash scripts/rl/launch_pilot.sh <组: grow|phiseg03|gigpo|pbrs1|msv|...> <GPU，如 0,1,2,3> [前缀 pilot] [步数 60]
# 学习率等其余设置由调用者的环境变量给出（第二、三轮：LR=5e-6）。
set -euo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
cd "$ROOT"
ARM=${1:?arm}; GPUS=${2:?gpus}; P=${3:-pilot}; STEPS=${4:-60}
case "$ARM" in
  grow)     ADV=grow;     LAM=0.3 ;;   # 主基线（GROW）
  phiseg03) ADV=phi_seg;  LAM=0.3 ;;   # ours
  phiseg10) ADV=phi_seg;  LAM=1.0 ;;   # ours，λ 敏感性
  gigpo)    ADV=gigpo;    LAM=0.3 ;;   # 相关工作
  pbrs1)    ADV=phi_pbrs; LAM=1.0 ;;   # 消融：普通势函数塑形
  # 第三轮（docs/credit_design_v3_20261121.md）
  # 注意：不要通过 actor_rollout_ref.rollout.seed 换种子。verl 会把 rollout 配置里所有 SamplingParams 认识的键
  # 塞进每个请求，seed 会让每次生成都用同一个固定随机种子（多样性塌缩，初始验证从 0.56 掉到 0.09）。
  # 重复实验直接用同一配置重跑：异步调度和 Minecraft 本身的不确定性已足以让两次运行分开。
  grow2)     ADV=grow; LAM=0.3 ;;                                            # GROW 重复：量训练本身的波动
  msv)       ADV=msv;  LAM=0.3 ;;                                            # ours v3：里程碑价值信用
  msv2)      ADV=msv;  LAM=0.3 ;;                                            # ours v3 重复
  msvnogate) ADV=msv;  LAM=0.3; export MSV_FIXED_RHO=mine:1,kill:1,craft:1,smelt:1 ;;  # 消融：不按族门控
  msvmc)     ADV=msv;  LAM=0.3; export MSV_GAE_LAMBDA=1.0 ;;                 # 消融：λ=1，只做基线（严格无偏）
  msvb2)     ADV=msv;  LAM=0.3; export MSV_BETA=2.0 ;;                       # 敏感性：β=2
  # 第四轮（docs/rl_round4_design_20261122.md）：难任务为主的任务表；每个臂两条训练序列 a / b（MCVLA_TRAIN_SEQ = 0 / 1），
  # 同一条序列上各臂逐轮配对。msvt = v3 + 迁移价值（value_mode=lift）+ 固定可信度（kill 关闭，由离线留任务检验决定）
  grow_a|grow_b) ADV=grow; LAM=0.3 ;;
  msvt_a|msvt_b) ADV=msv;  LAM=0.3; export MSV_VALUE=lift MSV_FIXED_RHO=mine:1,kill:0,craft:1,smelt:1 ;;
  *) echo "unknown arm $ARM"; exit 1 ;;
esac
TASKS_TRAIN=$ROOT/configs/pilot_train_tasks.json; TASKS_VAL=$ROOT/configs/pilot_test_tasks.json
case "$ARM" in
  *_a|*_b)
    TASKS_TRAIN=$ROOT/configs/r4_train_tasks.json; TASKS_VAL=$ROOT/configs/r4_val_tasks.json
    [ -f "$TASKS_TRAIN" ] && [ -f "$TASKS_VAL" ] || { echo "missing r4 task lists (run scripts/rl/analyze_probe.py --write)"; exit 1; }
    export MCVLA_TRAIN_SEQ=$([ "${ARM##*_}" = a ] && echo 0 || echo 1) ;;
esac
mkdir -p outputs/rl_runs/_launch
export TASK_PATH=$TASKS_TRAIN VAL_TASK_PATH=$TASKS_VAL VAL_REPEAT=2
export N_TASKS=4 GROUP_N=8 MAX_STEPS=600 N_GPUS=4 PPO_MINI=256 MAX_UPDATE_ROWS=2048
export VAL_BEFORE=True EPOCHS=$STEPS SAVE_FREQ=10 TEST_FREQ=10
export ENFORCE_EAGER=False   # vLLM 用 CUDA graph（已验证：与 eager 的 rollout_probs_diff 相同，睡眠/唤醒正常）
NAME=${P}_$ARM
# Ray 对象存储放到磁盘目录：/dev/shm 只有 16GB，两个实验同时跑会撑满（SIGBUS）
export MCVLA_PLASMA_DIR=/tmp/mcvla_plasma/$NAME MCVLA_OBJ_STORE_GB=${OBJ_STORE_GB:-48}
CUDA_VISIBLE_DEVICES=$GPUS PHI_LAM=$LAM nohup bash scripts/rl/train_grow.sh "$NAME" "$ADV" \
  > "outputs/rl_runs/_launch/$NAME.log" 2>&1 < /dev/null &
echo "$NAME: pid $! gpus $GPUS adv $ADV lam $LAM tasks $(basename "$TASK_PATH") seq ${MCVLA_TRAIN_SEQ:-0} value ${MSV_VALUE:-shrink}"
