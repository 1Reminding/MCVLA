#!/usr/bin/env bash
# GROW 风格 VLA 的多轮 RL（MTRL / verl-agent）。
# 用法：bash scripts/rl/train_grow.sh <实验名> <优势估计: grow|phi_seg|gigpo> [额外的 hydra 覆盖参数...]
# 关键环境变量（有默认值）：
#   TASKS        逗号分隔的任务名                 N_TASKS  每轮任务数（= data.train_batch_size）
#   GROUP_N      每个任务的 rollout 数（组大小）  MAX_STEPS 每局最大环境步数
#   N_GPUS       GPU 数                            EPOCHS / SAVE_FREQ / TEST_FREQ
set -euo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
cd "$ROOT"
source scripts/env.sh
export PATH="$ROOT/.venv-rl/bin:$PATH"
export VLLM_ATTENTION_BACKEND=XFORMERS
export TOKENIZERS_PARALLELISM=false RAY_DEDUP_LOGS=1 HYDRA_FULL_ERROR=1
MTRL=$ROOT/third_party/GROW/third_party/OpenHA/CrossAgent/MTRL
export PYTHONPATH="$MTRL:$PYTHONPATH"

EXP=${1:?experiment name}; ADV=${2:?grow|phi_seg|gigpo}; shift 2
TASKS=${TASKS:-"mine_block:oak_log,kill_entity:sheep,craft_item:crafting_table,craft_item:cooked_cod"}
N_TASKS=${N_TASKS:-4}; GROUP_N=${GROUP_N:-8}; MAX_STEPS=${MAX_STEPS:-600}
N_GPUS=${N_GPUS:-8}; EPOCHS=${EPOCHS:-30}; SAVE_FREQ=${SAVE_FREQ:-10}; TEST_FREQ=${TEST_FREQ:-1000}
TASK_PATH=${TASK_PATH:-null}            # 训练任务列表（json）；为 null 时用 TASKS
VAL_TASK_PATH=${VAL_TASK_PATH:-null}    # 验证（留出）任务列表（json）；为 null 时用训练任务
VAL_REPEAT=${VAL_REPEAT:-1}             # 验证时每个任务的局数
MAX_UPDATE_ROWS=${MAX_UPDATE_ROWS:-0}   # 每步更新时随机抽取的行数（0 = 全部）
VAL_BEFORE=${VAL_BEFORE:-False}
if [ "$VAL_TASK_PATH" != "null" ]; then
  VAL_N=$(( $(python -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$VAL_TASK_PATH") * VAL_REPEAT ))
fi
VAL_N=${VAL_N:-$N_TASKS}
OUT=$ROOT/outputs/rl_runs/$EXP
mkdir -p "$OUT"
python scripts/rl/patch_mtrl.py "$MTRL" > "$OUT/patch.log"
python scripts/rl/prepare_dummy_data.py --out "$OUT/data" --train "$N_TASKS" --val "$VAL_N" > /dev/null

# Ray：补丁后的 main_ppo 在没有 RAY_ADDRESS 时于进程内启动本地集群（ray 2.43 的命令行与新版 click 不兼容，不用 ray start）。
unset RAY_ADDRESS

# MTRL 会导入 OpenHA 的 system_prompt 模块，它用相对路径读取 openagents/assets/...，所以要在 OpenHA 根目录运行
cd "$OPENHA_ROOT"
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV \
    algorithm.gamma=0.995 \
    algorithm.use_kl_in_reward=False \
    algorithm.filter_groups.enable=False \
    algorithm.filter_groups.max_num_gen_batches=${GEN_BATCHES:-1} \
    algorithm.dynamic_rollouts=True \
    data.train_files=$OUT/data/train.parquet \
    data.val_files=$OUT/data/test.parquet \
    data.train_batch_size=$N_TASKS \
    data.val_batch_size=$VAL_N \
    data.max_prompt_length=1536 \
    data.max_response_length=64 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=$GROW_MODEL \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI:-256} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.99 \
    actor_rollout_ref.rollout.limit_images=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=False \
    env.env_name=minecraft_grow \
    env.seed=0 \
    "env.tasks='$TASKS'" \
    env.task_path=$TASK_PATH \
    +env.val_task_path=$VAL_TASK_PATH \
    +env.val_repeat=$VAL_REPEAT \
    +algorithm.max_update_rows=$MAX_UPDATE_ROWS \
    env.max_steps=$MAX_STEPS \
    env.maximum_history_length=0 \
    env.rollout.n=$GROUP_N \
    +env.add_generation_prompt=True \
    +env.disable_openha_format_penalty=True \
    +algorithm.phi.lam=${PHI_LAM:-0.3} \
    +algorithm.phi.time_cost=${PHI_TIME_COST:-0.002} \
    +algorithm.phi.max_seg_turns=${PHI_MAX_SEG:-5} \
    trainer.critic_warmup=0 \
    "trainer.logger=['console']" \
    trainer.project_name=mcvla \
    trainer.experiment_name=$EXP \
    trainer.default_local_dir=$OUT/ckpt \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_epochs=$EPOCHS \
    trainer.val_before_train=$VAL_BEFORE "$@" 2>&1 | tee -a "$OUT/train.log"
