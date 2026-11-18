#!/usr/bin/env bash
# MCVLA 远端运行环境。只读复用 V2A 中已装好的系统资产（conda 环境、Java、软件渲染库），
# 代码、引擎副本、缓存和输出都放在 MCVLA 自己的目录下。
export MCVLA_ROOT=/mnt/liyang/xingqinghua/MCVLA
export V2A_ROOT=/mnt/liyang/xingqinghua/V2A
export PY_ENV="$V2A_ROOT/.conda/envs/v2a-openha"        # minestudio 1.1.5, vllm 0.8.5, torch 2.6
export JAVA_HOME="$V2A_ROOT/.conda/envs/v2a-jarvis"     # openjdk 1.8
export V2A_RENDER="$V2A_ROOT/.cache/render/sysroot"     # Xvfb + mesa 软件渲染
export GROW_ROOT="$MCVLA_ROOT/third_party/GROW"
export OPENHA_ROOT="$GROW_ROOT/third_party/OpenHA"

export MINESTUDIO_DIR="$MCVLA_ROOT/runtime/minestudio"
export PATH="$MCVLA_ROOT/scripts/bin:$PY_ENV/bin:$V2A_RENDER/usr/bin:$JAVA_HOME/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export PYTHONPATH="$MCVLA_ROOT/src:$MCVLA_ROOT:$GROW_ROOT:$OPENHA_ROOT"
export GROW_MODEL="$MCVLA_ROOT/assets/models/GROW-b7d0a0b886b8"
unset PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$V2A_RENDER/usr/lib/x86_64-linux-gnu"
export LIBGL_DRIVERS_PATH="$V2A_RENDER/usr/lib/x86_64-linux-gnu/dri"
export LIBGL_ALWAYS_SOFTWARE=1
export XKB_CONFIG_ROOT="$V2A_RENDER/usr/share/X11/xkb"
export XKB_BINDIR="$V2A_RENDER/usr/bin"
export MINESTUDIO_GPU_RENDER=0
export MAX_RESETTING_ENV_COUNT=20
export GRADLE_USER_HOME="$MCVLA_ROOT/runtime/gradle"
export HF_HOME="$MCVLA_ROOT/runtime/huggingface"
export XDG_CACHE_HOME="$MCVLA_ROOT/runtime/xdg"
export TMPDIR=/tmp/mcvla
export VLLM_CACHE_ROOT="$TMPDIR/vllm"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 USE_TF=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TMPDIR" "$GRADLE_USER_HOME" "$HF_HOME" "$XDG_CACHE_HOME"
