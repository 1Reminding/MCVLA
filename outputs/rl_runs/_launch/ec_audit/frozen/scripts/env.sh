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
# GROW_MODEL_OVERRIDE：评测 / 继续训练自己蒸馏出的 HF 格式 checkpoint 时用
export GROW_MODEL="${GROW_MODEL_OVERRIDE:-$MCVLA_ROOT/assets/models/GROW-b7d0a0b886b8}"
# 没有 CUDA 工具包的机器（2026-11-26 换的新机器）：deepspeed 在 import 时要找 nvcc 查版本，找不到就报错，
# transformers 也跟着导入失败。我们不编译任何 CUDA 算子（torch / vLLM / flash-attn 都是预编译的，
# SFT 用的是 torch 的 AdamW），所以用一个只回答版本号的 nvcc 桩（12.4，与 torch cu124 一致）。真要编译时会直接报错。
if [ -z "${CUDA_HOME:-}" ] && [ ! -x /usr/local/cuda/bin/nvcc ] && ! command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$MCVLA_ROOT/runtime/cuda_stub"
  if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
    mkdir -p "$CUDA_HOME/bin"
    printf '%s\n' '#!/bin/sh' \
      'case "$*" in *-V*|*--version*) echo "nvcc: NVIDIA (R) Cuda compiler driver"; echo "Cuda compilation tools, release 12.4, V12.4.131"; exit 0;; esac' \
      'echo "cuda_stub: nvcc is a version-only stub (scripts/env.sh); no CUDA toolkit on this machine" >&2; exit 1' \
      > "$CUDA_HOME/bin/nvcc"
    chmod +x "$CUDA_HOME/bin/nvcc"
  fi
fi
unset PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1
# 新机器缺少 libunwind8，项目内解压的运行库补齐 Xvfb 的依赖。
export LD_LIBRARY_PATH="$MCVLA_ROOT/runtime/render/usr/lib/x86_64-linux-gnu:$V2A_RENDER/usr/lib/x86_64-linux-gnu"
export LIBGL_DRIVERS_PATH="$V2A_RENDER/usr/lib/x86_64-linux-gnu/dri"
export LIBGL_ALWAYS_SOFTWARE=1
export XKB_CONFIG_ROOT="$V2A_RENDER/usr/share/X11/xkb"
export XKB_BINDIR="$V2A_RENDER/usr/bin"
# 复用的 Xvfb 内置 /tmp/v2a/xkbcomp 路径，机器重启后需要重新建立。
mkdir -p /tmp/v2a
if [ ! -e /tmp/v2a/xkbcomp ]; then
  ln -s "$V2A_RENDER/usr/bin/xkbcomp" /tmp/v2a/xkbcomp || [ -x /tmp/v2a/xkbcomp ]
fi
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
