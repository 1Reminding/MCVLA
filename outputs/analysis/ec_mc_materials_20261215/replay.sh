#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ../../../scripts/env.sh
export PATH="$MCVLA_ROOT/.venv-rl/bin:$PATH"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 LP_NUM_THREADS=2
export JAVA_TOOL_OPTIONS='-XX:ActiveProcessorCount=2 -XX:ParallelGCThreads=2 -XX:ConcGCThreads=1 -XX:CICompilerCount=2'
exec nice -n 10 "$MCVLA_ROOT/.venv-rl/bin/python" -u replay.py "$@"
