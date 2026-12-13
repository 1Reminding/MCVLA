#!/usr/bin/env bash
# Independent causal diagnostics only; shares no training state and cannot see CUDA.
set -euo pipefail
ROOT=/mnt/chenhanting/liyang/xingqinghua/MCVLA
cd "$ROOT"
source scripts/env.sh
export PATH="$ROOT/.venv-rl/bin:$PATH"
export CUDA_VISIBLE_DEVICES=''
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
if [ -n "${MCVLA_WITCH_CPU_EXIT:-}" ]; then
  trap 'code=$?; printf "%s\n" "$code" > "$MCVLA_WITCH_CPU_EXIT"' EXIT
fi
python scripts/audit/reproduce_ec_witch.py \
  --backend transformers-cpu --cpu-threads 4 \
  --mode grow grow-unpaired --repeats 3 --resume \
  --episode-timeout 21600 \
  --out outputs/rl_runs/_launch/ec_witch_diagnostics_20261202_fixed_hash
