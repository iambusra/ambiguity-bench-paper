#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
bash submit-unified-full.sh --workers-per-model 2 --time 06:00:00 \
  --out "$(cd .. && pwd)/unified-results/qwen25-omni-full-v4" qwen2.5-omni
