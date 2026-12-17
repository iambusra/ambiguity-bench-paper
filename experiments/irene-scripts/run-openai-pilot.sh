#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
python -u submit_openai_pilot.py "$@"
