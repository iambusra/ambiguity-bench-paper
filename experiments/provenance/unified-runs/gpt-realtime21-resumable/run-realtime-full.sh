#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
export HF_HUB_CACHE=/juice2/scr2/busra/.cache/huggingface/hub
export HF_HOME=/juice2/scr2/busra/.cache/huggingface
export PYTHONDONTWRITEBYTECODE=1
python -u submit_realtime_full.py "$@"
