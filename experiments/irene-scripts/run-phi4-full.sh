#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
: "${HF_TOKEN:?Use the same HF_TOKEN setup as the preceding jobs}"
python -u rescore_saved.py \
  --input ../unified-results/phi4-pilot-fix2-v4 \
  --out ../unified-results/phi4-pilot-fix2-rescored-v2 \
  --models phi4 --require-complete
bash submit-unified-full.sh --workers-per-model 2 --time 12:00:00 \
  --out "$(cd .. && pwd)/unified-results/phi4-full-v4" phi4
