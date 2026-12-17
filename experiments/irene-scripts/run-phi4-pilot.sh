#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
: "${HF_TOKEN:?Use the same HF_TOKEN setup as the preceding pilot jobs}"
export BENCH_UNIFIED_OUT="$(cd .. && pwd)/unified-results/phi4-pilot-fix2-v4"
python - <<'PY'
import os
from pathlib import Path
p=Path(os.environ['BENCH_UNIFIED_OUT'])
if (p/'submission.started').exists() or (p/'phi4/manifest.json').exists():
    raise SystemExit('This Phi-4 retry already started. Inspect its jobs/logs before resubmitting.')
PY
python check_dependencies.py --models phi4
python -u unified_bench.py --mode prepare --scope pilot --models phi4 \
  --audio-source stream --out "$BENCH_UNIFIED_OUT"
python check_prepared.py --models phi4 --out "$BENCH_UNIFIED_OUT"
touch "$BENCH_UNIFIED_OUT/submission.started"
bash submit-unified-pilot.sh phi4
