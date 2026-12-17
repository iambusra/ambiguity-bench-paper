#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
: "${HF_TOKEN:?Use the same HF_TOKEN setup as the preceding pilot jobs}"
# Deliberately ignore a stale output variable inherited from the failed run.
export BENCH_UNIFIED_OUT="$(cd .. && pwd)/unified-results/next-models-pilot-fix1-v4"
python - <<'PY'
import os
from pathlib import Path
p=Path(os.environ['BENCH_UNIFIED_OUT'])
if (p/'submission.started').exists() or any((p/m/'manifest.json').exists() for m in ['phi4','qwen2.5-omni']):
    raise SystemExit('Corrected pilot already submitted/started. Inspect its jobs and logs before resubmitting; existing responses are preserved.')
PY
python check_dependencies.py --models phi4 qwen2.5-omni
python checkpoint_cache.py --models phi4 qwen2.5-omni
python -u unified_bench.py --mode prepare --scope pilot --models phi4 qwen2.5-omni \
  --audio-source stream --out "$BENCH_UNIFIED_OUT"
python check_prepared.py --models phi4 qwen2.5-omni --out "$BENCH_UNIFIED_OUT"
touch "$BENCH_UNIFIED_OUT/submission.started"
bash submit-unified-pilot.sh phi4 qwen2.5-omni
