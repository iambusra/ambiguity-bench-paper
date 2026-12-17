#!/bin/bash
# Set SBATCH_PARTITION for your cluster before submission.
# Set SBATCH_ACCOUNT for your allocation before submission.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=48G
set -euo pipefail
cd "${1:?frozen run directory}"
model="${2:?model}"
output="${3:?output directory}"
budget="${4:?runtime budget}"
cache="${5:?existing HF cache}"
workers="${6:-1}"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export HF_HUB_CACHE="$cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
if [[ "$workers" -gt 1 ]]; then
  python -u run_full_worker.py --model "$model" --out "$output" --count "$workers" \
    --index "${SLURM_ARRAY_TASK_ID:?array worker index}" --budget "$budget"
  exit 0
fi
python -u unified_bench.py --mode run --scope full --models "$model" --out "$output" \
  --audio-source stream --max-runtime-seconds "$budget" --progress-every 100
python - "$output" "$model" <<'PY'
import json,sys
from pathlib import Path
result=json.loads((Path(sys.argv[1])/sys.argv[2]/'readiness.json').read_text())
unfinished={key:value for key,value in result['status_counts'].items() if key not in ('ok','invalid_output')}
if unfinished:
    print('Saved partial progress:',unfinished,flush=True)
    print('After all campaign jobs finish, resume with: bash submit-unified-full.sh --resume '+sys.argv[2],flush=True)
    raise SystemExit(75 if set(unfinished)=={'missing'} else 1)
print('Full collection complete. Response status counts:',result['status_counts'],flush=True)
print('Invalid model responses remain in scoring denominators and are not retried.',flush=True)
PY
