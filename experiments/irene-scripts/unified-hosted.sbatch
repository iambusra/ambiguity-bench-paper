#!/bin/bash
#SBATCH --job-name=ambiguity-api-pilot
#SBATCH --output=logs/unified_api_%j.log
#SBATCH --error=logs/unified_api_%j.err
# Set SBATCH_PARTITION for your cluster before submission.
# Set SBATCH_ACCOUNT for your allocation before submission.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
# Audio is range-read from HF; selected hosted inference also requires provider access.
python -u unified_bench.py --mode run --scope pilot --models "${1:?model}" \
  --out "${BENCH_UNIFIED_OUT:-../unified-results/stream-pilot-v4}" --audio-source stream --require-complete
