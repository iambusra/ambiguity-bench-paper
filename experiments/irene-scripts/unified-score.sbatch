#!/bin/bash
#SBATCH --job-name=ambiguity-pilot-check
#SBATCH --output=logs/unified_check_%j.log
#SBATCH --error=logs/unified_check_%j.err
# Set SBATCH_PARTITION for your cluster before submission.
# Set SBATCH_ACCOUNT for your allocation before submission.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
python -u unified_bench.py --mode check --scope pilot --models "$@" \
  --out "${BENCH_UNIFIED_OUT:-../unified-results/stream-pilot-v4}" --audio-source stream --offline
