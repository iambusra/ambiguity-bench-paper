#!/bin/bash
#SBATCH --partition=jag-hi
#SBATCH --account=nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
export PYTHONDONTWRITEBYTECODE=1
python -u realtime_full.py worker --out "${BENCH_REALTIME_FULL_OUT:?}" \
  --index "${SLURM_ARRAY_TASK_ID:?}" --attempt "${BENCH_REALTIME_ATTEMPT:?}"
