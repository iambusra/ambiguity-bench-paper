#!/bin/bash
#SBATCH --job-name=ab-realtime-pilot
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
mode="${1:?Expected run or check}"
case "$mode" in run|check) ;; *) exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1
python -u realtime_pilot.py "$mode" --out "${BENCH_REALTIME_OUT:?}"
