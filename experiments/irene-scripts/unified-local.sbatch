#!/bin/bash
#SBATCH --job-name=ambiguity-pilot
#SBATCH --output=logs/unified_%j.log
#SBATCH --error=logs/unified_%j.err
# Set SBATCH_PARTITION for your cluster before submission.
# Set SBATCH_ACCOUNT for your allocation before submission.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=48G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:?Set BENCH_CONDA_SH to your conda.sh}"
conda activate experiment2
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
python -u unified_bench.py --mode run --scope pilot --models "${1:?model}" \
  --out "${BENCH_UNIFIED_OUT:-../unified-results/stream-pilot-v4}" --audio-source stream --require-complete
