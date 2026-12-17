#!/bin/bash
#SBATCH --job-name=ambiguity-pilot-check
#SBATCH --output=logs/unified_check_%j.log
#SBATCH --error=logs/unified_check_%j.err
#SBATCH --partition=jag-hi
#SBATCH --account=nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
python -u unified_bench.py --mode check --scope pilot --models "$@" \
  --out "${BENCH_UNIFIED_OUT:-../unified-results/stream-pilot-v4}" --audio-source stream --offline
