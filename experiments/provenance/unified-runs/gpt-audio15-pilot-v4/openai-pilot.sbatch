#!/bin/bash
#SBATCH --job-name=ab-pilot-gpt-audio
#SBATCH --partition=jag-hi
#SBATCH --account=nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
python -u unified_bench.py --mode run --scope pilot --models gpt-audio-1.5 \
  --out "${BENCH_UNIFIED_OUT:?}" --audio-source stream \
  --max-new-calls 100 --progress-every 10 --require-complete
