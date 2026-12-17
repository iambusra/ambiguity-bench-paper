#!/bin/bash
#SBATCH --job-name=sarcasm-oruk-pilot
#SBATCH --output=logs/oruk_pilot_%j.log
#SBATCH --error=logs/oruk_pilot_%j.err
#SBATCH --partition=jag-hi
#SBATCH --account=nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
result_args=(--results-dir "${BENCH_RESULTS_DIR:-results}")
: "${ORUK_API_KEY:?Set ORUK_API_KEY before submission}"
python -u experiment.py oruk --model resonance1 --scope pilot "${result_args[@]}"
python -u experiment.py oruk --model resonance2 --scope pilot "${result_args[@]}"
