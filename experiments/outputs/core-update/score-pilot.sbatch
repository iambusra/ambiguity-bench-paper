#!/bin/bash
#SBATCH --job-name=sarcasm-score-pilot
#SBATCH --output=logs/score_pilot_%j.log
#SBATCH --error=logs/score_pilot_%j.err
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
result_args=(--results-dir "${BENCH_RESULTS_DIR:-results}")
python -u experiment.py score --scope pilot --require-complete "${result_args[@]}"
python check-pilot.py "${result_args[@]}"
