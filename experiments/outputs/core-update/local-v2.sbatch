#!/bin/bash
#SBATCH --job-name=sarcasm-v2
#SBATCH --output=logs/v2_%j.log
#SBATCH --error=logs/v2_%j.err
#SBATCH --partition=jag-hi
#SBATCH --account=nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=48G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
result_args=(--results-dir "${BENCH_RESULTS_DIR:-results}")
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
python check_experiment2.py --gpu
python -u experiment.py local --model "${1:?qwen or voxtral}" --scope "${2:-pilot}" "${result_args[@]}"
