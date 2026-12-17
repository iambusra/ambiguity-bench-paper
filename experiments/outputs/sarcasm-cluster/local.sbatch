#!/bin/bash
#SBATCH --job-name=sarcasm-local
#SBATCH --output=logs/local_%j.log
#SBATCH --error=logs/local_%j.err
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
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate ambiguity-sarcasm
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
nvidia-smi
python experiment.py local --model "${1:?Specify qwen or voxtral}" --scope "${2:-pilot}"
