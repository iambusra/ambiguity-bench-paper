#!/bin/bash
#SBATCH --job-name=sarcasm-oruk
#SBATCH --output=logs/oruk_%j.log
#SBATCH --error=logs/oruk_%j.err
#SBATCH --partition=jag-hi
#SBATCH --account=nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate ambiguity-sarcasm
: "${ORUK_API_KEY:?Set ORUK_API_KEY before submission}"
# Sequential runs share one locked $50 reservation ledger.
python experiment.py oruk --model resonance1 --scope pilot
python experiment.py oruk --model resonance2 --scope pilot
