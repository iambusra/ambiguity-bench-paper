#!/bin/bash
#SBATCH --job-name=ab-pilot-gpt-audio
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
mode="${1:-run}"
case "$mode" in
  run) options=(--max-new-calls 76 --progress-every 10) ;;
  check) options=(--offline) ;;
  *) echo 'Expected run or check' >&2; exit 2 ;;
esac
python -u unified_bench.py --mode "$mode" --scope pilot --models gpt-audio-1.5 \
  --tracks audio_reference audio_only \
  --out "${BENCH_UNIFIED_OUT:?}" --audio-source stream \
  "${options[@]}" --require-complete
