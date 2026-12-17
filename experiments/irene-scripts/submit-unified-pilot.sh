#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$#" -eq 0 ]]; then
 echo "Choose models explicitly, for example: bash submit-unified-pilot.sh qwen voxtral qwen2.5-omni phi4" >&2
 exit 1
fi
: "${HF_TOKEN:?Export HF_TOKEN for streaming the private HF dataset in model jobs}"
python check_dependencies.py --models "$@"
python check_prepared.py --models "$@" --out "${BENCH_UNIFIED_OUT:-../unified-results/stream-pilot-v4}"
mkdir -p logs
record="logs/unified-submission-$(date +%Y%m%d-%H%M%S)-$$.txt"
submit() {
 local id
 id=$(sbatch --parsable "$@")
 id=${id%%;*}
 [[ "$id" =~ ^[0-9]+$ ]] || { echo "Unrecognized submission result" >&2; return 1; }
 echo "$id $*" >> "$record"
 echo "$id"
}
dependencies=""
for model in "$@"; do
 case "$model" in
  qwen|voxtral|gemma|qwen2.5-omni|phi4) job=$(submit --job-name="ab-pilot-$model" unified-local.sbatch "$model") ;;
  qwen3-omni) job=$(submit --job-name=ab-pilot-qwen3 --gres=gpu:2 --mem=128G unified-local.sbatch "$model") ;;
  gpt-audio-1.5|gemini-*) job=$(submit --job-name="ab-pilot-$model" unified-hosted.sbatch "$model") ;;
  *) echo "Unknown model: $model" >&2; exit 1 ;;
 esac
 dependencies="${dependencies:+$dependencies:}$job"
done
submit --dependency="afterany:$dependencies" unified-score.sbatch "$@"
cat "$record"
echo "Pilot only; no full-campaign jobs submitted. Keep this submission record."
