#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${HF_TOKEN:?Export HF_TOKEN in this shell first}"
: "${ORUK_API_KEY:?Export ORUK_API_KEY in this shell first}"
result_args=(--results-dir "${BENCH_RESULTS_DIR:-results}")
python check-pilot.py --inputs-only "${result_args[@]}"
mkdir -p logs
record="logs/pilot-submission-$(date +%Y%m%d-%H%M%S)-$$.txt"
submit() {
 local job_id
 job_id=$(sbatch --parsable "$@")
 job_id=${job_id%%;*}
 [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "Unrecognized submission result" >&2; return 1; }
 echo "$job_id $*" >> "$record"
 echo "$job_id"
}
qpilot=$(submit --job-name=sarcasm-pilot-qwen local-v2.sbatch qwen pilot)
vpilot=$(submit --job-name=sarcasm-pilot-voxtral local-v2.sbatch voxtral pilot)
opilot=$(submit oruk-pilot.sbatch)
submit --dependency="afterok:${qpilot}:${vpilot}:${opilot}" score-pilot.sbatch
cat "$record"
echo "Submission record: $record"
echo "Pilot only: 16 recordings, four models. Inspect the pilot before submitting core jobs."
