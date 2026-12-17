#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ORUK_API_KEY:?Export ORUK_API_KEY in this shell first}"
mkdir -p logs
record="logs/core-submission-$(date +%Y%m%d-%H%M%S).txt"
submit() {
 local job_id
 job_id=$(sbatch --parsable "$@")
 job_id=${job_id%%;*}
 [[ "$job_id" =~ ^[0-9]+$ ]] || { echo "Unrecognized submission result" >&2; return 1; }
 echo "$job_id $*" >> "$record"
 echo "$job_id"
}
qcheck=$(submit local-v2.sbatch qwen pilot)
vcheck=$(submit local-v2.sbatch voxtral pilot)
qcore=$(submit --dependency="afterok:${qcheck}" local-v2.sbatch qwen core)
vcore=$(submit --dependency="afterok:${vcheck}" local-v2.sbatch voxtral core)
ocore=$(submit oruk-core.sbatch)
submit --dependency="afterok:${qcore}:${vcore}:${ocore}" score-core.sbatch
cat "$record"
echo "Submission record: $record"
