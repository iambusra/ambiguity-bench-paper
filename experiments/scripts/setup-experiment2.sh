#!/bin/bash
set -euo pipefail
source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"
conda activate experiment2
python "$(dirname "$0")/check_experiment2.py" "$@"
