#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python -u launch_full.py "$@"
