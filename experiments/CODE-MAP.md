# Repository map

## Current workflow

- `CLUSTER-RUN.md`: the current step-by-step procedure, including metadata-only
  preparation, cached weights, streamed audio, Slurm submission and export.
- `irene-scripts/`: the maintained unified runner, supporting helpers and tests.
  Its location preserves the original contributor's source path.
- `irene-scripts/REALTIME-PILOT.md`: the all-condition GPT-Realtime-2.1 CPU pilot.
  `realtime_adapter.py` handles isolated WebSocket requests; `realtime_pilot.py`
  reuses the qualified core's inputs, parser, durable receipts and scoring.
- `irene-scripts/REALTIME-RUN.md`: the successful full Realtime continuation.
  `realtime_run.py` is the maintained interface; `realtime_reliability.py`
  retains transport evidence, immutable attempts and durable retry budgets.
- `scripts/stage_unified.py`: creates a separate cluster execution directory.
  `--fetch-metadata` permits only the two pinned reference JSONL files.
- `results/unified/`: indexes completed exports, original compact result files
  and separately identified verification reports.
- `provenance/unified-runs/`: exact, hash-matched source snapshots for completed
  runs. These are historical execution sources, not editable deployment copies.

The active engine is kept compatible with its qualified source and checkpoint
revisions. Full-run launchers freeze code before submission. Repository cleanup
does not edit cluster execution directories or any running Phi-4 process.

## Result preservation

Original uploaded ZIPs are private release assets. Compact original JSON members
are copied without reserialization. Verification reports describe their scope:
Omni includes raw receipts; the original Qwen/Voxtral export includes expanded
predictions and score reports but omits raw receipt files.

No original data, predictions, scores, reference labels or historical results
are removed or rewritten. Existing separately named parser-policy comparisons
are retained; their presence does not replace any original result.

## Historical material

- `outputs/sarcasm-cluster/`, `outputs/core-update/` and
  `work/core-results-complete/`: the original sarcasm experiments and saved data.
- `work/cluster-pilot-results/`: original pilot responses used for cache tests.
- `work/audit_core.py`, `work/build_analysis.py`, `work/build_report.py`:
  historical analysis and audit tools.
- The rollout-specific guides in `irene-scripts/` retain the exact procedures
  associated with earlier deployment packages. Start with `CLUSTER-RUN.md` for
  the current workflow.

Temporary imports, generated deployment folders and ZIP staging copies remain
outside the Git file listing. They are retained locally rather than deleted.
