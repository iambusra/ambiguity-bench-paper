# Experiments and paper results

This directory contains the maintained inference, parsing, scoring, saved-run
analysis, and aggregate results from the Ambiguity-Bench model experiments.
It also preserves historical execution sources for provenance. The dataset,
full transcripts/annotations, raw response archives, weights, and caches are
external inputs. This checkout does not run inference or fetch those inputs
as part of setup or tests.

Use Python 3.11 or later. All commands below run from this directory:

```bash
python -m unittest discover -s irene-scripts -p 'test_*.py'
python -m unittest discover -s analysis_tools/error_analysis -p 'test_*.py'
python irene-scripts/unified_bench.py --help
python scripts/stage_unified.py --help
python analysis_tools/error_analysis/run_analysis.py --help
```

Unit tests use synthetic records and mocked providers. Corpus integration and
historical raw-receipt checks are explicitly skipped when their external
fixtures are absent. A passing mocked test is not a live-model qualification.

## External references

Set `AMBIGUITY_DATA_ROOT`, or pass `--data-root` to the main runner, staging
helper, or saved-run analysis. Its compact layout is:

```text
external-reference-root/
  release-metadata/contrast/metadata.jsonl
  release-metadata/perception/metadata.jsonl
  legacy/inputs.json
  legacy/gold.json
  legacy/pilot.json
  legacy/core.json
```

These are frozen historical reference files, with the original source hashes
enforced. They are not included here. The [public v1.0.0 metadata](https://huggingface.co/datasets/oruk/ambiguity-bench-v1)
uses the newer paper partition and different file hashes. There is no automatic dataset fallback to the original
private GitHub repository. See [EXTERNAL_INPUTS.md](EXTERNAL_INPUTS.md).

## Reproduce the current paper's results

The current analysis has **729 Contrast pairs / 1,458 recordings** and
**3,008 Perception recordings**, from the same 4,466 original recordings.
The four original export archives are external inputs:

```text
archive-root/qwen-voxtral-full-results.zip
archive-root/qwen25-omni-full-results.zip
archive-root/phi4-full-results.zip
archive-root/realtime-complete/realtime-complete-results.zip
```

```bash
python analysis_tools/error_analysis/run_analysis.py \
  --repository . --data-root /path/to/external-reference-root \
  --archive-root /path/to/archive-root \
  --scope behavior --partition perceived --workspace /path/to/new-analysis

python analysis_tools/error_analysis/publish_results.py \
  --workspace /path/to/new-analysis --out /path/to/new-report
```

Behavioral analysis uses only the standard library. Install
`requirements-analysis.txt` to render its figures, or pass `--no-figures` to
the report exporter. Original scores are verified under their historical
membership before analysis derives the 729-pair partition. No predictions,
gold labels, or request identities change. The saved aggregate paper results
are under `results/derived/perceived-contrast-v1/`.

The optional acoustic scopes require existing feature/word-profile caches
and additional dependencies. They retain their historical partition and are
described in `analysis_tools/error_analysis/README.md`.

## Run a new campaign

The maintained runner retains the exact November campaign protocol, including
the separate historical sarcasm diagnostic and pinned data/model revisions.
It does not silently change that protocol to the later analysis partition.
The paper's main task has 26,796 expanded decisions per model; the historical
diagnostic adds 776 decisions, giving 27,572 total and 19,250 distinct requests.

```bash
python scripts/stage_unified.py /path/to/execution \
  --data-root /path/to/external-reference-root

python irene-scripts/unified_bench.py --mode plan --scope full \
  --models qwen --data-root /path/to/external-reference-root \
  --out /path/to/new-results
```

Plan/preparation require reference data but do not initialize model adapters.
Inference and checkpoint downloads are separate, explicit operations. Audio is
streamed from the pinned HF revision during requested inference. Provide
`HF_TOKEN` for gated input access and `OPENAI_API_KEY` for requested Realtime
inference; keep credentials in the environment. No credential values belong
in this repository.

`requirements-inference.txt` lists optional model dependencies. The original
local campaigns used Torch 2.2.0 / Transformers 4.57.1; consult each retained
manifest for the actual environment and install the platform-appropriate
Torch/CUDA build separately. Helpers do not automatically replace frameworks.

Slurm scripts inherit `SBATCH_PARTITION` and `SBATCH_ACCOUNT`. Set
`BENCH_CONDA_SH` to your conda initialization script and `HF_HUB_CACHE` to an
appropriate existing scratch cache. Archived source snapshots retain original
cluster settings as historical evidence and are not the default launch path.

The external-input adaptation changes the maintained source hash. Preserved
pilot evidence certifies the archived source, not this adapted source. Full
launchers deliberately retain their source-qualification checks: qualify a
new pilot before a new full campaign rather than bypassing those checks.

## Provenance and historical code

`SOURCE_SNAPSHOT.json` maps copied files to their origin commit and original
and adapted hashes. `provenance/unified-runs/` contains archived execution
sources; they are for inspecting/reproducing the original campaigns with
external inputs. Their original private-data fetch logic is historical and
must not be used as this checkout's dataset setup workflow.

`outputs/`, `work/`, and the additional root `tests/` preserve earlier sarcasm
experiments and their helpers. Their raw records are external, and their
results are separate from the five-model paper comparison. Start with the
maintained commands above. No license has been inferred from the older
repository; see the companion repository's licensing notice.

## Compact model predictions

`results/compact-predictions/` contains all 133,980 main-task prediction slots
in five CSVs. Fields are recording ID, model, condition, option order, parsed
prediction, and status. Gold labels, option paraphrases, transcripts, requested
readings, raw responses, and recruitment metadata are omitted. All four source
archives were checked against the preserved release-catalog SHA-256 values;
per-member and output hashes are recorded in `manifest.json`.

The export can be repeated from unchanged external archives:

```bash
python scripts/export_compact_predictions.py \
  --archive-root /path/to/archive-root --out /path/to/new-predictions
```

These CSVs make the model decisions available without private raw archives.
External HF gold/reference metadata are still required to recompute scores.
The existing `run_analysis.py` workflow consumes the original ZIP exports, not
these CSVs; it retains the stronger original-score and receipt/export checks.
No claim is made that this wrapper already accepts compact CSV input.
