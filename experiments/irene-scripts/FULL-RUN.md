# Full Qwen + Voxtral runs

> Deployment history: this guide describes a particular earlier bundle. For the current repository workflow, start with [CLUSTER-RUN.md](../CLUSTER-RUN.md). Existing runs retain their frozen source and results.

Use this package for new full runs. The existing unified inference engine already supports `--scope full`; the added launcher supplies full-run preparation, resources, frozen source, progress reporting and resume handling. Prompts, checkpoint revisions, BF16 settings and the `strict-letter-or-exact-option-echo-v1` scoring policy are unchanged from the corrected pilot.

The package extracts into `bench/full-runner/`, alongside your working `bench/unified/`. It does not replace the pilot folder, its results, the environment or any model weights. If you already submitted the earlier manual full-run commands, inspect those jobs first. This launcher refuses to overwrite their output directory.

## 1. Upload and extract

Upload `bench-full-run.zip` itself to `/nlp/scr/busra/bench/bench-full-run.zip`. On scdt or sc:

```bash
python -m zipfile -e /nlp/scr/busra/bench/bench-full-run.zip /nlp/scr/busra/bench
```

The launcher should be at `/nlp/scr/busra/bench/full-runner/submit-unified-full.sh`.

## 2. Activate the existing environment on sc

```bash
cd /nlp/scr/busra/bench/full-runner
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
export HF_HUB_CACHE=/juice2/scr2/busra/.cache/huggingface/hub
```

If the dataset token is not exported in this shell:

```bash
read -r -s -p "Hugging Face token: " HF_TOKEN
echo
export HF_TOKEN
```

## 3. Submit both models

```bash
bash submit-unified-full.sh qwen voxtral
```

The launcher automatically:

1. Reads the `jag-hi` maximum walltime and requests the smaller of 12 hours and that limit. `--time 09:00:00` can set a lower request when site/QoS policy calls for it. A partition limit shorter than one hour stops the launcher.
2. Copies the runner, helpers and frozen metadata into `bench/unified-runs/full-v4-...`, with SHA-256 hashes recorded in the output's `full-run.json`.
3. Checks dependencies using distribution metadata, prepares the full selection, and checks the existing cached checkpoint shards. It does not install packages, import model classes, stream the dataset during preparation, or download weights.
4. Validates both GPU requests and the CPU report request with `sbatch --test-only` before submitting any of them.
5. Submits two independent jobs: one 48 GB GPU, eight CPUs and 64 GB RAM per model. They can run concurrently when the scheduler has resources.
6. Submits the offline report job with `afterany`, so a model failure does not leave it permanently blocked.

The dataset remains pinned to `835d1459a698eccf884541d6bbba151296b0979c`. The full selection contains 4,466 interpretation recordings and a separate 388-recording historical diagnostic, with all three interpretation tracks and both answer orders: **27,572 expanded trials and 19,250 distinct requests per model**. Historical recordings overlap the release; they are not 388 additional source audio files.

Audio streams through HF ranges with no persistent dataset cache. Existing Qwen/Voxtral weights stay in the scratch HF cache and are loaded with `local_files_only=True`. Compute-node HF access was exercised by the completed baseline pilot.

## 4. Monitor

```bash
squeue -u "$USER"
tail -n 20 ../unified-results/stream-full-v4/logs/qwen_*.log
tail -n 20 ../unified-results/stream-full-v4/logs/voxtral_*.log
```

Progress and an approximate remaining time are printed every 100 new requests. The early estimate includes model-loading overhead and will change as the run proceeds. Job IDs are saved immediately after each submission in `../unified-results/stream-full-v4/full-run.json`, including partial submission failures.

Keep `experiment2` unchanged until both models finish. Inference uses its frozen source copy, so later source-folder edits cannot silently change or invalidate its receipts. Do not modify the frozen copy.

## 5. Completion versus answer validity

The offline check writes:

```text
bench/unified-results/stream-full-v4/campaign-readiness.json
bench/unified-results/stream-full-v4/qwen/collection.json
bench/unified-results/stream-full-v4/voxtral/collection.json
```

`collection_complete: true` means every expected trial has a saved model response. `valid_trials` and `response_validity` separately report whether the answers passed the frozen parser. Invalid or truncated model responses remain in the denominators, count as incorrect categorical answers, and are not automatically retried. Missing/started/execution/API errors make collection incomplete. The final report assesses both models even if one failed.

Accuracy reports and expanded predictions are under each model's `scores.json` and `expanded-predictions.json`. Request receipts remain in each model's `receipts/` directory. Continuous scores are unchanged.

## 6. Resume a time-budget stop

The inference process stops starting new requests 15 minutes before its allocation limit, finishes the active request and writes the partial report. This margin is best-effort; a hardware/network failure or a single unusually long request can still interrupt it. A clean budget stop exits with code 75 and retains all saved responses.

After the old inference and check jobs have finished, resume from `bench/full-runner`:

```bash
bash submit-unified-full.sh --resume qwen voxtral
```

Completed models are skipped. Only missing requests are generated again; finished responses, including invalid model outputs, are reused. Resumes use the original frozen code and selected model/cache configuration. The launcher refuses to resume while its earlier jobs remain queued/running, when frozen files changed, or when an uncertain/failed receipt needs inspection. It preserves those receipts for diagnosis.

If submission stopped during preflight, no GPU jobs were submitted; use `--resume` after resolving the reported issue because the frozen-run marker is already saved. For example:

```bash
bash submit-unified-full.sh --resume --time 08:00:00 qwen voxtral
```

## Runtime estimate

At two minutes for 100 distinct pilot requests, linear scaling gives 385 minutes (6 hours 25 minutes) per model. The recorded Slurm times, after subtracting checkpoint-loading progress times, suggest roughly 6.6 hours for Voxtral and 8.3 hours for Qwen if the remaining overhead scaled linearly. These are estimates, not measurements of the full workload. Allow approximately **6–9 hours per model**, with a 12-hour request when permitted. Parallel jobs take roughly the slower model's elapsed time when they start together, plus queueing and the final CPU report.

## Validation

67 offline regression tests pass, including the full prepare/run/report lifecycle with mocked inference, full real-metadata enumeration, runtime-budget stop and resume, frozen-source checks, duplicate-submission protection, uncertain-receipt preservation, scheduler preflight rejection and `afterany` dependencies. Python and Bash syntax checks pass. The packaged inference code's model/prompt/preprocessing/generation/parser paths are the same as the corrected pilot; the execution-budget and progress controls do not alter generated request contents.

Actual full-scale GPU inference has not been run here. There are no new performance claims or model downloads in this package.

## Optional data-parallel replicas

See `PARALLEL-RUN.md` and the separate `bench-parallel-run.zip`. `--workers-per-model 2` requests two independent one-GPU workers per model, with disjoint request ownership and global raw-receipt scoring. The default remains one worker for compatibility. The worker count is frozen on first submission and cannot change on resume. Already-running campaigns are not migrated automatically.
