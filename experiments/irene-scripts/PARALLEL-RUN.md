# Parallel full runs: Qwen + Voxtral

> Deployment history: this guide describes a particular earlier bundle. For the current repository workflow, start with [CLUSTER-RUN.md](../CLUSTER-RUN.md). Existing runs retain their frozen source and results.

Each GPU worker holds a complete copy of one model in GPU memory and processes a disjoint set of requests. This is inference data parallelism. It uses independent Slurm array tasks, with no gradient synchronization, tensor-parallel model splitting or new distributed-training dependencies.

**Recommended first configuration: two workers/model, four GPUs total.** Each worker still requests one 48 GB GPU, eight CPUs and 64 GB RAM. The scheduler can place workers on different nodes; they do not need a common node. Four workers/model requests up to eight GPUs total and should be used only when your account/resources support it.

## 1. Upload and extract

Upload `bench-parallel-run.zip` itself to `/nlp/scr/busra/bench/bench-parallel-run.zip`.

```bash
python -m zipfile -e /nlp/scr/busra/bench/bench-parallel-run.zip /nlp/scr/busra/bench
```

It creates `bench/parallel-runner/`, alongside the working pilot/full-run folders. It contains code and frozen metadata, with no audio, weights or credentials. It does not replace those other folders.

If you already submitted the one-worker full run, do not start a duplicate. The default output path is the same, and the launcher refuses to overwrite an existing campaign. Changing a running campaign's frozen worker count is deliberately blocked; existing jobs and completed responses are preserved.

## 2. Set up the existing environment on sc

```bash
cd /nlp/scr/busra/bench/parallel-runner
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
export HF_HUB_CACHE=/juice2/scr2/busra/.cache/huggingface/hub
```

If the HF token is not already exported in this shell:

```bash
read -r -s -p "Hugging Face token: " HF_TOKEN
echo
export HF_TOKEN
```

## 3. Submit four GPU workers

```bash
bash submit-unified-full.sh --workers-per-model 2 --time 06:00:00 qwen voxtral
```

This submits two array parents, each with tasks 0 and 1, and one CPU report job. Each task has one GPU; maximum simultaneous GPU use is four. The launcher validates the requests with Slurm before submitting either array. The requested six-hour time is capped by `jag-hi`'s maximum; a shorter QoS limit must also pass the scheduler preflight. There is a 15-minute best-effort margin for a clean budget stop.

The shared checkpoint cache is reused. Additional replicas consume GPU/host RAM and concurrent reads, not extra copies of the downloaded checkpoint files. Dataset audio remains streamed into bounded memory. Every worker may need to read the same Parquet row groups, so network traffic can increase.

The full benchmark remains **27,572 expanded trials / 19,250 unique requests per model**, including the separate historical diagnostic. More workers do not increase that total. Prompts, BF16 precision, pinned revisions, generation settings and the revised answer parser are unchanged.

## 4. Monitor the worker tasks

```bash
squeue -r -u "$USER"
tail -n 10 ../unified-results/stream-full-v4/logs/qwen_*_*.log
tail -n 10 ../unified-results/stream-full-v4/logs/voxtral_*_*.log
```

Log names use the array parent and task index. Each task prints its own progress/ETA every 100 new requests, and ends with `worker-readiness.json` reporting its assigned request count. Worker directories under `workers/000/`, `workers/001/`, etc. contain intermediate reports with unassigned trials marked missing. Use the merged global report for the benchmark results.

## 5. Global merge and scoring

The CPU job waits for every task in both arrays using `afterany` on the array-parent IDs. This also runs when a worker fails, so incomplete data is reported rather than leaving a permanently unsatisfied dependency.

Each exact request ID is assigned to exactly one worker by a stable SHA-256 rule. All repeated appearances of that request in the expanded benchmark stay with its owner. Workers have separate model locks, manifests and receipt directories. Their source/software/model/generation manifests must match before merging.

The merge validates ownership and request identities, rejects duplicate/wrong-worker receipts, and preserves the original responses. It uses hard links on the same filesystem, with an atomic-copy fallback. Final scoring expands the union of raw requests across all original cases; it never averages worker accuracies. This restores both option orders, all categories/views/tracks and the original fixed denominators.

Read:

```text
bench/unified-results/stream-full-v4/campaign-readiness.json
bench/unified-results/stream-full-v4/qwen/scores.json
bench/unified-results/stream-full-v4/voxtral/scores.json
```

`collection_complete: true` means all expected responses were collected. `valid_trials` and `response_validity` separately retain invalid/truncated answers under the frozen parser. Invalid answers are not retried or relabeled as missing; missing workers remain missing in the global denominators.

The original per-worker receipts, checksums and assignment metadata remain available. All execution code and pinned metadata are frozen in the run's `unified-runs/full-v4-...` directory. Keep `experiment2` unchanged until the campaign finishes.

## 6. Resume

After every old task and its CPU report have finished:

```bash
bash submit-unified-full.sh --resume qwen voxtral
```

The original worker count and frozen source are reused. Completed models and completed worker indices are skipped. A partial worker reuses its saved responses and generates only missing requests. The launcher refuses to resume while earlier tasks remain active or if uncertain/failed receipts need inspection. It never deletes those receipts.

Do not change `--workers-per-model` on resume. A different worker count belongs to a separate campaign; this avoids accidentally duplicating work or changing live assignments.

## Runtime

The one-worker estimate is roughly 6–9 hours/model. Two workers/model ideally halve request-processing time, so allow roughly **3–5 hours of active runtime** when all four GPU workers start together. Extra model-loading time, CPU processing, HF bandwidth and queueing can reduce the speedup. With four workers/model, ideal processing time is about a quarter of the one-worker run, but that scaling has not been measured on your cluster.

## Validation

77 offline tests pass. They include two independent operating-system worker processes; two/four-replica merges matching a single worker's complete predictions, scores and request IDs; exact-input cache deduplication; missing-worker denominators; changed-manifest and wrong-owner rejection; resume/array-index selection; scheduler preflight checks; and full real-metadata enumeration. Model inference is mocked in these tests. Actual multi-GPU performance must be measured on the cluster; the underlying Qwen/Voxtral inference paths were exercised by the completed pilot.

Slurm's array dependency behavior is documented at https://slurm.schedmd.com/job_array.html .
