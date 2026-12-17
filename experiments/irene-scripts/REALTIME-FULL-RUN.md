# GPT-Realtime-2.1 full run

Historical initial launcher. For the completed campaign's maintained
continuation, use [REALTIME-RUN.md](REALTIME-RUN.md) and `realtime_run.py`.
The initial frozen execution source remains in the raw result archive.

This launcher uses the passed v2 pilot's exact adapter, processor, prompts,
parser, software versions and generation settings. It freezes source and
metadata before submission. The two CPU workers own disjoint request hashes:
**19,250 distinct calls / 27,572 trial slots total**, including all four
categories, Contrast/Perception, three conditions, both answer orders and the
historical diagnostic. There is no additional pilot or automatic API retry.

The pilot-based estimate is about $47 before caching discounts; $65–70 is a
planning allowance, not a hard dollar cap. Generation remains text only, with
minimal reasoning and a 256-token limit. Two workers change throughput, not
the number of calls. The pilot suggests roughly five hours with two workers;
each receives an eight-hour allocation, stopping new calls 15 minutes early.

## 1. Extract the new folder on scdt

Upload `ambiguity-realtime-full-run.zip` to `/nlp/scr/busra/bench`:

```bash
cd /nlp/scr/busra/bench
unzip ambiguity-realtime-full-run.zip
```

It creates `realtime-full-run/`. The package contains code, pinned metadata,
and compact pilot qualification evidence. It contains no audio or model
weights. Existing pilot/full results and frozen snapshots remain unchanged.

## 2. Activate experiment2 on sc

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/realtime-full-run
```

Keep `HF_TOKEN` and `OPENAI_API_KEY` exported in this submission shell as for
the pilot. If either is unset, enter it silently:

```bash
if [ -z "${HF_TOKEN:-}" ]; then
  read -r -s -p "HF token: " HF_TOKEN
  echo
fi
export HF_TOKEN
if [ -z "${OPENAI_API_KEY:-}" ]; then
  read -r -s -p "OpenAI API key: " OPENAI_API_KEY
  echo
fi
export OPENAI_API_KEY
```

No environment creation, package installation, model imports or checkpoint
downloads are part of submission. Dependency metadata and the qualified pilot
software versions are checked before jobs are submitted.

## 3. Submit the full run

```bash
bash run-realtime-full.sh
```

Keep the printed inference-array and checker job IDs. The launcher validates
both Slurm specifications before submission, then submits a two-task CPU array
and an `afterany` offline collection/scoring job. Each worker requests two CPUs
and 8 GB RAM. Selected audio streams from HF into bounded memory during inference.

New output:
`/nlp/scr/busra/bench/unified-results/gpt-realtime21-full-v1`.

Preparation makes no API calls. Paid requests start in the scheduled array.
Every model-visible request belongs to one worker, including aliases shared
by several trial slots. Each completed/invalid response is retained unchanged.
The frozen directory and all jobs are recorded in `full-run.json`.

## 4. Check progress without touching the experiment

From the `realtime-full-run` folder:

```bash
squeue -u "$USER"
python realtime_full.py progress --out ../unified-results/gpt-realtime21-full-v1
```

This reads filenames and small control files only. It reports each worker's
percentage, overall percentage and approximate ETA, with at most one in-flight
receipt per worker included in the count. Inference logs print every 100 new
requests under the output's `logs/` directory.

## 5. Inspect the completed offline check

```bash
cat ../unified-results/gpt-realtime21-full-v1/campaign-readiness.json
cat ../unified-results/gpt-realtime21-full-v1/usage-summary.json
```

Collection is complete when `collection_complete` is true and the expected
distinct count is 19,250. The validity report covers 27,572 trial slots.
Invalid output is retained in scoring; it does not trigger selective retries.
The usage summary includes reasoning tokens and applies no caching discounts.

## 6. Resume only a cleanly interrupted collection

After **all campaign jobs have finished**, run:

```bash
bash run-realtime-full.sh --resume
```

This preserves the original source snapshot, manifests and worker count. It
submits only workers with missing requests and reuses their saved responses.
Queued/running jobs block duplicate submission. Any failed, started or uncertain
receipt blocks resume for review; the launcher never silently repeats it.
An ambiguous Slurm submission also blocks another launch until its IDs are
reconciled. A preempted job is not automatically restarted by this code.

## 7. Export on scdt after the checker finishes

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/realtime-full-run
python -u export_realtime_full.py
```

Download **`realtime-full-results.zip`**. The exporter reports progress and
includes raw receipts once, expanded predictions, scores, worker records,
usage, logs and frozen source. It verifies duplicate receipt bytes and retains
their original paths in an index. No audio is included or experiment data
modified. An existing export is never overwritten; use `--output` with a new
filename for a later export after resume.

Code and results are kept local until the experiment has been reviewed.
