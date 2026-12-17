# Cluster workflow

For the completed GPT-Realtime-2.1 campaign, use the dedicated
[Realtime test/resume/progress/export guide](irene-scripts/REALTIME-RUN.md).
The steps below concern local GPU models.

Use the existing Conda environment `experiment2`. The current workflow streams
selected audio from the pinned Hugging Face release and reuses local model
weights. Planning and dependency checks do not load model classes.

These steps create a **new campaign** from a repository checkout. Existing
campaigns continue using their frozen source. To export the current Omni or
Phi-4 runs, use the final section.

## 1. Open the repository on the data-transfer node

Use your existing checkout. For a first checkout only:

```bash
cd /nlp/scr/busra
git clone https://github.com/iambusra/ambiguity-bench-model-experiments.git
cd ambiguity-bench-model-experiments
```

## 2. Activate experiment2 and the scratch model cache

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
export HF_HUB_CACHE=/juice2/scr2/busra/.cache/huggingface/hub
export HF_HOME=/juice2/scr2/busra/.cache/huggingface
```

The private dataset requires an authorized HF login or `HF_TOKEN`. If the token
is not already exported, enter it without adding its value to shell history:

```bash
read -r -s -p "Hugging Face token: " HF_TOKEN
echo
export HF_TOKEN
```

## 3. Stage one execution folder

From the repository root:

```bash
python scripts/stage_unified.py /nlp/scr/busra/bench/repo-runner --fetch-metadata
cd /nlp/scr/busra/bench/repo-runner
```

The explicit metadata flag retrieves only the two pinned JSONL reference files
if they are not bundled locally. It verifies their SHA-256 hashes. No audio,
Parquet shards or checkpoint weights are requested. Reference metadata is kept
outside Git; the historical reference JSON is copied from the repository.

To reuse an existing verified metadata folder without network access, replace
`--fetch-metadata` with `--metadata-dir` followed by that folder's path.
The staging helper refuses to overwrite different existing source files unless
an explicit update is requested. Use a new execution folder for a new source
version.

## 4. Inspect dependencies and existing weights

The baseline example uses Qwen2-Audio and Voxtral:

```bash
python check_dependencies.py --models qwen voxtral
```

This inspects distribution metadata only. It does not install or replace
packages. Resolve a reported missing dependency before submission.

The next-model storage planner is also read-only:

```bash
python checkpoint_cache.py --models phi4 qwen2.5-omni
```

That command reports cached files, additional bytes required and free space.
Checkpoint downloads are a separate explicit operation. The current four-model
campaign already has its weights cached.

## 5. Prepare and check the pilot inputs

```bash
python -u unified_bench.py --mode prepare --scope pilot \
  --models qwen voxtral --out ../unified-results/new-pilot-v4

python check_prepared.py --models qwen voxtral \
  --out ../unified-results/new-pilot-v4

python -u unified_bench.py --mode probe --scope pilot \
  --models qwen voxtral --out ../unified-results/new-pilot-v4
```

Preparation saves selection metadata. The cached-checkpoint check accesses local
files only. The separate probe reads the selected audio through HTTP ranges,
checks its source hashes and discards it.

Expected pilot coverage is 16 main recordings across all four categories,
Contrast/Perception, three conditions and both answer orders, plus six historical
sarcasm clips: **108 expanded trials / 100 distinct requests per model**.

The private release is pinned to
`835d1459a698eccf884541d6bbba151296b0979c`. Parquet row groups can contain
neighboring recordings; one bounded audio group is retained in RAM. No
persistent audio corpus is written.

## 6. Submit a new pilot from sc

On sc, activate the same environment, export the same scratch cache and HF token,
and enter the staged execution folder:

```bash
cd /nlp/scr/busra/bench/repo-runner
bash submit-unified-pilot.sh qwen voxtral
```

Keep the printed job IDs. The scripts submit one GPU pilot per selected model
and an `afterany` CPU check. Compute nodes need HF network access while
inference runs. Weights are loaded with `local_files_only=True`.

After the GPU and CPU jobs end:

```bash
python -u unified_bench.py --mode check --scope pilot \
  --models qwen voxtral --out ../unified-results/new-pilot-v4 --offline
```

Inspect missing, failed or invalid trials before expanding. Pilot readiness is
an execution/format check; it does not impose an accuracy threshold.

## 7. Submit a new full campaign after qualification

```bash
bash submit-unified-full.sh --workers-per-model 2 \
  --out ../unified-results/new-full-v4 qwen voxtral
```

This prepares the full selection, verifies cached checkpoints, freezes source
and metadata, validates Slurm requests, and submits two one-GPU workers per
model plus a CPU collection/scoring job. Each worker requests one 48 GB GPU,
eight CPUs and 64 GB RAM. Walltime is capped to the partition limit.

Full scope is **27,572 expanded trials / 19,250 distinct requests per model**.
Exact-input aliases share one request. Stable request-ID hashes assign requests
to workers; scoring reconstructs the global union rather than averaging worker
scores.

Omni and Phi-4 full launches additionally require recorded pilot qualification
matching the source. Use their qualified run bundles for the source versions
already tested. A changed inference source must be qualified before a new full
campaign. The historical scripts and rollout-specific bundles are documented
separately from the current canonical workflow.

## 8. Monitor and inspect completion

```bash
squeue -u "$USER"
tail -n 10 ../unified-results/new-full-v4/logs/qwen_*.log
tail -n 10 ../unified-results/new-full-v4/logs/voxtral_*.log
```

Workers log request counts and estimated remaining time every 100 new requests.
Reading logs does not affect inference. The CPU check waits for the GPU array
parents to end.

After the CPU check finishes:

```bash
cat ../unified-results/new-full-v4/campaign-readiness.json
```

`collection_complete: true` means the responses are collected. Answer validity
and predictive accuracy are separate. Invalid responses remain saved and in
the fixed trial denominators.

If collection is partial, inspect its logs first. After all campaign jobs end,
resume the same output and frozen worker count:

```bash
bash submit-unified-full.sh --resume \
  --out ../unified-results/new-full-v4 qwen voxtral
```

## 9. Rescore saved responses under the common parser policy

After collection ends:

```bash
python rescore_saved.py \
  --input ../unified-results/new-full-v4 \
  --out ../unified-results/new-full-v4-parser-v2 \
  --models qwen voxtral
```

This is offline: no model imports, inference, audio reads or downloads. It
validates original request identities and preserves original bytes. Revised
results and strict-format comparison scores go to the separate output folder.
Genuinely invalid responses remain invalid.

## 10. Export the currently deployed runs

Once each run's final check has finished, use its existing execution folder
on the **data-transfer node (scdt)**. Exporting thousands of small receipt files
can be slow on the submission node; the exporter reports its final archive path
when complete. An interrupted export leaves the experiment outputs unchanged.

Omni:

```bash
cd /nlp/scr/busra/bench/omni-full-run
python export_omni_full.py
```

This creates `qwen25-omni-full-results.zip`.

Phi-4:

```bash
cd /nlp/scr/busra/bench/phi4-full-run
python export_phi4_full.py
```

This creates `phi4-full-results.zip`. Download these archives for verification
and later error analysis. The exporters include saved responses, metadata and
logs; they do not copy audio or model weights. See
[the results record](results/unified/README.md) for repository publication.

## 11. Run the OpenAI pilot with all input conditions

Use [REALTIME-PILOT.md](irene-scripts/REALTIME-PILOT.md) for the separate
GPT-Realtime-2.1 execution folder. It reuses `experiment2` and HF streaming,
requests no GPUs or checkpoint downloads, and supports text-only, audio+reference
and audio-only inputs with text answers. It first validates two requests, then
reuses them in the 108-trial / 100-request pilot. No full OpenAI run is submitted.
