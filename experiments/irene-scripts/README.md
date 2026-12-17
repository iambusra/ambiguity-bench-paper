# Unified benchmark runner

This is the canonical source for the current full-benchmark experiment.
Use [the step-by-step cluster guide](../CLUSTER-RUN.md) for environment, staging,
pilot, full submission, monitoring and export commands. The folder name retains
the original runner's location in repository history.

## Tasks and denominators

The main interpretation task covers question/statement, contrastive focus,
sarcasm and syntactic attachment in Contrast and Perception. Each recording
receives audio+reference, text-only and audio-only conditions in both answer
orders. The generic historical sarcasm task has its own labels and cohorts.

| Scope | Main recordings | Historical evaluations | Expanded trials/model | Unique requests/model |
|---|---:|---:|---:|---:|
| Pilot | 16 | 6 | 108 | 100 |
| Full | 4,466 | 388 | 27,572 | 19,250 |

The pilot uses fixed IDs and label coverage. Historical evaluations overlap
the release. Exact-input caching explains why multiple trials share a request.

## Current campaign models

| Key | Checkpoint |
|---|---|
| `qwen` | Qwen/Qwen2-Audio-7B-Instruct |
| `voxtral` | mistralai/Voxtral-Mini-3B-2507 |
| `qwen2.5-omni` | Qwen/Qwen2.5-Omni-7B |
| `phi4` | microsoft/Phi-4-multimodal-instruct |
| `gpt-realtime-2.1` | OpenAI hosted alias; native audio/text, textual answers |

Local checkpoint SHAs are pinned in `MODELS` and copied into every manifest.
The hosted model records its provider alias and exact adapter source hashes.
Other
registered adapters remain optional and require their own compatibility,
account-access and pilot checks. Their presence is not a benchmark result.

The tested cluster stack reuses `experiment2` with Torch 2.2.0 and Transformers
4.57.1. Phi-4 uses pinned official custom code with scoped compatibility handling,
`use_cache=False` and `num_logits_to_keep=1`; these settings are recorded in its
manifest. Omni uses the text-output Thinker with explicit EOS/pad IDs.

## Runtime files

| File | Purpose |
|---|---|
| `unified_bench.py` | Pinned data selection, prompts, adapters, request receipts and scoring |
| `hf_audio_stream.py` | Bounded HF HTTP-range audio reads and source-integrity checks |
| `answer_parsing.py` | Gold-independent strict-letter / exact-option-echo parsing |
| `check_dependencies.py` | Distribution metadata inspection and explicit constrained additions |
| `check_prepared.py` | Selection, preparation and local-checkpoint verification |
| `checkpoint_cache.py` | Offline storage plan; explicit one-model checkpoint downloads |
| `launch_full.py` | Source freeze, Slurm submission, qualification and resume |
| `run_full_worker.py` | Deterministic one-GPU request partition |
| `merge_full_workers.py` | Validate ownership and assemble global saved responses |
| `check_full_results.py` | Offline collection and validity reports |
| `rescore_saved.py` | Separate reports from existing immutable receipts |
| `verify_unified_archive.py` | Verify raw-receipt archives against their exact frozen source |
| `verify_unified_export.py` | Verify original exported predictions/scores without rewriting them |
| `realtime_adapter.py` | Native Realtime audio/text inputs, isolated contexts and text-only responses |
| `realtime_pilot.py` | Two-request compatibility gate, fixed all-condition pilot and offline check |
| `submit_realtime_pilot.py` | Freeze and submit the bounded CPU pilot and afterany checker |
| `export_realtime_pilot.py` | Export immutable receipts, usage, logs and frozen source without audio |
| `realtime_run.py` | Maintained Realtime interface: test, resume, progress, check and export |
| `realtime_reliability.py` | Transport evidence, bounded retries, immutable attempt journals and durable resume |
| `realtime_full.py` | Qualified full selection, manifest and unchanged offline scoring |

Local full campaigns use independent GPU replicas. Realtime uses CPU jobs;
see [the step-by-step Realtime guide](REALTIME-RUN.md). Exact-input aliases share one
owner, and global scoring expands the union of raw requests. Each campaign
retains its source hashes and worker assignment. Running source snapshots must
remain unchanged.

Preparation stores selection metadata only. Private release JSONL is staged
with an explicit metadata-only option; audio is streamed during inference.
Local weights use `local_files_only=True`. No setup command creates an
environment or silently replaces the installed frameworks.

## Parser versions and saved results

Protocol v4 originally used `strict-letter-or-exact-option-echo-v1`.
Policy v2 additionally accepts an exact historical echo such as `B. Genuine`,
matching that task's displayed period separator. Interpretation still uses a
colon. Text must uniquely match the named displayed option after whitespace and
Unicode-composition normalization. Mismatches, paraphrases, explanations and
unfinished outputs remain invalid.

The completed Phi-4 retry had 100 EOS-finished requests. Rechecking its seven
period-separated historical echoes yields 108/108 valid expanded trials without
new inference. Original results remain unchanged, and all models will receive
the same parser policy before comparison.

A valid parse does not mean a correct prediction. Collection completeness,
answer validity and predictive metrics are reported separately. Continuous
first-token A/B scores are preserved and are not calibrated probabilities.

## Verification

From the repository root:

```bash
python3 -m unittest discover -s irene-scripts -p 'test_*.py'
```

Tests mock model/provider calls. They cover data coverage, prompt/answer-order
mapping, parser rejection cases, source hashes, immutable receipts, streaming
bounds, deterministic partitions, global reconstruction and Slurm submission.
See [validation history](VALIDATION.md) for the distinction between offline tests
and actual cluster evidence.

The current [results record](../results/unified/README.md) tracks verified
exports. The older rollout-specific guides remain historical context rather
than the primary installation procedure.

All four local-model collections and the [Realtime full collection](../results/unified/gpt-realtime21-resumable/README.md)
are complete. Use `realtime_run.py` and [REALTIME-RUN.md](REALTIME-RUN.md) for
the successful resumable workflow. The initial full-run launcher and pilot
guide document the earlier rollout; they are not the recovery entry point.
The [GPT-Audio guide](OPENAI-PILOT.md) describes its separate audio-condition
configuration and retained text-only failure.
