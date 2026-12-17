# Companion repository adaptation

This document describes the source archive's original organization. In this
companion, corpus metadata and raw responses are external inputs, not bundled
files. Start with [README.md](README.md) for current commands. Historical claims
about files being present refer to the original repository; source snapshots and
aggregate scores alone are preserved here. Source origins and adaptation hashes
are recorded in SOURCE_SNAPSHOT.json.

# Reproduction and provenance

## Current unified campaigns

The unified protocol `ambiguity-unified-stream-v4` evaluates the pinned release
at `835d1459a698eccf884541d6bbba151296b0979c`: 4,466 main recordings and a
separate historical diagnostic, totaling 27,572 expanded trials and 19,250
distinct requests/model. The balanced pilot has 108 trials / 100 requests.
These experiments are separate from the historical sarcasm archive below.

Each campaign records the selection, request identities, checkpoint revisions,
generation settings, software versions and source hashes. Full execution freezes
the source and metadata, partitions requests deterministically among GPU
workers, and reconstructs global predictions from the union of their receipts.
The final CPU check distinguishes complete collection from answer validity.

The working `experiment2` environment includes Torch 2.2.0 and Transformers
4.57.1. Actual manifests remain the authority for each run's full software
record. Environment creation or automatic framework replacement is not part of
the current workflow. Runtime weights are loaded from the existing local cache;
selected audio is streamed and verified against the pinned source hashes.

Parsing policy v1 accepted bare letters and exact colon-separated option echoes.
Policy `strict-letter-or-exact-option-echo-v2` additionally accepts exact
period-separated echoes for the historical sarcasm task, matching its displayed
options. The Phi-4 retry produced seven such historical responses; offline
rechecking recovers them, giving 108/108 valid pilot trials across 100 normally
finished requests. This is a post-hoc parsing correction, not new inference or
an accuracy result. Strict-format scores and original receipts are preserved.
All models will receive the same policy before cross-model aggregation.

See [the unified results record](results/unified/README.md) for the campaign
status and archive policy. Large raw response archives will be kept as private
GitHub release assets with SHA-256 checksums; compact validated summaries,
manifests and reproduction commands belong in Git. Frozen campaign source must
be retained alongside the corresponding results rather than reconstructed from
a later working runner. Live deployment copies and temporary imports are not
authoritative repository sources.

The [Omni full-run record](results/unified/qwen25-omni-full-v4/README.md) now
includes a completed archive audit and its 17 hash-matched frozen source files.
`verify_unified_archive.py` verifies raw receipt checksums, worker ownership,
trial identities and original score reproduction directly from the ZIP. It
also saves a separate common-policy report; policy v2 changes zero Omni
predictions. Two non-exact option echoes remain invalid in fixed denominators.

The [original Qwen/Voxtral full export](results/unified/qwen-voxtral-full-v4/README.md)
is also preserved. All 16 frozen source files match the campaign inventory;
exported coverage, request identities and original scores were verified.
This ZIP does not include raw receipts, so the export verification explicitly
does not claim independent raw-answer parsing or a policy-v2 rescore. Compact
original JSON members were copied byte-for-byte and are indexed by their
original member checksums. Original ZIPs remain unmodified private release assets.

The [Phi-4 full archive](results/unified/phi4-full-v4/README.md) is now also
verified: all 19,250 receipts and 27,572 expanded trials match the exact
17-file frozen source snapshot. Its original scores reproduce, with 27,237
valid and 335 invalid expanded trials retained unchanged. The 307 distinct
invalid requests include 98 length-limited generations and 209 finished
out-of-format answers. Original parser policy is already v2; verification
changes zero predictions. Original compact result members match the raw ZIP
byte-for-byte. A new release preserves this archive without modifying earlier
release assets or tags.

## Completed Realtime collection

The [Realtime record](results/unified/gpt-realtime21-resumable/README.md)
preserves the completed 19,250-request / 27,572-trial archive and its exact
30-file source snapshot. All recorded session settings, native input routing,
request identities, receipt hashes and worker ownership verify offline;
original scores reproduce. Original compact members are retained byte-for-byte.
The source alias is `gpt-realtime-2.1`; no immutable provider checkpoint revision
is reported. The original failed attempts and their uncertain usage remain in
the private raw archive. The successful continuation adds 3,380 distinct
answers, with 3,380 recorded start/response journal pairs and no non-ok new
attempts. This does not turn uncertain earlier attempts into known-zero charges.

Use the reproduction command in the result record. The bounded test and full
continuation share one maintained runner; their pinned generation settings,
prompts, input preprocessing and answer parser match the qualified pilot.

## November 14 operational fixes

The November 10 archive is preserved in Git at `eee153bb6ab54892db0f00853448db9937cb4978`. Subsequent changes to the canonical core runner, its tests, and job scripts fix interruption recovery, billing/revision checks, and scoring validation. New helpers stage an execution directory and add missing packages to `experiment2` while preserving installed versions. See [CLUSTER-RUN.md](CLUSTER-RUN.md). Prompts, labels, core membership, and mathematical scoring rules are unchanged. The updated scorer still reproduces the historical core summary exactly.

The original source inventory remains a record of the initial archive. Claims below about byte-for-byte preservation of runner/scripts describe that original archive, rather than their subsequently updated working versions. Saved response files and frozen reference metadata remain unchanged and continue to match the inventory.

## Source and preservation

Source project: historical model-testing workspace (machine-specific location omitted).

`provenance/source-files.json` records the SHA-256 and size of every copied source artifact. Raw result JSON files, the experiment runners, reference metadata, and cluster scripts are preserved byte-for-byte. Only two analysis helpers were adjusted for portability:

1. `work/build_analysis.py` now reads `outputs/sarcasm-cluster/data/analysis-text.json` instead of a local private manifest. This lookup contains only the 168 opaque core recording IDs and sentence strings already present in the saved pair-error table. It is used for analysis display, not inference or reference-label construction.
2. `work/render_charts.cjs` imports the npm `sharp` package rather than a local runtime path. Its completion message now says six figures.

Original versions of both helpers are in `provenance/original-scripts/`. Historical `work/export.py` and `work/patch_core.py` are included to document construction, but depend on the original local source workspace. They are not required for offline scoring or report regeneration. `work/export.py` also predates later manifest hardening; use the frozen bundled metadata rather than rerunning it as a reconstruction shortcut.

The incomplete `work/core-results/` download, duplicate ZIP packages, `.DS_Store`, bytecode, and empty runtime lock files were omitted. No audio was copied or changed. No model inference was performed to create this repository.

## Frozen data

The base package's `data/provenance.json` specifies the private Hugging Face dataset, audio revision, manifest revision/path, and expected manifest hash. `inputs.json` contains opaque IDs and source audio hashes. `gold.json` contains the fixed reference labels and grouping IDs. `pilot.json` fixes pilot membership; the update's `data/core.json` fixes the 168-recording core.

Inference uses inputs and selected IDs without reading `gold.json`. Reference labels are used by scoring. The complete pool includes 388 recordings, but only the 168 primary recordings received the complete core comparison.

## Authoritative results

The complete downloaded result snapshot is `work/core-results-complete/`:

- `resonance1/` and `resonance2/`: 176 responses per model, comprising the 168 primary recordings plus eight secondary pilot recordings. Core scoring selects primary IDs explicitly.
- `v2/qwen/` and `v2/voxtral/`: updated normalized A/B probabilities, generated answers, feature shapes, checkpoint revisions, and per-scope run metadata. Only responses selected by core membership and the v2 protocol contribute to the main comparison.
- `qwen/`, `qwen-invalid-20261015-213758/`, and `voxtral/`: original pilot generations and invalid attempts retained for audit. Do not pool them with v2 results.
- `summary-v2-core.json`: the recorded complete core summary.
- Ledgers and historical pricing snapshots: preserved to document API use and cache reuse, not as current prices or credentials.

`work/cluster-pilot-results/` is the separate original pilot snapshot used by tests and the audit to confirm that existing API responses were reused.

## Offline verification

`scripts/verify_saved_results.py` checks raw-result hashes against the original inventory, verifies core membership, and uses the final saved scorer to recompute the complete core summary in a temporary directory. It compares that summary with the stored JSON and blocks network connections during the operation.

The existing `test_v2.py` includes mocked API-cache replay. It does not submit live requests. `work/audit_core.py` checks saved response parsing, audio hashes, feature shapes, answer mapping, probability calculations, and model versions, and recomputes paired bootstrap comparisons.

## Limits on exact reruns

The final core scripts use the existing `experiment2` environment. The saved Qwen/Voxtral run metadata records PyTorch 2.2.0 and Transformers 4.57.1. The original pilot `setup.sh` specifies different versions. A complete resolved environment file, original `data/model-lock.json`, prepared-audio metadata, and scheduler logs were not present in the local package copied into this repository.

Checkpoint revisions are still recorded in saved v2 responses and run metadata. Recover the original cluster lock/environment files before claiming an exact environment reconstruction. Without a model lock, the saved preparation code resolves a current checkpoint revision, which would be a new run configuration. Resonance 2 response revisions are preserved; Resonance 1 does not expose an equivalent pinned revision in these responses.

Preparing or submitting fresh runs is separate from reproducing the saved analysis. The historical scripts include downloads, cluster jobs, and paid API calls. They require suitable hardware, private data access, environment setup, and current provider access. The stored client-side reservation ledger is not an account-wide billing cap.
# Current perceived-reading analysis

Current result tables use the `perceived` analysis partition: 729 Contrast pairs,
1,458 Contrast recordings and 3,008 Perception recordings. The original 4,466
recordings and all gold labels are unchanged. This is a post-hoc membership
change, recorded separately from the original inference dataset revision and
request manifests. Do not rerun inference against edited metadata in an old
output directory: changing its manifest or digest would change cache keys.

Use the behavior-only command in the root README to verify the original saved
scores, derive membership, and rescore the five main-task campaigns without
network calls, audio reads or model loads. The generated partition audit records
every promoted ID and checks that non-view metadata are unchanged. Published
summary tables, diagnostic reports and figures are under
`results/derived/perceived-contrast-v1/`; their manifests record source archives,
metadata, analysis code and generated-file hashes. Historical acoustic analyses
continue to use the `historical` partition unless explicitly requalified.

For the main interpretation task, parser v1 and v2 recognize exactly the same
response language. `irene-scripts/PARSER-EQUIVALENCE.md` supplies the specialized
source comparison and tests. Qwen2-Audio and Voxtral remain exported-prediction
audits, without raw-receipt reparsing claims; equivalence for this task permits
their main predictions to be compared without changing the preserved answers.
