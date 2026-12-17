# Unified full-run results

**Current analysis:** use the [revised perceived-reading results](../derived/perceived-contrast-v1/README.md)
for the 729-pair Contrast partition. This page and the campaign subdirectories
preserve the original November collection and score records (603 pairs).

This record covers the completed unified campaigns. The original sarcasm-only
archive remains under its existing paths and is not pooled with these results.

## Collection status

Status reflects verified exports available as of November 19, 2026 (Pacific).

| Model key | Checkpoint | Current evidence |
|---|---|---|
| `qwen` | Qwen/Qwen2-Audio-7B-Instruct | [Original full export verified](qwen-voxtral-full-v4/README.md): 19,250 requests, 27,572 trials; original scores and data preserved |
| `voxtral` | mistralai/Voxtral-Mini-3B-2507 | [Original full export verified](qwen-voxtral-full-v4/README.md): 19,250 requests, 27,572 trials; original scores and data preserved |
| `qwen2.5-omni` | Qwen/Qwen2.5-Omni-7B | [Full archive verified](qwen25-omni-full-v4/README.md): 19,250 requests, 27,572 trials; 27,570 valid and two invalid option echoes |
| `phi4` | microsoft/Phi-4-multimodal-instruct | [Full raw archive verified](phi4-full-v4/README.md): 19,250 requests, 27,572 trials; 27,237 valid and 335 invalid expanded trials, all preserved |
| `gpt-realtime-2.1` | OpenAI provider alias, native audio/text inputs | [Full raw archive verified](gpt-realtime21-resumable/README.md): 19,250 requests, 27,572 valid trials; all 30 frozen source files and original scores verified |

Omni's completed GPU array is 18549782; its completed CPU check is 18549783.
Job completion establishes collection status, not predictive accuracy or that
every answer satisfies the parser. Omni's saved scores were reproduced from
all receipts using its exact frozen source. All 17 source-file hashes, receipt
checksums and worker assignments match the campaign record. Parser v2 makes
no change to its predictions or scores.

## Repository and release layout

For each verified campaign, retain compact score summaries, the exact selection
and model manifests, collection/validity reports, source hashes, parser policy,
and an archive checksum/link. Preserve the source snapshot used for inference
and provide the exact offline reproduction command.

Attach compressed raw receipts, expanded predictions and logs to a private
GitHub release. Keep their unmodified originals available for later error
analysis. Audio, checkpoint weights, caches, credentials and generated deployment
directories are excluded from Git.

The original Qwen/Voxtral ZIP contains expanded predictions and score reports
but not raw receipts. Its verification is therefore limited to exported trial
identities, metadata and score reproduction. It has not been silently rescored
or converted to another parsing policy. The Omni ZIP includes all raw receipts.

Original archives and the deployment packages are listed in
[archives.json](archives.json), including their sizes and SHA-256 checksums.
They are attached to the private
[unified-runs-2026-11-17 release](https://github.com/iambusra/ambiguity-bench-model-experiments/releases/tag/unified-runs-2026-11-17).

The subsequently completed Phi-4 raw archive and the prepared OpenAI pilot
package have a separate [archive catalogue](phi4-full-v4/archives.json) and
[private release](https://github.com/iambusra/ambiguity-bench-model-experiments/releases/tag/unified-phi4-openai-pilot-2026-11-17).
All four local model collections are now complete. Existing raw data, original
scores and the earlier release assets are unchanged.

The first [GPT-Audio-1.5 pilot](gpt-audio15-pilot-v4/README.md) is retained as an
incomplete attempt: two successful audio responses, one HTTP 400 text-only
response, and 97 unrequested inputs. Its partial scores are not comparison
results. The corrected pilot covers the two audio conditions and records
text-only as unsupported because the provider requires audio input or output.

The subsequent [GPT-Realtime-2.1 full run](gpt-realtime21-resumable/README.md)
completed after preserving and resuming interrupted attempts. Its final raw
export independently verifies all 19,250 request identities, 27,572 valid
trial slots, worker ownership and original score reproduction. All three
conditions use text answers. The [archive catalogue](gpt-realtime21-resumable/archives.json)
records the unchanged raw ZIP and exact successful deployment package.
The provider reports an alias rather than an immutable checkpoint revision.

## Validation before publication

Each model expects 19,250 unique requests and 27,572 expanded trials. Validation
must reconstruct request identities and both answer orders from the pinned
metadata, reconcile worker ownership and duplicates, confirm source/checkpoint
versions, and reproduce the saved reports from the raw receipts. Missing,
failed, truncated and unparseable responses remain identifiable.

Raw-receipt audits where available use
`strict-letter-or-exact-option-echo-v2` into separate output directories before
comparison. This accepts only a bare letter or the exact text of its named
displayed option. The historical sarcasm prompt's period separator is supported.
Original frozen-policy reports and a strict-format comparison remain available.
For the main interpretation task, v1/v2 response languages are identical; see
[the source-level equivalence audit](../../irene-scripts/PARSER-EQUIVALENCE.md).
The Qwen/Voxtral exports remain coverage/score audits without raw-receipt
reparsing. Historical generic sarcasm remains a separate task and is not pooled
into the current comparisons.

## Analysis after collection

Analysis will include precision, recall, accuracy, F-scores and prediction counts
per label and category, confusion matrices, answer-order consistency, and error
examples. Keep Contrast/Perception, the three input conditions and the historical
diagnostic separately identifiable. Large class imbalances must be visible in
the counts and per-label results. Metric aggregation and substantive model
comparisons remain deferred until collection and common-policy verification
are complete.
