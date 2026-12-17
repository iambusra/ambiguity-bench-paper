# GPT-Realtime-2.1 completed full run

The unchanged `realtime-complete-results.zip` verifies against all 30 frozen
source files. Every request identity, worker assignment, receipt checksum,
expanded label and answer order matches the pinned benchmark. Original saved
scores reproduce without inference, audio access or downloads.

| Check | Verified result |
| --- | ---: |
| Distinct requests collected | 19,250 / 19,250 |
| Expanded trials | 27,572 / 27,572 |
| Valid expanded trials | 27,572 |
| Invalid, failed or missing final trials | 0 |
| Worker 0 requests | 9,711 |
| Worker 1 requests | 9,539 |
| Frozen source files | 30 |
| Archive members with verified CRC | 26,174 |
| Common parser changes | 0 |

Contrast and Perception cover question/statement, focus, sarcasm and syntactic
attachment, with audio+reference, audio-only, text-only and both answer orders.
The historical sarcasm diagnostic remains separate. Exact-input aliases explain
the difference between distinct requests and trial slots. Output validity is
separate from predictive accuracy. Per-label metrics and error analysis remain
a subsequent analysis step.

## Model settings

The provider reports `gpt-realtime-2.1`, an alias rather than an immutable
checkpoint revision. Each request opens a fresh WebSocket session and uses
explicit isolated input with `conversation=none`. Output is text only, with
minimal reasoning, a 256-token output cap and the explicit task-neutral
instruction recorded in the manifest. The recorded adapter does not support
temperature; it remains at the provider default.

The selected audio is decoded in memory, downmixed and resampled to mono PCM16
at 24 kHz. Input transcription, VAD and noise reduction are disabled. All 19,250
recorded session acknowledgements and input modality/transport hashes verify
against the adapter settings. Audio token usage is present exactly for the
audio-bearing requests. See [manifest.json](manifest.json) for the complete
generation, software, dataset and parser record.

## Continuation and failed attempts

The source supplied 15,870 saved final answers. The successful continuation
reused them and added 3,380 start/response journal pairs, all successful. Its
bounded operational test first collected 20 answers across all three input
conditions, paused after five, then verified those five answers unchanged on
resume. No completed test answer was requested again. Test answers contribute
to the final campaign.

Four earlier failed attempts remain in the unchanged archive: a provider server
error with zero reported usage, a pre-request connection closure, an uncertain
response timeout, and a pre-request address-setup failure. Original statuses,
payloads, logs and controls are retained. Synthetic HTTP 400 values in older
receipts are not interpreted as actual provider HTTP responses. See
[attempt-history.json](attempt-history.json) for locations and hashes.

The original [usage summary](usage-summary.json) estimates $42.756112 for the
canonical successful calls using its recorded uncached rates. This is not an
invoice or total campaign charge: earlier uncertain attempts may add charges,
and the summary does not apply caching discounts. Missing usage stays unknown.

Recorded bounded test job: `18588736`. Final continuation/scoring job:
`18588850`. Verification changes no generation setting, source label, saved
answer or original score.

## Preserved files

Compact original JSON members are copied byte-for-byte; their original member
names and hashes appear in [original-members.json](original-members.json).
`scores-original.json` preserves the original scores. Separately named parser
and strict-format comparisons are derived reports, not replacements.
[audit.json](audit.json) records the independent checks.

The [private release](https://github.com/iambusra/ambiguity-bench-model-experiments/releases/tag/unified-realtime21-full-2026-11-19)
contains the unchanged raw ZIP and exact successful deployment package.
[archives.json](archives.json) records their checksums. The raw ZIP has
79,001,303 bytes and SHA-256
`6876b325f90c8501e03e1a005a3d4ced4bcd6659424664feab79cde05c084329`.
Exact execution source is under
`provenance/unified-runs/gpt-realtime21-resumable/`.

## Reproduce verification

From the repository root, after downloading the raw release asset:

```bash
python3 irene-scripts/verify_unified_archive.py \
  --archive realtime-complete-results.zip \
  --source provenance/unified-runs/gpt-realtime21-resumable \
  --model gpt-realtime-2.1 \
  --out /tmp/realtime-full-verification
```

This reads receipts from the ZIP and writes separate reports. It makes no API
calls and imports no model classes. Cluster commands are in
[the maintained Realtime guide](../../../irene-scripts/REALTIME-RUN.md).
