# Streaming runner validation

## November 19: completed Realtime campaign

The completed raw ZIP verifies all 19,250 unique requests and 27,572 expanded
trials, with all final statuses `ok`. All 30 frozen source files, recorded
session settings, native input routing, receipt checksums, deterministic worker
ownership, labels and answer orders match. Original scores reproduce; parser
v2 changes zero predictions. All 26,174 ZIP members pass CRC verification.
Four earlier failed attempts remain intact.

The maintained package has 42 offline failure/restart and workflow tests. The
staged repository checkout runs 196 tests: 191 pass and five optional checks
skip because private deployment metadata or optional audio/Arrow dependencies
are unavailable. Verification performs no inference or paid API calls. Live
evidence is separate: the cluster's 20-attempt bounded test passed across all
three input conditions, and the final continuation collected the remaining
requests. See [the result record](../results/unified/gpt-realtime21-resumable/README.md).

## Current campaign evidence

The entries below preserve the history of earlier rollout checks. Current
offline validation comprises 120 tests: 119 passed and one optional test was
skipped. These include Phi-4 two-worker option-echo collection/reconstruction,
historical-period parser rejection cases, and source-qualified full submission.
Model/provider calls in the automated tests are mocked.

Archive rescoring accepts exported snapshots without temporary lock files and
does not create or modify source files. Existing exclusive inference locks
still block rescoring. Fresh-checkout staging was checked with exactly two
mocked pinned metadata requests and model/audio/network imports forbidden;
the staged plan had 108 trials / 100 requests and retained qualification evidence.

The actual uploaded Phi-4 retry contains all 100 expected requests. Every one
finished at EOS; all 76 audio requests have nonempty audio features and all
24 text-only requests have no audio features. Its original check accepted
101/108 trials. A separately recorded policy-v2 rescore recovers seven exact
historical option echoes and accepts 108/108 trials. Original files were
verified unchanged, and model/network/audio imports were forbidden during the
offline replay. This establishes execution and parsing, not predictive accuracy.

Qwen2-Audio and Voxtral full collections were reported complete. Omni's full raw
archive was verified against all 17 exact frozen-source files: 19,250 requests,
27,572 expanded trials, 27,570 valid and two invalid option echoes. Every request
ended normally at EOS; raw checksums, worker ownership, labels and answer orders
match, and the original saved scores reproduce. Parser v2 changes zero Omni
responses. Verification directly from the ZIP preserved its bytes and blocked
model/network/audio imports. Three archive regression tests reject duplicate
members, unsafe paths and changed source before snapshot execution.

Phi-4's full archive now verifies against all 17 frozen source files: all 19,250
requests and 27,572 expanded trials are present, with 27,237 valid and 335 invalid
trial slots retained unchanged. All receipt hashes, worker assignments, labels,
orders, prepared interpretation audio hashes and original scores match.
The 307 distinct invalid requests comprise 98 length-limited generations and
209 finished out-of-format answers. All 18,640 audio-bearing requests have
nonempty audio features and all 610 text-only requests have none.

Six additional mocked tests exercise the prepared GPT-Audio-1.5 pilot: 108/100
coverage, text-only response payload, recorded usage, first-request auth failure,
frozen CPU submission, afterany check, duplicate guard and missing-key rejection.
These tests make no live provider requests. See
[the results record](../results/unified/README.md) for the latest recorded state.

Base source: GitHub `8ae2a272b70e56806aad339ad21cd5625222b0fb`. Current protocol: `ambiguity-unified-stream-v4`; saved v3 receipts are supported by the separate offline rescorer.

## Live HF audio probe

The actual private release `oruk/ambiguity-bench-release-candidate`, pinned to `835d1459a698eccf884541d6bbba151296b0979c`, was read using the new HF range reader. All **22 distinct pilot recordings** passed source byte-length and SHA-256 verification. The probe completed without loading models or running inference. The designated HF cache contained zero files, and the probe created no output directory or audio/shard files.

A separately measured first live read returned a 311,340-byte recording from a 28,700,384-byte in-memory audio row group. That is an example, not a universal memory estimate. Default group and encoded-recording bounds are 256 MiB and 32 MiB; Arrow/decoder/model overhead is additional. Row groups may contain neighboring recordings.

This verifies HF access from the local test runtime, not from cluster compute nodes. The cluster guide includes the same probe so network/authentication can be tested there.

## Automated checks

- **55 unified-runner tests passed**, including the real PyArrow HTTP-range test. Inference/provider calls are mocked.
- A real multi-row-group Parquet file was served by a local HTTP server requiring `Range` requests. Selected audio columns were read without transferring the full file or writing it locally; reading another clip in the same group reused memory.
- Reader tests verify pinned revision paths, disabled fsspec byte caching, clip-size rejection before network access, and oversized-group rejection before audio allocation.
- A complete mocked streaming prepare/run/check lifecycle produced 108 valid expanded trials without `.wav`, `.mp3` or `.parquet` files or a prepared-audio directory. Reader cleanup runs even on inference failure.
- Streamed source bytes retain original encoding for interpretation; the historical task keeps the existing mono 16 kHz PCM16 conversion, now in memory.
- Balanced coverage uses all four categories, both views, all three tracks and both orders. Complete Contrast pairs, both labels, fixed IDs/seed and input-order stability are checked.
- Real frozen metadata was checked: 4,466 recordings, 603 Contrast pairs, and all 388 historical source-audio hash matches. The pilot has 16 interpretation and 6 historical recordings, 108 trials and 100 distinct requests/model.
- Legacy disk-cache integrity, resume/rescore, durable receipts and strict completeness remain covered.
- Adapter tests exercise audio/text routing, finite features and A/B score normalization with mocks.
- Fake Slurm submission checks explicit model selection, dependencies and the two-GPU Qwen3 resource override.
- Dependency checking reads package metadata only; replacement of installed Torch is rejected by the installer plan.
- Python parsing, Bash syntax checks and `git diff --check` passed.

## Runtime limits

The user reported actual Qwen/Voxtral cluster jobs that loaded their weights and completed all 100 distinct requests/model. Their original strict format checks accepted 35/108 and 63/108 expanded trials. This establishes execution of those two adapters in that run; exact revised coverage still requires rescoring the complete receipts on the cluster. The three added local adapters and live provider requests have not been qualified here. No predictive-performance claim follows from these checks. No paid requests, cluster submissions, checkpoint downloads or GitHub pushes were made during this streaming update.

The bundle contains code and frozen reference metadata, with no audio, weights or credentials. The user's working top-level environment setup script is unchanged. Model loads use `local_files_only=True`; model downloads remain a separate explicit operation and are absent from the cluster instructions. Voxtral's processor uses one short-lived temporary decoded waveform, removed after processing; the streaming reader itself writes no audio.

## Answer-parser correction and offline recovery

The v3 interpretation parser required an exact bare letter. Ten distinct rejected answer examples supplied by the user were checked against the actual frozen dataset; all match the exact text of their indicated displayed option and pass the revised policy. The revision accepts those exact echoes after whitespace/Unicode-composition normalization only. It rejects mismatched letter/text, ambiguous echoes, extra explanations, paraphrases, and unfinished/failed responses. It does not choose answers using gold labels.

New regression tests cover strict-format preservation, option-order mapping, conflicting text, ambiguity, Unicode/whitespace, all supplied examples, fresh-run parsing, a two-model 108-trial/100-request legacy recovery, immutable original files, receipt identity checks, fixed denominators, source-label validation, and refusal to overwrite the original run. Offline recovery was tested with inference/network/audio imports forbidden.

The actual rescoring CLI was also run against synthetic v3 receipts constructed from the real frozen pilot metadata: both models had 108/108 valid revised trials and 100 unique saved requests, with original bytes unchanged. These fixture results validate the tool, not predictive performance or the recovery count of the user's unseen full receipts. No model inference or downloads were performed for the parsing fix.

`rescore_saved.py` produces a separate output directory with revised and strict-format reports plus original-manifest/receipt hashes and parser/scorer-source provenance. New inference is protocol v4 and defaults to `stream-pilot-v4`; old v3 generations are never silently appended. Existing v3 receipts can be rescored without satisfying the new runner's source-hash manifest, because the offline tool validates their original request identities directly.

## Full-run execution controls

67 tests now pass, including real-metadata full-scope enumeration (4,466 main recordings, 388 historical evaluations, 27,572 trials/19,250 unique requests per model), a mocked full prepare/inference/offline report lifecycle, timer-based partial coverage and response reuse on resume, full-scope cached-input checks, frozen-source hashes, duplicate/active/manual-run protection, uncertain-receipt preservation, Slurm time parsing/capping, preflight rejection with no submissions, and two independent GPU jobs plus an `afterany` report. Actual full-scale GPU execution is left to the cluster. The added execution-budget and progress options are excluded from inference/request manifests so a saved run can resume with a different allocation budget; model, prompt, generation and parser configuration remain fixed.

## Parallel inference

77 tests pass, including two separate worker processes and two/four-replica reconstruction of exactly the same expanded predictions, metrics and request-ID set as a single worker with mocked inference. Tests cover exact-input deduplication across expanded aliases, per-worker completion/resume, wrong-owner duplicates, manifest/software consistency, partial global denominators, independent Slurm array tasks and afterany dependencies on array parents. The full GPU workload and its scaling have not been run locally. Inference prompts, pinned models, precision, generation and scoring policy remain unchanged; worker assignment is execution metadata, with request identities shared across workers.
