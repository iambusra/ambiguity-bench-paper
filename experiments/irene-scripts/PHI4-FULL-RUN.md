# Phi-4 full run after the completed pilot

> Deployment history: this guide describes a particular earlier bundle. For the current repository workflow, start with [CLUSTER-RUN.md](../CLUSTER-RUN.md). Existing runs retain their frozen source and results.

The uploaded `phi4-pilot-fix2-results.zip` contains all 100 expected requests.
Every request finished at EOS, and audio features were present for all 76 audio
requests and absent for all 24 text requests. The original check accepted
101/108 expanded trials. Its seven rejected responses are exact historical
sarcasm option echoes such as `B. Genuine`; that prompt uses a period where the
original echo parser accepted only a colon.

The corrected, gold-independent parser accepts that displayed historical
format only when the letter and entire option text agree with the displayed
answer order. Conflicting labels, paraphrases, explanations and unfinished
responses remain invalid. Offline rechecking now accepts 108/108 trials.
This is parsing policy `strict-letter-or-exact-option-echo-v2`, recorded as a
post-hoc correction. No new inference was needed.

The model runner and audio reader are byte-identical to the completed pilot.
Generation settings, prompts, model revision and input selection are unchanged.
Qualification evidence records the original manifest, all 100 receipt hashes,
and the revised parser hash. The full launcher verifies these source hashes.

## 1. Upload and extract the bundle

Upload `ambiguity-phi4-full-run.zip` into `/nlp/scr/busra/bench` using the same
file-transfer method as before. On the cluster:

```bash
cd /nlp/scr/busra/bench
unzip ambiguity-phi4-full-run.zip
```

The bundle creates `phi4-full-run/`. Keep the previous pilot results at
`unified-results/phi4-pilot-fix2-v4/`; the wrapper rechecks those saved results.

## 2. Submit the full experiment from sc

Keep your existing `HF_TOKEN` setup. Run:

```bash
cd /nlp/scr/busra/bench/phi4-full-run
bash run-phi4-full.sh
```

The wrapper activates `experiment2`, uses the existing scratch HF model cache,
and rechecks the saved pilot offline into the separate directory
`unified-results/phi4-pilot-fix2-rescored-v2`. Expect `status: passed`,
108 valid trials and 100 unique requests. It then submits two independent GPU
workers and an afterany CPU collection/scoring job. Keep the printed job IDs.

The request covers 4,466 main recordings, all four categories, both views,
three conditions and both answer orders, plus the historical diagnostic:
27,572 expanded trials / 19,250 distinct requests. Each worker requests one
48 GB GPU, eight CPUs and 64 GB RAM. The requested 12-hour walltime is capped
to the partition limit. New requests stop 15 minutes before that limit.

Results: `/nlp/scr/busra/bench/unified-results/phi4-full-v4`.
Logs: `unified-results/phi4-full-v4/logs/phi4_JOBID_WORKER.log` and `.err`.
Progress and estimated remaining time are printed every 100 new requests.

Preparation reads the bundled metadata and cached checkpoint only. The wrapper
does not install packages or download weights. Inference streams selected HF
audio ranges and stores no persistent audio corpus. Existing Omni jobs and
their frozen source use their own directories.

## 3. Check completion

After the two GPU workers and CPU check finish:

```bash
cd /nlp/scr/busra/bench/phi4-full-run
cat ../unified-results/phi4-full-v4/campaign-readiness.json
```

`collection_complete: true` means all responses were saved. Validity and model
accuracy are separate: genuinely invalid responses remain in the denominator
and are retained for error analysis.

If collection stops early, inspect the logs. After all campaign jobs end, resume
the same frozen campaign with:

```bash
bash submit-unified-full.sh --resume \
  --out ../unified-results/phi4-full-v4 phi4
```

The worker count remains two, and completed requests are reused. The launcher
rejects resubmission while its campaign jobs remain queued or running.

## 4. Export results

After the final check finishes:

```bash
python export_phi4_full.py
```

Download and share `phi4-full-results.zip`. It contains the saved responses,
expanded predictions, provenance and logs; audio and checkpoint weights are
excluded. The existing raw pilot outputs remain unchanged.

## Later aggregation

Apply the same v2 parser to all completed models' saved responses before making
cross-model comparisons. Use `rescore_saved.py` with a separate output directory
for each campaign after its jobs finish. Keep original results and receipts.
This correction affects parsing only; detailed per-label/category metrics and
error analysis remain a later step.
