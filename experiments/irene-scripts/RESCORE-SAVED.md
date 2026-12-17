# Recover the existing pilot from saved responses

Both local models completed 100 distinct requests, expanded to 108 trials/model through exact-input cache reuse. The v3 strict parser accepted 35 Qwen and 63 Voxtral trials. The provided rejected examples are complete letter-plus-option echoes, such as `B: The students are in the library while discussing an article about the election.`

The new policy accepts a bare letter under the original task-specific rule, or an uppercase letter followed by a colon and the exact text of that displayed option. Only whitespace and Unicode composition are normalized. A letter/text conflict, extra explanation, paraphrase, unfinished response or execution/API failure remains rejected. Gold labels never determine parsing. This is an explicit post-hoc scoring-policy revision; original strict-format reports remain available.

## 1. Upload the correction

Extract `bench-answer-parsing-fix.zip` and merge its contents into `/nlp/scr/busra/bench`, replacing matching files. In particular, `unified/` must now contain `answer_parsing.py`, `rescore_saved.py` and the revised `unified_bench.py` together. The archive contains no audio, model weights or credentials. Your existing results are outside `unified/` and are preserved.

## 2. Rescore on scdt — no GPU job

```bash
cd /nlp/scr/busra/bench/unified
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
python -u rescore_saved.py --input ../unified-results/stream-pilot --out ../unified-results/stream-pilot-rescored --models qwen voxtral
```

This command reads JSON and the bundled frozen metadata. It does not import Torch, load models, stream audio, download files, install packages, or submit jobs. There is no need to rerun preparation or inference. It refuses an output directory that overlaps the original run, validates receipt identities against the saved original manifest, and refuses an active worker lock.

It prints each model's revised `valid_trials`, `strict_valid_trials`, `recovered_option_echo_trials`, status counts and unique saved request count. All shown examples pass the new rule against the actual frozen dataset options. The complete saved outputs still need this command to establish how many other responses are recoverable. Remaining invalid responses are kept invalid and counted in denominators.

## 3. Read the new reports

```text
bench/unified-results/stream-pilot-rescored/readiness.json
bench/unified-results/stream-pilot-rescored/rescore-manifest.json
bench/unified-results/stream-pilot-rescored/qwen/scores.json
bench/unified-results/stream-pilot-rescored/qwen/scores-strict.json
bench/unified-results/stream-pilot-rescored/voxtral/scores.json
bench/unified-results/stream-pilot-rescored/voxtral/scores-strict.json
```

`status: passed` means all 108 expanded trial responses are valid under the revised policy; it does not impose an accuracy threshold. `needs_review` means some responses remain invalid/missing/failed. Read `readiness.json` directly; these are separate rescore reports, not a new inference run, so do not use `unified_bench.py --mode check` on this directory.

Raw receipts, old expanded predictions, old scores, and old `readiness.json` under `stream-pilot/` are unchanged. The new provenance file includes the original manifests, raw receipt hashes, scoring-source hashes and policy ID. Continuous token probabilities/scores are preserved.

## Fresh experiments after recovery

The revised runner is protocol `ambiguity-unified-stream-v4`. Its new inference manifests include the answer-parser policy/hash. The supplied pilot scripts now default to `../unified-results/stream-pilot-v4` to prevent mixing generations across code revisions. Follow `CLUSTER-RUN.md` only when intentionally starting a fresh run; the existing pilot can be scored without another model run. Keep `HF_HUB_CACHE=/juice2/scr2/busra/.cache/huggingface/hub` exported on both scdt and sc when using existing weights.
