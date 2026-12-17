# Qualified Omni full run and Phi-4 retry

> Deployment history: this guide describes a particular earlier bundle. For the current repository workflow, start with [CLUSTER-RUN.md](../CLUSTER-RUN.md). Existing runs retain their frozen source and results.

Unzip the bundle inside `/nlp/scr/busra/bench`. It creates two independent
runner directories, `omni-full-run` and `phi4-pilot-fix2`. Existing runs remain
unchanged. Use the Slurm submission node **sc**, with HF_TOKEN available as in
the prior pilots. Both wrappers activate the existing experiment2 environment
and reuse the scratch Hugging Face cache. Neither installs packages or downloads
checkpoint weights. Audio is streamed during inference.

## 1. Launch the qualified Omni full run

```bash
cd /nlp/scr/busra/bench/omni-full-run
bash run-omni-full.sh
```

This submits a two-worker GPU array (one 48 GB GPU per worker) and an afterany
CPU collection/scoring job. It covers 4,466 recordings, all four categories,
both views, three input conditions and both answer orders, plus the historical
sarcasm diagnostic: 27,572 expanded trials / 19,250 distinct requests. Output:

`/nlp/scr/busra/bench/unified-results/qwen25-omni-full-v4`

The inference source is byte-identical to the passed pilot, with runner SHA256
`ac54aae2d8ad02a72066d26879cd459ef146404b8d07322bec2190196204245a`.
The launcher verifies that source, parser and reader against the bundled pilot
evidence before a new submission, then freezes the full run. A new full run
cannot overwrite an existing run. The walltime request is capped to the
partition limit; workers stop starting requests 15 minutes before that limit.

If workers finish before collecting everything, inspect their logs first. After
all campaign jobs finish, resume the same frozen run with:

```bash
bash submit-unified-full.sh --resume \
  --out ../unified-results/qwen25-omni-full-v4 qwen2.5-omni
```

Worker count remains frozen at two. Saved requests are reused; invalid completed
responses are retained rather than regenerated. Keep the submission output and
the campaign's `full-run.json` with its job IDs.

## 2. Submit Phi-4's pilot retry independently

```bash
cd /nlp/scr/busra/bench/phi4-pilot-fix2
bash run-phi4-pilot.sh
```

This submits one GPU pilot and an afterany CPU check, for 108 trials / 100
distinct requests. Output:

`/nlp/scr/busra/bench/unified-results/phi4-pilot-fix2-v4`

The preceding retry successfully loaded the Phi-4 weights and reached the first
forward pass, then failed at `hidden_states[:, -num_logits_to_keep:, :]` because
`num_logits_to_keep` was None. Its pinned prepare_inputs_for_generation uses
that older argument name, while Transformers 4.57.1 auto-populates the newer
`logits_to_keep` name only. This retry explicitly passes `num_logits_to_keep=1`,
computing the final-position logits required for next-token generation. The
earlier scoped PEFT initialization fix and `use_cache=False` remain in place.
No parser change, forced answer or token-budget increase is introduced.

This Phi-4-only source change is isolated from Omni's qualified full-run source.
It still requires a successful GPU pilot before any Phi-4 full run.

After Phi-4's GPU and CPU jobs finish, inspect:

```bash
cat ../unified-results/phi4-pilot-fix2-v4/phi4/readiness.json
```

From the Phi-4 runner directory, package the saved retry results with
`python export_phi4_pilot.py` and share `phi4-pilot-fix2-results.zip`.
After Omni's full campaign ends, from its runner directory use
`python export_omni_full.py` to create `qwen25-omni-full-results.zip`, including
raw saved responses for later error analysis. These exporters do not run
inference or copy audio/weights.

## Current qualification

- Omni: all 100 saved request identities verified, all 108 expanded trials valid;
  all requests stop at EOS 151645. Audio-bearing requests have saved nonempty
  audio feature shapes; text-only requests have no audio feature inputs. Saved
  scores reproduce from the expanded predictions. The warning about speech
  output's preferred system prompt concerns speech generation; this adapter
  uses the text-only Thinker.
- Phi-4: one execution-error receipt, 107 missing trials in the preceding retry;
  it has not yet qualified. Keep that run and the earlier failed runs intact.

The uploaded pilot evidence came from `next-model-pilot-fix-results.zip`.
Score aggregation and detailed error analysis remain deferred as requested.
