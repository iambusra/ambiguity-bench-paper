# GPT-Audio-1.5 audio pilot

The original pilot stopped at its first text-only request: HTTP 400, "This model
requires that either input content or output modality contain audio." Two audio
requests completed successfully before the error. The failed attempt, source
snapshot, responses and partial reports are retained under
[gpt-audio15-pilot-v4](../results/unified/gpt-audio15-pilot-v4/README.md).
It is an incomplete pilot and is not included in model comparisons.

The corrected pilot tests `audio_reference` and `audio_only` with text answers.
It keeps all four categories, Contrast and Perception, both answer orders, the
same fixed 16 main recordings, and six historical sarcasm recordings:
**76 expanded trials / 76 distinct requests**. The 32 text-only trials (24
distinct requests) are recorded as unsupported in the submission record; they
receive no accuracy score. A different text model would be a separate baseline.

## 1. Apply the small fix on scdt

Upload `ambiguity-openai-pilot-audio-fix.zip` to `/nlp/scr/busra/bench`.
It contains five code/documentation files for the existing `openai-pilot`
folder and uses the runner and metadata already uploaded there.

```bash
cd /nlp/scr/busra/bench
unzip -o ambiguity-openai-pilot-audio-fix.zip
```

Existing frozen source snapshots and result directories remain intact.
From a fresh repository checkout instead, stage the complete execution folder
using `scripts/stage_unified.py` as described in `CLUSTER-RUN.md`.

## 2. Activate experiment2 and set credentials on sc

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/openai-pilot
```

Keep the existing exported `HF_TOKEN`. If the OpenAI key is not already
exported, enter it without storing its value in shell history:

```bash
read -r -s -p "OpenAI API key: " OPENAI_API_KEY
echo
export OPENAI_API_KEY
```

Do not paste tokens into chat or put them in scripts.

## 3. Submit the corrected pilot

```bash
bash run-openai-pilot.sh
```

The wrapper activates `experiment2`, uses the scratch HF cache, checks 76/76
coverage offline, freezes source and metadata, then submits one two-CPU/8 GB
API job plus an `afterany` offline check. Both jobs use the two audio conditions.
There are no GPU requests, package installations, model downloads, or persistent
audio files. Selected audio is streamed from HF during inference.

New output:
`/nlp/scr/busra/bench/unified-results/gpt-audio15-pilot-audio-v5`.

This fresh pilot makes at most **76 new API requests**. Earlier responses stay
in the original attempt; they are not migrated into a different run manifest.
Preparation/submission makes no API requests. Paid classification begins in
the scheduled CPU job, with temperature 0 and at most 32 text output tokens
per call. No full campaign is submitted.

Keep the printed job IDs. `openai-pilot-submission.json` stores the job IDs,
selection, unsupported-condition explanation and source hashes without
credentials. A second submission into the same nonempty output directory is
refused. Provider/configuration errors stop the job without automatic retries.

## 4. Check completion

```bash
squeue -u "$USER"
cat ../unified-results/gpt-audio15-pilot-audio-v5/gpt-audio-1.5/readiness.json
```

Expected: `status: passed`, `expected_trials: 76`, `valid_trials: 76`.
Readiness checks validity and coverage; it is not an accuracy threshold.
Logs are in that output directory's `logs/` folder, with progress every ten
requests. Retain any failure receipts before another submission.

## 5. Export on scdt

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/openai-pilot
python -u export_openai_pilot.py
```

Download and share **`openai-audio-pilot-results.zip`**. The new filename preserves
the earlier `openai-pilot-results.zip`. The exporter packs saved JSONs and logs
with progress, refuses to overwrite an existing archive, and makes no inference
calls or changes to source results.

## Cost and validation boundary

Listed prices checked November 17, 2026 are $32 per million audio input tokens,
$2.50 per million text input tokens, and $10 per million text output tokens.
We request no generated speech. Before caching discounts:

`USD = (32 * audio_input_tokens + 2.50 * text_input_tokens + 10 * text_output_tokens) / 1_000_000`

The original attempt's two successful requests used 64 audio input tokens,
214 text input tokens and two output tokens: **$0.002603** at listed prices.
The error response contains no usage record. This is a token-based calculation,
not an invoice. Two answers for one clip cannot establish full-run cost.

Allowing $1 for this pilot is a planning allowance, not an enforced dollar cap.
The software cap is 76 requests. The earlier roughly $25–60 full-run estimate
was provisional. Recalculate from a completed pilot's usage before expansion,
weighting request types separately: 8,932 audio+reference, 8,932 audio-only
interpretation, and 776 historical audio requests = 18,640 requests.
Text-only is unsupported for this configuration.

Model/pricing reference:
https://developers.openai.com/api/docs/models/gpt-audio-1.5

Offline tests enforce the audio requirement, complete category/view/order
coverage, 76-call limit, preserved usage, frozen CPU submission, offline check
and duplicate protection. The live pilot must still establish behavior on the
remaining inputs. No live calls were made while preparing this fix.
