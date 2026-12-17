# GPT-Realtime-2.1: all three input conditions

Version 2 fixes the first attempt's configuration check. The server retained
its voice defaults when sent an empty instruction string; the runner now sends
an explicit task-neutral instruction. The first attempt stopped before model
inference. Its files remain in `gpt-realtime21-pilot-v1`; this version uses a new
`gpt-realtime21-pilot-v2` results directory.

This pilot restores the original comparison: the same model receives text only,
audio plus the reference transcript, or audio without the reference transcript.
All conditions request textual A/B answers. It uses the existing fixed 16 main
recordings and six historical sarcasm clips: **108 trials / 100 distinct calls**,
covering every category, Contrast/Perception, and both answer orders.

The scheduled job first checks one text-only and one text+audio request. If both
return valid answers, their receipts are reused by the remaining pilot. **The
total is capped at 100 calls, including those first two.** Accuracy is not a
compatibility gate. Failed, uncertain and invalid responses remain recorded.
No full campaign is submitted.

## 1. Apply the small fix on scdt

Upload `ambiguity-realtime-pilot-v2-fix.zip` to `/nlp/scr/busra/bench`:

```bash
cd /nlp/scr/busra/bench
unzip -o ambiguity-realtime-pilot-v2-fix.zip
```

The fix updates three scripts and this README in the existing `realtime-pilot/`
folder. It uses the runner and metadata already uploaded there. Existing frozen
source snapshots, attempts, scores and data remain unchanged. No dependencies,
audio or model checkpoints need downloading for this fix.

## 2. Check the existing environment on scdt

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/realtime-pilot
python realtime_pilot.py deps
```

This reads selected package metadata only. It imports no Torch, model classes,
WebSocket client or audio libraries, and performs no inference or downloads.
The only new dependency is `websocket-client`. If it is listed as missing:

```bash
python -m pip install --no-deps websocket-client==1.8.0
python realtime_pilot.py deps
```

This adds a small Python client without changing existing dependency versions.
If other packages are missing, retain the printed list before changing anything.
Do not create another environment or upgrade Torch/Transformers.

## 3. Activate the environment and credentials on sc

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/realtime-pilot
```

Both tokens must be exported in this submission shell. If not already set:

```bash
if [ -z "${HF_TOKEN:-}" ]; then
  read -r -s -p "HF token: " HF_TOKEN
  echo
fi
export HF_TOKEN
if [ -z "${OPENAI_API_KEY:-}" ]; then
  read -r -s -p "OpenAI API key: " OPENAI_API_KEY
  echo
fi
export OPENAI_API_KEY
```

The values are entered silently and are not written into scripts or control
records. Do not paste them into chat. The API project needs access to
`gpt-realtime-2.1` and billing/credits available.

## 4. Submit the compatibility check and pilot

```bash
bash run-realtime-pilot.sh
```

This freezes the code and metadata, prepares selection metadata without fetching
audio, validates both Slurm specifications, and submits a two-CPU/8 GB job plus
an `afterany` offline checker. Preparation/submission makes no paid calls.
Selected HF audio streams into bounded memory during the scheduled job.

Output: `/nlp/scr/busra/bench/unified-results/gpt-realtime21-pilot-v2`.

Keep the printed job IDs. The `realtime-pilot-submission.json` control file records
them, the request limits, generation settings and frozen-source hashes. A repeat
submission into the same nonempty directory is refused. A run-start marker also
blocks automatic restart after interruption; uncertain calls are never retried.

## 5. Monitor and inspect completion

```bash
squeue -u "$USER"
cat ../unified-results/gpt-realtime21-pilot-v2/smoke.json
cat ../unified-results/gpt-realtime21-pilot-v2/gpt-realtime-2.1/readiness.json
cat ../unified-results/gpt-realtime21-pilot-v2/usage-summary.json
```

Files appear as their stages complete. `smoke.json` should show `passed: true`.
Final readiness should show `status: passed`, `expected_trials: 108`, and
`valid_trials: 108`. The job logs are in the output's `logs/` folder. If a check
fails, preserve its receipts/logs; do not resubmit into another folder blindly.

The usage report counts all output tokens, including internal reasoning, and
separates audio+reference, audio-only, text-only, and historical requests.
Its listed-price estimate applies no caching discount and is not an invoice.
Requests without usable usage may have uncertain charges.

## 6. Export on scdt after both jobs finish

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/realtime-pilot
python -u export_realtime_pilot.py
```

Download and share **`realtime-pilot-v2-results.zip`**. It includes receipts, raw
provider response metadata/output/usage, scores, logs, selection and exact frozen
source. It includes no audio. The exporter reports progress and refuses to
overwrite an existing ZIP; source results remain unchanged.

## Recorded protocol and cost boundary

Each distinct request opens a fresh WebSocket session and provides explicit
input with `conversation: none`, excluding previous trials. The model receives
native audio, not an ASR transcript. Automatic turn detection, input
transcription, noise reduction, tools and generated speech are disabled.
Instructions and interpretation options match the existing unified benchmark.

Realtime requires mono 24 kHz PCM16 audio. Interpretation clips are decoded,
downmixed and resampled in memory. The historical task retains the unified
16 kHz preparation before conversion to the required transport format. Encoded
and transported audio hashes, transport duration, model identity and acknowledged
session settings are retained. No waveform is cached on disk.

Reasoning effort is fixed to `minimal`, with **256 maximum output tokens per
response**, allowing internal reasoning as well as the answer. The previous
Chat Completions budget of 32 tokens is not reused. Realtime GA does not expose
the same temperature setting; this is recorded instead of sending an unsupported
parameter. These generation settings remain identical across all conditions.

Prices checked November 18, 2026: $32/M audio input, $4/M text input and $24/M
text output tokens. A planning allowance of $2 for this pilot is not an enforced
dollar cap. Request/output limits are enforced; actual charges depend on inputs
and reasoning usage. No full run is authorized by this submission script.

Adapter validation uses mocked provider events. Local optional audio-library
tests run where those libraries are installed; the live two-request check
establishes actual cluster audio/API compatibility. No paid API calls were made
while building the package.

References:
- https://developers.openai.com/api/docs/models/gpt-realtime-2.1
- https://developers.openai.com/api/docs/guides/realtime-conversations
- https://developers.openai.com/api/reference/resources/realtime/client-events
