# GPT-Audio-1.5: incomplete first pilot

This attempt did **not** pass the pilot. CPU inference job `18557677` stopped
after the first text-only request returned HTTP 400. Offline check `18557678`
retained the failed and missing trials. No full OpenAI campaign was submitted.

| Measurement | Count |
|---|---:|
| Planned expanded trials / distinct requests | 108 / 100 |
| Successful requests | 2 |
| Rejected text-only requests | 1 |
| Unrequested distinct inputs | 97 |
| Expanded trial statuses | 2 ok, 2 api_error, 104 missing |

The text-only failure expands into two aliased trials. It is not two API calls.
Both successful responses concern one audio clip with the two answer orders.
These observations cannot establish benchmark accuracy or full-run cost.
The original partial score reports remain available for auditing and must not
be treated as completed model results.

The provider response states: "This model requires that either input content
or output modality contain audio." The adapter asked for text output, making
pure text input unsupported. The corrected
[audio pilot](../../../irene-scripts/OPENAI-PILOT.md) uses the two audio
conditions, all categories/views and both answer orders, plus the historical
diagnostic: 76 requests / 76 trials. Text-only receives no score and is recorded
as unsupported. No substitute text model or dummy audio is used.

## Preservation and verification

`original/` contains all 15 original ZIP members byte-for-byte: three receipts,
raw provider responses and usage, original predictions/scores/readiness,
selection, preparation, submission record, and logs.
`original-members.sha256.json` indexes every original member.
The unmodified `openai-pilot-results.zip` is attached to the private release
listed in [archives.json](archives.json).

All 14 frozen files match the submission inventory. The exact source snapshot
is preserved in `provenance/unified-runs/gpt-audio15-pilot-v4/`.
The separate `audit.json` verifies input identities, raw answers, provider model,
audio hashes, token accounting, and exact offline reproduction of the original
expanded predictions, scores and readiness. No inference, audio reads or
downloads were performed during verification.

From the repository root, with the release ZIP downloaded:

```bash
python irene-scripts/verify_openai_pilot.py \
  --archive analysis-input/openai-pilot-results.zip \
  --source provenance/unified-runs/gpt-audio15-pilot-v4 \
  --out /tmp/openai-pilot-new-audit
```

Use a new output directory; the verifier refuses to overwrite an existing one.

The successful responses recorded 64 audio input tokens, 214 text input tokens,
and two text output tokens, with no cached input. Listed prices checked
November 17, 2026 imply **$0.002603** for those two responses. The HTTP 400 has
no usage record. This calculation is not a provider invoice.
