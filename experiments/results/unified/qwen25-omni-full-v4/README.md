# Qwen2.5-Omni full run

The complete raw archive has been verified offline against the exact frozen
source used on the cluster. No inference, model imports, audio reads or network
access were required for verification.

| Check | Result |
|---|---:|
| Distinct requests | 19,250 / 19,250 |
| Expanded trials | 27,572 / 27,572 |
| Requests ending normally at EOS | 19,250 |
| Valid expanded trials | 27,570 |
| Invalid expanded trials | 2 |
| Frozen source files matching recorded SHA-256 | 17 / 17 |
| Worker 0 requests | 9,630 |
| Worker 1 requests | 9,620 |

All request identities, source metadata, option orders, receipt checksums and
worker assignments were checked. Audio features were present in all 18,640
audio-bearing requests and absent from all 610 text-only requests. The original
score reports reproduce from the saved raw responses.

The two invalid answers alter the displayed interpretation text, including one
duplicated word and one changed relative clause. Both are rejected by the exact
echo policy. They remain in the trial denominators and are preserved in
[invalid-outputs.json](invalid-outputs.json). Collection is complete; these
responses are not missing work and should not be regenerated.

Original parsing policy is `strict-letter-or-exact-option-echo-v1`. Rechecking
with `strict-letter-or-exact-option-echo-v2` changes zero responses. The original,
common-policy and strict-format reports are saved separately; valid trials are
not counts of correct predictions.

## Provenance

- Checkpoint: `Qwen/Qwen2.5-Omni-7B`
- Revision: `ae9e1690543ffd5c0221dc27f79834d0294cba00`
- Inference source SHA-256: `ac54aae2d8ad02a72066d26879cd459ef146404b8d07322bec2190196204245a`
- GPU array: `18549782`; final CPU check: `18549783`
- Archive: `qwen25-omni-full-results.zip` (22,549,547 bytes)
- Archive SHA-256: `8645f7e28807b85cce0161ea79e5494884c18fe7aeda72dd033f61706d3f1364`

The 17 hash-matched source files are preserved under
`provenance/unified-runs/qwen25-omni-full-v4/`. The unmodified raw ZIP will be
attached to the private GitHub release when the campaign update is published.
It contains original receipts, expanded predictions and cluster logs.

## Reproduce the verification

From the repository root, after obtaining the unmodified raw archive:

```bash
python3 irene-scripts/verify_unified_archive.py \
  --archive qwen25-omni-full-results.zip \
  --source provenance/unified-runs/qwen25-omni-full-v4 \
  --model qwen2.5-omni \
  --out /tmp/qwen25-omni-verification
```

The command writes compact audit and score JSONs outside the source archive.
See [audit.json](audit.json) for the machine-readable verification record.
Cross-model aggregation and substantive error analysis remain deferred until
the other full-run exports are verified under the same policy.
