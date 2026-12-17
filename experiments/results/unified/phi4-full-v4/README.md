# Phi-4 Multimodal full run

The original `phi4-full-results.zip` was verified offline against all 17 frozen
source files used by the campaign. Original responses and score files are
preserved, including invalid outputs. No model inference or audio access was
needed for verification.

| Check | Result |
|---|---:|
| Distinct requests | 19,250 / 19,250 |
| Expanded trials | 27,572 / 27,572 |
| Originally valid expanded trials | 27,237 |
| Originally invalid expanded trials | 335 |
| Distinct requests with invalid output | 307 |
| Requests finishing at EOS | 19,152 |
| Requests reaching the generation length limit | 98 |
| Worker 0 requests | 9,761 |
| Worker 1 requests | 9,489 |

The 307 invalid requests include 98 truncated generations and 209 finished
responses outside the accepted answer format. Shared request aliases account
for the difference between 307 requests and 335 expanded trial slots. These
outputs remain invalid in the fixed denominators and have not been regenerated
or relabeled.

All raw receipt checksums, worker assignments, request identities, labels and
answer orders match the source metadata. Audio features are present for all
18,640 audio-bearing requests and absent for all 610 text-only requests.
Original saved scores reproduce from the receipts.

The original parsing policy is `strict-letter-or-exact-option-echo-v2`.
Common-policy verification therefore changes zero predictions. The separately
named strict-format comparison is retained alongside the original reports.
Answer validity is not predictive accuracy.

## Provenance

- Checkpoint: `microsoft/Phi-4-multimodal-instruct`.
- Revision: `93f923e1a7727d1c4f446756212d9d3e8fcc5d81`.
- Inference source SHA-256: `d3e4dfd31bcbdff8162ecc8ad581b2b4a91f14e8c430546daa9de1d4e3b8fddc`.
- GPU array: `18550381`; final CPU check: `18550382`.
- Raw archive size: 23,678,686 bytes.
- Raw archive SHA-256: `309badcd4a61edf87a1d63d91ff1ff1a5c94321bd45f60c2f1f524866826e380`.
- Exact frozen source: `provenance/unified-runs/phi4-full-v4/`.

Original compact metadata and `scores-original.json` match their ZIP members
byte-for-byte. The unmodified ZIP and the previously prepared OpenAI pilot
package are recorded in [archives.json](archives.json) and attached to the
[private Phi-4 release](https://github.com/iambusra/ambiguity-bench-model-experiments/releases/tag/unified-phi4-openai-pilot-2026-11-17).
Earlier release assets and tags remain unchanged.

## Reproduce verification

From the repository root, with the original raw ZIP downloaded:

```bash
python3 irene-scripts/verify_unified_archive.py \
  --archive phi4-full-results.zip \
  --source provenance/unified-runs/phi4-full-v4 \
  --model phi4 \
  --out /tmp/phi4-full-verification
```

See [audit.json](audit.json) for the compact verification record. This completes
collection of the four local models; substantive comparisons and error analysis
remain separate from preservation and verification.
