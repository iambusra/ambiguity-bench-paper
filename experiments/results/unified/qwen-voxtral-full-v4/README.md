# Original Qwen2-Audio and Voxtral full-run export

The original `qwen-voxtral-full-results.zip` is preserved without modification.
Its compact metadata, manifests, scores and collection reports are copied here
byte-for-byte. Full expanded predictions remain inside the original ZIP attached
to the private GitHub release.

| Model | Expanded trials | Distinct requests | Originally valid trials | Originally invalid trials |
|---|---:|---:|---:|---:|
| Qwen2-Audio | 27,572 | 19,250 | 27,391 | 181 |
| Voxtral | 27,572 | 19,250 | 27,117 | 455 |

The counts describe collection and answer-format validity, not accuracy.
Original parsing policy is `strict-letter-or-exact-option-echo-v1`.
No scores or predictions have been recalculated into replacement result files.

The export contains expanded predictions, manifests, collection reports and
scores; raw request receipts are not included. Verification confirms complete
exported trial coverage, labels, grouping, request identities and reproduction
of the original score reports. It does not independently reparse raw answers
or perform a policy-v2 rescore. Those original receipts remain on the cluster.

## Provenance

- Archive size: 3,402,128 bytes.
- Archive SHA-256: `7994ef526e41d42c51aee9ce50de6435a2d8da9d725a8387fa660670fa8bf3dc`.
- Inference source SHA-256: `eb563076f0cfb07830a455ed40933078f4685d75ac3a0e827be225bde8fefa6c`.
- Exact frozen source: `provenance/unified-runs/qwen-voxtral-full-v4/` (16 files).
- GPU arrays: Qwen `18542461`, Voxtral `18542462`; CPU check `18542463`.
- `original-members.sha256.json` records each original ZIP member's checksum.

## Reproduce the export verification

From the repository root, with the original release asset downloaded:

```bash
python3 irene-scripts/verify_unified_export.py \
  --archive qwen-voxtral-full-results.zip \
  --source provenance/unified-runs/qwen-voxtral-full-v4 \
  --out /tmp/qwen-voxtral-export-audit.json
```

The verifier writes a new audit only and refuses to overwrite an existing audit.
Original input files remain unchanged.
