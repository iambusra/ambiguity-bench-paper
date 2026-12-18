# External data contract

`AMBIGUITY_DATA_ROOT` (or `--data-root`) points to local reference inputs. Keep
this outside the Git checkout. The directory has `release-metadata/` and
`legacy/` children as shown in README.md. Missing files fail clearly before
model inference, and the maintained runner never fetches historical data from
private GitHub.

The two reference JSONL files preserve the historical 603-pair / 3,260-recording
membership used by the original campaigns, at HF revision
`835d1459a698eccf884541d6bbba151296b0979c`. Main metadata fields include
`recording_id`, `audio_sha256`, `audio_bytes`, `audio_locator`, `text`,
`interpretation_1`, `interpretation_2`, `label`, `speaker_pair_id`, `speaker_id`,
`pair_id`, and `category`. The maintained selection validates size, duplicate
identifiers, label values, pair structure, and frozen file hashes. Do not
substitute rewritten 729-pair metadata for these historical campaign inputs.

`legacy/` contains four original historical selection/reference JSON files:
`inputs.json`, `gold.json`, `pilot.json`, and `core.json`. These retain the
separate sarcasm cohorts and are not additional source recordings.

The current 729-pair paper partition is derived by
`irene-scripts/evaluation_partition.py`: same speaker, item, lexical items and
option paraphrases, with opposite listener labels. Reversed requested/perceived
pairs are eligible. All other recordings enter Perception. Rescoring changes
membership only and first verifies saved original scores.

Saved-run reproduction additionally requires the four original response
archives listed in README.md. These contain model decisions and may contain
dataset-derived prompts; they are not committed. Acoustic analysis additionally
requires hash-matched `acoustic_features.jsonl`, and exploratory analysis needs
`word_profiles.json`. No acoustic extraction or model calls occur during the
behavior-only workflow.

For new evaluations, use the [public v1.0.0 dataset](https://huggingface.co/datasets/oruk/ambiguity-bench-v1).
Its metadata indexes are under `metadata/{contrast,perception}/metadata.jsonl`.
Use `recording_id` to join the compact CSVs and `speaker_pair_id` for Contrast.
This release already applies the perceived partition. The historical files above
remain necessary for archive validation.
