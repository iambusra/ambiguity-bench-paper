# Data remain outside Git

The [full dataset](https://huggingface.co/datasets/oruk/ambiguity-bench-v1) is distributed separately.
See the [license scope](../README.md#licensing-and-citation) before use.

## Included

- Source code, dependency declarations, configuration templates and schemas.
- Synthetic fixtures for unit tests and non-uploading local demonstrations.
- Aggregate model scores, paper tables and figures.
- Compact model predictions with only recording ID, model, input condition,
  option order, parsed prediction and output status. These contain no gold,
  transcripts, options, requested readings or raw provider responses.
- Small derived plotting curves used in the paper's acoustic illustrations,
  where present. These are derived figure inputs, not recordings or the full
  benchmark's acoustic feature cache.
- Source hashes and configuration provenance that do not include credentials or
  recruitment records.

## External inputs

| Input | Used by |
|---|---|
| Full reviewed stimuli, contexts and interpretation paraphrases | Production collection and item validation |
| Recordings and recording-level reference metadata | Screening, listener collection and model evaluation |
| Requested/perceived labels, pair membership and label provenance | Dataset preparation and scoring |
| Saved model responses and original campaign archives | Exact offline result reproduction |
| Acoustic feature/word-profile caches | Historical acoustic/exploratory analyses |
| Consent evidence, exclusion policies and collection history | Authorized internal preparation and provenance audits |
| Third-party corpus files | Historical candidate-mining tools |

Reference metadata include transcripts and annotations even when they contain no
audio. They remain external dataset inputs. Model prediction archives can contain
those same fields and are not bundled indiscriminately.

Use an external directory for these artifacts. Where supported by the experiment
tools, `AMBIGUITY_DATA_ROOT` or `--data-root` selects it. Component documentation
describes the exact historical tree and separate archive-root argument. Do not
point a preparation command at the repository itself as its output directory.

The public v1.0.0 release contains the paper's 729 Contrast pairs and 3,008
Perception recordings. Historical sources refer to the earlier 603-pair
partition. Preserve those references for original campaign reproduction.
The public export removes ancillary tags from 39 WAV files. Their container
hashes differ while the audio samples are unchanged. Use the public checksums
for the public files and join model outputs by recording ID.
