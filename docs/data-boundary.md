# Data remain outside Git

The complete dataset will be published separately on Hugging Face. No dataset
upload or change to the existing Hugging Face release is part of this repository
assembly.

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

Historical source code may contain the original dataset identifier and pinned
revision. This is provenance, not a declaration that the final paper dataset has
already been republished at that identifier. The final Hugging Face location and
version will be wired up when the dataset release is prepared.
