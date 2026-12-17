> Companion adaptation: reference metadata are external. Pass `--data-root`
> or set `AMBIGUITY_DATA_ROOT`, as described in `../../README.md` and
> `../../EXTERNAL_INPUTS.md`. Raw archive inputs are not bundled. The historical
> source-package descriptions below refer to the original repository.

# Offline model error analysis

This package analyzes five completed model runs on 4,466 main-task recordings,
including both input-option orders. It supports the revised perceived-reading
partition for behavioral analysis and preserves the historical November
partition for reproducing the acoustic analyses. It reads saved predictions
and, for acoustic analyses, existing measurements. It does not download recordings, load
model weights, call providers, or run new inference.

The five models are Qwen2-Audio, Voxtral Mini, Qwen2.5-Omni, Phi-4 Multimodal
and GPT-Realtime-2.1. Historical sarcasm diagnostics and organizer-model results
are excluded. Input experiments are pinned to commit
`887c18bd4dbafb55280a76ca7e3848cfe264b9da`, dataset revision
`835d1459a698eccf884541d6bbba151296b0979c`.

## Inputs

Use Python 3.11 or later. Install `requirements.txt` for the blog analysis or
`requirements-exploratory.txt` for all included exploratory modules.

The checkout supplies reference metadata and scores under `provenance/` and
`results/unified/`. Provide these original local export archives in an archive
directory, retaining the names below:

```text
qwen-voxtral-full-results.zip
qwen25-omni-full-results.zip
phi4-full-results.zip
realtime-complete/realtime-complete-results.zip
```

The archives are preserved in the private GitHub releases linked from
[the results record](../../results/unified/README.md). They are not downloaded
automatically. The preparation step checks every main-task trial against the
frozen metadata and saved category scores, preserving original predictions.

For the historical `blog` and `exploratory` scopes, also supply the saved
`acoustic_features.jsonl` cache. It must cover the same
4,466 recording IDs and contain matching audio SHA-256 hashes. The exploratory
scope additionally requires `word_profiles.json`, containing the existing word
timings and aligned measurements. These derived caches are explicit external
inputs; they are not bundled here. The analysis does not extract or regenerate
them. Their hashes are recorded in the generated run manifest.

## Run

From the experiment repository root:

```bash
python analysis_tools/error_analysis/run_analysis.py \
  --repository . \
  --archive-root /path/to/saved-export-archives \
  --scope behavior \
  --partition perceived \
  --workspace analysis_tools/error_analysis/runs/perceived-behavior
```

The `behavior` scope uses only the Python standard library and needs no acoustic
cache. It generates harmonized predictions,
semantic recall, answer-order diagnostics, pair outcomes, comparisons across input
conditions, example candidates, and category-macro F1. Its default partition is
`perceived`: 729 Contrast pairs (1,458 recordings) and 3,008 Perception recordings.
Both opposite perceived readings qualify, including pairs reversed relative to
their requested readings. Use `--partition historical` to generate these same
behavioral reports under the original 603-pair partition.

Before either partition is written, preparation verifies all archived predictions
against the original metadata and reproduces the original saved scores under
their historical views. The maintained stdlib helper
`irene-scripts/evaluation_partition.py` then assigns analysis membership in fresh
output copies. It changes no predictions, gold labels, request identities, source
manifests, archives, or original scores. `data/analysis-partition.json` records the
helper's audit, file hashes, arguments, and the historical source-check partition;
`run-manifest.json` records the selected scope, partition, and executed code hashes.

The existing acoustic workflow remains available:

```bash
python analysis_tools/error_analysis/run_analysis.py \
  --repository . \
  --archive-root /path/to/saved-export-archives \
  --acoustic-features /path/to/acoustic_features.jsonl \
  --workspace analysis_tools/error_analysis/runs/blog
```

The default `blog` scope uses the historical partition and generates:

- Validated, harmonized predictions for 133,980 main-task order slots.
- Interpretation-label mappings and category summaries.
- Semantic recall, answer-order flips, paired outcomes and input comparisons.
- Category-macro F1 and separately labelled meaning-aligned diagnostics.
- Matched rising/nonrising statement analyses, noise and tracker sensitivity,
  and paired crossed-bootstrap intervals.

For the broader existing-data analyses:

```bash
python analysis_tools/error_analysis/run_analysis.py \
  --repository . \
  --archive-root /path/to/saved-export-archives \
  --acoustic-features /path/to/acoustic_features.jsonl \
  --word-profiles /path/to/word_profiles.json \
  --scope exploratory \
  --workspace analysis_tools/error_analysis/runs/exploratory
```

This also runs question-contour comparisons, shared errors, conditional cue
associations, focus-target timing analyses and sarcasm timing analyses. Results
are written beside their modules inside the workspace; F1 summaries are under
`reports/`. Choose a new or empty workspace for each run. The `runs/` directory
is ignored by Git, and original exports are never rewritten.

The `blog` and `exploratory` scopes accept only `--partition historical`.
Their acoustic cohorts and historical checks have not been adapted to the revised
partition; requesting `perceived` with either scope fails before creating outputs.

The source modules retain their original relative layout and fixed random
seeds. The wrapper copies them into an isolated output workspace before
execution. Some individual modules perform analysis when imported; use the
wrapper rather than importing those modules as a library.

## Scoring and interpretation

Macro F1 first averages the two fixed benchmark interpretation-label F1 scores
within each category, then averages the four category scores equally. Both
answer-order slots contribute equally after mapping back from displayed
positions. Invalid answers remain false negatives; they are not a third gold
class. There is no universal 50-point chance baseline for macro F1.

Interpretation labels refer to different meanings across sentence items.
Therefore aggregate label F1 does not itself remove a preference for statements
or genuine readings. Question/statement and genuine/sarcastic diagnostics use
the audited semantic mapping. Position diagnostics include only recordings
valid in both orders and report that denominator explicitly.

Matched rising-statement rates are recall diagnostics, not macro F1: every
recording in that cohort has a supported statement label. Intervals describe
the paired change, not the two endpoint rates. These are exploratory analyses
of natural recordings with repeated speakers and sentences, approximate
acoustic measurements and multiple comparisons. They do not isolate a causal
effect of pitch or reveal a model's internal use of a cue. Accuracy intervals
must not be relabelled as F1 intervals.

The source report included some manually assembled leave-one-out and
between-model contrasts whose generators were not saved. This package does not
claim to regenerate those additional tables or the blog's interactive charts.

## Checks

```bash
python -m unittest discover -s analysis_tools/error_analysis -p 'test_*.py'
```

`source-provenance.json` and `validation.json` preserve the original November
packaging and reproduction record. Subsequent wrapper and preparation changes
add explicit partition selection and the behavior-only scope. Behavioral metric
definitions and the historical acoustic modules and random seeds are unchanged.
Current executed module hashes are recorded in each new run manifest.
