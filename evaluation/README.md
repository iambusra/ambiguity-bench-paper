# Compact sample scorer

This is a **new companion scorer**, implemented for this code repository from
the paper's compact evaluation contract. The exact historical `score.py` and
Balanced-80 selection script were not recovered. This implementation does not
claim source identity, historical reproduction or verified equivalence to the
existing Hugging Face scorer. It does not select or regenerate Balanced-80.

The [Balanced-80 reference](https://huggingface.co/datasets/oruk/ambiguity-bench-balanced-80)
uses the default column names below. The [full dataset](https://huggingface.co/datasets/oruk/ambiguity-bench-v1)
uses reading IDs and two evaluation views. Its Perception view is outside
this paired scorer's scope.
The reference file remains external. JSONL needs only Python 3.11+; Parquet also
requires `pyarrow`. Showing `--help` never imports `pyarrow` or reads data.

```bash
python evaluation/score.py predictions.jsonl --data /path/to/reference.jsonl
```

Each prediction line is an object with a nonempty string `id` and uppercase
`prediction` (`A` or `B`). Reference rows have `id`, `pair_id`, `category` and
`answer`, each a nonempty string; `answer` must be uppercase `A` or `B`. For
Parquet use `--data /path/to/test.parquet`. Alternative column names can be
mapped without modifying files:

```bash
python evaluation/score.py predictions.jsonl --data /path/to/test.parquet \
  --id-column recording_id --pair-column pair \
  --category-column ambiguity_type --answer-column gold \
  --output /path/to/aggregate-report.json
```

Both recordings in a pair must use the same displayed option order. Each
Contrast pair must contain exactly two distinct recordings in one category,
with one A and one B reference answer. Duplicate, missing, unknown or invalid
prediction entries are rejected before any score is reported. This validator
rejects invalid outputs; it does not treat them as incorrect in a partially
completed full-benchmark campaign. The archived full-benchmark scoring tools
under `experiments/` retain that separate protocol.

The report gives recording and pair counts, recording accuracy, category-level
recording accuracy and both-correct pair accuracy, all on a 0–100 scale. Pair
accuracy is pooled over pairs; recording accuracy is pooled over recordings.
Only the supplied option order is evaluated. It reports neither strict success
over two orders nor answer-order agreement, and an 80-recording file is not
assumed to be the frozen Balanced-80 sample solely because of its size.

Inputs are read-only. An optional JSON report contains aggregate scores and
counts, with no recording identifiers or gold-label export. The scorer makes
no network requests, model calls or dataset downloads. Tests contain only
synthetic in-memory examples:

```bash
python -m unittest discover -s evaluation -p 'test_*.py'
```
