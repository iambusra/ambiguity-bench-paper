# Reproduction workflows

## Collection and preparation

1. Review `generation/README.md` to distinguish the preserved exploratory tools
   from the final expert-reviewed materials. Supply licensed corpora separately.
2. Run the synthetic production demo in `collection/production/`. For an actual
   study, provide approved external stimuli and configure storage and study
   settings explicitly.
3. Run the perception application's tests and configure an external recording
   manifest. The listener and researcher interfaces are in
   `collection/perception/`.
4. Use `preparation/` to inspect audio integrity, record screening decisions and
   build external dataset artifacts. Dataset publishing utilities are included
   as source; testing the repository does not run them.

## Model inference and scoring

Read `experiments/README.md` and its component instructions. Local checkpoints
and API-backed inference have separate dependencies and explicit entry points.
GPU jobs are site-specific; inspect the Slurm settings before submission. There
is no automatic inference or model download in the root checks.

For reproducing the paper, use the saved-campaign behavioral analysis rather
than rerunning inference. Supply historical reference metadata and original
campaign archives externally, then use `--scope behavior --partition perceived`.
Preserve historical input revisions when reproducing saved campaign scores.
Do not replace the fixed Balanced-80 selection or alter predictions to fit the
new analysis partition.

The primary counts are 729 Contrast pairs and 3,008 Perception recordings. Pair
accuracy tests both recordings in one option order; strict success tests both
recordings in both orders. Reading-ID macro F1 is secondary and does not balance
semantic classes across items. See the paper and the metric documentation for
invalid-response and answer-order denominators.

## Figures and paper

Follow `reproduction/README.md` for figure regeneration from saved derived
measurements and aggregate scores. This is independent of model inference.
The paper source is in `paper/`; the original official COLING style and full
bibliography are external compilation dependencies. Exact pagination of the
revised main text has not been verified in this environment.

## Validation record

`VALIDATION.md` records commands actually run on this assembled repository and
their outcomes. Unit tests use synthetic fixtures; opt-in checks that need
external data are distinguished from executed tests. Passing code tests does
not establish participant consent, dataset completeness, live deployment or
successful remote model inference.
