# Ambiguity-Bench: paper companion

Code and paper materials for constructing, collecting, validating and evaluating
Ambiguity-Bench. The [full dataset (v1.0.0)](https://huggingface.co/datasets/oruk/ambiguity-bench-v1) is on Hugging Face. This
repository does not contain the recordings, full stimulus inventory, participant
records, annotations, or model weights.

The paper's evaluation uses **4,466 recordings from 124 speakers**:
**729 Contrast pairs (1,458 recordings)** and **3,008 Perception recordings**.
Both subsets are scored against resolved listener interpretations. Contrast
includes 126 pairs whose listener interpretations reverse the production
instructions. The fixed Balanced-80 sample retains its historical selection.
Compact saved predictions for all five models are included: 133,980 main-task
recording/condition/order slots, without transcripts, gold labels or raw provider
responses. Aggregate paper scores and provenance are included alongside them.

## Repository map

| Directory | Contents |
|---|---|
| `generation/` | Original corpus candidate mining, deterministic item authoring and validation tools, with historical protocol notes |
| `collection/production/` | Browser recording study and Express/PostgreSQL backend; synthetic demo inputs |
| `collection/perception/` | Listener study, balanced assignment, expert review, paired audits and adjudication/export tools |
| `preparation/` | Recording preparation, integrity checks, screening, metadata transformation and Hugging Face build/upload utilities |
| `experiments/` | Five-model inference, answer extraction, scoring, current partition analysis, diagnostics and tests |
| `evaluation/` | Compact companion scorer for new-model A/B predictions, using external reference files |
| `figures/` | Paper figures and derived plotting inputs |
| `reproduction/` | Figure regeneration scripts and provenance |
| `paper/` | Revised LaTeX paper and appendix material |
| `docs/` | Data boundary, reproduction instructions and availability record |

Component READMEs describe setup and commands. Work from the component directory
when following preserved historical commands.

## Start here

Use Python 3.11+ and Node.js 20+. The offline behavioral scorer uses the Python
standard library; plotting, model inference, browser applications and acoustic
analysis have their own dependency files. No command below starts a paid model
request or live participant study.

```bash
python3 scripts/check_release.py
make test-python
```

For browser applications, install the dependencies documented inside the
respective component, then run its tests or local demo. Production uploads are
disabled in the distributed configuration. Example items are synthetic and do
not belong to the benchmark.

See [docs/reproduction.md](docs/reproduction.md) for the workflow and
[docs/data-boundary.md](docs/data-boundary.md) for external inputs. The two public metadata files are
[Contrast](https://huggingface.co/datasets/oruk/ambiguity-bench-v1/resolve/v1.0.0/metadata/contrast/metadata.jsonl)
and [Perception](https://huggingface.co/datasets/oruk/ambiguity-bench-v1/resolve/v1.0.0/metadata/perception/metadata.jsonl).
Join the compact prediction CSVs on `recording_id`. The public release uses the
paper partition. Historical runners that verify archived inputs still require
the original files.

## Historical campaigns and current paper results

The inference campaigns used the original frozen dataset revision and partition.
The current 729-pair results rescore those saved predictions according to the
validated listener readings, without modifying audio, gold labels or predictions.
Archived inference sources retain their historical meaning. The current
behavioral analysis uses the `perceived` partition; historical acoustic analyses
remain explicitly historical. A fresh inference run and reproduction of saved
campaigns are different workflows.

## What can be reproduced

This repository preserves actual source files, including local collection and
adjudication code absent from the older GitHub commits. Source manifests record
the original repository revisions and packaged hashes. It does not recreate
missing historical evidence:

- Exact GPT-5 generation prompts and API generation logs were not found in the
  available sources. The item-development tools include earlier exploratory
  categories and deterministic templates; they do not regenerate the final
  expert-reviewed 280 items from scratch.
- The original published Balanced-80 scorer and historical selection script
  were not recovered. `evaluation/` provides a tested new companion scorer;
  it does not reproduce or replace that fixed selection.
- Full scoring requires the external reference metadata and saved prediction
  inputs. Compact predictions are included; the historical receipt-verifying
  analysis wrapper still uses the original external archives.
- Historical deployment reconstruction requires the original collection Git
  history in addition to the code snapshot.
- The paper's official COLING style and complete bibliography were not supplied.
  Use the original Overleaf project for compilation and the final page check.

The precise inventory is in [docs/availability.md](docs/availability.md). Dataset
publication, new inference, live collection and deployment are not performed by
installing or testing this repository.

## Licensing and citation

Oruk, Inc. releases the software it owns in this repository under the
[MIT License](LICENSE). This applies to Oruk-owned code only. Other contributors
retain rights to their work unless separately licensed. The manuscript,
figures, third-party materials, source corpora, trademarks and model weights
are outside this software grant. Dependencies retain their own terms.

The [dataset terms](https://huggingface.co/datasets/oruk/ambiguity-bench-v1/blob/v1.0.0/LICENSE.md)
allow use of the recordings for AI benchmarking. Oruk annotations and
dataset documentation are CC BY 4.0. The audio has separate terms that
exclude redistribution, training, voice cloning and speaker identification.

Marşan, B., Roll, N., & Yi, I. (2026). *Ambiguity-Bench* (v1.0.0)
[Data set]. Oruk, Inc. [Hugging Face](https://huggingface.co/datasets/oruk/ambiguity-bench-v1).
Cite the exact revision used. This citation identifies the dataset.
