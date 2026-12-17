# Paper figure reproduction

From the repository root:

```sh
python -m pip install -r reproduction/requirements.txt
python reproduction/redraw_all.py
```

The command writes all six PDF/PNG figures and validation manifests to
`build/figures/`. It uses the same maintained drawing code as the manuscript
graphics. It never requests model inference, accesses audio, or downloads the
dataset. Pass `--out /path/to/new/figures` to choose a fresh output directory.
The committed `figures/` files remain unchanged.

| Figure | Source | Verification |
|---|---|---|
| Statement/question contours | Four-example derived curves in `inputs/acoustics/` | Preserves measured coordinates, F0 values, and unvoiced gaps |
| Focus on *violence* | Same derived curves | Preserves word boundaries, elapsed time, relative RMS values and F0 |
| System workflow | `rebuild_workflow_figure.py` | Diagram of implemented inference/scoring stages |
| Category reading-ID F1 | `inputs/results/` aggregate reports | CSV/JSON agreement across 120 category cells |
| Input-condition comparison | Same aggregate reports | Category-macro F1 and pooled strict pair success |
| Transcript deltas | Same aggregate reports | All 40 numeric and displayed signed deltas checked against the frozen CSV |

These bundled numeric inputs are derived plotting inputs and aggregate model
results, not the speech dataset. The acoustic inputs cover only the two
same-speaker example pairs printed in the paper. Raw recordings, the full
sentence/item corpus, participant records, gold annotations, and model receipts
are not included. Example metadata retains only the paper pseudonym, pair and
recording identifiers, audio hashes and noise flags needed to verify these
plots. It excludes original local paths and recruitment identity information.

The aggregate partition manifest is deliberately minimized to post-partition
counts. Membership audits require external dataset metadata. The frozen
reading-ID F1 figure is secondary: item-specific identifiers do not balance
questions against statements or genuine against sarcastic interpretations.

## Acoustic extraction from externally supplied audio

`extract_example_acoustics.py` is a portable implementation of the documented
final figure extraction settings. It verifies external audio hashes and writes
the four curve CSVs to a new directory; it performs no network access. Supply
the original encoded audio as `<recording_id>.wav` under an external directory:

```sh
python -m pip install -r reproduction/requirements-acoustics.txt
python reproduction/extract_example_acoustics.py \
  --audio-root /path/to/external/audio --out build/extracted-acoustics
```

The final plots use pYIN at 16 kHz, 1,024-sample frames, 80-sample hops and
75–500 Hz, with no F0 interpolation. Focus-word RMS uses 512-sample frames and
is relative to preceding speech. Boundaries are approximate waveform/
spectrogram estimates, not forced alignment or auditory verification.

The original focus extraction code is retained as
`historical/compare_violence.py`, adapted to accept an external metadata file
and output directory. The earlier exploratory 2,048-frame, 60–500 Hz procedure
is described in `historical/README.md`; it is not used to regenerate the final
figure. The exact standalone historical command that created the final
question-contour pYIN intermediates was not found, so the portable extraction
helper is identified as a new implementation rather than a recovered script.

The portable helper was checked against the four existing source WAVs through
external temporary paths. Their hashes verified, and every regenerated CSV
field matched the frozen plotting inputs exactly, including F0, probabilities,
RMS levels, timestamps and voicing. The source audio remains outside this
repository. All six maintained redraws also reproduced the committed PDF bytes
exactly in the recorded environment; see `VALIDATION.json`.

`SOURCE_SNAPSHOT.json` records source and packaged hashes and the path/privacy
adaptations. Regeneration may produce different PDF bytes across plotting
versions; numeric-value equality and preserved coordinate arrays are checked
explicitly.
