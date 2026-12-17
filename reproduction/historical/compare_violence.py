"""Reproduce a descriptive comparison of the word 'violence' in cf_005.

Run with the original audio paths in verified_pairs.json, or redraw from the
bundled CSV/JSON files with --redraw. No source recordings are modified.
"""
from pathlib import Path
import argparse
import os
import tempfile
import hashlib
import json
import shutil
import zipfile

import numpy as np
import pandas as pd
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ambiguity-paper-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "ambiguity-paper-cache"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / 'inputs/acoustics'
parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'build/violence-comparison')
parser.add_argument('--redraw', action='store_true')
parser.add_argument('--source', type=Path, help='External metadata JSON with source_audio_path values for recomputation')
args = parser.parse_args()
OUT = args.output_dir.resolve()
OUT.mkdir(parents=True, exist_ok=True)

if not args.redraw:
    import soundfile as sf
    import librosa
    if args.source is None:
        parser.error('--source external-metadata.json is required unless --redraw is used')
    source = json.loads(args.source.read_text())
    records = [r for r in source['records']
               if r['speaker_id'] == 'speaker_0077' and r['pair_id'] == 'cf_005']
    # Approximate boundaries inspected in the waveform and spectrogram. TDT ASR
    # independently confirms the transcript/terminal word, but its token timing
    # is too coarse for phonetic segmentation. These are not forced alignments.
    bounds = {'r1': (2.23, 2.96, 1.13), 'r2': (2.17, 2.89, 1.18)}
    measurements = []
    for r in records:
        audio = Path(r['source_audio_path'])
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == r['audio_sha256']
        y, sr = sf.read(audio, dtype='float64')
        if y.ndim > 1:
            y = y.mean(axis=1)
        start, end, speech_start = bounds[r['label']]
        word = y[round(start * sr):round(end * sr)]
        context = y[round(speech_start * sr):round(start * sr)]
        reference_db = float(20 * np.log10(np.sqrt(np.mean(context ** 2))))
        word_db = float(20 * np.log10(np.sqrt(np.mean(word ** 2))))
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        f0, voiced, probability = librosa.pyin(
            y16, sr=16000, fmin=75, fmax=500, frame_length=1024,
            hop_length=80, fill_na=np.nan)
        times = librosa.times_like(f0, sr=16000, hop_length=80)
        level = librosa.feature.rms(y=y16, frame_length=512, hop_length=80)[0]
        level_db = 20 * np.log10(np.maximum(level, 1e-8))
        d = pd.DataFrame({'recording_time_s': times, 'f0_hz': f0,
                          'voiced': voiced, 'voiced_probability': probability,
                          'relative_rms_db': level_db - reference_db})
        d['word_time_s'] = d['recording_time_s'] - start
        d['in_word'] = (d.recording_time_s >= start) & (d.recording_time_s <= end)
        filename = f"cf_005_speaker_0077_{r['label']}.csv"
        d.to_csv(OUT / filename, index=False)
        values = d.loc[d.in_word, 'f0_hz'].dropna()
        measurements.append(dict(
            label=r['label'], focus='action' if r['label'] == 'r1' else 'violence',
            word_start_s=start, word_end_s=end, duration_s=end - start,
            preceding_speech_start_s=speech_start,
            median_f0_hz=float(values.median()), mean_f0_hz=float(values.mean()),
            word_rms_dbfs=word_db, preceding_speech_rms_dbfs=reference_db,
            word_relative_rms_db=word_db-reference_db, csv=filename,
            recording_id=r['recording_id'], audio_sha256=r['audio_sha256'],
            source_audio_path=str(audio), noise_flag=r['noisy_but_understandable'],
            interpretation_1=r['interpretation_1'], interpretation_2=r['interpretation_2']))
    analysis = dict(
        dataset_repo=source['dataset_repo'], dataset_revision=source['dataset_revision'],
        split='contrast', pair_id='cf_005', speaker_id='speaker_0077',
        transcript='we ran away from violence',
        segmentation='Approximate waveform/spectrogram boundaries; not forced aligned or auditorily checked.',
        pitch_method='librosa.pyin; 16kHz; 1024-sample frames; 80-sample hops; 75–500Hz; default voiced/unvoiced decisions; no interpolation or manual F0 correction.',
        level_method='20log10(RMS), 512-sample frames, 80-sample hops; reference is RMS of preceding speech within the same recording. Uncalibrated amplitude, not SPL or direct perceived loudness.',
        comparison='Descriptive comparison of two tokens; no inferential statistics. Original duration retained; no time warping.',
        measurements=measurements)
    (OUT / 'violence_measurements.json').write_text(json.dumps(analysis, indent=2))
else:
    analysis = json.loads((ROOT / 'violence_measurements.json').read_text())
    for row in analysis['measurements']:
        if ROOT != OUT:
            shutil.copy2(ROOT / row['csv'], OUT / row['csv'])
    if ROOT != OUT:
        shutil.copy2(ROOT / 'violence_measurements.json', OUT / 'violence_measurements.json')

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
colors = {'r1': '#0072B2', 'r2': '#D55E00'}
labels = {'r1': 'Focus on action', 'r2': 'Focus on violence'}
for row in analysis['measurements']:
    d = pd.read_csv(OUT / row['csv'])
    w = d[d.in_word]
    axes[0].plot(w.word_time_s, w.f0_hz, color=colors[row['label']],
                 label=labels[row['label']], lw=2)
    axes[1].plot(w.word_time_s, w.relative_rms_db,
                 color=colors[row['label']], lw=1.6)
for ax in axes:
    ax.set_xlim(0, .75)
    ax.set_xlabel('Time from word onset (s)')
    ax.grid(axis='y', color='#e4e4e4', lw=.7)
axes[0].set_ylabel('Estimated F0 (Hz)')
axes[0].set_ylim(115, 165)
axes[1].set_ylabel('Relative RMS level (dB)')
axes[1].set_ylim(-35, 8)
fig.suptitle('“violence” with and without contrastive focus', y=.99, fontsize=13)
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5, .925),
           ncol=2, frameon=False, fontsize=10)
fig.text(.5, .012, 'Contrast · cf_005 · speaker_0077 · approximate word boundaries',
         ha='center', fontsize=8, color='#555555')
fig.subplots_adjust(left=.09, right=.98, bottom=.20, top=.77, wspace=.44)
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(OUT / f'violence_focus_comparison.{ext}', dpi=220, facecolor='white')
plt.close(fig)

for name in ['compare_violence.py', 'focus_references.bib', 'asr_timestamp_qa.json', 'verified_pairs.json']:
    p = ROOT / name
    if p.exists() and p.resolve() != (OUT / name).resolve():
        shutil.copy2(p, OUT / name)
readme = '''# Same-word comparison: violence

Actual Contrast pair cf_005, speaker_0077, “we ran away from violence”.
r1 contrasts running away with another response. r2 contrasts violence with
another source of danger. Both have participant-consensus opposing readings
and intended/perceived agreement. r1 carries a noisy_but_understandable flag.
Source audio hashes were checked against frozen Contrast metadata. Dataset
revision, IDs, exact interpretation options and source paths are in JSON.

The figures compare the SAME word with versus without contrastive focus.
Its lexical stress is not being removed in the nonfocused condition.

Word bounds were estimated by waveform/spectrogram inspection and are
provisional, not forced aligned or auditorily checked. Offline Parakeet TDT
independently produced the correct transcript and a coarsely corresponding
terminal word interval; its 80ms token emissions are not phonetic boundaries.
The figures retain actual time from estimated word onset, with no duration
normalization, time warping or F0 interpolation. Unvoiced frames are gaps.

Pitch: librosa.pyin at 16kHz, 1024-sample frames, 80-sample hops, 75–500Hz,
using its default voiced/unvoiced decisions. A separate normalized
autocorrelation check at several vowel locations supported the observed
F0 difference. RMS amplitude: 512-sample frames, 80-sample hops, in dB
relative to the RMS of preceding speech within each recording. This controls
constant recording gain; it is not calibrated SPL or perceived loudness.

These two tokens show higher F0 and greater relative amplitude on violence
in the violence-focus reading. Estimated word durations are similar (~0.7s).
Do not claim duration lengthening from this pair. These are descriptive token
measurements, not population-level effects. Inspect boundaries against audio
before treating the durations as publication-ready phonetic measurements.

Recompute from explicit external paths: python compare_violence.py --source external-metadata.json --output-dir rebuilt
Redraw from bundled measurements: python compare_violence.py --redraw --output-dir redrawn
Dependencies: numpy, pandas, matplotlib; recomputing also needs librosa and
soundfile, original audio, and verified_pairs.json from the source preparation.
No raw audio is bundled. No source file has been modified.
'''
(OUT / 'README.md').write_text(readme)
with zipfile.ZipFile(OUT / 'violence_focus_materials.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.suffix != '.zip':
            z.write(p, p.name)
print(json.dumps(analysis['measurements'], indent=2))
