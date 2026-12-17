from pathlib import Path
import hashlib
import json
import subprocess
import zipfile

import argparse

parser = argparse.ArgumentParser(description="Historical 2,048-frame example acoustics; not final-paper F0 settings")
parser.add_argument('--metadata', type=Path, required=True, help='External original campaign ZIP or metadata JSONL')
parser.add_argument('--specs', type=Path, required=True, help='External JSON array: pair_id, speaker_id, label, audio_path')
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
ARCHIVE = args.metadata
member = 'frozen-source/release-metadata/contrast/metadata.jsonl'
if ARCHIVE.suffix == '.zip':
    with zipfile.ZipFile(ARCHIVE) as z:
        rows = [json.loads(x) for x in z.read(member).decode().splitlines()]
else:
    rows = [json.loads(x) for x in ARCHIVE.read_text().splitlines() if x.strip()]
specs = [(r['pair_id'], r['speaker_id'], r['label'], Path(r['audio_path']))
         for r in json.loads(args.specs.read_text())]

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

selected = []
for pair, speaker, label, path in specs:
    candidates = [r for r in rows if r['pair_id'] == pair and r['speaker_id'] == speaker and r['label'] == label]
    assert len(candidates) == 1, (pair, speaker, label)
    r = dict(candidates[0])
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == r['audio_sha256'], (path, sha, r['audio_sha256'])
    info = sf.info(path)
    stem = f'{speaker}_{pair}_{label}'
    pitch_path = OUT / (stem + '_pitch.csv')
    intensity_path = OUT / (stem + '_intensity.csv')
    y, sr = sf.read(path, dtype='float64')
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, voiced, probability = librosa.pyin(y, sr=16000, fmin=60, fmax=500,
        frame_length=2048, hop_length=80, fill_na=np.nan)
    times = librosa.times_like(f0, sr=16000, hop_length=80)
    pd.DataFrame({'time_s':times, 'f0_hz':f0, 'voiced':voiced,
                  'voiced_probability':probability}).to_csv(pitch_path, index=False)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=80)[0]
    intensity_db = 20*np.log10(np.maximum(rms, 1e-8))
    pd.DataFrame({'time_s':librosa.times_like(rms, sr=16000, hop_length=80),
                  'intensity_dbfs':intensity_db}).to_csv(intensity_path, index=False)
    r.update(source_audio_path=str(path), verified_sha256=sha, duration_s=info.duration,
             sample_rate=info.samplerate, channels=info.channels,
             pitch_csv=str(pitch_path), intensity_csv=str(intensity_path))
    selected.append(r)
    print(stem, round(info.duration, 3), 's', 'noise_flag', r['noisy_but_understandable'])

record = {
    'dataset_repo': 'oruk/ambiguity-bench-release-candidate',
    'dataset_revision': '835d1459a698eccf884541d6bbba151296b0979c',
    'metadata_source': str(ARCHIVE),
    'metadata_member': member if ARCHIVE.suffix == '.zip' else None,
    'librosa_version': librosa.__version__,
    'pitch_settings': {'method': 'librosa.pyin', 'time_step_s': 0.005, 'floor_hz': 60, 'ceiling_hz': 500, 'frame_samples':2048, 'analysis_sample_rate':16000, 'plot_minimum_voiced_probability':0.1},
    'intensity_settings': {'method':'RMS amplitude, 20*log10(RMS)', 'frame_samples':512, 'hop_samples':80, 'analysis_sample_rate':16000, 'calibrated_spl':False},
    'records': selected,
}
(OUT / 'verified_pairs.json').write_text(json.dumps(record, indent=2, ensure_ascii=False))
