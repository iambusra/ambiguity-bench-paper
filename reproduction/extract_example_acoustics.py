#!/usr/bin/env python3
"""Extract the documented final-paper curves from four external audio files.

This portable helper implements the recorded 1,024-frame extraction settings;
it is not represented as the recovered historical question-extraction command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, required=True,
                        help="External directory containing <recording_id>.wav")
    parser.add_argument("--out", type=Path, required=True,
                        help="New directory for extracted curve CSVs and plot metadata")
    args = parser.parse_args()
    source = here / "inputs/acoustics"
    out = args.out.resolve()
    if out == source.resolve():
        parser.error("Choose a new output directory, not the frozen input directory.")
    rows = json.loads((source / "verified_pairs.json").read_text())["records"]
    files = {}
    for row in rows:
        path = args.audio_root / (row["recording_id"] + ".wav")
        if not path.is_file():
            parser.error(f"Missing external audio: {path.name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["audio_sha256"]:
            parser.error(f"Audio hash differs from the frozen example: {path.name}")
        files[row["recording_id"]] = path

    # Optional extraction dependencies are imported after CLI/input validation.
    import librosa
    import numpy as np
    import pandas as pd
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=True)
    for name in ("verified_pairs.json", "statement_question_measurements.json", "violence_measurements.json"):
        shutil.copyfile(source / name, out / name)
    qvs = json.loads((source / "statement_question_measurements.json").read_text())
    focus = json.loads((source / "violence_measurements.json").read_text())
    for row in qvs["records"] + focus["measurements"]:
        audio, sr = sf.read(files[row["recording_id"]], dtype="float64")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        y = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        f0, voiced, probability = librosa.pyin(
            y, sr=16000, fmin=75, fmax=500, frame_length=1024,
            hop_length=80, fill_na=np.nan,
        )
        times = librosa.times_like(f0, sr=16000, hop_length=80)
        if "speech_onset_s" in row:
            frame = pd.DataFrame({"time": times, "f0": f0, "p": probability})
            frame = frame[(frame.time >= row["speech_onset_s"]) &
                          (frame.time <= row["speech_offset_s"] + 0.02)].copy()
            frame["time_from_onset_s"] = frame.time - row["speech_onset_s"]
            frame.to_csv(out / row["pitch_csv"], index=False)
        else:
            start, end = row["word_start_s"], row["word_end_s"]
            context = audio[round(row["preceding_speech_start_s"] * sr):round(start * sr)]
            if context.size == 0:
                raise ValueError("Empty preceding-speech reference interval")
            reference = float(20 * np.log10(np.sqrt(np.mean(context ** 2))))
            rms = librosa.feature.rms(y=y, frame_length=512, hop_length=80)[0]
            frame = pd.DataFrame({
                "recording_time_s": times, "f0_hz": f0, "voiced": voiced,
                "voiced_probability": probability,
                "relative_rms_db": 20 * np.log10(np.maximum(rms, 1e-8)) - reference,
            })
            frame["word_time_s"] = frame.recording_time_s - start
            frame["in_word"] = (frame.recording_time_s >= start) & (frame.recording_time_s <= end)
            frame.to_csv(out / row["csv"], index=False)
    (out / "extraction_manifest.json").write_text(json.dumps({
        "implementation": "portable final-settings extraction helper",
        "librosa": librosa.__version__, "sample_rate": 16000,
        "pitch_frame_samples": 1024, "hop_samples": 80,
        "pitch_range_hz": [75, 500], "rms_frame_samples": 512,
        "audio_hashes_verified": True, "raw_audio_included": False,
        "interpolation": False, "time_warping": False,
    }, indent=2) + "\n")
    print(f"Extracted four verified example curves to {out}")


if __name__ == "__main__":
    main()
