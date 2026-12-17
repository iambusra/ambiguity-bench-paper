#!/usr/bin/env python3
"""Redraw the two verified introduction examples without changing measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ambiguity-intro-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "ambiguity-intro-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#0072B2", "#D55E00"
STYLES = {"r1": (BLUE, (0, (4, 2))), "r2": (ORANGE, "-")}
SOURCE_FILES = (
    "verified_pairs.json",
    "statement_question_measurements.json", "violence_measurements.json",
    "qvs_058_speaker_0077_r1.csv", "qvs_058_speaker_0077_r2.csv",
    "cf_005_speaker_0077_r1.csv", "cf_005_speaker_0077_r2.csv",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def checked_line(ax, x, y, label, reading, width=1.4):
    color, style = STYLES[reading]
    line, = ax.plot(x, y, color=color, linestyle=style,
                    linewidth=width, label=label, zorder=3)
    if not np.array_equal(line.get_xdata(), np.asarray(x), equal_nan=True):
        raise ValueError("Plot changed a source time coordinate")
    if not np.array_equal(line.get_ydata(), np.asarray(y), equal_nan=True):
        raise ValueError("Plot changed a source measurement or missing-value gap")
    return line, {
        "reading": reading, "legend_label": label, "points": len(x),
        "missing_y_points": int(np.isnan(np.asarray(y)).sum()),
        "x_sha256": array_sha(x), "y_sha256": array_sha(y),
        "source_arrays_preserved": True, "color": color,
        "line_style": "dashed" if reading == "r1" else "solid",
    }


def style_axis(ax):
    ax.set_facecolor("#FCFCFC")
    ax.grid(axis="y", color="#E5E7E9", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4, labelsize=7.6)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        ax.spines[name].set_color("#BFC5C9")


def header(fig, title, handles, labels):
    fig.text(0.56, 0.975, title, ha="center", va="top", fontsize=9.5)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 0.90),
               ncol=2, frameon=False, fontsize=7.7, handlelength=2.2,
               columnspacing=1.5, handletextpad=0.6)


def save_checked(fig, out, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for text in fig.findobj(match=matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if box.x0 < canvas.x0 - 0.5 or box.x1 > canvas.x1 + 0.5 or box.y0 < canvas.y0 - 0.5 or box.y1 > canvas.y1 + 0.5:
            raise ValueError(f"Figure would clip text: {text.get_text()!r}")
    for extension in ("pdf", "png"):
        kwargs = {"metadata": {"CreationDate": None}} if extension == "pdf" else {}
        fig.savefig(out / f"{stem}.{extension}", dpi=300, facecolor="white", **kwargs)
    result = {"inches": list(fig.get_size_inches()), "png_dpi": 300,
              "axes": len(fig.axes), "text_within_canvas": True}
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "inputs/acoustics")
    parser.add_argument("--out", type=Path, default=HERE.parent / "build/figures")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    before = {name: sha(source / name) for name in SOURCE_FILES}
    qvs = json.loads((source / "statement_question_measurements.json").read_text())
    focus = json.loads((source / "violence_measurements.json").read_text())
    pairs = json.loads((source / "verified_pairs.json").read_text())["records"]
    for item, info in (("qvs_058", qvs), ("cf_005", focus)):
        if info["pair_id"] != item or info["speaker_id"] != "speaker_0077":
            raise ValueError("Unexpected source example")
        records = [r for r in pairs if r["pair_id"] == item and r["speaker_id"] == "speaker_0077"]
        if len(records) != 2 or {r["label"] for r in records} != {"r1", "r2"}:
            raise ValueError("Verified example pair is incomplete")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "text.color": "#30383D", "axes.labelcolor": "#30383D",
        "xtick.color": "#626B72", "ytick.color": "#626B72",
        "axes.linewidth": 0.65, "axes.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.solid_capstyle": "round",
    })

    # The CSV already stores the original onset-relative time coordinates.
    fig, ax = plt.subplots(figsize=(3.25, 2.25))
    handles, curves = [], []
    for reading, label in (("r1", "Statement"), ("r2", "Question")):
        record = next(r for r in qvs["records"] if r["label"] == reading)
        data = pd.read_csv(source / record["pitch_csv"])
        original_window = ((data.time >= record["speech_onset_s"])
                           & (data.time <= record["speech_offset_s"] + 0.02))
        if not original_window.all():
            raise ValueError("Stored QVS CSV differs from the original plotted time window")
        line, audit = checked_line(ax, data.time_from_onset_s, data.f0, label, reading)
        handles.append(line)
        curves.append({**audit, **record, "source_csv": record["pitch_csv"]})
    style_axis(ax)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(100, 455)
    ax.set_yticks([100, 200, 300, 400])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Pitch (F0, Hz)", labelpad=5)
    ax.set_xlabel("Time from speech onset (s)", labelpad=5)
    header(fig, "“we have a problem”", handles, ["Statement", "Question"])
    fig.subplots_adjust(left=0.18, right=0.975, bottom=0.23, top=0.735)
    qvs_validation = {"curves": curves, **save_checked(fig, out, "statement-question")}

    # Keep only the existing in-word samples, with their original elapsed times.
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 2.35))
    handles, curves = [], []
    for reading, label in (("r1", "Not focused"), ("r2", "Focused")):
        record = next(r for r in focus["measurements"] if r["label"] == reading)
        data = pd.read_csv(source / record["csv"])
        word = data[data.in_word]
        if word.empty or word.word_time_s.min() < -1e-12:
            raise ValueError("Invalid stored word window")
        if not np.allclose(word.word_time_s, word.recording_time_s - record["word_start_s"], atol=1e-12, rtol=0):
            raise ValueError("Stored word times differ from the fixed source boundary")
        line, pitch_audit = checked_line(axes[0], word.word_time_s, word.f0_hz, label, reading)
        _, level_audit = checked_line(axes[1], word.word_time_s, word.relative_rms_db,
                                     label, reading, width=1.25)
        handles.append(line)
        curves.append({"reading": reading, "source_csv": record["csv"],
                       "recording_id": record["recording_id"], "audio_sha256": record["audio_sha256"],
                       "word_start_s": record["word_start_s"], "word_end_s": record["word_end_s"],
                       "pitch": pitch_audit, "relative_level": level_audit})
    for ax in axes:
        style_axis(ax)
        ax.set_xlim(0, 0.75)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
    axes[0].set_ylabel("Pitch (F0, Hz)", labelpad=4)
    axes[0].set_ylim(115, 165)
    axes[0].set_yticks([120, 140, 160])
    axes[1].set_ylabel("Relative level (dB)", labelpad=3)
    axes[1].set_ylim(-35, 8)
    axes[1].set_yticks([-30, -20, -10, 0])
    header(fig, "“violence”", handles, ["Not focused", "Focused"])
    fig.supxlabel("Time from word onset (s)", x=0.56, y=0.095, fontsize=8)
    fig.subplots_adjust(left=0.18, right=0.975, bottom=0.25, top=0.735, wspace=0.78)
    focus_validation = {"curves": curves, **save_checked(fig, out, "violence")}

    after = {name: sha(source / name) for name in SOURCE_FILES}
    if before != after:
        raise ValueError("A source measurement or metadata file changed")
    manifest = {
        "arguments": {"source": str(source), "out": str(out)},
        "source_sha256": before, "source_files_unchanged": True,
        "script_sha256": sha(Path(__file__)),
        "python": platform.python_version(), "matplotlib": matplotlib.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
        "plotting_only": True, "new_audio_extraction": False,
        "interpolation": False, "time_warping": False,
        "level_normalization": focus["level_method"],
        "speaker": "speaker_0077", "qvs_058": qvs_validation, "cf_005": focus_validation,
        "output_sha256": {f"{stem}.{ext}": sha(out / f"{stem}.{ext}")
                          for stem in ("statement-question", "violence") for ext in ("pdf", "png")},
    }
    (out / "intro_plot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(out), "source_files_unchanged": True,
                      "qvs_points": [r["points"] for r in qvs_validation["curves"]],
                      "focus_points": [r["pitch"]["points"] for r in focus_validation["curves"]]}))


if __name__ == "__main__":
    main()
