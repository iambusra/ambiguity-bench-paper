#!/usr/bin/env python3
"""Rebuild three accessible manuscript figures from immutable saved results.

Only figures, value-check CSVs and a rendering manifest are written. This script
does not call models, access audio, alter metrics, or modify the source results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ambiguity-plot-repair-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "ambiguity-plot-repair-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
MODELS = (
    ("qwen", "Qwen2-Audio"),
    ("voxtral", "Voxtral Mini"),
    ("qwen2.5-omni", "Qwen2.5-Omni"),
    ("phi4", "Phi-4"),
    ("gpt-realtime-2.1", "GPT-Realtime-2.1"),
)
MODEL_TICKS = ("Qwen2-\nAudio", "Voxtral\nMini", "Qwen2.5-\nOmni", "Phi-4", "GPT-Realtime\n2.1")
CATEGORIES = (
    ("question_vs_statement", "Question / statement"),
    ("contrastive_focus", "Contrastive focus"),
    ("sarcasm", "Sarcasm"),
    ("syntactic_attachment", "Syntactic attachment"),
)
VIEWS = ("contrast", "perception")
TRACKS = ("text_only", "audio_reference", "audio_only")
TRACK_LABELS = ("Text only", "Audio + transcript", "Audio only")
COLORS = {"text_only": "#A0A0A0", "audio_reference": "#D55E00", "audio_only": "#0072B2"}
HATCHES = {"text_only": "...", "audio_reference": "///", "audio_only": "\\\\"}
NEGATIVE, POSITIVE = COLORS["audio_reference"], COLORS["audio_only"]
DELTA_LIMITS = (-40, 40)
DPI = 240
SOURCES = ("category_results.csv", "summary.csv", "summary.json", "macro_f1.json", "analysis-partition.json")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def close(a: float, b: float, label: str) -> None:
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Source results disagree for {label}: {a} versus {b}")


def load_values(results: Path) -> tuple[list[dict], list[dict], list[dict], dict]:
    partition = json.loads((results / "analysis-partition.json").read_text())
    after = partition["audit"]["after"]
    if (partition["partition"], after["contrast"]["recordings"],
        after["contrast"]["contrasting_pairs"], after["perception"]["recordings"]) != ("perceived", 1458, 729, 3008):
        raise ValueError("Expected the unchanged 729-pair perceived-reading partition.")
    categories = read_csv(results / "category_results.csv")
    summaries = read_csv(results / "summary.csv")
    category_index = {(r["category"], r["view"], r["model"], r["track"]): r for r in categories}
    summary_index = {(r["view"], r["model"], r["track"]): r for r in summaries}
    if len(categories) != 120 or len(category_index) != 120 or len(summaries) != 30 or len(summary_index) != 30:
        raise ValueError("Missing or duplicate source result cells.")
    expected_category_keys = {(c, v, m, t) for c, _ in CATEGORIES for v in VIEWS for m, _ in MODELS for t in TRACKS}
    if set(category_index) != expected_category_keys:
        raise ValueError("Category result coverage differs from the five-model protocol.")
    json_summary = json.loads((results / "summary.json").read_text())
    f1 = json.loads((results / "macro_f1.json").read_text())
    for r in json_summary["results"]:
        csv_row = summary_index[r["view"], r["model"], r["track"]]
        for key, value in r.items():
            if isinstance(value, (int, float)):
                close(float(csv_row[key]), value, f"summary/{key}")
    for (category, view, model, track), r in category_index.items():
        if int(r["order_trials"]) != 2 * int(r["recordings"]):
            raise ValueError("Category recording/order denominator changed.")
        score = float(r["reading_id_macro_f1"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Reading-ID F1 must be finite and in [0, 1].")
        close(score, f1["models"][model]["results"][view + "/" + track]["by_category"][category]["macro_f1"], "category/F1")
    for (view, model, track), r in summary_index.items():
        close(float(r["category_macro_f1"]), sum(float(category_index[c, view, model, track]["reading_id_macro_f1"]) for c, _ in CATEGORIES) / 4, "equal-category macro F1")

    heatmap, conditions, deltas = [], [], []
    for view in VIEWS:
        for model, name in MODELS:
            for category, _ in CATEGORIES:
                r = category_index[category, view, model, "audio_reference"]
                heatmap.append({"view": view, "model": model, "category": category,
                                "reading_id_macro_f1_percent": 100 * float(r["reading_id_macro_f1"])})
    for metric in ("category_macro_f1", "strict_pair_success"):
        for model, name in MODELS:
            for track in TRACKS:
                value = 100 * float(summary_index["contrast", model, track][metric])
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError("Input-condition score outside [0, 100].")
                conditions.append({"model": model, "track": track, "metric": metric, "score_percent": value})
    for category, _ in CATEGORIES:
        for view in VIEWS:
            for model, name in MODELS:
                ref = category_index[category, view, model, "audio_reference"]
                audio = category_index[category, view, model, "audio_only"]
                if (ref["recordings"], ref["order_trials"]) != (audio["recordings"], audio["order_trials"]):
                    raise ValueError("Transcript conditions have different evaluation coverage.")
                ref_f1, audio_f1 = (float(r["reading_id_macro_f1"]) for r in (ref, audio))
                delta = 100 * (ref_f1 - audio_f1)
                if not DELTA_LIMITS[0] <= delta <= DELTA_LIMITS[1]:
                    raise ValueError("Transcript delta exceeds the unchanged signed limits.")
                deltas.append({"category": category, "view": view, "model": model,
                               "model_name": name, "recordings": int(ref["recordings"]),
                               "order_trials": int(ref["order_trials"]),
                               "audio_reference_reading_id_macro_f1": ref_f1,
                               "audio_only_reading_id_macro_f1": audio_f1,
                               "delta_f1_points": delta, "display_delta": f"{delta:+.1f}"})
    if (len(heatmap), len(conditions), len(deltas)) != (40, 30, 40):
        raise ValueError("Unexpected plotted value count.")
    return heatmap, conditions, deltas, partition


def canvas_check(fig) -> dict:
    fig.canvas.draw()
    renderer, canvas = fig.canvas.get_renderer(), fig.bbox
    count = 0
    for label in fig.findobj(match=matplotlib.text.Text):
        if not label.get_visible() or not label.get_text():
            continue
        bounds = label.get_window_extent(renderer)
        if (bounds.x0 < canvas.x0 - 0.5 or bounds.x1 > canvas.x1 + 0.5 or
                bounds.y0 < canvas.y0 - 0.5 or bounds.y1 > canvas.y1 + 0.5):
            raise ValueError(f"Text outside figure canvas: {label.get_text()!r}")
        count += 1
    return {"text_within_canvas": True, "checked_text_elements": count,
            "figure_inches": list(fig.get_size_inches()), "axes": len(fig.axes), "png_dpi": DPI}


def save_figure(fig, output: Path, name: str, title: str) -> dict:
    checks = canvas_check(fig)
    fig.savefig(output / (name + ".pdf"), metadata={"Title": title, "CreationDate": None, "ModDate": None})
    fig.savefig(output / (name + ".png"), dpi=DPI)
    raster_images = len(re.findall(rb"/Subtype\s*/Image\b", (output / (name + ".pdf")).read_bytes()))
    if raster_images:
        raise ValueError(f"Expected a vector PDF, found {raster_images} embedded raster images in {name}.")
    checks["pdf_embedded_raster_images"] = raster_images
    checks["png_pixels"] = list(plt.imread(output / (name + ".png")).shape[1::-1])
    plt.close(fig)
    return checks


def text_color(rgba) -> tuple[str, float]:
    # Pick black/white by the larger WCAG contrast ratio, rather than a value
    # threshold: cividis is perceptually uniform but its luminance is nonlinear.
    rgb = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgba[:3]]
    luminance = sum(a * b for a, b in zip(rgb, (0.2126, 0.7152, 0.0722)))
    black, white = (luminance + 0.05) / 0.05, 1.05 / (luminance + 0.05)
    return ("black", black) if black >= white else ("white", white)


def render_heatmap(values: list[dict], output: Path) -> dict:
    indexed = {(r["view"], r["model"], r["category"]): r["reading_id_macro_f1_percent"] for r in values}
    fig, axes = plt.subplots(2, 1, figsize=(4.65, 5.65))
    fig.subplots_adjust(left=0.275, right=0.865, bottom=0.12, top=0.895, hspace=0.57)
    fig.suptitle("Audio + reference transcript", y=0.975, fontsize=11.5, weight="semibold")
    ratios = []
    for ax, view, title in zip(axes, VIEWS, ("Contrast: 729 pairs", "Perception: 3,008 recordings")):
        matrix = np.array([[indexed[view, model, c] for c, _ in CATEGORIES] for model, _ in MODELS])
        image = ax.pcolormesh(np.arange(5) - 0.5, np.arange(6) - 0.5, matrix,
                              vmin=0, vmax=100, cmap="cividis", shading="flat", rasterized=False)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(4.5, -0.5)
        ax.set_xticks(range(4), ["Question /\nstatement", "Focus", "Sarcasm", "Attachment"])
        ax.set_yticks(range(5), [name for _, name in MODELS])
        ax.tick_params(axis="both", length=0, labelsize=9.0, pad=6)
        ax.tick_params(axis="x", labelsize=8.6)
        ax.set_title(title, loc="left", fontsize=11, pad=9, weight="semibold")
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(5):
            for j in range(4):
                color, ratio = text_color(image.cmap(image.norm(matrix[i, j])))
                ratios.append(ratio)
                ax.text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center", fontsize=10.1, color=color)
    color_axis = fig.add_axes((0.905, 0.13, 0.025, 0.72))
    colorbar = fig.colorbar(image, cax=color_axis, ticks=range(0, 101, 20))
    colorbar.solids.set_rasterized(False)
    colorbar.ax.tick_params(labelsize=8.5, length=2, pad=3)
    colorbar.outline.set_linewidth(0.45)
    fig.text(0.59, 0.013, "Reading-ID macro F1 (%)", ha="center", va="bottom", fontsize=9.5)
    checks = save_figure(fig, output, "contrast_perception", "Reading-ID macro F1 by category and subset")
    if min(ratios) < 4.5:
        raise ValueError("A heatmap label fails the 4.5:1 contrast threshold.")
    return {**checks, "numeric_labels": 40, "metric_limits": [0, 100], "colormap": "cividis",
            "minimum_numeric_label_contrast_ratio": min(ratios)}


def render_conditions(values: list[dict], output: Path) -> dict:
    indexed = {(r["metric"], r["model"], r["track"]): r["score_percent"] for r in values}
    fig, axes = plt.subplots(2, 1, figsize=(4.65, 5.65), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.115, top=0.84, hspace=0.29)
    fig.suptitle("Contrast: 729 same-speaker pairs", y=0.985, fontsize=11.5, weight="semibold")
    handles = [Patch(facecolor=COLORS[t], edgecolor="#222222", linewidth=0.55,
                     hatch=HATCHES[t], label=label) for t, label in zip(TRACKS, TRACK_LABELS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.943),
               frameon=False, ncol=3, fontsize=9, handlelength=1.35,
               handletextpad=0.45, columnspacing=0.95)
    for ax, metric, title in zip(axes, ("category_macro_f1", "strict_pair_success"),
                                ("Category-macro reading-ID F1", "Strict pair success")):
        for i, track in enumerate(TRACKS):
            scores = [indexed[metric, model, track] for model, _ in MODELS]
            ax.bar(np.arange(5) + (i - 1) * 0.25, scores, width=0.235,
                   color=COLORS[track], hatch=HATCHES[track], edgecolor="#222222",
                   linewidth=0.5, zorder=3)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel("Percent", fontsize=10)
        ax.set_title(title, loc="left", fontsize=10.6, weight="semibold", pad=7)
        ax.grid(axis="y", color="#DEDEDE", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=9, length=2.5)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#777777")
        ax.spines["left"].set_color("#777777")
        ax.set_xlim(-0.55, 4.55)
    axes[-1].set_xticks(range(5), MODEL_TICKS, fontsize=9.0)
    fig.text(0.55, 0.012, "Text-only strict success is 0 under response reuse.",
             ha="center", va="bottom", fontsize=8.7, color="#333333")
    return {**save_figure(fig, output, "input_conds", "Contrast F1 and strict success across input conditions"),
            "data_bars": 30, "metric_limits": [0, 100], "colors": COLORS, "hatches": HATCHES}


def render_deltas(values: list[dict], output: Path) -> dict:
    fig, axes = plt.subplots(4, 2, figsize=(7, 6), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.135, top=0.865,
                        hspace=0.66, wspace=0.16)
    indexed = {(r["category"], r["view"], r["model"]): r["delta_f1_points"] for r in values}
    for row_index, (category, title) in enumerate(CATEGORIES):
        for column, view in enumerate(VIEWS):
            ax = axes[row_index, column]
            deltas = [indexed[category, view, model] for model, _ in MODELS]
            bars = ax.barh(range(5), deltas, height=0.60,
                           color=[POSITIVE if d >= 0 else NEGATIVE for d in deltas],
                           edgecolor="#222222", linewidth=0.4, zorder=3)
            for bar, delta in zip(bars, deltas):
                if delta < 0:
                    bar.set_hatch("///")
            ax.set_xlim(*DELTA_LIMITS)
            ax.set_ylim(4.65, -0.65)
            ax.set_yticks(range(5), [name for _, name in MODELS])
            ax.tick_params(axis="y", labelleft=column == 0, length=0, pad=7, labelsize=8.3)
            ax.set_xticks([-40, -20, 0, 20, 40])
            ax.tick_params(axis="x", labelsize=8, length=2.5, color="#777777")
            ax.grid(axis="x", color="#E2E2E2", linewidth=0.55, zorder=0)
            ax.axvline(0, color="#555555", linewidth=0.8, zorder=2)
            for spine in ("top", "right", "left"):
                ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#AAAAAA")
            for index, delta in enumerate(deltas):
                # Keep the longest label inside the bar. A narrow stroke in the
                # bar's own color clears hatch lines around the glyphs without
                # breaking the visual continuity of the bar.
                effects = None
                text_fill = "#202020"
                if delta <= -30:
                    x, align = delta + 1.5, "left"
                    effects = [path_effects.withStroke(linewidth=1.6, foreground=NEGATIVE)]
                elif delta >= 30:
                    x, align = delta - 1.5, "right"
                    text_fill = "white"
                    effects = [path_effects.withStroke(linewidth=1.6, foreground=POSITIVE)]
                else:
                    x, align = delta + (1.1 if delta >= 0 else -1.1), ("left" if delta >= 0 else "right")
                ax.text(x, index, f"{delta:+.1f}".replace("-", "−"), ha=align, va="center",
                        fontsize=8.3, color=text_fill, path_effects=effects, clip_on=False, zorder=4)
        bounds = axes[row_index, 0].get_position()
        fig.text(0.590, bounds.y1 + 0.014, title, ha="center", va="bottom", fontsize=9.5, weight="semibold")
    for column, (title, count) in enumerate((("Contrast", "729 pairs"), ("Perception", "3,008 recordings"))):
        bounds = axes[0, column].get_position()
        x = (bounds.x0 + bounds.x1) / 2
        fig.text(x, 0.956, title, ha="center", va="top", fontsize=10.5, weight="bold")
        fig.text(x, 0.925, count, ha="center", va="top", fontsize=9)
    fig.supxlabel("Change in reading-ID macro F1 (points)", x=0.590, y=0.071, fontsize=9)
    fig.legend(handles=[Patch(facecolor=NEGATIVE, edgecolor="#222222", linewidth=0.4, hatch="///", label="Lower F1 with transcript"),
                        Patch(facecolor=POSITIVE, edgecolor="#222222", linewidth=0.4, label="Higher F1 with transcript")],
               loc="lower center", bbox_to_anchor=(0.590, 0.012), ncol=2,
               frameon=False, fontsize=8.2, handlelength=1.2, columnspacing=1.8)
    return {**save_figure(fig, output, "transcript_delta", "Transcript-condition reading-ID F1 changes"),
            "data_bars": 40, "signed_numeric_labels": 40, "metric_limits": list(DELTA_LIMITS),
            "colors": {"negative": NEGATIVE, "positive": POSITIVE}, "negative_hatch": "///"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "inputs/results")
    parser.add_argument("--out", type=Path, default=WORKSPACE / "build/figures/perceived-contrast-v1")
    parser.add_argument("--previous-delta-values", type=Path,
                        default=HERE / "inputs/results/expected_transcript_delta_values.csv")
    args = parser.parse_args()
    results, output = args.results.resolve(), args.out.resolve()
    source_hashes = {name: digest(results / name) for name in SOURCES}
    heatmap, conditions, deltas, partition = load_values(results)
    previous_check = {"available": args.previous_delta_values.is_file()}
    if previous_check["available"]:
        previous = read_csv(args.previous_delta_values)
        old = {(r["category"], r["view"], r["model"]): r for r in previous}
        if len(old) != 40:
            raise ValueError("Previous transcript figure did not contain 40 deltas.")
        for r in deltas:
            old_row = old[r["category"], r["view"], r["model"]]
            for key in ("audio_reference_reading_id_macro_f1", "audio_only_reading_id_macro_f1", "delta_f1_points"):
                close(r[key], float(old_row[key]), "previous transcript values")
            if r["display_delta"] != old_row["display_delta"]:
                raise ValueError("A displayed signed transcript delta changed.")
        previous_check.update({"path": str(args.previous_delta_values.resolve()), "sha256": digest(args.previous_delta_values),
                               "all_40_numeric_and_signed_display_values_unchanged": True})
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.5,
                         "axes.unicode_minus": True, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white", "hatch.linewidth": 0.45})
    save_csv(output / "contrast_perception_values.csv", heatmap)
    save_csv(output / "input_conds_values.csv", conditions)
    save_csv(output / "transcript_delta_values.csv", deltas)
    validation = {"contrast_perception": render_heatmap(heatmap, output),
                  "input_conds": render_conditions(conditions, output),
                  "transcript_delta": render_deltas(deltas, output)}
    if source_hashes != {name: digest(results / name) for name in SOURCES}:
        raise ValueError("A source result file changed while rendering.")
    manifest = {"source_results": str(results), "source_sha256": source_hashes,
                "source_files_unchanged": True, "script_sha256": digest(Path(__file__)),
                "python": platform.python_version(), "matplotlib": matplotlib.__version__, "numpy": np.__version__,
                "partition": {"contrast_pairs": 729, "contrast_recordings": 1458, "perception_recordings": 3008},
                "metrics": {"heatmap": "Reading-ID macro F1 by category, audio_reference, 0--100",
                            "input_conds_top": "Equal mean of four category reading-ID macro F1 values, 0--100",
                            "input_conds_bottom": "Strict pair success, pooled 729 pairs, 0--100",
                            "transcript_delta": "100 * (audio_reference - audio_only) reading-ID macro F1, -40--40"},
                "checks": {"all_120_category_scores_match_json": True, "all_30_summaries_match_json": True,
                           "category_macro_f1_equal_weights_verified": True, "previous_delta_comparison": previous_check},
                "rendering": validation, "new_inference": False,
                "output_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "figure_manifest.json"}}
    (output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "source_files_unchanged": True,
                      "previous_delta_check": previous_check, "rendering": validation}, indent=2))


if __name__ == "__main__":
    main()
