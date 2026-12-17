#!/usr/bin/env python3
"""Build local, clickable review guides from the immutable quality-audit results."""
import argparse
import collections
import json
from pathlib import Path
from prepare_hf_import import within


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.report_dir / "audio-quality.json").read_text())
    rows = report["rows"]
    queue = json.loads((args.report_dir / "review-queue.json").read_text())
    def local_path(row):
        if row["source"] == "railway_snapshot":
            return within(args.batch / "originals/audio", row["hf_path"].split("/")[-1])
        return within(args.hf_root, row["hf_path"])
    def table(selected):
        lines = ["| Recording | Speaker | Seconds | RMS dBFS | Flags |", "|---|---|---:|---:|---|"]
        for row in selected:
            label = row["pair_id"] + "_" + row["reading"]
            link = f"[{label}](<{local_path(row)}>)"
            duration = f"{row['duration_sec']:.3f}" if row.get("duration_sec") is not None else "unavailable"
            rms = f"{row['rms_dbfs']:.1f}" if row.get("rms_dbfs") is not None else "digital silence/unavailable"
            lines.append(f"| {link} | `{row['speaker_id']}` | {duration} | {rms} | {', '.join(row['quality_flags'])} |")
        return lines
    railway_saved = [r for r in rows if r["source"] == "railway_snapshot" and r["session_document_present"] is True]
    suspicious = []
    for speaker in sorted({r["speaker_id"] for r in railway_saved}):
        group = [r for r in railway_saved if r["speaker_id"] == speaker]
        short = sum("very_short" in r["quality_flags"] for r in group)
        quiet = sum("very_quiet" in r["quality_flags"] for r in group)
        if short / len(group) >= .5 and quiet / len(group) >= .5:
            suspicious.append((speaker, group, short, quiet))
    silent = [r for r in rows if r.get("digital_silence")]
    repeated = [r for r in rows if r.get("longest_full_scale_run_samples", 0) >= 3]
    flagged = [r for r in rows if r["quality_flags"]]
    channel_only = sum(r["quality_flags"] == ["channel_review"] for r in rows)
    lines = ["# Listen to these first", "", "No recordings have been altered or excluded. These are listening priorities, not findings of misconduct or payment recommendations.", "",
             f"Checked {len(rows)} files against HF commit `{report['hf_revision']}`. All {report['summary']['decoded']} decode.", "",
             f"{len(flagged)} files have at least one broad screening flag. {channel_only} are flagged only for stereo layout, which is not an audio-quality failure.", "",
             "## 1. Saved sessions with a concentration of short, quiet recordings", "",
             "Selection rule: at least half of the session's clips are shorter than 0.75 seconds, and at least half have RMS below -35 dBFS.", "",
             "Listen at a moderate volume first. If a clip appears inaudible, increase volume cautiously; do not assume the following clip is equally quiet.", ""]
    for speaker, group, short, quiet in suspicious:
        lines += [f"### `{speaker}`", "", f"{len(group)} recordings; {short} short and {quiet} very quiet. A saved session document exists. Listen before deciding usability or investigating the cause.", ""]
        lines += table(group) + [""]
    if not suspicious:
        lines += ["No sessions meet this concentration rule.", ""]
    lines += ["## 2. Completely silent recordings", "",
              f"{len(silent)} files contain only zero-valued decoded samples. These are structurally valid audio files but contain no recorded signal.", "",
              f"Of these, {sum(r.get('session_document_present') is False for r in silent)} have no saved session document. Keep this metadata distinction separate from signal-quality decisions.", ""]
    lines += table(silent) + ["", "## 3. Repeated full-scale samples", "",
                            f"{len(repeated)} clips have runs of at least 3 full-scale samples. This is a listening-priority heuristic, not proof of audible clipping.", "",
                            "The wider clipping-candidate flag also includes isolated rail hits. A few full-scale samples need not make a recording unusable.", ""]
    lines += table(repeated) + ["", "## After this shortlist", "",
                              "Use REVIEW_QUEUE.md for the complete queue and SUMMARY.md for methods and limitations. Check whether the target sentence is audible, complete, intelligible, and free of disruptive noise. Interpretation/prosody validation is a separate human task."]
    with (args.report_dir / "REVIEW_FIRST.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    full = ["# Complete audio review queue", "", "Review priorities only. No automatic exclusions. Start with REVIEW_FIRST.md for concentrated session-level problems.", ""]
    for priority in (1, 2, 3):
        selected = [r for r in queue if r["priority"] == priority]
        full += [f"## Priority {priority}: {len(selected)} files", ""] + table(selected) + [""]
    with (args.report_dir / "REVIEW_QUEUE.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(full) + "\n")
    print(json.dumps({"concentrated_short_quiet_sessions": len(suspicious), "silent_files": len(silent),
                      "repeated_full_scale_candidates": len(repeated), "all_flagged": len(flagged),
                      "channel_only": channel_only}, indent=2))


if __name__ == "__main__":
    main()
