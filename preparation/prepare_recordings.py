#!/usr/bin/env python3
"""Prepare DataPipe voice recordings for private participant review.

Requires ffmpeg and ffprobe on PATH. The input folder is never modified.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote


AUDIO_EXTENSIONS = {".webm", ".m4a", ".mp4", ".ogg", ".wav"}


def command_output(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "Command failed"
        raise RuntimeError(message)
    return result.stdout


def duration_seconds(path: Path) -> float:
    output = command_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ])
    return float(output.strip())


def convert_to_wav(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command_output([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-vn", "-ar", "48000", "-ac", "1",
        "-c:a", "pcm_s16le", str(destination),
    ])


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_speaker_id(filename: str) -> str | None:
    marker = "_spk_"
    position = filename.rfind(marker)
    if position < 0:
        return None
    remainder = filename[position + 1:]
    return remainder.split(".", 1)[0]


def choose_samples(records: list[dict], count: int) -> list[dict]:
    available = sorted(
        (row for row in records if row["category"] == "wav"),
        key=lambda row: row["filename"],
    )
    chosen: list[dict] = []
    for interpretation in ("_r1_", "_r2_"):
        group = [row for row in available if interpretation in row["filename"]]
        if group:
            chosen.append(group[0])
        if len(group) > 1:
            chosen.append(group[-1])
    for row in available:
        if row not in chosen:
            chosen.append(row)
        if len(chosen) >= count:
            break
    return chosen[:count]


def write_report_csv(path: Path, participants: list[dict], sample_count: int) -> None:
    fields = [
        "prolific_pid", "speaker_id", "expected_recordings", "audio_files_found",
        "valid_wav_files", "under_one_second", "conversion_failures", "status",
    ] + [f"sample_{index}" for index in range(1, sample_count + 1)] + ["decision", "notes"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for participant in participants:
            row = {key: participant.get(key, "") for key in fields}
            for index, sample in enumerate(participant["samples"], 1):
                row[f"sample_{index}"] = sample["relative_path"]
            writer.writerow(row)


def write_review_html(path: Path, participants: list[dict]) -> None:
    cards = []
    for participant in participants:
        speaker = participant["speaker_id"]
        pid = participant["prolific_pid"] or "MAPPING NOT FOUND"
        players = []
        for sample in participant["samples"]:
            source = quote(sample["relative_path"])
            players.append(
                f'<div class="sample"><div>{html.escape(sample["filename"])}</div>'
                f'<audio controls preload="none" src="{source}"></audio></div>'
            )
        cards.append(f"""
        <section class="card" data-speaker="{html.escape(speaker)}">
          <h2>{html.escape(pid)}</h2>
          <p class="speaker">{html.escape(speaker)}</p>
          <div class="counts">
            <span>Found: {participant['audio_files_found']}/{participant['expected_recordings']}</span>
            <span>Valid: {participant['valid_wav_files']}</span>
            <span>Under 1 second: {participant['under_one_second']}</span>
            <span>Failures: {participant['conversion_failures']}</span>
          </div>
          <p class="status {participant['status_class']}">{html.escape(participant['status'])}</p>
          <div class="samples">{''.join(players) or '<p>No valid samples available.</p>'}</div>
          <label>Decision
            <select class="decision">
              <option value="">Not reviewed</option>
              <option value="approve">Approve</option>
              <option value="review">Needs review</option>
              <option value="reject">Reject</option>
            </select>
          </label>
          <label>Notes <input class="notes" type="text"></label>
        </section>""")

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Private participant review</title>
<style>
body{{font:16px system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;background:#f5f3ee;color:#17201d}}
h1{{margin-bottom:6px}} .warning{{color:#8a3b12}} .toolbar{{position:sticky;top:0;background:#f5f3ee;padding:12px 0;z-index:2}}
button{{padding:10px 14px}} .card{{background:white;border:1px solid #d8d4ca;border-radius:12px;padding:20px;margin:18px 0}}
.card h2{{margin:0}} .speaker{{color:#68706c;margin-top:4px}} .counts{{display:flex;gap:16px;flex-wrap:wrap}}
.status{{font-weight:700}} .ready{{color:#176b4b}} .check{{color:#a34810}} .samples{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:18px 0}}
.sample{{background:#f4f6f5;padding:10px;border-radius:8px;overflow-wrap:anywhere}} audio{{width:100%;margin-top:8px}}
label{{display:block;margin-top:10px}} select,input{{font:inherit;padding:7px;margin-left:8px}} input{{width:min(500px,70%)}}
</style></head><body>
<h1>Private participant review</h1>
<p class="warning">Contains Prolific IDs. Keep this page private and do not publish it.</p>
<div class="toolbar"><button id="export">Export decisions CSV</button></div>
{''.join(cards)}
<script>
const key = 'voice-review-decisions-v1';
const saved = JSON.parse(localStorage.getItem(key) || '{{}}');
document.querySelectorAll('.card').forEach(card => {{
  const id = card.dataset.speaker, decision = card.querySelector('.decision'), notes = card.querySelector('.notes');
  if (saved[id]) {{ decision.value = saved[id].decision || ''; notes.value = saved[id].notes || ''; }}
  const save = () => {{ saved[id] = {{decision: decision.value, notes: notes.value}}; localStorage.setItem(key, JSON.stringify(saved)); }};
  decision.addEventListener('change', save); notes.addEventListener('input', save);
}});
document.querySelector('#export').addEventListener('click', () => {{
  const rows = [['prolific_pid','speaker_id','decision','notes']];
  document.querySelectorAll('.card').forEach(card => rows.push([
    card.querySelector('h2').textContent, card.dataset.speaker,
    card.querySelector('.decision').value, card.querySelector('.notes').value
  ]));
  const csv = rows.map(row => row.map(value => '"' + String(value).replaceAll('"','""') + '"').join(',')).join('\n');
  const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([csv], {{type:'text/csv'}}));
  link.download = 'participant-decisions.csv'; link.click(); URL.revokeObjectURL(link.href);
}});
</script></body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert OSF recordings to WAV and build a private review page.")
    parser.add_argument("input", type=Path, help="Downloaded OSF folder")
    parser.add_argument("--output", type=Path, help="Output folder (default: beside the input folder)")
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"Input folder does not exist: {args.input}")
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("ffmpeg and ffprobe are required. Install them with: brew install ffmpeg")

    output = (args.output or args.input.resolve().parent / f"{args.input.resolve().name}-processed").resolve()
    output.mkdir(parents=True, exist_ok=True)
    wav_dir = output / "wav"
    short_dir = output / "under-1-second"
    mappings: dict[str, str] = {}
    expected: dict[str, int] = {}

    for path in args.input.rglob("admin_*.json"):
        data = read_json(path)
        speaker, pid = data.get("speaker_id"), data.get("prolific_pid")
        if speaker and pid:
            if speaker in mappings and mappings[speaker] != pid:
                raise RuntimeError(f"Conflicting Prolific IDs for {speaker}")
            mappings[speaker] = pid
    for path in args.input.rglob("session_*.json"):
        data = read_json(path)
        speaker = data.get("speaker_id")
        if speaker:
            expected[speaker] = int(data.get("expected_recordings", 40))

    records: dict[str, list[dict]] = {}
    failures: list[dict] = []
    audio_paths = sorted(path for path in args.input.rglob("*") if path.suffix.lower() in AUDIO_EXTENSIONS)
    for index, source in enumerate(audio_paths, 1):
        speaker = get_speaker_id(source.name)
        if not speaker:
            failures.append({"source": str(source), "error": "Speaker ID not found in filename"})
            continue
        try:
            duration = duration_seconds(source)
            category = "under-1-second" if duration < args.min_duration else "wav"
            destination_dir = short_dir if category == "under-1-second" else wav_dir
            destination = destination_dir / f"{source.stem}.wav"
            if destination.exists():
                raise RuntimeError(f"Duplicate output filename: {destination.name}")
            convert_to_wav(source, destination)
            row = {
                "filename": destination.name,
                "source": str(source),
                "duration": duration,
                "category": category,
                "relative_path": destination.relative_to(output).as_posix(),
            }
            records.setdefault(speaker, []).append(row)
            print(f"[{index}/{len(audio_paths)}] {source.name} -> {row['relative_path']}")
        except Exception as error:
            failures.append({"source": str(source), "speaker_id": speaker, "error": str(error)})
            records.setdefault(speaker, []).append({
                "filename": source.name, "source": str(source), "duration": "",
                "category": "failed", "relative_path": "", "error": str(error),
            })

    speakers = sorted(set(records) | set(mappings) | set(expected))
    participants = []
    for speaker in speakers:
        rows = records.get(speaker, [])
        valid = [row for row in rows if row["category"] == "wav"]
        short = [row for row in rows if row["category"] == "under-1-second"]
        failed = [row for row in rows if row["category"] == "failed"]
        expected_count = expected.get(speaker, 40)
        found = len(valid) + len(short)
        ready = found == expected_count and not short and not failed and speaker in mappings
        participant = {
            "prolific_pid": mappings.get(speaker, ""), "speaker_id": speaker,
            "expected_recordings": expected_count, "audio_files_found": found,
            "valid_wav_files": len(valid), "under_one_second": len(short),
            "conversion_failures": len(failed),
            "status": "READY FOR MANUAL REVIEW" if ready else "CHECK BEFORE APPROVAL",
            "status_class": "ready" if ready else "check",
            "samples": choose_samples(rows, args.samples),
        }
        participants.append(participant)

    write_report_csv(output / "participant-review.csv", participants, args.samples)
    write_review_html(output / "review.html", participants)
    (output / "conversion-failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    summary = {
        "participants": len(participants), "audio_files_found": len(audio_paths),
        "valid_wav_files": sum(row["valid_wav_files"] for row in participants),
        "under_one_second": sum(row["under_one_second"] for row in participants),
        "failures": len(failures), "output": str(output),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Open this private review page: {output / 'review.html'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        raise SystemExit(130)
