#!/usr/bin/env python3
"""Read-only quality audit of cached audio verified against an immutable HF commit."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from prepare_hf_import import sha256, within
from upload_hf_batch import credential, REPO, digest_pair, matches_remote

THRESHOLDS = {"silence_dbfs": -45, "window_seconds": .020, "minimum_silence_seconds": .25,
              "quiet_rms_dbfs": -35, "mostly_silence_fraction": .5,
              "short_seconds": .75, "long_seconds": 20, "long_edge_silence_seconds": 1.5}


def dbfs(value):
    return 20 * math.log10(value) if value > 0 else None


def signal_metrics(samples, rate, codec="pcm_s16le", bits=16):
    """Native-rate/channel float PCM. No gain, resampling, downmixing, or filtering."""
    if samples.ndim != 2 or not len(samples) or rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("Empty or non-finite decoded signal")
    x = samples.astype(np.float64)
    frames, channels = x.shape
    absolute = np.abs(x)
    peak = float(absolute.max())
    rms = float(np.sqrt(np.mean(x * x)))
    integer_pcm = codec.startswith("pcm_s") or codec.startswith("pcm_u")
    upper = 1 - 2.0 ** -(bits - 1) if integer_pcm and bits and bits <= 24 else 1.0
    full_scale = (x >= upper) | (x <= -1)
    longest_full_scale = 0
    for channel in range(channels):
        edges = np.diff(np.r_[False, full_scale[:, channel], False].astype(np.int8))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        if len(starts):
            longest_full_scale = max(longest_full_scale, int(np.max(ends - starts)))
    window = max(1, round(rate * THRESHOLDS["window_seconds"]))
    starts = np.arange(0, frames, window)
    lengths = np.minimum(window, frames - starts)
    energies = np.add.reduceat(np.sum(x * x, axis=1), starts)
    low = np.sqrt(energies / (lengths * channels)) < 10 ** (THRESHOLDS["silence_dbfs"] / 20)
    edges = np.diff(np.r_[False, low, False].astype(np.int8))
    run_starts, run_ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    silence = 0.0
    leading, trailing = 0.0, 0.0
    for a, b in zip(run_starts, run_ends):
        seconds = float(lengths[a:b].sum() / rate)
        if seconds + 1e-12 >= THRESHOLDS["minimum_silence_seconds"]:
            silence += seconds
        if a == 0:
            leading = seconds
        if b == len(low):
            trailing = seconds
    active_energy = float(energies[~low].sum())
    active_count = int(lengths[~low].sum()) * channels
    duration = frames / rate
    return {"duration_sec": duration, "peak_dbfs": dbfs(peak), "rms_dbfs": dbfs(rms),
            "active_rms_dbfs": dbfs(math.sqrt(active_energy / active_count)) if active_count else None,
            "digital_silence": peak == 0,
            "silent_channels": int(np.sum(absolute.max(axis=0) == 0)),
            "silence_sec": silence, "silence_fraction": silence / duration,
            "leading_silence_sec": leading, "trailing_silence_sec": trailing,
            "full_scale_samples": int(full_scale.sum()),
            "full_scale_fraction": float(full_scale.mean()),
            "longest_full_scale_run_samples": longest_full_scale,
            "full_scale_kind": "integer_pcm_rail" if integer_pcm else "decoded_overload"}


def flags_for(row):
    flags = []
    for key in ("checksum_ok", "byte_count_ok"):
        if row.get(key) is False:
            flags.append(key.replace("_ok", "_mismatch"))
    if not row.get("decode_ok"):
        return flags + [row.get("error_code", "decode_error")]
    if row["digital_silence"]:
        flags.append("silent_audio")
    elif row["silent_channels"]:
        flags.append("silent_channel")
    if row["full_scale_samples"]:
        flags.append("clipping_candidate" if row["full_scale_kind"] == "integer_pcm_rail" else "decoded_overload")
    if row["digital_silence"] or row["rms_dbfs"] < THRESHOLDS["quiet_rms_dbfs"]:
        flags.append("very_quiet")
    if row["silence_fraction"] > THRESHOLDS["mostly_silence_fraction"]:
        flags.append("mostly_silence")
    if row["duration_sec"] < THRESHOLDS["short_seconds"]:
        flags.append("very_short")
    if row["duration_sec"] > THRESHOLDS["long_seconds"]:
        flags.append("very_long")
    if max(row["leading_silence_sec"], row["trailing_silence_sec"]) > THRESHOLDS["long_edge_silence_seconds"]:
        flags.append("long_edge_silence")
    if row["channels"] != 1:
        flags.append("channel_review")
    return flags


def inspect(item):
    row = {k: v for k, v in item.items() if k != "local_path"}
    row.update(decode_ok=False, checksum_ok=None, byte_count_ok=None)
    try:
        source = Path(item["local_path"])
        if not source.is_file():
            row["error_code"] = "missing_file"
            return row
        row["file_sha256"] = sha256(source)
        row["bytes"] = source.stat().st_size
        row["checksum_ok"] = (row["file_sha256"] == item["expected_sha256"] if item.get("expected_sha256")
                              else digest_pair(source.read_bytes())["git_blob"] == item["expected_git_blob"])
        row["byte_count_ok"] = row["bytes"] == item["expected_bytes"]
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a",
                                "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_sample:format=duration",
                                "-of", "json", str(source)], capture_output=True, timeout=20)
        if probe.returncode:
            row["error_code"] = "probe_error"
            return row
        info = json.loads(probe.stdout)
        streams = info.get("streams", [])
        if len(streams) != 1:
            row["error_code"] = "audio_stream_count_review"
            return row
        stream = streams[0]
        rate, channels = int(stream["sample_rate"]), int(stream["channels"])
        if float(info.get("format", {}).get("duration", 0)) > 600 or not 1 <= channels <= 8:
            row["error_code"] = "analysis_resource_limit"
            return row
        decoded = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
                                  "-i", str(source), "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
                                 capture_output=True, timeout=45)
        if decoded.returncode or decoded.stderr.strip():
            row["error_code"] = "decode_error"
            return row
        if len(decoded.stdout) % (channels * 4):
            row["error_code"] = "incomplete_decoded_frame"
            return row
        samples = np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, channels)
        row.update(signal_metrics(samples, rate, stream["codec_name"], int(stream.get("bits_per_sample", 0))))
        row.update(decode_ok=True, codec=stream["codec_name"], sample_rate_hz=rate, channels=channels,
                   bits_per_sample=int(stream.get("bits_per_sample", 0)) or None,
                   decoded_sha256=hashlib.sha256(f"f32le:{rate}:{channels}:".encode() + decoded.stdout).hexdigest())
    except subprocess.TimeoutExpired:
        row["error_code"] = "analysis_timeout"
    except Exception as error:
        row["error_code"] = "analysis_error"
        row["error_type"] = type(error).__name__
    finally:
        row["quality_flags"] = flags_for(row)
    return row


def duplicate_groups(rows, field):
    groups = collections.defaultdict(list)
    for row in rows:
        if row.get(field):
            groups[row[field]].append(row["hf_path"])
    return [paths for paths in groups.values() if len(paths) > 1]


def load_items(hf_root, batch, receipt):
    from huggingface_hub import HfApi, RepoFile
    api = HfApi(token=credential())
    revision = receipt["revision"]
    remote = {f.path: f for f in api.list_repo_tree(REPO, repo_type="dataset", revision=revision,
                                                  recursive=True) if isinstance(f, RepoFile)}
    if api.repo_info(REPO, repo_type="dataset").private is not True:
        raise RuntimeError("Expected private dataset")
    for name in ("recordings.json", "sessions.json"):
        data = (batch / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt["files"][name]["sha256"]:
            raise RuntimeError("Local metadata differs from uploaded archive")
    items = []
    for split in ("native", "non_native"):
        relative = f"data/{split}/metadata.csv"
        metadata = hf_root / relative
        if not matches_remote(remote[relative], digest_pair(metadata.read_bytes())):
            raise RuntimeError("Legacy metadata differs from pinned HF commit")
        with metadata.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                source = within(metadata.parent, row["file_name"])
                hf_path = f"data/{split}/{row['file_name']}"
                remote_file = remote[hf_path]
                items.append({"source": "previous_" + split, "local_path": str(source), "hf_path": hf_path,
                              "speaker_id": row["actor_id"], "pair_id": row["pair_id"], "reading": row["reading"],
                              "text": row["text"], "intended_interpretation": row["intended_interpretation"],
                              "label_status": "historical_hf_metadata", "session_document_present": None,
                              "expected_sha256": remote_file.lfs.sha256 if remote_file.lfs else None,
                              "expected_git_blob": remote_file.blob_id, "expected_bytes": remote_file.size})
    recordings = json.loads((batch / "recordings.json").read_text())
    for row in recordings:
        hf_path = receipt["prefix"] + "/" + row["destination"]
        digest = receipt["files"][row["destination"]]
        if not matches_remote(remote[hf_path], digest):
            raise RuntimeError("HF archive differs from upload receipt")
        labels = row.get("candidate_labels") or {}
        items.append({"source": "railway_snapshot", "local_path": str(within(batch / "originals", row["destination"])),
                      "hf_path": hf_path, "speaker_id": row["speaker_id"], "pair_id": row["pair_id"],
                      "reading": row["interpretation_id"], "text": labels.get("text"),
                      "candidate_intended_interpretation": labels.get("interpretation_1" if row["interpretation_id"] == "r1" else "interpretation_2"),
                      "label_status": row["label_status"], "session_document_present": row["session_document_present"],
                      "metadata_issues": row["issues"], "expected_sha256": digest["sha256"], "expected_bytes": digest["size"]})
    if len({r["hf_path"] for r in items}) != len(items):
        raise RuntimeError("Duplicate input paths")
    return items


def summarize(rows):
    flags = collections.Counter(flag for row in rows for flag in row["quality_flags"])
    durations = [r["duration_sec"] for r in rows if r.get("decode_ok")]
    return {"files": len(rows), "decoded": sum(r["decode_ok"] for r in rows),
            "checksum_matches": sum(r["checksum_ok"] is True for r in rows),
            "byte_count_matches": sum(r["byte_count_ok"] is True for r in rows),
            "flagged_files": sum(bool(r["quality_flags"]) for r in rows), "flags": dict(flags),
            "total_audio_minutes": sum(durations) / 60,
            "duration_median_sec": float(np.median(durations)) if durations else None}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        path.chmod(0o600)
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory; existing reports will not be overwritten")
    receipt = json.loads(args.receipt.read_text())
    items = load_items(args.hf_root, args.batch, receipt)
    print(f"Verified HF snapshot inputs: {len(items)} audio files", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(inspect, item) for item in items]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 100 == 0 or len(rows) == len(items):
                print(f"Audio checked: {len(rows)}/{len(items)}", flush=True)
    rows.sort(key=lambda r: r["hf_path"])
    duplicates = {field: duplicate_groups(rows, field) for field in ("file_sha256", "decoded_sha256")}
    duplicate_paths = set(p for groups in duplicates.values() for group in groups for p in group)
    for row in rows:
        if row["hf_path"] in duplicate_paths:
            row["quality_flags"].append("exact_duplicate_review")
    source_names = sorted({r["source"] for r in rows})
    per_source = {s: summarize([r for r in rows if r["source"] == s]) for s in source_names}
    speakers = []
    for source, speaker in sorted({(r["source"], r["speaker_id"]) for r in rows}):
        subset = [r for r in rows if (r["source"], r["speaker_id"]) == (source, speaker)]
        speakers.append({"source": source, "speaker_id": speaker, **summarize(subset)})
    high = {"silent_audio", "decode_error", "probe_error", "missing_file", "checksum_mismatch", "byte_count_mismatch",
            "analysis_error", "analysis_timeout", "incomplete_decoded_frame", "analysis_resource_limit", "audio_stream_count_review"}
    queue = []
    for row in rows:
        if row["quality_flags"]:
            priority = 1 if high.intersection(row["quality_flags"]) else 2 if any(f in row["quality_flags"] for f in ("clipping_candidate", "decoded_overload", "mostly_silence", "very_quiet", "exact_duplicate_review")) else 3
            queue.append({"priority": priority, **row})
    queue.sort(key=lambda r: (r["priority"], -len(r["quality_flags"]), r["hf_path"]))
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "hf_repository": REPO,
              "hf_revision": receipt["revision"], "audio_unchanged": True,
              "method": "Native-rate native-channel float decoding; window-energy heuristics; no gain or denoising",
              "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
              "numpy_version": np.__version__, "audit_script_sha256": sha256(Path(__file__)),
              "thresholds": THRESHOLDS, "summary": summarize(rows), "by_source": per_source,
              "duplicate_groups": duplicates, "speakers": speakers, "rows": rows}
    args.output.mkdir(parents=True, mode=0o700)
    write_json(args.output / "audio-quality.json", report)
    write_json(args.output / "review-queue.json", queue)
    write_json(args.output / "speaker-summary.json", speakers)
    lines = ["# Audio-quality audit", "", f"HF snapshot: `{receipt['revision']}`", "",
             "Original files were not changed. Flags are a review queue, not exclusions or payment decisions.", "",
             "| Batch | Files | Decoded | Flagged |", "|---|---:|---:|---:|"]
    lines += [f"| {s} | {v['files']} | {v['decoded']} | {v['flagged_files']} |" for s, v in per_source.items()]
    lines += ["", "## Flags", "", "Counts overlap: one recording can have multiple flags.", ""]
    lines += [f"- {flag}: {count}" for flag, count in sorted(report["summary"]["flags"].items())]
    lines += ["", f"Exact file-duplicate groups: {len(duplicates['file_sha256'])}.",
              f"Exact native-decoded-audio duplicate groups: {len(duplicates['decoded_sha256'])}.", "",
              "## Review order", "", "1. Priority 1: silent, missing, damaged, mismatched, or unanalysed files.",
              "2. Priority 2: full-scale samples, low volume, mostly silence, and exact duplicates.",
              "3. Priority 3: unusual duration, edge silence, and channel layout.", "",
              "See review-queue.json for each file, speaker, pair, metrics, and flags. Speaker-summary.json groups patterns by speaker.", "",
              "## Interpretation limits", "", "- Low-energy windows are not a speech detector. Room noise can hide silence.",
              "- Full-scale samples are clipping candidates, not proof of audible distortion. Decoded MP3 overload is reported separately.",
              "- Stereo is a layout difference, not automatically bad audio. Channels are analysed without downmixing.",
              "- RMS is not perceptual loudness. These thresholds are transparent screening heuristics, not calibrated quality standards.",
              "- Exact decoded duplicates require identical rate, channels, and decoded samples. Near duplicates are not tested.",
              "- Intelligibility, correct words, intended interpretation, fluency, and background-speaker content require listening or separate checks.",
              "- The 88 Railway recordings without session documents remain included. Missing metadata is separate from signal quality.",
              "- Historical and provisional current labels remain separate. No coverage or payment decisions were made."]
    (args.output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "by_source": per_source, "report_directory": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
