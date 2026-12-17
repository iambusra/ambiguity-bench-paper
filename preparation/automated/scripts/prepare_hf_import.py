#!/usr/bin/env python3
"""Offline, non-destructive inventory. Does not upload or alter either dataset."""

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

from pg_dump_reader import dump_rows

LABEL_FIELDS = ("text", "interpretation_1", "interpretation_2")
ITEM_FIELDS = ("pair_id", "source", "ambiguity_type", *LABEL_FIELDS, "linguistic_phenomenon")
DEMOGRAPHIC_FIELDS = ("gender", "age_range", "accent", "first_language",
                      "english_learning_age", "other_languages", "native_english")
RECORDING_FIELDS = ("speaker_id", "filename", "pair_id", "interpretation_id",
                    "presentation_position", "mime_type", "recording_duration_ms",
                    "recording_attempts", "sha256", "object_key", "byte_size",
                    "sample_rate_hz", "bits_per_sample", "channels", "created_at")
INTEGER_FIELDS = {"presentation_position", "recording_duration_ms", "recording_attempts",
                  "byte_size", "sample_rate_hz", "bits_per_sample", "channels"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(item):
    labels = {key: item.get(key, "") for key in LABEL_FIELDS}
    return hashlib.sha256(json.dumps(labels, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def within(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Path escapes dataset directory")
    return path


def inventory_hf(root):
    records, issues = [], []
    identities = set()
    for split in ("native", "non_native"):
        metadata = root / "data" / split / "metadata.csv"
        with metadata.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                identity = row["clip_id"]
                if identity in identities:
                    issues.append({"issue": "duplicate_clip_id", "clip_id": identity})
                identities.add(identity)
                audio = within(metadata.parent, row["file_name"])
                digest, size = None, None
                if not audio.is_file():
                    issues.append({"issue": "missing_audio", "clip_id": identity})
                else:
                    with audio.open("rb") as f:
                        pointer = f.read(80).startswith(b"version https://git-lfs.github.com/spec/v1")
                    if pointer:
                        issues.append({"issue": "lfs_pointer_only", "clip_id": identity})
                    else:
                        digest, size = sha256(audio), audio.stat().st_size
                records.append({"clip_id": identity, "pair_id": row["pair_id"],
                                "actor_id": row["actor_id"], "reading": row["reading"],
                                "split": split, "sha256": digest, "byte_size": size,
                                "labels": {k: row.get(k, "") for k in ITEM_FIELDS},
                                "label_fingerprint": fingerprint(row)})
    return records, issues


def safe_session(row):
    payload = json.loads(row["payload"])
    speaker = row["speaker_id"]
    if payload.get("speaker_id") != speaker:
        raise ValueError("Session speaker mismatch")
    demos = payload.get("demographics") or {}
    checks = {}
    for kind in ("attention_check", "final_attention_check"):
        check = payload.get(kind) or {}
        checks[kind] = {k: check[k] for k in ("response", "response_label", "passed", "after_pair") if k in check}
    uploaded = payload.get("uploaded_recordings") or []
    return {"speaker_id": speaker, "assignment_condition": payload.get("assignment_condition"),
            "expected_recordings": payload.get("expected_recordings"),
            "item_pairs": payload.get("item_pairs"), "created_at": payload.get("created_at"),
            "demographics": {k: demos[k] for k in DEMOGRAPHIC_FIELDS if k in demos},
            **checks,
            # Never infer production/test status from a missing field.
            "is_diagnostic": payload.get("is_diagnostic") if isinstance(payload.get("is_diagnostic"), bool) else None,
            "uploaded_filenames": [u.get("filename") for u in uploaded if isinstance(u, dict)],
            "has_demo_upload": any(u.get("demo_only") is True for u in uploaded if isinstance(u, dict))}


def prepare(dump, hf_root, stimuli, pg_restore):
    existing, existing_issues = inventory_hf(hf_root)
    items = json.loads(stimuli.read_text())
    item_map = {item["pair_id"]: item for item in items}
    if len(items) != len(item_map):
        raise ValueError("Duplicate stimulus pair IDs")
    sessions, recordings = {}, []
    for table, row in dump_rows(dump, pg_restore):
        if table == "ambiguity_study_documents":
            session = safe_session(row)
            if session["speaker_id"] in sessions:
                raise ValueError("Duplicate saved session")
            sessions[session["speaker_id"]] = session
        else:
            selected = {k: row.get(k) for k in RECORDING_FIELDS}
            for key in INTEGER_FIELDS:
                selected[key] = int(selected[key]) if selected[key] is not None else None
            recordings.append(selected)
    current_labels = {pair: fingerprint(item) for pair, item in item_map.items()}
    old_labels = collections.defaultdict(set)
    for row in existing:
        old_labels[row["pair_id"]].add(row["label_fingerprint"])
    conflicts = sorted(pair for pair, labels in old_labels.items()
                       if pair in current_labels and labels != {current_labels[pair]})
    hashes = {r["sha256"] for r in existing if r["sha256"]}
    identities = {(r["actor_id"], r["pair_id"], r["reading"]): r for r in existing}
    per_speaker = collections.defaultdict(list)
    for row in recordings:
        per_speaker[row["speaker_id"]].append(row)
    session_issues = {}
    for speaker, session in sessions.items():
        rows = per_speaker[speaker]
        issues = []
        if len(rows) != session["expected_recordings"]:
            issues.append("expected_recording_count_mismatch")
        filenames = [r["filename"] for r in rows]
        if sorted(filenames) != sorted(session["uploaded_filenames"]):
            issues.append("session_upload_list_mismatch")
        pair_readings = collections.defaultdict(list)
        for row in rows:
            pair_readings[row["pair_id"]].append(row["interpretation_id"])
        if any(sorted(readings) != ["r1", "r2"] for readings in pair_readings.values()):
            issues.append("incomplete_or_duplicate_reading_pair")
        if session["item_pairs"] != len(pair_readings):
            issues.append("expected_pair_count_mismatch")
        session_issues[speaker] = issues
    seen_destinations = set()
    for row in recordings:
        issues = list(session_issues.get(row["speaker_id"], ["no_saved_session_document"]))
        name = row["filename"] or ""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.(wav|webm|m4a|mp3|flac|ogg)", name):
            issues.append("unsafe_or_unsupported_filename")
        row["destination"] = "audio/" + name
        if row["destination"] in seen_destinations:
            raise ValueError("Duplicate audio destination")
        seen_destinations.add(row["destination"])
        if not row["object_key"] or not row["object_key"].startswith("recordings/") or re.search(r"(^|/)admin(/|$)", row["object_key"], re.I):
            issues.append("missing_or_disallowed_audio_object")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"] or ""):
            issues.append("missing_or_invalid_sha256")
        if not row["byte_size"] or row["byte_size"] < 1:
            issues.append("missing_or_empty_byte_size")
        row["same_hash_in_existing_hf"] = row["sha256"] in hashes
        identity = (row["speaker_id"], row["pair_id"], row["interpretation_id"])
        previous = identities.get(identity)
        if previous and previous["sha256"] != row["sha256"]:
            issues.append("existing_clip_content_conflict")
        item = item_map.get(row["pair_id"])
        row["candidate_labels"] = {k: item.get(k, "") for k in ITEM_FIELDS} if item else None
        row["candidate_label_fingerprint"] = fingerprint(item) if item else None
        # A current stimulus file is not proof of what an older deployment showed.
        row["label_status"] = "candidate_requires_version_confirmation" if item else "missing_stimulus"
        row["pair_id_reused_with_changed_labels"] = row["pair_id"] in conflicts
        row["session_document_present"] = row["speaker_id"] in sessions
        row["issues"] = issues
    source_revision = subprocess.check_output(["git", "-C", str(hf_root), "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "existing_hf_recordings": len(existing), "existing_hf_issues": len(existing_issues),
        "railway_recordings": len(recordings), "railway_speakers": len(per_speaker),
        "saved_session_documents": len(sessions),
        "recordings_with_saved_session": sum(r["session_document_present"] for r in recordings),
        "recordings_without_saved_session": sum(not r["session_document_present"] for r in recordings),
        "sessions_with_consistency_issues": sum(bool(v) for v in session_issues.values()),
        "recordings_with_inventory_issues": sum(bool(r["issues"]) for r in recordings),
        "same_audio_hash_in_existing_hf": sum(r["same_hash_in_existing_hf"] for r in recordings),
        "historical_pair_ids_with_changed_labels": len(conflicts),
        "declared_audio_bytes": sum(r["byte_size"] or 0 for r in recordings),
        "saved_session_expected_recording_counts": dict(collections.Counter(s["expected_recordings"] for s in sessions.values())),
        "unknown_diagnostic_status_sessions": sum(s["is_diagnostic"] is None for s in sessions.values()),
    }
    return {"schema_version": 1, "summary": summary,
            "provenance": {"dump_sha256": sha256(dump), "stimuli_sha256": sha256(stimuli),
                           "existing_hf_revision": source_revision},
            "historical_label_conflicts": conflicts, "existing_hf_issues": existing_issues,
            "session_consistency_issues": {k: v for k, v in session_issues.items() if v},
            "limitations": ["Database inventory only; bucket bytes have not been downloaded or verified.",
                            "A saved session document is not proof of payment or successful final completion.",
                            "Diagnostic status is unknown unless explicitly present in session metadata.",
                            "Current stimulus labels are candidates, not historical ground truth.",
                            "No metadata CSVs have been overwritten and no data has been uploaded."]}, recordings, list(sessions.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--hf-root", type=Path, required=True)
    parser.add_argument("--stimuli", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pg-restore", default="pg_restore")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Use a new directory to preserve previous inventories.")
    report, recordings, sessions = prepare(args.dump, args.hf_root, args.stimuli, args.pg_restore)
    args.output.mkdir(parents=True, mode=0o700)
    for name, value in (("inventory.json", report), ("recordings.json", recordings), ("sessions.json", sessions)):
        path = args.output / name
        with path.open("x", encoding="utf-8") as f:
            path.chmod(0o600)
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
