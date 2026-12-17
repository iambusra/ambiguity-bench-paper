#!/usr/bin/env python3
"""One explicitly approved exclusion pass. Dry run unless --apply is supplied.

Only the named 22-file session and three all-zero files are eligible. Quietness,
duration and pauses alone never authorize further removal. Originals are moved
to a local quarantine, not destroyed. HF history is not rewritten.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from upload_hf_batch import REPO, credential, digest_pair, matches_remote, serialized

REVISION = "5b21b8fc9321d4c907cc2cece00df1203aa9640e"
PREFIX = "raw/railway/2026-09-08"
# Private session identity must be supplied explicitly from external review data.
def load_approval_policy(path):
    value = json.loads(Path(path).read_text())
    if value.get("source_revision") != REVISION or value.get("session_count") != 22 or value.get("silent_count") != 3:
        raise ValueError("Approval policy does not bind the original revision and selection counts")
    speaker = value.get("speaker_id")
    if not isinstance(speaker, str) or not speaker.strip():
        raise ValueError("Approval policy requires the externally reviewed speaker identifier")
    return speaker
PASS_ID = "2026-09-09-unusable-audio-01"


def select_rows(rows, speaker):
    session = [r for r in rows if r["speaker_id"] == speaker]
    silent = [r for r in rows if r.get("digital_silence") is True]
    if len(session) != 22 or len(silent) != 3:
        raise ValueError("Approved selection changed")
    selected = {r["hf_path"]: r for r in session + silent}
    if len(selected) != 25 or any(r["source"] != "railway_snapshot" for r in selected.values()):
        raise ValueError("Unexpected or overlapping targets")
    if any(not r["decode_ok"] or not r["checksum_ok"] for r in selected.values()):
        raise ValueError("Unverified target")
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--quarantine", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--approval-policy", type=Path, required=True, help="External private session/silence approval policy")
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()
    audit = json.loads(args.audit.read_text())
    if audit["hf_revision"] != REVISION:
        raise ValueError("Unexpected audit revision")
    speaker = load_approval_policy(args.approval_policy)
    selected = select_rows(audit["rows"], speaker)
    from huggingface_hub import HfApi, RepoFile, hf_hub_download, CommitOperationAdd, CommitOperationDelete
    api = HfApi(token=credential())
    info = api.repo_info(REPO, repo_type="dataset")
    if not info.private or info.sha != REVISION:
        raise ValueError("Private target revision changed; re-review before applying")

    def tree(rev):
        return {f.path: f for f in api.list_repo_tree(REPO, repo_type="dataset", revision=rev,
                recursive=True) if isinstance(f, RepoFile)}

    before = tree(REVISION)
    old = {}
    for name in ("recordings.json", "sessions.json", "inventory.json", "README.md", "checksums.sha256"):
        cached = hf_hub_download(REPO, PREFIX + "/" + name, repo_type="dataset", revision=REVISION,
                                 token=api.token, cache_dir=None)
        old[name] = Path(cached).read_bytes()
    recordings = json.loads(old["recordings.json"])
    sessions = json.loads(old["sessions.json"])
    inventory = json.loads(old["inventory.json"])
    if len(recordings) != 1010 or len(sessions) != 39:
        raise ValueError("Source inventory changed")
    # Local manifests must describe the same pre-cleanup source snapshot.
    for name in ("recordings.json", "sessions.json"):
        if json.loads((args.batch / name).read_text()) != json.loads(old[name]):
            raise ValueError("Local and HF manifests differ")
    retained = [r for r in recordings if PREFIX + "/" + r["destination"] not in selected]
    remaining_speakers = {r["speaker_id"] for r in retained}
    kept_sessions = [s for s in sessions if s["speaker_id"] in remaining_speakers]
    if len(retained) != 985 or len(kept_sessions) != 38:
        raise ValueError("Unexpected retained inventory")
    if any(s["speaker_id"] != speaker for s in sessions if s not in kept_sessions):
        raise ValueError("Unexpected session removal")
    entries = []
    for row in sorted(selected.values(), key=lambda r: r["hf_path"]):
        filename = Path(row["hf_path"]).name
        if row["hf_path"] != PREFIX + "/audio/" + filename:
            raise ValueError("Target outside approved audio directory")
        source = args.batch / "originals/audio" / filename
        if source.is_symlink() or not source.is_file():
            raise ValueError("Missing or symlinked source")
        digest = digest_pair(source.read_bytes())
        if digest["sha256"] != row["file_sha256"] or not matches_remote(before[row["hf_path"]], digest):
            raise ValueError("Local, audit and HF bytes do not match")
        original = next(r for r in recordings if r["filename"] == filename)
        if digest["sha256"] != original["sha256"]:
            raise ValueError("Original recording metadata hash mismatch")
        reason = "user_approved_session_exclusion" if row["speaker_id"] == speaker else "digital_silence_all_samples_zero"
        entries.append({"hf_path": row["hf_path"], "filename": filename, "speaker_id": row["speaker_id"],
            "sha256": digest["sha256"], "bytes": digest["size"], "reason": reason,
            "duration_sec": row["duration_sec"], "rms_dbfs": row["rms_dbfs"],
            "digital_silence": row["digital_silence"], "quality_flags": row["quality_flags"],
            "original_local_relative_path": "hf-import-2026-09-08/originals/audio/" + filename,
            "quarantine_relative_path": "quarantine/" + PASS_ID + "/audio/" + filename})
    manifest = {"pass_id": PASS_ID, "repository": REPO, "source_revision": REVISION,
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "policy": "22 specifically user-approved session files plus 3 verified all-zero files. No blanket quiet/short/pause exclusion. Test ownership unconfirmed.",
        "excluded_recordings": 25, "retained_railway_recordings": 985, "retained_total_recordings": 1143,
        "entries": entries}
    summary = inventory["summary"]
    inventory["original_import_summary"] = dict(summary)
    summary.update(railway_recordings=len(retained), railway_speakers=len(remaining_speakers),
        saved_session_documents=len(kept_sessions),
        recordings_with_saved_session=sum(r["session_document_present"] is True for r in retained),
        recordings_without_saved_session=sum(r["session_document_present"] is False for r in retained),
        recordings_with_inventory_issues=sum(bool(r["issues"]) for r in retained),
        declared_audio_bytes=sum(r["byte_size"] for r in retained),
        saved_session_expected_recording_counts=dict(Counter(str(s["expected_recordings"]) for s in kept_sessions)),
        unknown_diagnostic_status_sessions=sum(s["is_diagnostic"] is None for s in kept_sessions))
    inventory["exclusion_pass"] = {"pass_id": PASS_ID, "excluded_recordings": 25, "manifest": "exclusions.json"}
    inventory["audio_verification"].update(files=985, bytes=summary["declared_audio_bytes"])
    readme = """# Railway import, September 8, 2026: quality-screened working archive

Private research data. This folder is not yet an analysis-ready dataset split.
Original audio bytes are preserved for all retained recordings.

## Exclusion pass: September 9, 2026

The original import contained 1,010 recordings and 39 saved session documents.
25 recordings were removed from the current HF revision and moved to a local
quarantine: 22 specifically approved by the dataset owner from one short/quiet
session, plus 3 files containing only zero-valued audio samples. The identity of
the 22-file session as a test run is unconfirmed. See exclusions.json for every
file, reason and checksum. Previous HF revisions retain the original files.

985 recordings remain: 900 with saved session metadata and 85 without it.
38 saved session documents remain. Expected session lengths are historical,
not revised quality quotas. The excluded session document and original manifests
are preserved in the local quarantine. Railway itself is unchanged.

The older 158 recordings in data/native and data/non_native are unchanged.
1,143 recordings remain across those splits and this working archive.

Retained does not mean approved: quietness, short duration, pauses, stereo layout
and clipping candidates remain listening-review flags, not automatic rejection.
Diagnostic status is unknown where it was not recorded. No payment decisions
or participant-identification conclusions follow from these exclusions.

25 pair IDs have different text or interpretations across collection versions.
Candidate labels remain provisional; do not merge by pair ID alone. Existing
native/non_native split patterns do not include this folder. Integration into a
combined dataset still requires version-aware labels and speaker-group handling.

audio/ holds original WAV bytes; recordings.json maps retained recordings to
pseudonymous IDs and provenance; sessions.json contains allowlisted session
metadata; inventory.json separates original-import and current counts;
exclusions.json records removals; checksums.sha256 covers all current batch files
except itself. Admin files, recruitment identifiers and credentials are excluded.
"""
    new = {"recordings.json": serialized(retained), "sessions.json": serialized(kept_sessions),
           "inventory.json": serialized(inventory), "README.md": readme.encode(),
           "exclusions.json": serialized(manifest)}
    hashes = {}
    for row in retained:
        source = args.batch / "originals" / row["destination"]
        if source.is_symlink() or not source.is_file():
            raise ValueError("Retained file missing")
        digest = digest_pair(source.read_bytes())
        if digest["sha256"] != row["sha256"] or not matches_remote(before[PREFIX + "/" + row["destination"]], digest):
            raise ValueError("Retained audio verification failed")
        hashes[row["destination"]] = digest
    hashes.update({name: digest_pair(data) for name, data in new.items()})
    new["checksums.sha256"] = "".join(f"{hashes[name]['sha256']}  {name}\n" for name in sorted(hashes)).encode()
    hashes["checksums.sha256"] = digest_pair(new["checksums.sha256"])
    print(json.dumps({"delete": len(entries), "retained_railway": len(retained), "retained_all":1143,
                      "bytes_to_quarantine": sum(e["bytes"] for e in entries), "apply": args.apply}), flush=True)
    if not args.apply:
        return
    if args.quarantine.name != PASS_ID or args.quarantine.exists() or args.log_dir.exists():
        raise ValueError("Use new, correctly named quarantine and log directories")
    (args.quarantine / "audio").mkdir(parents=True)
    (args.quarantine / "original_hf_metadata").mkdir()
    (args.quarantine / "original_local_metadata").mkdir()
    for name, data in old.items():
        (args.quarantine / "original_hf_metadata" / name).write_bytes(data)
        local = args.batch / name
        if local.is_file():
            shutil.copy2(local, args.quarantine / "original_local_metadata" / name)
    (args.quarantine / "exclusions.json").write_bytes(serialized(manifest))
    (args.quarantine / "excluded_recordings.json").write_bytes(serialized([r for r in recordings if r not in retained]))
    (args.quarantine / "excluded_sessions.json").write_bytes(serialized([s for s in sessions if s not in kept_sessions]))
    for entry in entries:
        shutil.move(str(args.batch / "originals/audio" / entry["filename"]),
                    str(args.quarantine / "audio" / entry["filename"]))
    # Parent commit guards concurrent changes. If a request has an uncertain
    # outcome, do not rerun blindly: inspect HF and the preserved quarantine.
    operations = [CommitOperationDelete(path_in_repo=e["hf_path"]) for e in entries]
    operations += [CommitOperationAdd(path_in_repo=PREFIX + "/" + n, path_or_fileobj=d) for n,d in new.items()]
    result = api.create_commit(REPO, repo_type="dataset", parent_commit=REVISION, operations=operations,
        commit_message="Quarantine 22 approved session clips and 3 digitally silent recordings")
    (args.quarantine / "hf-commit.json").write_bytes(serialized({"parent":REVISION,"revision":result.oid}))
    after = tree(result.oid)
    changed = {PREFIX + "/" + n for n in new}
    if set(before) - set(after) != set(selected) or set(after) - set(before) != {PREFIX + "/exclusions.json"}:
        raise ValueError("Unexpected remote path changes")
    for path, f in before.items():
        if path not in selected and path not in changed and (after[path].blob_id,after[path].size) != (f.blob_id,f.size):
            raise ValueError("An unrelated remote file changed")
    for name,digest in hashes.items():
        if not matches_remote(after[PREFIX + "/" + name],digest):
            raise ValueError("Retained batch verification failed")
    if not api.repo_info(REPO,repo_type="dataset").private:
        raise ValueError("HF privacy changed")
    for entry in entries:
        if hashlib.sha256((args.quarantine / "audio" / entry["filename"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Quarantine hash mismatch")
    for name,data in new.items():
        (args.batch / name).write_bytes(data)
    receipt = {"repository": REPO, "prefix": PREFIX, "private": True, "parent_revision": REVISION,
        "revision": result.oid, "verified_at": datetime.now(timezone.utc).isoformat(), "files":hashes,
        "verified_remote_files": len(hashes), "unrelated_files_unchanged": True, "excluded_recordings":25}
    (args.batch / ("hf-cleanup-receipt-" + result.oid[:12] + ".json")).write_bytes(serialized(receipt))
    manifest.update(result_revision=result.oid, verified_at=receipt["verified_at"], status="verified_complete")
    args.log_dir.mkdir(parents=True)
    (args.log_dir / "exclusions.json").write_bytes(serialized(manifest))
    lines = ["# Audio exclusion pass: September 9, 2026", "", manifest["policy"], "",
        f"HF source: `{REVISION}`. Result: `{result.oid}`.", "",
        "25 files removed from current HF; 985 Railway + 158 older = 1,143 retained pending review.",
        "Original audio was moved to local quarantine and SHA-256 verified. HF history remains recoverable.",
        "Original metadata is preserved locally. Active HF/local recording manifests and checksums were updated.",
        "Railway, human-validation, recruitment, and payment state were not changed.", "",
        "Local paths in exclusions.json are relative to the railway-backups directory.",
        "The old 1,168-file audit is an immutable pre-cleanup report, not the current active inventory.", "",
        "## Files", "", "| File | Reason | Seconds |", "|---|---|---:|"]
    lines += [f"| `{e['filename']}` | {e['reason']} | {e['duration_sec']:.3f} |" for e in entries]
    lines += ["", "## Recovery", "", "Restore selected bytes from quarantine or the source HF revision. Reconcile the recording/session manifests and checksums before re-inclusion. Do not blindly reupload the original import or use the stale audit as an active file list."]
    (args.log_dir / "README.md").write_text("\n".join(lines) + "\n")
    (args.quarantine / "completed-log.json").write_bytes(serialized(manifest))
    retained_audit = [r for r in audit["rows"] if r["hf_path"] not in selected]
    active_review = {"hf_revision": result.oid, "measurements_from_revision": REVISION,
        "method": "Pre-cleanup measurements reused only for checksum-verified unchanged files; excluded rows removed.",
        "recordings": len(retained_audit),
        "flags_overlap": True,
        "flag_counts": dict(Counter(f for r in retained_audit for f in r["quality_flags"])),
        "rows": [r for r in retained_audit if r["quality_flags"]]}
    (args.batch / "post-cleanup-review.json").write_bytes(serialized(active_review))
    print(json.dumps({"status":"verified_complete","revision":result.oid,"quarantined":25,"remaining":1143}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Network errors can contain signed URLs. Inspect remote state before
        # retrying an uncertain commit; never print a credential-bearing trace.
        detail = str(error) if type(error) is ValueError else "Inspect quarantine and HF state before retrying."
        print(f"Cleanup stopped ({type(error).__name__}): {detail}", flush=True)
        raise SystemExit(1)
