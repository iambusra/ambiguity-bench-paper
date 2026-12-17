#!/usr/bin/env python3
"""Publish an explicit, verified Railway snapshot to the existing PRIVATE HF dataset."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from prepare_hf_import import RECORDING_FIELDS, DEMOGRAPHIC_FIELDS, ITEM_FIELDS, sha256

REPO = "oruk/oruk-ambiguity-bench-v1"
EXTRA_RECORDING_FIELDS = {"destination", "candidate_labels", "candidate_label_fingerprint",
                         "label_status", "pair_id_reused_with_changed_labels", "issues",
                         "same_hash_in_existing_hf", "session_document_present"}
SESSION_FIELDS = {"speaker_id", "assignment_condition", "created_at", "demographics",
                  "expected_recordings", "item_pairs", "attention_check", "final_attention_check",
                  "is_diagnostic", "uploaded_filenames", "has_demo_upload"}
CHECK_FIELDS = {"response", "response_label", "passed", "after_pair"}


def exact_allowlist(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Unexpected fields in {label}; upload stopped")


def validate_metadata(recordings, sessions):
    for row in recordings:
        exact_allowlist(row, set(RECORDING_FIELDS) | EXTRA_RECORDING_FIELDS, "recording")
        if row.get("candidate_labels") is not None:
            exact_allowlist(row["candidate_labels"], ITEM_FIELDS, "candidate labels")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.wav", row.get("filename", "")):
            raise ValueError("Unexpected audio filename")
        if row.get("destination") != "audio/" + row["filename"]:
            raise ValueError("Unexpected destination")
    for session in sessions:
        exact_allowlist(session, SESSION_FIELDS, "session")
        demos = session.get("demographics") or {}
        exact_allowlist(demos, DEMOGRAPHIC_FIELDS, "demographics")
        # Free text can contain accidental contact details even with safe keys.
        if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|https?://", json.dumps(demos)):
            raise ValueError("Possible contact detail in demographics; review locally before uploading")
        for key in ("attention_check", "final_attention_check"):
            exact_allowlist(session.get(key) or {}, CHECK_FIELDS, key)


def serialized(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def digest_pair(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}


def prepare_operations(batch, prefix):
    if not re.fullmatch(r"raw/railway/\d{4}-\d{2}-\d{2}", prefix):
        raise ValueError("Destination must be raw/railway/YYYY-MM-DD")
    recordings = json.loads((batch / "recordings.json").read_text())
    sessions = json.loads((batch / "sessions.json").read_text())
    inventory = json.loads((batch / "inventory.json").read_text())
    validate_metadata(recordings, sessions)
    sources, hashes = {}, {}
    for row in recordings:
        relative = row["destination"]
        source = batch / "originals" / relative
        if source.is_symlink() or not source.is_file():
            raise ValueError("Audio source is missing or is a symlink")
        if source.stat().st_size != row["byte_size"] or sha256(source) != row["sha256"]:
            raise ValueError("Local audio does not match the verified inventory")
        if relative in sources:
            raise ValueError("Duplicate audio path")
        sources[relative] = source
        # Hashes for both HF binary storage and Git storage are verified remotely.
        hashes[relative] = digest_pair(source.read_bytes())
    allowed_inventory = {"schema_version", "summary", "provenance", "historical_label_conflicts",
                         "existing_hf_issues", "session_consistency_issues", "limitations"}
    exact_allowlist(inventory, allowed_inventory, "inventory")
    inventory["limitations"] = [
        "This is the September 8 database snapshot, not a live collection feed.",
        "A saved session document is not proof of payment or successful final completion.",
        "Missing diagnostic status remains unknown.",
        "Candidate labels require collection-version confirmation; historical labels are unchanged.",
        "Checksums verify original bytes, not intelligibility or the intended reading.",
    ]
    inventory["audio_verification"] = {"files": len(recordings), "failed": 0,
                                       "bytes": sum(r["byte_size"] for r in recordings),
                                       "method": "SHA-256 and byte count against database snapshot"}
    readme = f"""# Railway raw archive: 2026-09-08

Private research data. Original audio and allowlisted metadata from the production
database snapshot dated September 8, 2026. This is an archival batch, not a new
analysis-ready split. The existing native/non_native dataset files are unchanged.

- {len(recordings)} original WAV recordings; no conversion or recompression.
- {len(sessions)} saved session documents. 922 recordings have matching session
  metadata; 88 lack a saved session document and remain flagged in recordings.json.
- Diagnostic status is unknown where it was not recorded. Attention-check responses
  are preserved for analysis, not used to automatically exclude recordings.
- 25 pair IDs have changed text or interpretations relative to the older HF data.
  Candidate labels are explicitly provisional. Preserve collection-specific labels
  when building combined coverage statistics or validation tasks.

## Contents

`audio/` contains original bytes. `recordings.json` maps files to pseudonymous
speaker IDs, pair/reading IDs, bucket object keys, hashes, and candidate labels.
`sessions.json` contains allowlisted demographics, attention-check results, and
expected session lengths. `inventory.json` records counts and source fingerprints.
`checksums.sha256` covers the audio and metadata files, excluding itself.

Admin payloads, recruitment identifiers, completion/withdrawal codes, credentials,
and the raw database dump are not included. Do not make this archive public.

This folder is outside the existing dataset split patterns. Access its files
directly for automated validation. Do not interpret a successful byte-integrity
check as evidence of audio quality, fluency, or a correctly conveyed interpretation.
"""
    for name, data in (("recordings.json", serialized(recordings)), ("sessions.json", serialized(sessions)),
                       ("inventory.json", serialized(inventory)), ("README.md", readme.encode())):
        sources[name] = data
        hashes[name] = digest_pair(data)
    checksum_data = "".join(f"{hashes[name]['sha256']}  {name}\n" for name in sorted(hashes)).encode()
    sources["checksums.sha256"] = checksum_data
    hashes["checksums.sha256"] = digest_pair(checksum_data)
    return sources, hashes


def credential():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    result = subprocess.run(["git", "credential", "fill"],
                            input="protocol=https\nhost=huggingface.co\n\n", text=True,
                            capture_output=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if result.returncode or not values.get("password"):
        raise RuntimeError("No existing Hugging Face credential available")
    return values["password"]


def matches_remote(remote, digest):
    if remote.size != digest["size"]:
        return False
    return remote.lfs.sha256 == digest["sha256"] if remote.lfs else remote.blob_id == digest["git_blob"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--prefix", default="raw/railway/2026-09-08")
    parser.add_argument("--upload", action="store_true", help="Explicitly authorize the HF commit")
    args = parser.parse_args()
    sources, hashes = prepare_operations(args.batch, args.prefix)
    print(json.dumps({"verified_local_files": len(sources), "destination": args.prefix}), flush=True)
    if not args.upload:
        print("Dry run complete. Nothing uploaded.")
        return
    from huggingface_hub import HfApi, RepoFile, CommitOperationAdd
    api = HfApi(token=credential())
    info = api.repo_info(REPO, repo_type="dataset")
    if info.private is not True:
        raise RuntimeError("Target dataset is not private; upload stopped")
    parent = info.sha
    def tree(revision):
        return {f.path: f for f in api.list_repo_tree(REPO, repo_type="dataset", recursive=True,
                                                     revision=revision) if isinstance(f, RepoFile)}
    before = tree(parent)
    expected = {args.prefix + "/" + name: digest for name, digest in hashes.items()}
    present = {name: f for name, f in before.items() if name.startswith(args.prefix + "/")}
    if present:
        if set(present) != set(expected) or any(not matches_remote(present[k], v) for k, v in expected.items()):
            raise RuntimeError("Destination already contains different data; nothing overwritten")
        revision = parent
        print("Batch already exists and matches. Verifying receipt.", flush=True)
    else:
        print("Private target confirmed. Uploading one additive archive commit.", flush=True)
        operations = [CommitOperationAdd(path_in_repo=args.prefix + "/" + name,
                                         path_or_fileobj=str(value) if isinstance(value, Path) else value)
                      for name, value in sources.items()]
        commit = api.create_commit(REPO, repo_type="dataset", operations=operations,
                                   commit_message="Archive verified Railway recordings from 2026-09-08",
                                   parent_commit=parent, num_threads=4)
        revision = commit.oid
        print("Upload committed. Checking remote hashes and existing files.", flush=True)
    after = tree(revision)
    if {k for k in after if k.startswith(args.prefix + "/")} != set(expected):
        raise RuntimeError("Remote batch file list mismatch")
    if any(not matches_remote(after[k], v) for k, v in expected.items()):
        raise RuntimeError("Remote file integrity mismatch")
    for name, previous in before.items():
        if name not in after or (after[name].blob_id, after[name].size) != (previous.blob_id, previous.size):
            raise RuntimeError("An existing dataset file changed; investigate before proceeding")
    if set(after) - set(before) - set(expected):
        raise RuntimeError("Unexpected file outside archive destination")
    if api.repo_info(REPO, repo_type="dataset").private is not True:
        raise RuntimeError("Privacy changed during verification")
    receipt = {"repository": REPO, "prefix": args.prefix, "private": True,
               "parent_revision": parent, "revision": revision,
               "verified_remote_files": len(expected), "existing_files_unchanged": True,
               "verified_at": datetime.now(timezone.utc).isoformat(), "files": hashes}
    path = args.batch / ("hf-upload-receipt-" + revision[:12] + ".json")
    with path.open("w", encoding="utf-8") as f:
        path.chmod(0o600)
        json.dump(receipt, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Server/library exceptions can contain signed URLs. Keep them out of logs.
        detail = str(error) if type(error) in (ValueError, RuntimeError) else "Check remote batch state before retrying."
        print(f"Upload stopped ({type(error).__name__}): {detail}", flush=True)
        raise SystemExit(1)
