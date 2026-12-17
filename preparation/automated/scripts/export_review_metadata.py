#!/usr/bin/env python3
"""Prepare HF metadata annotations locally; no uploads or audio deletions.

The generated plan names exact source hashes and an HF parent revision for a
later separately approved upload. Free-text notes and edit history stay local.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from review_audio import export_decisions, noise_flag

PREFIX = "raw/railway/2026-09-08"


def annotations(review, report):
    if review["hf_revision"] != report["hf_revision"]:
        raise ValueError("Review and audited snapshot revisions differ")
    rows = {r["hf_path"]: r for r in report["rows"]}
    result = {}
    for key, row in export_decisions(review)["decisions"].items():
        path = row["hf_path"]
        if (path in result or path not in rows or row["sha256"] != rows[path]["file_sha256"] or
            key != hashlib.sha256(path.encode()).hexdigest()[:24] or row["id"] != key or
            row["decision"] not in {"keep", "exclude", "unsure"}):
            raise ValueError("Review does not match the audited recording")
        result[path] = {"hf_path": path, "sha256": row["sha256"],
            "audio_review_decision": row["decision"],
            "noisy_but_understandable": noise_flag(row.get("noisy_but_understandable")),
            "reviewed_at": row["reviewed_at"]}
    return result


def annotate_csv(data, split, labels):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    fields = list(reader.fieldnames or [])
    for field in ("audio_review_decision", "noisy_but_understandable"):
        if field not in fields:
            fields.append(field)
    rows = list(reader)
    for row in rows:
        label = labels.get(f"data/{split}/{row['file_name']}")
        if label:
            row["audio_review_decision"] = label["audio_review_decision"]
            noisy = label["noisy_but_understandable"]
            row["noisy_but_understandable"] = "" if noisy is None else str(noisy).lower()
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    return output.getvalue().encode()


def annotate_railway(records, labels):
    result = []
    for original in records:
        row = dict(original)
        label = labels.get(PREFIX + "/" + row["destination"])
        if label:
            if row["sha256"] != label["sha256"]:
                raise ValueError("Railway metadata hash differs from review")
            row.update({k: label[k] for k in ("audio_review_decision", "noisy_but_understandable")})
        else:
            row.setdefault("audio_review_decision", None)
            row.setdefault("noisy_but_understandable", None)
        result.append(row)
    return result


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--hf-root", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Use a new export directory")
    review_bytes = a.review.read_bytes()
    review = json.loads(review_bytes)
    labels = annotations(review, json.loads(a.report.read_text()))
    old, new = {}, {}
    for split in ("native", "non_native"):
        name = f"data/{split}/metadata.csv"
        old[name] = (a.hf_root / name).read_bytes()
        new[name] = annotate_csv(old[name], split, labels)
    name = PREFIX + "/recordings.json"
    old[name] = (a.batch / "recordings.json").read_bytes()
    records = json.loads(old[name])
    new[name] = encoded(annotate_railway(records, labels))
    checksum_path = PREFIX + "/checksums.sha256"
    old[checksum_path] = (a.batch / "checksums.sha256").read_bytes()
    lines = old[checksum_path].decode().splitlines()
    replaced = 0
    for index, line in enumerate(lines):
        parts = line.split("  ", 1)
        if len(parts) == 2 and parts[1] == "recordings.json":
            lines[index] = hashlib.sha256(new[name]).hexdigest() + "  recordings.json"
            replaced += 1
    if replaced != 1:
        raise ValueError("Expected one recordings.json checksum entry")
    new[checksum_path] = ("\n".join(lines) + "\n").encode()
    inventory = {PREFIX + "/" + r["destination"] for r in records}
    for split in ("native", "non_native"):
        inventory.update(f"data/{split}/{r['file_name']}" for r in
            csv.DictReader(io.StringIO(old[f"data/{split}/metadata.csv"].decode("utf-8-sig"))))
    if set(labels) - inventory:
        raise ValueError("Reviewed recording missing from active metadata")
    # Check the original audio bytes without moving, transforming, or deleting.
    for path, label in labels.items():
        root = a.batch / "originals" if path.startswith(PREFIX + "/") else a.hf_root
        relative = path.removeprefix(PREFIX + "/") if path.startswith(PREFIX + "/") else path
        local = (root / relative).resolve()
        if not local.is_relative_to(root.resolve()) or hashlib.sha256(local.read_bytes()).hexdigest() != label["sha256"]:
            raise ValueError("Reviewed local audio differs from its hash")
    review_sha = hashlib.sha256(review_bytes).hexdigest()
    annotation_path = f"quality/listening-reviews/{review_sha}.json"
    new[annotation_path] = encoded({"schema_version": 1, "source_revision": review["hf_revision"],
        "review_sha256": review_sha, "annotations": list(labels.values()),
        "semantics": {"noisy_but_understandable": "true=yes; false=explicit No; null=not assessed",
            "audio_review_decision": "Review judgment only. Exclude does not delete files or apply an exclusion."}})
    plan = {"repository": "oruk/oruk-ambiguity-bench-v1", "parent_revision": review["hf_revision"],
        "review_sha256": review_sha, "upload_performed": False, "audio_changes": 0,
        "reviewed": len(labels), "noise_yes": sum(r["noisy_but_understandable"] is True for r in labels.values()),
        "noise_no": sum(r["noisy_but_understandable"] is False for r in labels.values()),
        "noise_not_assessed": sum(r["noisy_but_understandable"] is None for r in labels.values()),
        "files": [{"path": path, "before_sha256": hashlib.sha256(old[path]).hexdigest() if path in old else None,
            "after_sha256": hashlib.sha256(data).hexdigest()} for path, data in new.items()]}
    a.output.mkdir(parents=True)
    for path, data in new.items():
        dest = a.output / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    (a.output / "upload-plan.json").write_bytes(encoded(plan))
    print(json.dumps({k: v for k, v in plan.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
