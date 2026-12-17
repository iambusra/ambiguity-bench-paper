"""Read-only reconstruction of recording labels from Railway deployment history.

This is deployment-level evidence, not a claim that each browser saved a prompt
snapshot. Ambiguous/missing versions fail closed. No credentials are serialized.
"""
from datetime import datetime, timezone
import hashlib
import json
import re
import subprocess

PROJECT = "16153946-af2b-48a2-99d3-f649dff023cb"
SERVICE = "cc154647-aaf1-4a63-939d-0328ab8b7877"
ENVIRONMENT = "629456a8-4a58-4777-bced-d0e8672b93fd"
COLLECTION_REPO = "https://github.com/iambusra/voicedata-collection"
STIMULI_PATH = "stimuli/study-items.json"
LABEL_FIELDS = ("text", "interpretation_1", "interpretation_2")


def timestamp(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Recording/deployment timestamp needs a timezone")
    return result


def reconstruct(records, deployments, read_git):
    if not records or not deployments or len(deployments) >= 1000:
        raise ValueError("Need complete deployment history and nonempty recordings")
    start = min(timestamp(r["created_at"]) for r in records)
    end = max(timestamp(r["created_at"]) for r in records)
    history = sorted(deployments, key=lambda d: timestamp(d["createdAt"]))
    # REMOVED includes previously active deployments. Include every attempted
    # version during the collection window as a conservative check as well.
    before = [d for d in history if timestamp(d["createdAt"]) <= start
              and d["status"] in ("SUCCESS", "REMOVED")]
    if not before:
        raise ValueError("No deployed baseline before the first recording")
    selected = [before[-1]] + [d for d in history if start < timestamp(d["createdAt"]) <= end]
    versions, labels, snapshots, safe_deployments = {}, None, set(), []
    for deployment in selected:
        commit = deployment.get("meta", {}).get("commitHash", "")
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError("Deployment has no immutable Git source revision")
        data = read_git(commit, STIMULI_PATH)
        digest = hashlib.sha256(data).hexdigest()
        snapshots.add(digest)
        items = json.loads(data)
        current = {item["pair_id"]: item for item in items}
        if len(current) != len(items):
            raise ValueError("Duplicate pair IDs in collection stimuli")
        if labels is not None and current != labels:
            raise ValueError("Stimuli changed during collection; explicit per-session mapping needed")
        labels = current
        versions[commit] = {
            "stimuli_sha256": digest,
            "config_sha256": hashlib.sha256(read_git(commit, "config.js")).hexdigest(),
            "experiment_sha256": hashlib.sha256(read_git(commit, "experiment.js")).hexdigest(),
        }
        safe_deployments.append({"id": deployment["id"], "created_at": deployment["createdAt"],
                                 "status_at_audit": deployment["status"], "commit": commit})
    if len(snapshots) != 1:
        raise ValueError("Collection source files are not identical")
    for row in records:
        item = labels.get(row["pair_id"])
        if item is None or row["interpretation_id"] not in ("r1", "r2"):
            raise ValueError("Unknown recorded pair or interpretation ID")
        if "candidate_labels" in row:
            if any(row["candidate_labels"].get(k) != item[k] for k in LABEL_FIELDS):
                raise ValueError("Candidate labels disagree with deployed collection stimuli")
            expected = hashlib.sha256(json.dumps({k: item[k] for k in LABEL_FIELDS},
                                                ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if row.get("candidate_label_fingerprint") != expected:
                raise ValueError("Candidate label fingerprint mismatch")
        else:
            # Newer exports retain one candidate interpretation, not the option pair.
            # The options still come exclusively from the audited deployment history.
            reading = 1 if row["interpretation_id"] == "r1" else 2
            if row.get("text") != item["text"] or row.get("candidate_intended_interpretation") != item[f"interpretation_{reading}"]:
                raise ValueError("New export candidate disagrees with deployed labels")
    evidence = {
        "method": "reconstructed_deployment_history",
        "repository": COLLECTION_REPO, "stimuli_path": STIMULI_PATH,
        "railway_project": PROJECT, "railway_service": SERVICE, "railway_environment": ENVIRONMENT,
        "recording_start": start.isoformat(), "recording_end": end.isoformat(),
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "deployments": safe_deployments, "versions": versions,
        "stimuli_sha256": next(iter(snapshots)),
        "limitation": "Reconstructed from deployment history and stored reading IDs, not per-browser prompt snapshots.",
    }
    return evidence, labels


def verify_collection_history(records, repository):
    command = ["railway", "deployment", "list", "--project", PROJECT, "--service", SERVICE,
               "--environment", ENVIRONMENT, "--limit", "1000", "--json"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    def read_git(commit, path):
        return subprocess.run(["git", "-C", str(repository), "show", f"{commit}:{path}"],
                              capture_output=True, check=True).stdout
    return reconstruct(records, json.loads(result.stdout), read_git)
