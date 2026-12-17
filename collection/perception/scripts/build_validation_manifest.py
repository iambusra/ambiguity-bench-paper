#!/usr/bin/env python3
"""Build a pinned private-HF validation manifest. Unproven labels are held back."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from collection_history import verify_collection_history

REPO = "oruk/oruk-ambiguity-bench-v1"


def token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    r = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=huggingface.co\n\n",
        capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT":"0"})
    fields = dict(x.split("=",1) for x in r.stdout.splitlines() if "=" in x)
    if r.returncode or not fields.get("password"):
        raise ValueError("A read token for the private HF dataset is required")
    return fields["password"]


def label_digest(text, one, two):
    # Same canonical encoding is checked independently by the JS server.
    return hashlib.sha256(json.dumps([text, one, two], ensure_ascii=False, separators=(",",":")).encode()).hexdigest()


def safe_labels(row):
    labels = [row.get(k) for k in ("text", "interpretation_1", "interpretation_2")]
    if any(not isinstance(s,str) or not s.strip() for s in labels) or labels[1] == labels[2]:
        raise ValueError("Missing or identical interpretation options")
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision", required=True)
    p.add_argument("--hf-root", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--railway-prefix", action="append", help="Repeat for each sanitized HF archive prefix")
    p.add_argument("--queue-report", type=Path, help="Local clip inventory for locating original audio, verified against HF")
    p.add_argument("--collection-repo", type=Path,
                   help="Reconstruct Railway labels using read-only deployment history and this Git checkout")
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Output must be a new directory")
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile
    api = HfApi(token=token())
    info = api.repo_info(REPO,repo_type="dataset",revision=a.revision)
    if info.private is not True or info.sha != a.revision:
        raise ValueError("Require a private dataset and immutable full revision")
    tree = {f.path:f for f in api.list_repo_tree(REPO,repo_type="dataset",revision=a.revision,recursive=True) if isinstance(f,RepoFile)}
    local_paths = {}
    if a.queue_report:
        for row in json.loads(a.queue_report.read_text())["rows"]:
            if row["hf_path"] in local_paths: raise ValueError("Duplicate local inventory path")
            local_paths[row["hf_path"]] = Path(row["local_path"])
    metadata = {}
    def read(name):
        data=Path(hf_hub_download(REPO,name,repo_type="dataset",revision=a.revision,token=api.token,
            cache_dir=None)).read_bytes()
        metadata[name]=hashlib.sha256(data).hexdigest()
        return data
    def audio_info(path, local):
        if path not in tree or local.is_symlink() or not local.is_file():
            raise ValueError("Recording missing from cleaned HF/local archive")
        data=local.read_bytes();digest=hashlib.sha256(data).hexdigest();remote=tree[path]
        git=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if remote.size!=len(data) or (remote.lfs.sha256!=digest if remote.lfs else remote.blob_id!=git):
            raise ValueError("Audio checksum does not match pinned HF snapshot")
        return digest,len(data)
    quality_path = "quality/clip-review/annotations.jsonl"
    quality = {}
    for line in read(quality_path).decode().splitlines():
        row = json.loads(line)
        if row["hf_path"] in quality: raise ValueError("Duplicate clip quality path")
        quality[row["hf_path"]] = row
    eligible,held=[],[]
    for split in ("native","non_native"):
        name=f"data/{split}/metadata.csv"
        for row in csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))):
            text,one,two=safe_labels(row)
            reading=row["reading"]
            if reading not in ("r1","r2") or row["intended_interpretation"] != (one if reading=="r1" else two):
                raise ValueError("Historical intended interpretation contradicts its answer pair")
            if row.get("correct_answer") != ("1" if reading=="r1" else "2"):
                raise ValueError("Historical correct-answer mapping contradicts reading")
            path=f"data/{split}/{row['file_name']}"
            source=local_paths.get(path, a.hf_root/path)
            digest,size=audio_info(path,source)
            labels_sha=label_digest(text,one,two)
            eligible.append({"id":hashlib.sha256(json.dumps([path,digest,labels_sha,reading],separators=(",",":")).encode()).hexdigest(),
                "hf_path":path,"audio_sha256":digest,"audio_bytes":size,
                "mime_type":"audio/mpeg" if path.endswith(".mp3") else "audio/wav",
                "speaker_id":row["actor_id"],"pair_id":row["pair_id"],"ambiguity_type":row["ambiguity_type"],
                "sentence_key":hashlib.sha256(text.strip().casefold().encode()).hexdigest(),
                "text":text,"interpretation_1":one,"interpretation_2":two,"intended_interpretation":reading,
                "label_version":labels_sha,"label_status":"verified_historical_metadata",
                "label_evidence":{"metadata_path":name,"metadata_sha256":metadata[name],"revision":a.revision},
                "source":"previous_"+split})
    histories = []
    for prefix in a.railway_prefix or ["raw/railway/2026-09-08"]:
        records_name=prefix+"/recordings.json"
        records=json.loads(read(records_name))
        history = None
        if a.collection_repo:
            history, collection_labels = verify_collection_history(records, a.collection_repo)
            history["metadata_path"] = records_name
            history["metadata_sha256"] = metadata[records_name]
            history["label_versions"] = {pair:label_digest(*safe_labels(item)) for pair,item in collection_labels.items()}
            evidence_sha=hashlib.sha256(json.dumps(history,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
            histories.append(history)
        for row in records:
            path=prefix+"/"+row["destination"]
            source=local_paths.get(path, a.batch/"originals"/row["destination"])
            digest,size=audio_info(path,source)
            if digest!=row["sha256"]:raise ValueError("Recording metadata hash mismatch")
            if history:
                text,one,two=safe_labels(collection_labels[row["pair_id"]])
                reading=row["interpretation_id"]
                labels_sha=label_digest(text,one,two)
                eligible.append({"id":hashlib.sha256(json.dumps([path,digest,labels_sha,reading],separators=(",",":")).encode()).hexdigest(),
                    "hf_path":path,"audio_sha256":digest,"audio_bytes":size,"mime_type":row["mime_type"],
                    "speaker_id":row["speaker_id"],"pair_id":row["pair_id"],"ambiguity_type":collection_labels[row["pair_id"]]["ambiguity_type"],
                    "sentence_key":hashlib.sha256(text.strip().casefold().encode()).hexdigest(),
                    "text":text,"interpretation_1":one,"interpretation_2":two,"intended_interpretation":reading,
                    "label_version":labels_sha,"label_status":"reconstructed_collection_history",
                    "label_evidence":{"metadata_path":records_name,"metadata_sha256":metadata[records_name],
                                      "revision":a.revision,"collection_evidence_sha256":evidence_sha},
                    "recorded_at":row["created_at"],"source":prefix})
            else:
                held.append({"hf_path":path,"audio_sha256":digest,"pair_id":row["pair_id"],
                    "reason":"recorded_stimulus_version_not_proven"})
    verified_count = len(eligible) + len(held)
    kept = []
    for row in eligible:
        review = quality.get(row["hf_path"])
        if not review or review.get("sha256") != row["audio_sha256"]:
            raise ValueError("Missing or mismatched clip review")
        if review.get("quality_decision") != "keep":
            held.append({"hf_path":row["hf_path"],"audio_sha256":row["audio_sha256"],"reason":"quality_"+str(review.get("quality_decision"))})
            continue
        if type(review.get("noisy_but_understandable")) is not bool:
            raise ValueError("Kept clip has an unfinished noise annotation")
        kept.append({**row,"quality_decision":"keep","noisy_but_understandable":review["noisy_but_understandable"],
                     "quality_evidence_sha256":metadata[quality_path]})
    eligible = kept
    if len({r['hf_path'] for r in eligible+held}) != verified_count:
        raise ValueError("Duplicate audio paths across input batches")
    if set(quality) != {r['hf_path'] for r in eligible+held}:
        raise ValueError("Input archives do not cover the full clip-quality inventory")
    manifest={"schema_version":2,"repository":REPO,"data_revision":a.revision,
        "created_at":datetime.now(timezone.utc).isoformat(),"source_metadata_sha256":metadata,
        "recordings":eligible,"held_recordings":held,
        "collection_evidence":histories,
        "quality_evidence":{"revision":a.revision,"metadata_path":quality_path,"metadata_sha256":metadata[quality_path]},
        "policy":"Historical labels remain version-specific. Railway labels are eligible only after checking identical deployed stimulus versions against stored candidate labels and reading IDs. No cross-version fallback by pair_id."}
    data=(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n").encode()
    a.output.mkdir(parents=True)
    (a.output/"manifest.json").write_bytes(data)
    receipt={"data_revision":a.revision,"manifest_sha256":hashlib.sha256(data).hexdigest(),
        "eligible":len(eligible),"held":len(held),"audio_verified":len(eligible)+len(held),
        "held_by_reason":{reason:sum(r['reason']==reason for r in held) for reason in sorted({r['reason'] for r in held})},
        "distinct_sentences":len({r['sentence_key'] for r in eligible}),
        "label_sources":{status:sum(r['label_status']==status for r in eligible)
                         for status in sorted({r['label_status'] for r in eligible})}}
    (a.output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    try:main()
    except Exception as error:
        print(f"Manifest build failed ({type(error).__name__}): "+(str(error) if type(error) is ValueError else "Check private dataset access and input files."))
        raise SystemExit(1)
