#!/usr/bin/env python3
"""Apply exactly the seven approved listening decisions; dry run by default."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil

from upload_hf_batch import REPO, credential, digest_pair, matches_remote, serialized

PARENT = "d50d59391b5260b4dec84fd75c6be0874c9f7cf0"
PREFIX = "raw/railway/2026-09-08"
PASS = "2026-09-09-listening-02"
DECISIONS_SHA = "249624b933d181e662a18c29a585d8db7ac682c29bc827049fad3e8de24e4855"
# The exact private target list belongs with external review data, not source code.
def load_approval_policy(path):
    value = json.loads(Path(path).read_text())
    if value.get("source_revision") != PARENT or value.get("review_sha256") != DECISIONS_SHA:
        raise ValueError("Approval policy does not bind the original review revision/hash")
    approved = value.get("approved")
    if not isinstance(approved, dict) or len(approved) != 7 or any(
        not isinstance(name, str) or Path(name).name != name or not name.endswith(".wav") or
        not isinstance(reason, str) or not reason.strip() for name, reason in approved.items()
    ):
        raise ValueError("Approval policy needs exactly seven explicit filename/reason entries")
    return approved



def approved_decisions(data, approved):
    if data["hf_revision"] != PARENT or data["applied_to_hf"]:
        raise ValueError("Unexpected review revision/state")
    chosen = [v for v in data["decisions"].values() if v["decision"] == "exclude"]
    if len(chosen) != 7 or {Path(v["hf_path"]).name: v["reason"] for v in chosen} != approved:
        raise ValueError("The seven authorized decisions changed")
    return chosen


def filter_csv(data, split, removed):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    rows = list(reader)
    keep = [r for r in rows if f"data/{split}/{r['file_name']}" not in removed]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=reader.fieldnames)
    writer.writeheader(); writer.writerows(keep)
    return output.getvalue().encode(), [r for r in rows if r not in keep]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--hf-root", type=Path, required=True)
    p.add_argument("--review-dir", type=Path, required=True)
    p.add_argument("--quarantine", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, required=True)
    p.add_argument("--approval-policy", type=Path, required=True, help="External private exact-target review policy")
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    review_path = a.review_dir / "decisions.json"
    review_bytes = review_path.read_bytes()
    if hashlib.sha256(review_bytes).hexdigest() != DECISIONS_SHA:
        raise ValueError("Review changed after approval; inspect before applying")
    review = json.loads(review_bytes)
    chosen = approved_decisions(review, load_approval_policy(a.approval_policy))
    removed = {d["hf_path"] for d in chosen}
    report = json.loads((a.batch / "post-cleanup-review.json").read_text())
    if report["hf_revision"] != PARENT:
        raise ValueError("Wrong current review manifest")
    report_rows = {r["hf_path"]: r for r in report["rows"]}
    from huggingface_hub import HfApi, RepoFile, hf_hub_download, CommitOperationAdd, CommitOperationDelete
    api = HfApi(token=credential())
    info = api.repo_info(REPO, repo_type="dataset")
    if info.private is not True or info.sha != PARENT:
        raise ValueError("HF is not private or has changed since review")
    def tree(rev):
        return {f.path:f for f in api.list_repo_tree(REPO,repo_type="dataset",revision=rev,recursive=True) if isinstance(f,RepoFile)}
    before = tree(PARENT)
    names = [PREFIX + "/" + n for n in ("recordings.json","sessions.json","inventory.json","README.md","checksums.sha256","exclusions.json")]
    names += [f"data/{s}/metadata.csv" for s in ("native","non_native")]
    old = {n:Path(hf_hub_download(REPO,n,repo_type="dataset",revision=PARENT,token=api.token,
           cache_dir=None)).read_bytes() for n in names}
    def local(path):
        if path.startswith(PREFIX+"/audio/"):
            return a.batch / "originals/audio" / Path(path).name
        if path.startswith(PREFIX+"/"):
            return a.batch / path.removeprefix(PREFIX+"/")
        return a.hf_root / path
    for n in names:
        if local(n).read_bytes() != old[n]:
            raise ValueError("Local metadata differs from reviewed HF version")
    entries = []
    for d in chosen:
        path = d["hf_path"]
        if path not in report_rows or report_rows[path]["file_sha256"] != d["sha256"]:
            raise ValueError("Decision is not linked to audited bytes")
        source = local(path)
        if source.is_symlink() or not source.is_file():
            raise ValueError("Source missing or symlinked")
        digest = digest_pair(source.read_bytes())
        if digest["sha256"] != d["sha256"] or not matches_remote(before[path],digest):
            raise ValueError("Audio hash mismatch")
        entries.append({"hf_path":path,"filename":Path(path).name,"sha256":d["sha256"],
            "bytes":digest["size"],"reason":d["reason"],"notes":d["notes"],
            "reviewed_at":d["reviewed_at"],"speaker_id":report_rows[path]["speaker_id"],
            "quarantine_relative_path":"quarantine/"+PASS+"/audio/"+Path(path).name,
            "original_local_location":("railway-backups/hf-import-2026-09-08/originals/audio/"+Path(path).name
                if path.startswith(PREFIX) else "oruk-ambiguity-bench-v1/"+path)})
    records = json.loads(old[PREFIX+"/recordings.json"])
    retained = [r for r in records if PREFIX+"/"+r["destination"] not in removed]
    if len(records)!=985 or len(retained)!=981:
        raise ValueError("Unexpected Railway recording count")
    new = {PREFIX+"/recordings.json":serialized(retained)}
    excluded_csv = {}
    for split,expected in (("native",2),("non_native",1)):
        name=f"data/{split}/metadata.csv"
        new[name],excluded_csv[split]=filter_csv(old[name],split,removed)
        if len(excluded_csv[split])!=expected:
            raise ValueError("Unexpected legacy CSV removal count")
    manifest={"pass_id":PASS,"source_revision":PARENT,"review_sha256":DECISIONS_SHA,
        "policy":"Exactly seven explicit human-listening exclusions approved by the owner. No additional flag-based exclusions.",
        "excluded":7,"retained":1136,"retained_railway":981,"retained_previous":155,"entries":entries}
    exclusion_path="quality/exclusions/"+PASS+".json"
    new[exclusion_path]=serialized(manifest)
    inv=json.loads(old[PREFIX+"/inventory.json"])
    inv["pre_listening_pass_summary"]=dict(inv["summary"])
    inv["summary"].update(existing_hf_recordings=155,railway_recordings=981,
        railway_speakers=len({r['speaker_id'] for r in retained}),
        recordings_with_saved_session=sum(r['session_document_present'] is True for r in retained),
        recordings_without_saved_session=sum(r['session_document_present'] is False for r in retained),
        recordings_with_inventory_issues=sum(bool(r['issues']) for r in retained),
        declared_audio_bytes=sum(r['byte_size'] for r in retained))
    inv["audio_verification"].update(files=981,bytes=inv["summary"]["declared_audio_bytes"])
    inv.setdefault("subsequent_exclusion_passes",[]).append({"pass_id":PASS,"railway_removed":4,"legacy_removed":3,"manifest":exclusion_path})
    # Saved session documents describe the original collection event. Keep
    # expected counts and original filenames as provenance, not active quotas.
    counts=Counter(r['speaker_id'] for r in retained)
    inv["retained_recordings_by_speaker"]=dict(sorted(counts.items()))
    inv["session_document_semantics"]="Historical collection metadata. recordings.json, not uploaded_filenames or expected_recordings, is the active quality-filtered inventory."
    new[PREFIX+"/inventory.json"]=serialized(inv)
    readme=old[PREFIX+"/README.md"].decode()
    # Retain prior-pass narrative under an explicit historical section.
    intro="""# Railway working archive: current listening-review status

After the second September 9 pass, 981 Railway recordings remain, plus 155 in
the older native/non_native splits: 1,136 total. The owner approved seven
listening exclusions: four Railway and three older files. The 51 Keep decisions
were preserved. No other flags caused automatic exclusions.

See /quality/exclusions/2026-09-09-listening-02.json for file hashes and reasons.
Both passes cumulatively removed 29 Railway and 3 older recordings from the
current HF revision. Originals and removed metadata remain in local quarantine,
and prior HF revisions remain recoverable. Railway itself is unchanged.

recordings.json and the split CSVs are the active file lists. sessions.json still
describes the original collection events, including historical expected counts
and uploaded filenames. Do not use those historical counts as retained totals.
The Railway archive is not yet integrated into the native/non_native splits;
collection-specific provisional labels still require confirmation.

## Historical first-pass documentation (counts below are not current)

"""
    new[PREFIX+"/README.md"]=(intro+readme).encode()
    # Verify every retained recording and prepare a reusable cleanup receipt.
    hashes={}
    for r in retained:
        path=PREFIX+"/"+r["destination"]
        digest=digest_pair(local(path).read_bytes())
        if digest['sha256']!=r['sha256'] or not matches_remote(before[path],digest):
            raise ValueError("Retained Railway audio changed")
        hashes[r['destination']]=digest
    for split in ('native','non_native'):
        for r in csv.DictReader(io.StringIO(new[f'data/{split}/metadata.csv'].decode())):
            path=f"data/{split}/{r['file_name']}"
            if not matches_remote(before[path],digest_pair(local(path).read_bytes())):
                raise ValueError("Retained older audio changed")
    for name in names:
        if name.startswith(PREFIX+'/') and not name.endswith('/checksums.sha256'):
            hashes[name.removeprefix(PREFIX+'/')]=digest_pair(new.get(name,old[name]))
    new[PREFIX+'/checksums.sha256']=''.join(f"{hashes[n]['sha256']}  {n}\n" for n in sorted(hashes)).encode()
    hashes['checksums.sha256']=digest_pair(new[PREFIX+'/checksums.sha256'])
    print(json.dumps({'remove':7,'railway':4,'older':3,'remaining':1136,'apply':a.apply}),flush=True)
    if not a.apply:return
    if a.quarantine.name!=PASS or a.quarantine.exists() or a.log_dir.exists():
        raise ValueError("Use fresh pass directories")
    if review_path.read_bytes()!=review_bytes:
        raise ValueError("Review was edited while planning")
    (a.quarantine/'audio').mkdir(parents=True)
    for name,data in old.items():
        target=a.quarantine/'metadata-before'/name
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    (a.quarantine/'decisions-before.json').write_bytes(review_bytes)
    (a.quarantine/'review-queue-before.json').write_bytes((a.batch/'post-cleanup-review.json').read_bytes())
    (a.quarantine/'excluded-csv-rows.json').write_bytes(serialized(excluded_csv))
    (a.quarantine/'excluded-railway-rows.json').write_bytes(serialized([r for r in records if r not in retained]))
    (a.quarantine/'planned-exclusions.json').write_bytes(serialized(manifest))
    for e in entries:shutil.move(str(local(e['hf_path'])),str(a.quarantine/'audio'/e['filename']))
    operations=[CommitOperationDelete(path_in_repo=path) for path in sorted(removed)]
    operations += [CommitOperationAdd(path_in_repo=path,path_or_fileobj=data) for path,data in new.items()]
    commit=api.create_commit(REPO,repo_type='dataset',parent_commit=PARENT,operations=operations,
        commit_message='Apply seven owner-reviewed audio exclusions and update active manifests')
    (a.quarantine/'hf-commit.json').write_bytes(serialized({'revision':commit.oid,'parent':PARENT}))
    after=tree(commit.oid)
    if set(before)-set(after)!=removed or set(after)-set(before)!={exclusion_path}:
        raise ValueError('Unexpected remote file changes')
    for path,f in before.items():
        if path not in removed and path not in new and (after[path].blob_id,after[path].size)!=(f.blob_id,f.size):
            raise ValueError('Unrelated remote file changed')
    for path,data in new.items():
        if not matches_remote(after[path],digest_pair(data)):raise ValueError('Metadata verification failed')
    if not api.repo_info(REPO,repo_type='dataset').private:raise ValueError('HF privacy changed')
    for e in entries:
        if digest_pair((a.quarantine/'audio'/e['filename']).read_bytes())['sha256']!=e['sha256']:
            raise ValueError('Quarantine verification failed')
    for path,data in new.items():
        if path!=exclusion_path:local(path).write_bytes(data)
    receipt={'repository':REPO,'prefix':PREFIX,'revision':commit.oid,'parent_revision':PARENT,
        'private':True,'files':hashes,'excluded_recordings':7,'verified_at':datetime.now(timezone.utc).isoformat(),
        'verified_remote_files':len(hashes),'unrelated_files_unchanged':True}
    (a.batch/('hf-cleanup-receipt-'+commit.oid[:12]+'.json')).write_bytes(serialized(receipt))
    remaining_rows=[r for r in report['rows'] if r['hf_path'] not in removed]
    report.update(hf_revision=commit.oid,recordings=1136,rows=remaining_rows,
        flag_counts=dict(Counter(f for r in remaining_rows for f in r['quality_flags'])))
    (a.batch/'post-cleanup-review.json').write_bytes(serialized(report))
    manifest.update(result_revision=commit.oid,status='verified_complete',verified_at=receipt['verified_at'])
    (a.review_dir/'applied-exclusions-2026-09-09-listening-02.json').write_bytes(serialized(manifest))
    # Preserve the original complete review and migrate only retained decisions
    # to the new byte-verified revision so Keep judgements need not be repeated.
    (a.review_dir/'decisions-before-listening-02.json').write_bytes(review_bytes)
    review.update(hf_revision=commit.oid,carried_forward_from_revision=PARENT,
        applied_exclusions_receipt='applied-exclusions-2026-09-09-listening-02.json',
        decisions={k:v for k,v in review['decisions'].items() if v['hf_path'] not in removed})
    review_path.write_bytes(serialized(review))
    a.log_dir.mkdir(parents=True)
    (a.log_dir/'exclusions.json').write_bytes(serialized(manifest))
    lines=['# Human-listening exclusion pass: September 9, 2026','',manifest['policy'],'',
        f"Source HF revision: `{PARENT}`. Result: `{commit.oid}`.",'',
        '7 removed: 4 Railway, 2 older native, 1 older non_native. 1,136 remain (981 Railway + 155 older).',
        '51 Keep decisions carried forward unchanged by audio checksum. 404 other flagged clips remain unreviewed.',
        'Originals, source manifests and the complete review history are preserved in local quarantine.',
        'Only the seven approved exclusions and necessary manifest/documentation updates were applied.',
        'HF remains private. Railway, recruitment, payment state and the human-validation branch are unchanged.','',
        '## Removed recordings','', '| File | Reason | Reviewer note |','|---|---|---|']
    lines += [f"| `{e['filename']}` | {e['reason']} | {e['notes'].replace('|','/')} |" for e in entries]
    lines += ['', '## Recovery', '', 'Paths and SHA-256 hashes are in exclusions.json. Originals are under railway-backups/quarantine/'+PASS+'/audio/. Restore selected files and their matching manifest rows together; prior HF revisions also retain them. Historical session expected counts are intentionally unchanged.']
    (a.log_dir/'README.md').write_text('\n'.join(lines)+'\n')
    (a.quarantine/'completed-log.json').write_bytes(serialized(manifest))
    print(json.dumps({'status':'verified_complete','revision':commit.oid,'removed':7,'remaining':1136}),flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(f"Stopped ({type(error).__name__}): "+(str(error) if type(error) is ValueError else 'Inspect HF and quarantine state before retrying.'),flush=True)
        raise SystemExit(1)
