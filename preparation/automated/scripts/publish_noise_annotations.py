#!/usr/bin/env python3
"""Publish explicit Yes/No noise labels only. Dry run unless --apply is supplied."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

from export_review_metadata import annotations, encoded, PREFIX
from upload_hf_batch import credential, REPO, digest_pair, matches_remote


def patch_csv(data, split, labels):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
    fields = list(reader.fieldnames)
    if 'noisy_but_understandable' not in fields:
        fields.append('noisy_but_understandable')
    rows = list(reader)
    found = set()
    for row in rows:
        path = f"data/{split}/{row['file_name']}"
        if path in labels:
            row['noisy_but_understandable'] = str(labels[path]['noisy_but_understandable']).lower()
            found.add(path)
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue().encode(), found


def patch_records(data, labels):
    rows = json.loads(data)
    found = set()
    for row in rows:
        path = PREFIX + '/' + row['destination']
        if path in labels:
            if row['sha256'] != labels[path]['sha256']:
                raise ValueError('Recording metadata hash mismatch')
            row['noisy_but_understandable'] = labels[path]['noisy_but_understandable']
            found.add(path)
        else:
            row.setdefault('noisy_but_understandable', None)
    return encoded(rows), found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--hf-root', type=Path, required=True)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Use a new receipt directory')
    review_bytes = a.review.read_bytes()
    review = json.loads(review_bytes)
    assessed = annotations(review, json.loads(a.report.read_text()))
    labels = {path: {k: row[k] for k in ('hf_path', 'sha256', 'noisy_but_understandable', 'reviewed_at')}
              for path, row in assessed.items() if type(row['noisy_but_understandable']) is bool}
    if not labels:
        raise ValueError('No explicit noise assessments to upload')
    from huggingface_hub import HfApi, RepoFile, hf_hub_download, CommitOperationAdd
    api = HfApi(token=credential())
    info = api.repo_info(REPO, repo_type='dataset')
    if info.private is not True:
        raise ValueError('Dataset must remain private')
    parent = info.sha
    def tree(revision):
        return {r.path: r for r in api.list_repo_tree(REPO, repo_type='dataset', revision=revision, recursive=True) if isinstance(r, RepoFile)}
    before = tree(parent)
    def read(path, revision=parent):
        return Path(hf_hub_download(REPO, path, repo_type='dataset', revision=revision, token=api.token,
                    cache_dir=None)).read_bytes()
    # The review may be based on an older revision. Require the exact same
    # retained audio bytes at the current parent, not just a matching filename.
    for path, row in labels.items():
        root = a.batch / 'originals' if path.startswith(PREFIX + '/') else a.hf_root
        relative = path.removeprefix(PREFIX + '/') if path.startswith(PREFIX + '/') else path
        local = (root / relative).resolve()
        if not local.is_relative_to(root.resolve()) or path not in before:
            raise ValueError('Reviewed audio missing from current dataset')
        digest = digest_pair(local.read_bytes())
        if digest['sha256'] != row['sha256'] or not matches_remote(before[path], digest):
            raise ValueError('Current HF audio differs from reviewed original')
    old, new, found = {}, {}, set()
    for split in ('native', 'non_native'):
        path = f'data/{split}/metadata.csv'
        old[path] = read(path)
        new[path], matched = patch_csv(old[path], split, labels)
        found.update(matched)
    path = PREFIX + '/recordings.json'
    old[path] = read(path)
    new[path], matched = patch_records(old[path], labels)
    found.update(matched)
    if found != set(labels):
        raise ValueError('Some assessments have no current recording metadata')
    path = PREFIX + '/checksums.sha256'
    old[path] = read(path)
    lines = old[path].decode().splitlines()
    indices = [i for i, line in enumerate(lines) if line.split('  ', 1)[-1] == 'recordings.json']
    if len(indices) != 1:
        raise ValueError('Unexpected Railway checksum manifest')
    lines[indices[0]] = hashlib.sha256(new[PREFIX + '/recordings.json']).hexdigest() + '  recordings.json'
    new[path] = ('\n'.join(lines) + '\n').encode()
    review_sha = hashlib.sha256(review_bytes).hexdigest()
    audit_path = f'quality/noise-assessments/{review_sha}.json'
    if audit_path in before:
        raise ValueError('This review snapshot was already published; inspect its receipt')
    new[audit_path] = encoded({'schema_version': 1, 'source_review_revision': review['hf_revision'],
        'parent_revision': parent, 'review_sha256': review_sha,
        'semantics': 'true=explicit Yes; false=explicit No; null/blank=not assessed. Not an exclusion criterion.',
        'annotations': list(labels.values())})
    docs_path = 'quality/noise-assessments/README.md'
    if docs_path in before:
        old[docs_path] = read(docs_path)
    new[docs_path] = b'''# Noise assessments

The `noisy_but_understandable` field is present in both split metadata.csv files
and raw/railway/2026-09-08/recordings.json. It records a human listening judgment:

- true: noisy but understandable.
- false: explicitly assessed No.
- null in JSON or blank in CSV: not assessed, not automatically clean.

These annotations do not delete audio or apply Keep/Exclude decisions. Each
JSON receipt links assessments to original audio SHA-256 hashes. Notes and
review history remain local. Older unassessed rows retain unknown values.

The dataset viewer's native/non_native splits cover the older collection.
Railway recordings retain this field in their archival recordings.json; this
metadata update does not merge that archive into the viewer splits.
'''
    new = {path: data for path, data in new.items() if data != old.get(path)}
    summary = {'repository': REPO, 'parent_revision': parent, 'review_sha256': review_sha,
        'assessed': len(labels), 'yes': sum(r['noisy_but_understandable'] for r in labels.values()),
        'no': sum(not r['noisy_but_understandable'] for r in labels.values()),
        'reviewed_not_assessed': len(assessed) - len(labels),
        'assessed_railway': sum(path.startswith(PREFIX + '/') for path in labels),
        'assessed_older': sum(path.startswith('data/') for path in labels),
        'audio_changes': 0, 'apply': a.apply, 'files': list(new)}
    print(json.dumps(summary, indent=2), flush=True)
    a.output.mkdir(parents=True)
    (a.output / 'review-snapshot.json').write_bytes(review_bytes)
    for path, data in new.items():
        dest = a.output / 'prepared' / path
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(data)
    for path, data in old.items():
        dest = a.output / 'before' / path
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(data)
    (a.output / 'plan.json').write_bytes(encoded(summary))
    if not a.apply:
        return
    if a.review.read_bytes() != review_bytes:
        raise ValueError('Review changed while planning; rerun with the latest saved labels')
    if api.repo_info(REPO, repo_type='dataset').private is not True:
        raise ValueError('Dataset privacy changed')
    commit = api.create_commit(REPO, repo_type='dataset', parent_commit=parent,
        operations=[CommitOperationAdd(path_in_repo=path, path_or_fileobj=data) for path, data in new.items()],
        commit_message=f'Add explicit noise assessments for {len(labels)} recordings; preserve all audio')
    (a.output / 'commit.json').write_bytes(encoded({'revision': commit.oid, 'parent': parent}))
    after = tree(commit.oid)
    if set(before) - set(after) or set(after) - set(before) != set(new) - set(before):
        raise ValueError('Unexpected remote inventory changes')
    for path, remote in before.items():
        if path not in new and (remote.blob_id, remote.size) != (after[path].blob_id, after[path].size):
            raise ValueError('Unrelated remote file changed')
    for path, data in new.items():
        if not matches_remote(after[path], digest_pair(data)) or read(path, commit.oid) != data:
            raise ValueError('Uploaded metadata verification failed')
    if api.repo_info(REPO, repo_type='dataset').private is not True:
        raise ValueError('Dataset privacy changed after upload')
    receipt = {**summary, 'revision': commit.oid, 'verified': True, 'private': True,
        'all_audio_and_unrelated_files_unchanged': True, 'verified_at': datetime.now(timezone.utc).isoformat()}
    (a.output / 'receipt.json').write_bytes(encoded(receipt))
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('Stopped: ' + (str(error) if type(error) is ValueError else type(error).__name__ + '; inspect local receipt before retrying.'), flush=True)
        raise SystemExit(1)
