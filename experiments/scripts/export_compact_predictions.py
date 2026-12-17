#!/usr/bin/env python3
"""Export paper prediction slots without dataset text, gold, or raw responses."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

CAMPAIGNS = [
    ('qwen', 'qwen-voxtral-full-results.zip', 'qwen/expanded-predictions.json'),
    ('voxtral', 'qwen-voxtral-full-results.zip', 'voxtral/expanded-predictions.json'),
    ('qwen2.5-omni', 'qwen25-omni-full-results.zip', 'qwen2.5-omni/expanded-predictions.json'),
    ('phi4', 'phi4-full-results.zip', 'phi4/expanded-predictions.json'),
    ('gpt-realtime-2.1', 'realtime-complete/realtime-complete-results.zip',
     'gpt-realtime-2.1/expanded-predictions.json'),
]
EXPECTED_ARCHIVE_SHA256 = {
    'qwen-voxtral-full-results.zip': '7994ef526e41d42c51aee9ce50de6435a2d8da9d725a8387fa660670fa8bf3dc',
    'qwen25-omni-full-results.zip': '8645f7e28807b85cce0161ea79e5494884c18fe7aeda72dd033f61706d3f1364',
    'phi4-full-results.zip': '309badcd4a61edf87a1d63d91ff1ff1a5c94321bd45f60c2f1f524866826e380',
    'realtime-complete/realtime-complete-results.zip': '6876b325f90c8501e03e1a005a3d4ced4bcd6659424664feab79cde05c084329',
}
FIELDS = ('recording_id', 'model', 'condition', 'order', 'prediction', 'status')
CONDITIONS = {'audio_reference', 'audio_only', 'text_only'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(records, model, expected_recordings=4466):
    """Select and validate main interpretation slots; do not alter predictions."""
    output, keys, identifiers = [], set(), set()
    for row in records:
        if row['task'] != 'interpretation':
            continue
        key = (row['recording_id'], row['track'], row['order'])
        if key in keys or row['track'] not in CONDITIONS or row['order'] not in (0, 1):
            raise ValueError('Duplicate or unknown recording/condition/order slot')
        if row['prediction'] not in ('r1', 'r2', None):
            raise ValueError('Unexpected parsed prediction')
        if row['status'] not in ('ok', 'invalid_output', 'missing', 'api_error'):
            raise ValueError('Unexpected response status')
        if (row['status'] == 'ok') != (row['prediction'] in ('r1', 'r2')):
            raise ValueError('Parsed prediction and status disagree')
        keys.add(key)
        identifiers.add(row['recording_id'])
        output.append(dict(zip(FIELDS, (
            row['recording_id'], model, row['track'], row['order'],
            row['prediction'], row['status']))))
    if len(identifiers) != expected_recordings or len(output) != expected_recordings*6:
        raise ValueError('Expected every recording in all three conditions and both orders')
    return sorted(output, key=lambda row: (row['recording_id'], row['condition'], row['order']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output directory; existing artifacts are never overwritten.')
    for _, archive_name, _ in CAMPAIGNS:
        if not (args.archive_root/archive_name).is_file():
            parser.error('Missing original export archive: '+archive_name)
    payloads, records, hashes = {}, [], {}
    # Validate every original export before writing any output.
    for model, archive_name, member in CAMPAIGNS:
        archive_path = args.archive_root/archive_name
        if archive_name not in hashes:
            hashes[archive_name] = sha256(archive_path)
            if hashes[archive_name] != EXPECTED_ARCHIVE_SHA256[archive_name]:
                parser.error('Source archive hash differs from the preserved campaign catalog: '+archive_name)
        with zipfile.ZipFile(archive_path) as archive:
            payload = archive.read(member)
        normalized = normalize(json.loads(payload), model)
        payloads[model] = normalized
        records.append({'model': model, 'archive': archive_name,
                        'archive_sha256': hashes[archive_name], 'member': member,
                        'member_sha256': hashlib.sha256(payload).hexdigest(),
                        'recordings': 4466, 'prediction_slots': len(normalized),
                        'output': model+'.csv'})
    args.out.mkdir(parents=True)
    for record in records:
        target = args.out/record['output']
        with target.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(payloads[record['model']])
        record['output_sha256'] = sha256(target)
    manifest = {'schema_version': 1, 'task': 'interpretation', 'fields': list(FIELDS),
                'rows': 133980, 'models': records,
                'source_dataset_revision': '835d1459a698eccf884541d6bbba151296b0979c',
                'data_revision_note': 'Source request identity; no historical/current view membership is exported.',
                'privacy': 'No gold, transcripts, options, requested readings, recruitment data, or raw responses.',
                'exporter_sha256': sha256(__file__)}
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Exported 133,980 preserved main-task prediction slots in five CSV files.')


if __name__ == '__main__':
    main()
