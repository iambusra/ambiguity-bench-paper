#!/usr/bin/env python3
"""Verify original prediction/score exports that do not include raw receipts.

Writes a new audit only. Original predictions and scores are never rewritten.
This verifies exported coverage and score reproduction, not raw answer parsing.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import zipfile

from verify_unified_archive import equivalent, frozen_runner, require, sha


def verify(archive_path, source, output):
    archive_path, source, output = map(lambda p: Path(p).resolve(), (archive_path, source, output))
    require(not output.exists(), 'Audit already exists; original results will not be overwritten')
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Duplicate archive member names')
        data = {name: archive.read(name) for name in names}
    read = lambda name: json.loads(data[name])
    control = read('full-run.json')
    runner, parser = frozen_runner(source, control['source_sha256'])
    rows, legacy = runner.load_data()
    selection = read('selection.json')
    expected_selection = dict(protocol=runner.PROTOCOL, scope='full', audio_source='stream',
        tasks=['interpretation', 'sarcasm'], tracks=list(runner.TRACKS),
        data_revision=runner.DATA_REVISION, legacy_revision=runner.BUSRA_REVISION,
        data_digest=runner.digest({'current': rows, 'legacy': legacy}),
        recordings=[r['recording_id'] for r in rows],
        historical_recordings=[r['legacy']['id'] for r in legacy], coverage=runner.coverage(rows, legacy))
    require(selection == expected_selection, 'Selection differs from the complete pinned release')
    cases = runner.make_cases(rows, legacy, selection['tracks'], selection['tasks'])
    require(len(rows) == 4466 and len(cases) == 27572, 'Full coverage mismatch')
    key = lambda r: (r['task'], r['track'], r['id'], r['order'])
    expected = {key(case): case for case in cases}
    campaign = read('campaign-readiness.json'); audits = {}
    for model in control['models']:
        manifest = read(model+'/manifest.json')
        require(manifest['model'] == runner.MODELS[model]
                and manifest['script_sha256'] == control['source_sha256']['unified_bench.py']
                and manifest['audio_reader_sha256'] == control['source_sha256']['hf_audio_stream.py']
                and manifest['answer_parsing']['source_sha256'] == control['source_sha256']['answer_parsing.py']
                and manifest['answer_parsing']['policy'] == parser.POLICY
                and manifest['data_digest'] == selection['data_digest'], 'Model/source manifest mismatch')
        records = read(model+'/expanded-predictions.json')
        require(len(records) == len(expected) and {key(r) for r in records} == expected.keys(),
                'Expanded trial identities/coverage mismatch')
        jobs = defaultdict(list)
        for record in records:
            case = expected[key(record)]
            for field in ('label', 'pair', 'item', 'speaker'):
                require(record[field] == case[field], 'Label/group metadata mismatch')
            for field in ('view', 'category', 'recording_id'):
                require(record[field] == case['row'][field], 'Recording metadata mismatch')
            require(record['status'] in ('ok', 'invalid_output')
                    and (record['status'] == 'ok') == (record['prediction'] in ('r1', 'r2'))
                    and record['correct'] == (record['prediction'] == record['label']),
                    'Prediction/status inconsistency')
            require(record['p_r1'] is None or (math.isfinite(record['p_r1']) and 0 <= record['p_r1'] <= 1),
                    'Invalid exported continuous score')
            require(record['job_id'] == runner.digest(runner.request_identity(case, manifest)),
                    'Request identity mismatch')
            jobs[record['job_id']].append(record)
        require(len(jobs) == 19250 and all(len({r['status'] for r in group}) == 1 for group in jobs.values()),
                'Unique request coverage or alias status mismatch')
        scores = read(model+'/scores.json')
        require(equivalent(scores['results'], runner.make_report(records)), 'Original saved scores do not reproduce')
        counts = dict(Counter(r['status'] for r in records))
        collection = read(model+'/collection.json')
        require(collection == campaign[model] and collection['collection_complete'] is True
                and collection['status_counts'] == counts and collection['expected_unique_requests'] == len(jobs)
                and collection['expected_trials'] == len(records) and collection['valid_trials'] == counts.get('ok', 0),
                'Original collection report mismatch')
        audits[model] = dict(expanded_trials=len(records), unique_requests=len(jobs),
            expanded_status=counts, unique_status=dict(Counter(group[0]['status'] for group in jobs.values())),
            original_parsing_policy=parser.POLICY, coverage_verified=True,
            labels_orders_and_request_identities_verified=True, saved_scores_reproduced=True,
            checkpoint_revision=manifest['model']['revision'])
    result = dict(verification_status='passed', archive=archive_path.name,
        archive_sha256=sha(archive_path.read_bytes()), archive_members_crc_verified=len(data),
        frozen_files_sha256_verified=len(control['source_sha256']), models=audits,
        raw_receipts_present=False, raw_answer_parsing_verified=False,
        common_policy_rescore_performed=False,
        note='Original export verified from expanded predictions. Original bytes and original parser-policy scores are preserved; raw receipts remain outside this export.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.source, args.out), indent=2))


if __name__ == '__main__':main()
