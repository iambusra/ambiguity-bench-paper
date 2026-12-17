#!/usr/bin/env python3
"""Rebuild full-run scores offline; distinguish collected responses from valid answers."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import unified_bench as b
import check_prepared


def check(output, names):
    previous = b.OFFLINE
    b.OFFLINE = True
    try:
        return _check(output, names)
    finally:
        b.OFFLINE = previous


def _check(output, names):
    check_prepared.check(names, output, checkpoints=False, scope='full')
    rows, legacy = b.load_data()
    cases = b.make_cases(rows, legacy, list(b.TRACKS))
    data_digest = b.digest({'current': rows, 'legacy': legacy})
    marker = output/'full-run.json'
    workers = b.read(marker).get('workers_per_model', 1) if marker.exists() else 1
    args = SimpleNamespace(out=output, tracks=list(b.TRACKS), tasks=['interpretation', 'sarcasm'],
                           mode='score', scope='full', audio_source='stream',
                           max_new_calls=None, require_complete=False)
    results = {}
    for name in names:
        try:
            if workers > 1:
                from merge_full_workers import merge
                merge(output, name, workers, cases)
            b.execute_model(name, cases, args, data_digest)
            validity = b.readiness(name, cases, args)
            complete = all(status in ('ok', 'invalid_output') for status in validity['status_counts'])
            result = dict(validity, status='completed' if complete else 'incomplete',
                          response_validity=validity['status'], collection_complete=complete,
                          expected_unique_requests=b.request_count(cases))
        except Exception as error:
            result = {'status': 'error', 'collection_complete': False,
                      'error_type': type(error).__name__, 'error': str(error)}
        b.save(output / name / 'collection.json', result)
        results[name] = result
    b.save(output / 'campaign-readiness.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=['qwen', 'voxtral', 'qwen2.5-omni', 'phi4'], required=True)
    args = parser.parse_args()
    result = check(args.out, args.models)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(item['collection_complete'] for item in result.values()) else 1)
