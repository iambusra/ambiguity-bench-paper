#!/usr/bin/env python3
"""Run one deterministic partition of full-scope requests on one GPU."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import unified_bench as b
import check_prepared


def worker_root(output, index):
    return output/'workers'/f'{index:03d}'


def owned_identities(cases, manifest, index, count):
    identities = {}
    for case in cases:
        identity = b.request_identity(case, manifest)
        key = b.digest(identity)
        if b.request_owner(key, count) == index:
            identities[key] = identity
    return identities


def summarize(output, name, index, count):
    root = worker_root(output, index)/name
    manifest = b.read(root/'manifest.json')
    rows, legacy = b.load_data()
    cases = b.make_cases(rows, legacy, list(b.TRACKS))
    expected = owned_identities(cases, manifest, index, count)
    statuses = Counter()
    actual = set()
    for path in (root/'receipts').glob('*.json'):
        receipt = b.read(path)
        if path.stem not in expected or receipt.get('request_identity') != expected[path.stem]:
            raise ValueError('Receipt is outside this worker partition or has a changed identity')
        actual.add(path.stem)
        statuses[receipt.get('status', 'missing')] += 1
    statuses['missing'] += len(set(expected)-actual)
    if not statuses['missing']:
        del statuses['missing']
    complete = set(statuses) <= {'ok', 'invalid_output'}
    result = {'collection_complete': complete, 'model': name, 'worker_index': index,
              'worker_count': count, 'expected_unique_requests': len(expected),
              'saved_unique_requests': len(actual), 'status_counts': dict(statuses)}
    b.save(root/'worker-readiness.json', result)
    return result


def run(args):
    output = args.out.resolve()
    if args.count < 1 or not 0 <= args.index < args.count:
        raise ValueError('Invalid worker index/count')
    root = worker_root(output, args.index)
    plan = {'model': args.model, 'index': args.index, 'count': args.count,
            'partition_policy': 'sha256-request-first64-modulo-v1'}
    path = root/args.model/'worker-plan.json'
    if path.exists() and b.read(path) != plan:
        raise ValueError('Worker assignment changed; use the original count/index')
    b.save(path, plan)
    check_prepared.check([args.model], output, checkpoints=False, scope='full')
    rows, legacy = b.load_data()
    cases = b.make_cases(rows, legacy, list(b.TRACKS))
    b.save(root/'selection.json', b.read(output/'selection.json'))
    runtime = SimpleNamespace(out=root, mode='run', scope='full', tracks=list(b.TRACKS),
                              tasks=['interpretation', 'sarcasm'], audio_source='stream',
                              max_new_calls=None, max_runtime_seconds=args.budget, progress_every=100,
                              request_shard_index=args.index, request_shard_count=args.count)
    b.execute_model(args.model, cases, runtime, b.digest({'current': rows, 'legacy': legacy}))
    result = summarize(output, args.model, args.index, args.count)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result['collection_complete'] else 75


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', choices=['qwen', 'voxtral', 'qwen2.5-omni', 'phi4'], required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--budget', type=int, required=True)
    raise SystemExit(run(parser.parse_args()))
