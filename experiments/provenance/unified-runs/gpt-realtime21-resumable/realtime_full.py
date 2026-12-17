#!/usr/bin/env python3
"""Qualified Realtime full-run preparation, partitioned workers and offline check."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import realtime_pilot as pilot
import run_full_worker as workers
import check_full_results as checker

b = pilot.b
ROOT = Path(__file__).resolve().parent
MODEL = pilot.MODEL
EXPECTED_TRIALS = 27572
EXPECTED_REQUESTS = 19250
PARTITION = 'sha256-request-first64-modulo-v1'


def qualification():
    proof = b.read(ROOT/'qualified-realtime-pilot.json')
    if (proof.get('model') != MODEL or proof.get('valid_trials') != 108 or
            proof.get('expected_trials') != 108 or proof.get('unique_requests') != 100 or
            proof.get('completed_requests') != 100 or len(proof.get('receipt_sha256', {})) != 100):
        raise ValueError('Passed v2 pilot evidence is incomplete')
    manifest = proof['manifest']
    with pilot.runtime():
        if manifest['model'] != b.MODELS[MODEL]:
            raise ValueError('Realtime adapter differs from qualified pilot')
        if manifest['generation'] != {task:b.generation(MODEL, task) for task in pilot.TASKS}:
            raise ValueError('Generation settings differ from qualified pilot')
    required = {'unified_bench.py':manifest['script_sha256'],
                'hf_audio_stream.py':manifest['audio_reader_sha256'],
                'answer_parsing.py':manifest['answer_parsing']['source_sha256']}
    required.update(manifest['model']['adapter_sha256'])
    for name, checksum in required.items():
        if b.digest((ROOT/name).read_bytes()) != checksum:
            raise ValueError('Qualified inference source changed: '+name)
    return proof


def selected():
    previous = b.OFFLINE; b.OFFLINE = True
    try: rows, legacy = b.load_data()
    finally: b.OFFLINE = previous
    cases = b.make_cases(rows, legacy, pilot.TRACKS, pilot.TASKS)
    if (len(cases), b.request_count(cases)) != (EXPECTED_TRIALS, EXPECTED_REQUESTS):
        raise ValueError('Full dataset/request counts changed')
    selection = {'protocol':b.PROTOCOL, 'scope':'full', 'audio_source':'stream',
        'tasks':pilot.TASKS, 'tracks':pilot.TRACKS, 'data_revision':b.DATA_REVISION,
        'legacy_revision':b.BUSRA_REVISION, 'data_digest':b.digest({'current':rows,'legacy':legacy}),
        'recordings':[r['recording_id'] for r in rows],
        'historical_recordings':[r['legacy']['id'] for r in legacy], 'coverage':b.coverage(rows,legacy)}
    return selection, cases


def full_manifest(selection):
    manifest = copy.deepcopy(qualification()['manifest'])
    manifest.update(scope='full', data_digest=selection['data_digest'])
    return manifest


def prepare(output, count):
    if not 1 <= count <= 4:
        raise ValueError('Choose one to four CPU workers')
    selection, cases = selected()
    manifest = full_manifest(selection)
    b.save(output/'selection.json', selection)
    b.save(output/'prepared.json', {'selection_digest':b.digest(selection), 'audio_source':'stream',
        'prepared_task_audio_inputs':len({(c['task'],c['row']['audio_sha256']) for c in cases if c['track']!='text_only'})})
    b.save(output/MODEL/'manifest.json', manifest)
    expected = {}
    for index in range(count):
        root = workers.worker_root(output,index)
        b.save(root/'selection.json', selection)
        b.save(root/MODEL/'manifest.json', manifest)
        b.save(root/MODEL/'worker-plan.json', {'model':MODEL,'index':index,'count':count,'partition_policy':PARTITION})
        expected[str(index)] = len(workers.owned_identities(cases,manifest,index,count))
    if sum(expected.values()) != EXPECTED_REQUESTS:
        raise ValueError('Worker partition coverage mismatch')
    b.save(output/'request-counts.json', expected)
    return expected


def verify_snapshot(output):
    control = b.read(output/'full-run.json')
    for name, checksum in control['source_sha256'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or b.digest((ROOT/path).read_bytes()) != checksum:
            raise ValueError('Frozen source changed: '+name)
    qualification()
    return control


def verify_receipts(output, index, count, cases, manifest):
    expected = workers.owned_identities(cases,manifest,index,count)
    paths = list((workers.worker_root(output,index)/MODEL/'receipts').glob('*.json'))
    for path in paths:
        receipt = b.read(path)
        if path.stem not in expected or receipt.get('request_identity') != expected[path.stem]:
            raise ValueError('Receipt identity or worker ownership mismatch')
        if receipt.get('status') not in ('ok','invalid_output'):
            raise ValueError('Nonfinal/failed receipt requires review before resume: '+str(path))
    return len(paths), len(expected)


def worker(output, index, attempt):
    control = verify_snapshot(output)
    count = control['workers_per_model']
    if not 0 <= index < count or attempt != control['attempt']:
        raise ValueError('Worker index or submission attempt changed')
    selection,cases = selected()
    if b.read(output/'selection.json') != selection:
        raise ValueError('Saved selection changed')
    manifest = full_manifest(selection)
    root = workers.worker_root(output,index)
    if b.read(root/MODEL/'worker-plan.json') != {'model':MODEL,'index':index,'count':count,'partition_policy':PARTITION}:
        raise ValueError('Frozen worker assignment changed')
    if b.read(root/MODEL/'manifest.json') != manifest:
        raise ValueError('Worker manifest changed')
    if b.versions() != manifest['software']:
        raise ValueError('experiment2 runtime differs from passed pilot; inspect package metadata')
    saved, expected = verify_receipts(output,index,count,cases,manifest)
    if control['worker_request_counts'][str(index)] != expected:
        raise ValueError('Recorded worker request count changed')
    marker = root/'attempts'/f'{attempt:03d}.json'; marker.parent.mkdir(exist_ok=True)
    with marker.open('x') as stream:
        json.dump({'started_at':time.time(),'initial_saved_requests':saved,'attempt':attempt},stream)
    args = SimpleNamespace(out=root,mode='run',scope='full',tracks=pilot.TRACKS,tasks=pilot.TASKS,
        audio_source='stream',max_new_calls=expected-saved,
        max_runtime_seconds=control['runtime_budget_seconds'],progress_every=100,
        request_shard_index=index,request_shard_count=count)
    try:
        b.execute_model(MODEL,cases,args,selection['data_digest'])
    finally:
        summary = workers.summarize(output,MODEL,index,count)
        pilot.summarize_usage(root)
        print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary['collection_complete'] else 75


def check(output):
    control = verify_snapshot(output)
    result = checker.check(output,[MODEL])
    pilot.summarize_usage(output)
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result[MODEL].get('collection_complete') else 1


def progress(output):
    # Read filenames and small control files only; never open/write live receipts.
    control = b.read(output/'full-run.json')
    total = saved = 0
    for index in range(control['workers_per_model']):
        root = workers.worker_root(output,index)
        n = sum(1 for _ in (root/MODEL/'receipts').glob('*.json'))
        expected = control['worker_request_counts'][str(index)]
        suffix = ''
        markers = sorted((root/'attempts').glob('*.json'))
        if markers:
            start = b.read(markers[-1]);new = n-start['initial_saved_requests']
            if new > 0 and n < expected:
                eta = (time.time()-start['started_at'])/new*(expected-n)/60
                suffix = f'; estimated remaining {eta:.0f} min'
        print(f'Worker {index}: {n/expected:.1%} ({n:,}/{expected:,} receipts){suffix}')
        total += expected;saved += n
    print(f'Overall: {saved/total:.1%} ({saved:,}/{total:,} receipts)')
    print('Receipt counts can include one in-flight call per worker. This check is read-only.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','worker','check','progress'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--index',type=int)
    parser.add_argument('--attempt',type=int)
    args = parser.parse_args()
    if args.mode=='progress':progress(args.out);return 0
    with pilot.runtime():
        if args.mode=='prepare':
            print(json.dumps(prepare(args.out,args.workers),indent=2));return 0
        if args.mode=='check':return check(args.out)
        if args.index is None or args.attempt is None:parser.error('worker requires --index and --attempt')
        return worker(args.out,args.index,args.attempt)


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print('Realtime full run stopped:',type(error).__name__,str(error),file=sys.stderr)
        raise SystemExit(1)
