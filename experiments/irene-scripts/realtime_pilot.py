#!/usr/bin/env python3
"""Prepare, run, or check the fixed 108-trial / 100-request Realtime pilot."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import unified_bench as b
import realtime_adapter as adapter

ROOT = Path(__file__).resolve().parent
MODEL = adapter.MODEL
TASKS = ['interpretation', 'sarcasm']
TRACKS = list(b.TRACKS)


@contextmanager
def runtime():
    """Register an isolated adapter without editing the qualified core runner."""
    previous = b.MODELS.get(MODEL)
    hosted, generation, versions = b.Hosted, b.generation, b.versions
    b.MODELS[MODEL] = {'backend': 'openai-realtime', 'identity': MODEL,
        'adapter_sha256': {name:b.digest((ROOT/name).read_bytes())
                          for name in ('realtime_adapter.py', 'realtime_pilot.py')}}
    b.Hosted = lambda name: adapter.Realtime(name) if name == MODEL else hosted(name)
    b.generation = lambda name, task: adapter.generation_config() if name == MODEL else generation(name, task)
    def installed():
        result = dict(versions())
        for name in ('websocket-client', 'numpy', 'scipy', 'soundfile'):
            try:
                result[name] = md.version(name)
            except md.PackageNotFoundError:
                result[name] = None
        return result
    b.versions = installed
    try:
        yield
    finally:
        b.Hosted, b.generation, b.versions = hosted, generation, versions
        if previous is None:
            b.MODELS.pop(MODEL, None)
        else:
            b.MODELS[MODEL] = previous


def dependencies():
    needed = ('huggingface-hub','fsspec','pyarrow','numpy','scipy','soundfile','requests','websocket-client')
    versions, missing = {}, []
    for name in needed:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            missing.append(name)
    result = {'installed': versions, 'missing': missing}
    print(json.dumps(result, indent=2), flush=True)
    if missing:
        raise ValueError('Missing dependencies: '+', '.join(missing)+
                         '. For websocket-client alone: python -m pip install --no-deps websocket-client==1.8.0')
    return result


def selected():
    previous = b.OFFLINE
    b.OFFLINE = True
    try:
        rows, legacy = b.pilot_sample(*b.load_data())
    finally:
        b.OFFLINE = previous
    cases = b.make_cases(rows, legacy, TRACKS, TASKS)
    if (len(cases), b.request_count(cases)) != (108, 100):
        raise ValueError('Expected the fixed 108-trial / 100-request balanced pilot')
    selection = {'protocol': b.PROTOCOL, 'scope': 'pilot', 'audio_source': 'stream',
        'tasks': TASKS, 'tracks': TRACKS, 'data_revision': b.DATA_REVISION,
        'legacy_revision': b.BUSRA_REVISION, 'data_digest': b.digest({'current': rows, 'legacy': legacy}),
        'recordings': [r['recording_id'] for r in rows],
        'historical_recordings': [r['legacy']['id'] for r in legacy], 'coverage': b.coverage(rows, legacy)}
    return selection, cases


def prepare(output):
    selection, cases = selected()
    path = output/'selection.json'
    if path.exists() and b.read(path) != selection:
        raise ValueError('Existing selection changed; choose a new output')
    b.save(path, selection)
    audio_inputs = {(c['task'], c['row']['audio_sha256']) for c in cases if c['track'] != 'text_only'}
    b.save(output/'prepared.json', {'selection_digest': b.digest(selection),
           'prepared_task_audio_inputs': len(audio_inputs), 'audio_source': 'stream'})
    print('Prepared: 108 trials / 100 requests, all categories/views/conditions/orders.', flush=True)
    print('Metadata only; no audio reads, model imports, downloads or API requests.', flush=True)


def verify_source(output):
    record = b.read(output/'realtime-pilot-submission.json')
    for name, checksum in record['source_sha256'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or b.digest((ROOT/path).read_bytes()) != checksum:
            raise ValueError('Frozen source changed: '+name)


def summarize_usage(output):
    groups = defaultdict(lambda: {'requests': 0, 'audio_input_tokens': 0, 'text_input_tokens': 0,
                                  'output_tokens_including_reasoning': 0, 'uncached_price_usd': 0.0})
    statuses = Counter()
    missing_usage = []
    usage_errors = {}
    for path in sorted((output/MODEL/'receipts').glob('*.json')):
        receipt = b.read(path)
        statuses[receipt['status']] += 1
        response = (receipt.get('raw', {}).get('response_done') or {}).get('response', {})
        usage = response.get('usage')
        if usage is None:
            missing_usage.append(path.stem)
            continue
        try:
            cost = adapter.usage_cost(usage)
        except (adapter.ContractError, ValueError, KeyError, TypeError) as error:
            usage_errors[path.stem] = type(error).__name__
            continue
        identity = receipt['request_identity']
        key = 'historical_sarcasm' if identity['task'] == 'sarcasm' else identity['track']
        group = groups[key]
        group['requests'] += 1
        group['audio_input_tokens'] += usage['input_token_details']['audio_tokens']
        group['text_input_tokens'] += usage['input_token_details']['text_tokens']
        group['output_tokens_including_reasoning'] += usage['output_tokens']
        group['uncached_price_usd'] += cost
    result = {'model': MODEL, 'saved_request_status_counts': dict(statuses),
              'by_request_type': dict(groups), 'requests_without_usage': missing_usage,
              'requests_with_invalid_usage': usage_errors,
              'total_uncached_price_usd': sum(g['uncached_price_usd'] for g in groups.values()),
              'prices_usd_per_million': {'audio_input':32, 'text_input':4, 'text_output':24},
              'pricing_checked': '2026-11-18', 'pricing_reference':
              'https://developers.openai.com/api/docs/models/gpt-realtime-2.1',
              'notes': ['All billed output tokens, including reasoning, counted at text output rate.',
                        'No caching discount applied. Not a provider invoice.',
                        'Requests without usage may have uncertain charges; inspect their receipts.']}
    b.save(output/'usage-summary.json', result)
    return result


def run(output, checking=False):
    verify_source(output)
    selection, cases = selected()
    if b.read(output/'selection.json') != selection:
        raise ValueError('Saved selection differs from fixed pilot')
    if b.read(output/'prepared.json')['selection_digest'] != b.digest(selection):
        raise ValueError('Preparation did not complete for this selection')
    args = SimpleNamespace(out=output, scope='pilot', tracks=TRACKS, tasks=TASKS,
            audio_source='stream', mode='score' if checking else 'run',
            max_new_calls=0 if checking else 2, progress_every=0, require_complete=True)
    try:
        if not checking:
            if any((output/MODEL/'receipts').glob('*.json')):
                raise ValueError('Receipts already exist; do not automatically rerun paid work')
            # Exclusive marker also blocks Slurm requeue after an uncertain crash.
            with (output/'runtime-started.json').open('x') as stream:
                json.dump({'automatic_resume': False, 'max_provider_responses': 100}, stream)
            smoke = [next(c for c in cases if c['task']=='interpretation' and c['track']==track)
                     for track in ('text_only', 'audio_reference')]
            smoke_passed = False
            try:
                # Keep every order slot for the existing scorer. Only the first
                # two distinct inputs can execute; other slots remain missing.
                ordered = smoke+[c for c in cases if c not in smoke]
                b.execute_model(MODEL, ordered, args, selection['data_digest'])
                saved = b.read(output/MODEL/'expanded-predictions.json')
                keys = {(c['task'],c['track'],c['id'],c['order']) for c in smoke}
                checked = [r for r in saved if (r['task'],r['track'],r['id'],r['order']) in keys]
                smoke_passed = len(checked) == 2 and all(r['status']=='ok' for r in checked)
            finally:
                b.save(output/'smoke.json', {'passed': smoke_passed,
                       'conditions': ['text_only', 'audio_reference'],
                       'receipts_reused_by_pilot': True, 'accuracy_is_not_a_gate': True})
            if not smoke_passed:
                raise RuntimeError('Two-request compatibility check failed; no further calls started')
            print('Text-only and text+audio compatibility passed; continuing with at most 98 new requests.', flush=True)
            args.max_new_calls = 98
            args.progress_every = 10
        b.execute_model(MODEL, cases, args, selection['data_digest'])
        result = b.readiness(MODEL, cases, args)
        b.save(output/'readiness-realtime.json', {MODEL:result})
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        summarize_usage(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['deps', 'prepare', 'run', 'check'])
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.mode == 'deps':
        dependencies()
        return
    if args.out is None:
        parser.error('--out is required')
    if args.mode == 'prepare':
        prepare(args.out)
    else:
        with runtime():
            run(args.out, checking=args.mode == 'check')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # Exceptions from dependency/selection checks contain no credentials.
        # Provider errors are retained inside sanitized receipts by the adapter.
        print('Realtime pilot stopped:', type(error).__name__, str(error), file=sys.stderr)
        sys.exit(1)
