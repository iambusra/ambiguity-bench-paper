#!/usr/bin/env python3
"""Audit an exported OpenAI pilot offline, preserving every original ZIP member."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace
import zipfile

from verify_unified_archive import equivalent, frozen_runner, require, sha

MODEL = 'gpt-audio-1.5'


def verify(archive_path, source, output):
    archive_path, source, output = [Path(p).resolve() for p in (archive_path, source, output)]
    require(not output.exists(), 'Choose a new output directory; original reports are never overwritten')
    require(not output.is_relative_to(source), 'Output must be outside frozen source')
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Duplicate archive members')
        for name in names:
            path = PurePosixPath(name)
            require(not path.is_absolute() and '..' not in path.parts and not path.name == '',
                    'Unsafe archive member')
        payloads = {name: archive.read(name) for name in names if not name.endswith('/')}
    def read(name):
        return json.loads(payloads[name])
    control = read('openai-pilot-submission.json')
    require(control['model'] == MODEL and control['scope'] == 'pilot', 'Not an OpenAI pilot')
    b, _ = frozen_runner(source, control['source_sha256'])
    b.OFFLINE = True
    rows, legacy = b.pilot_sample(*b.load_data())
    selection = read('selection.json')
    cases = b.make_cases(rows, legacy, selection['tracks'], selection['tasks'])
    require((len(cases), b.request_count(cases)) ==
            (control['expanded_trials'], control['unique_requests']), 'Pilot coverage mismatch')
    require(selection['recordings'] == [r['recording_id'] for r in rows] and
            selection['historical_recordings'] == [r['legacy']['id'] for r in legacy],
            'Selected recordings changed')
    data_digest = b.digest({'current': rows, 'legacy': legacy})
    require(selection['data_digest'] == data_digest, 'Selected data digest changed')
    require(selection['coverage'] == b.coverage(rows, legacy), 'Category/label coverage changed')
    manifest = read(MODEL+'/manifest.json')
    require(manifest['script_sha256'] == sha((source/'unified_bench.py').read_bytes()),
            'Runner hash mismatch')
    expected = {b.digest(b.request_identity(c, manifest)): b.request_identity(c, manifest) for c in cases}
    cases_by_request = {b.digest(b.request_identity(c, manifest)): c for c in cases}
    receipts = {}
    usage = Counter()
    for name in names:
        if not name.startswith(MODEL+'/receipts/') or not name.endswith('.json'):
            continue
        request_id = PurePosixPath(name).stem
        receipt = read(name)
        require(request_id in expected and receipt['request_identity'] == expected[request_id],
                'Unknown request identity')
        receipts[request_id] = receipt
        require(receipt['status'] in ('ok', 'invalid_output', 'api_error'), 'Uncertain request needs review')
        if receipt['http_status'] != 200:
            require(receipt['status'] == 'api_error' and receipt['finished'] is False,
                    'HTTP failure classified as successful')
            continue
        raw = receipt['raw']
        choice = raw['choices'][0]
        require(raw['model'] == receipt['model_version'] == MODEL, 'Provider model changed')
        require(choice['message']['content'] == receipt['answer'], 'Saved answer differs from provider')
        finished = choice['finish_reason'] == 'stop' and not choice['message'].get('refusal')
        require(bool(finished) == receipt['finished'], 'Finish status mismatch')
        case = cases_by_request[request_id]
        letter = b.parse_answer(receipt['answer'], case['task'],
                                b.options_for(case['row'], case['task'], case['order']))
        require(receipt['status'] == ('ok' if letter and finished else 'invalid_output'),
                'Receipt status differs from original parser')
        require(receipt['p_a'] is None, 'Unexpected continuous score')
        require(receipt['prepared_audio_sha256'] == expected[request_id]['source_audio_sha256'],
                'Sent audio hash differs from selected recording')
        tokens = raw['usage']
        detail = tokens['prompt_tokens_details']
        require(detail['audio_tokens'] + detail['text_tokens'] == tokens['prompt_tokens'],
                'Unaccounted input token modality')
        require(tokens['prompt_tokens'] + tokens['completion_tokens'] == tokens['total_tokens'],
                'Token total mismatch')
        require(tokens['completion_tokens_details']['audio_tokens'] == 0, 'Unexpected audio output')
        require(tokens['completion_tokens'] <= manifest['generation'][expected[request_id]['task']]['max_tokens'],
                'Output token budget exceeded')
        usage.update(audio_input_tokens=detail['audio_tokens'], text_input_tokens=detail['text_tokens'],
                     cached_input_tokens=detail['cached_tokens'], text_output_tokens=tokens['completion_tokens'])
    # Reproduce with the exact original scorer in a disposable output directory.
    # Provider/audio adapters are blocked even if frozen code changes unexpectedly.
    def forbidden(*args, **kwargs):
        raise AssertionError('Offline verification attempted inference or audio access')
    b.Hosted = b.Local = b.streamed_audio = b.prepare_audio = forbidden
    b.versions = lambda: manifest['software']
    with tempfile.TemporaryDirectory() as temporary:
        target = Path(temporary)
        for name, payload in payloads.items():
            p = target/name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(payload)
        args = SimpleNamespace(out=target, mode='score', scope='pilot', tracks=selection['tracks'],
                               tasks=selection['tasks'], audio_source=selection['audio_source'],
                               max_new_calls=0, require_complete=False)
        b.execute_model(MODEL, cases, args, data_digest)
        for filename in ('expanded-predictions.json', 'scores.json'):
            require(equivalent(read(MODEL+'/'+filename), b.read(target/MODEL/filename)),
                    'Saved '+filename+' does not reproduce')
        ready = b.readiness(MODEL, cases, args)
        require(ready == read(MODEL+'/readiness.json'), 'Saved readiness does not reproduce')
    cost = (Decimal(32)*usage['audio_input_tokens'] + Decimal('2.50')*usage['text_input_tokens'] +
            Decimal(10)*usage['text_output_tokens'])/Decimal(1_000_000)
    report = {
        'archive_sha256': sha(archive_path.read_bytes()), 'archive_members': len(payloads),
        'frozen_source_files_verified': len(control['source_sha256']),
        'jobs': control['jobs'], 'readiness': ready,
        'expected_unique_requests': len(expected), 'saved_unique_requests': len(receipts),
        'request_status_counts': dict(Counter(r['status'] for r in receipts.values())),
        'missing_unique_requests': len(expected)-len(receipts),
        'usage_successful_requests_only': dict(usage),
        'listed_price_cost_usd_successful_requests_only': str(cost),
        'prices_usd_per_million_tokens': {'audio_input':32, 'text_input':2.5, 'text_output':10},
        'pricing_reference': 'https://developers.openai.com/api/docs/models/gpt-audio-1.5',
        'pricing_checked': '2026-11-17', 'cost_is_provider_invoice': False,
        'cached_discount_applied': False,
        'original_predictions_scores_readiness_reproduced': True,
        'inference_audio_reads_downloads': False,
    }
    output.mkdir(parents=True)
    for name, payload in payloads.items():
        p = output/'original'/name
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f:
            f.write(payload)
    for name, data in [('audit.json', report),
                       ('original-members.sha256.json', {n:sha(p) for n,p in payloads.items()})]:
        with (output/name).open('x') as f:
            json.dump(data, f, indent=2)
            f.write('\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.source, args.out), indent=2))
