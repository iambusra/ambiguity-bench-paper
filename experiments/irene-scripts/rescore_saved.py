#!/usr/bin/env python3
"""Rescore saved v3/v4 receipts offline into a separate directory; never run inference."""
import argparse
from collections import Counter
from contextlib import nullcontext
import fcntl
import json
import math
from pathlib import Path

import unified_bench as b
from answer_parsing import POLICY, parse_choice, strict_answer


SUPPORTED_PROTOCOLS = {'ambiguity-unified-stream-v3', 'ambiguity-unified-stream-v4'}


def load_selection(source):
    selection = b.read(source / 'selection.json')
    if selection['protocol'] not in SUPPORTED_PROTOCOLS:
        raise ValueError('Unsupported saved protocol')
    if (selection['data_revision'] != b.DATA_REVISION
            or selection['legacy_revision'] != b.BUSRA_REVISION):
        raise ValueError('Saved dataset revision differs from bundled release')
    if (not selection['tasks'] or not selection['tracks']
            or len(set(selection['tasks'])) != len(selection['tasks'])
            or len(set(selection['tracks'])) != len(selection['tracks'])
            or not set(selection['tasks']) <= {'interpretation', 'sarcasm'}
            or not set(selection['tracks']) <= set(b.TRACKS)):
        raise ValueError('Invalid saved tasks/tracks')
    old = b.OFFLINE
    b.OFFLINE = True
    try:
        all_rows, all_legacy = b.load_data()
    finally:
        b.OFFLINE = old
    indexed = {row['recording_id']: row for row in all_rows}
    historical = {row['legacy']['id']: row for row in all_legacy}
    rows = [indexed[key] for key in selection['recordings']]
    legacy = [historical[key] for key in selection['historical_recordings']]
    if (len(set(selection['recordings'])) != len(rows)
            or len(set(selection['historical_recordings'])) != len(legacy)
            or (rows and 'interpretation' not in selection['tasks'])
            or (legacy and 'sarcasm' not in selection['tasks'])):
        raise ValueError('Invalid saved recording selection')
    if (b.digest({'current': rows, 'legacy': legacy}) != selection['data_digest']
            or b.coverage(rows, legacy) != selection['coverage']):
        raise ValueError('Saved selection differs from frozen metadata')
    return selection, b.make_cases(rows, legacy, selection['tracks'], selection['tasks'])


def source_manifest(source, name, selection):
    manifest = b.read(source / name / 'manifest.json')
    expected = {
        'protocol': selection['protocol'], 'model': b.MODELS[name],
        'data_repo': b.DATA_REPO, 'data_revision': b.DATA_REVISION,
        'legacy_revision': b.BUSRA_REVISION, 'data_digest': selection['data_digest'],
        'scope': selection['scope'], 'audio_source': selection['audio_source'],
        'tracks': selection['tracks'], 'tasks': selection['tasks'],
        'generation': {task: b.generation(name, task) for task in ('interpretation', 'sarcasm')},
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f'{name}: saved manifest differs from selected inputs/model')
    return manifest


def identity_for(case, manifest):
    return {
        'manifest': b.digest({key: value for key, value in manifest.items() if key != 'software'}),
        'task': case['task'], 'track': case['track'], 'prompt': case['prompt'],
        'source_audio_sha256': (case['row']['audio_sha256']
                                if case['track'] != 'text_only' else None),
    }


def status_for(receipt, letter):
    status = receipt.get('status', 'missing')
    if status not in ('ok', 'invalid_output'):
        return status
    if receipt.get('http_status', 200) != 200:
        return 'api_error'
    return 'ok' if letter and receipt.get('finished') is True else 'invalid_output'


def rescore_model(source, name, selection, cases, manifest):
    # Live runners create and hold this lock before writing their manifest.
    # Exported JSON-only snapshots omit it; read those without creating files.
    lock_path = source / name / 'worker.lock'
    with (lock_path.open('r') if lock_path.exists() else nullcontext()) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        original = b.read(source / name / 'expanded-predictions.json')
        key = lambda record: (record['task'], record['track'], record['id'], record['order'])
        indexed = {key(record): record for record in original}
        if len(original) != len(cases) or len(indexed) != len(cases) or set(indexed) != {key(case) for case in cases}:
            raise ValueError(f'{name}: expanded trial identity/coverage mismatch')
        cached, hashes, records, strict_records = {}, {}, [], []
        expected_requests = set()
        for case in cases:
            identity = identity_for(case, manifest)
            request_id = b.digest(identity)
            expected_requests.add(request_id)
            if request_id not in cached:
                path = source / name / 'receipts' / (request_id + '.json')
                if path.exists():
                    payload = path.read_bytes()
                    cached[request_id] = json.loads(payload)
                    hashes[request_id] = b.digest(payload)
                    if cached[request_id].get('request_identity') != identity:
                        raise ValueError(f'{name}: receipt request identity mismatch')
                else:
                    cached[request_id] = {'status': 'missing'}
            receipt = cached[request_id]
            record = indexed[key(case)]
            expected_fields = {field: case[field] for field in ('task', 'track', 'id', 'order', 'label', 'pair', 'item', 'speaker')}
            expected_fields.update(recording_id=case['row']['recording_id'],
                                   view=case['row']['view'], category=case['row']['category'],
                                   job_id=request_id, status=receipt.get('status'))
            if any(record.get(field) != value for field, value in expected_fields.items()):
                raise ValueError(f'{name}: saved expanded trial differs from receipt/metadata')
            p_a = receipt.get('p_a')
            if p_a is not None and (type(p_a) not in (int, float) or not math.isfinite(p_a) or not 0 <= p_a <= 1):
                raise ValueError(f'{name}: invalid saved continuous score')
            expected_score = None if p_a is None else (1 - p_a if case['order'] else p_a)
            if record.get('p_r1') != expected_score:
                raise ValueError(f'{name}: continuous score differs from saved receipt')
            answer = receipt.get('answer', '')
            letter, method = parse_choice(answer, case['task'], b.options_for(case['row'], case['task'], case['order']))
            strict = strict_answer(answer, case['task'])
            normalized_status, strict_status = status_for(receipt, letter), status_for(receipt, strict)
            prediction = b.canonical(letter, case['order']) if normalized_status == 'ok' else None
            strict_prediction = b.canonical(strict, case['order']) if strict_status == 'ok' else None
            records.append(dict(record, status=normalized_status, prediction=prediction,
                                correct=prediction == case['label'], original_status=record['status'],
                                strict_status=strict_status, strict_prediction=strict_prediction,
                                answer_parse_method=method))
            strict_records.append(dict(record, status=strict_status, prediction=strict_prediction,
                                       correct=strict_prediction == case['label']))
        unexpected = {p.stem for p in (source / name / 'receipts').glob('*.json')} - expected_requests
        if unexpected:
            raise ValueError(f'{name}: unexpected receipts outside saved selection')
        counts = Counter(record['status'] for record in records)
        result = {
            'status': 'passed' if counts.get('ok', 0) == len(cases) else 'needs_review',
            'expected_trials': len(cases), 'valid_trials': counts.get('ok', 0),
            'strict_valid_trials': sum(record['status'] == 'ok' for record in strict_records),
            'recovered_option_echo_trials': sum(record['status'] == 'ok' and record['strict_status'] != 'ok' for record in records),
            'status_counts': dict(counts), 'parsing_policy': POLICY,
            'parse_method_counts': dict(Counter(record['answer_parse_method'] for record in records)),
            'unique_saved_requests': len(hashes), 'expected_unique_requests': len(expected_requests),
        }
        return records, strict_records, result, hashes


def rescore(source, output, names):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('Choose a separate output directory outside the original run')
    if not names or len(set(names)) != len(names) or any(name not in b.MODELS for name in names):
        raise ValueError('Choose distinct registered models')
    selection, cases = load_selection(source)
    manifests = {name: source_manifest(source, name, selection) for name in names}
    # Validate/read all source files before creating outputs.
    scored = {name: rescore_model(source, name, selection, cases, manifests[name]) for name in names}
    provenance = {
        'parsing_policy': POLICY, 'source_directory': str(source),
        'source_selection_sha256': b.digest((source / 'selection.json').read_bytes()),
        'source_manifests': manifests,
        'source_receipt_sha256': {name: scored[name][3] for name in names},
        'parser_sha256': b.digest((b.ROOT / 'answer_parsing.py').read_bytes()),
        'scorer_sha256': b.digest(Path(__file__).read_bytes()),
        'metric_source_sha256': b.digest((b.ROOT / 'unified_bench.py').read_bytes()),
        'note': 'Post-hoc scoring policy revision. Original receipts/results are unchanged; strict-format comparison is saved separately.',
    }
    marker = output / 'rescore-manifest.json'
    if output.exists() and any(output.iterdir()) and not marker.is_file():
        raise ValueError('Output directory is not an existing saved-response rescore')
    if marker.exists() and b.read(marker) != provenance:
        raise ValueError('Rescore inputs/policy changed; choose a new output directory')
    b.save(marker, provenance)
    b.save(output / 'selection.json', selection)
    checks = {}
    for name in names:
        records, strict_records, result, _ = scored[name]
        directory = output / name
        b.save(directory / 'expanded-predictions.json', records)
        b.save(directory / 'readiness.json', result)
        for filename, data, policy in [('scores.json', records, POLICY),
                                       ('scores-strict.json', strict_records, 'original-strict-format')]:
            b.save(directory / filename, {'model': name, 'source_protocol': selection['protocol'],
                'parsing_policy': policy, 'results': b.make_report(data),
                'notes': ['Fixed trial denominators; unresolved outputs remain invalid.',
                          'Continuous token scores are preserved unchanged.',
                          'Strict and revised format policies are separate reports.']})
        checks[name] = result
    b.save(output / 'readiness.json', checks)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result = rescore(args.input, args.out, args.models)
    print(json.dumps(result, indent=2))
    print('Offline rescoring complete: no inference, model imports, audio reads or downloads.')
    if args.require_complete and any(item['status'] != 'passed' for item in result.values()):
        raise SystemExit('Some responses remain invalid; reports were saved for review.')


if __name__ == '__main__':
    main()
