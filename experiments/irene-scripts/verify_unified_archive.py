#!/usr/bin/env python3
"""Verify a full-run ZIP against its frozen source, without inference or audio.

Reads receipts directly from the archive. Writes compact audit and score files;
original archive members and frozen source remain unchanged.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import sys
import zipfile

import answer_parsing as common_parser


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def equivalent(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equivalent(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)
    return left == right


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def frozen_runner(source, checksums):
    for name, checksum in checksums.items():
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and '..' not in relative.parts,
                'Unsafe frozen-source path')
        path = source/name
        require(path.is_file() and sha(path.read_bytes()) == checksum,
                'Frozen source missing or changed: '+name)
    require({'unified_bench.py', 'answer_parsing.py', 'hf_audio_stream.py'} <= checksums.keys(),
            'Frozen source inventory is incomplete')
    parser = load_module(source/'answer_parsing.py', 'verified_original_parser')
    previous = sys.modules.get('answer_parsing')
    sys.modules['answer_parsing'] = parser
    try:
        runner = load_module(source/'unified_bench.py', 'verified_frozen_runner')
    finally:
        if previous is None:
            sys.modules.pop('answer_parsing', None)
        else:
            sys.modules['answer_parsing'] = previous
    runner.OFFLINE = True
    return runner, parser


def normalized_status(receipt, letter):
    if receipt.get('http_status', 200) != 200:
        return 'api_error'
    return 'ok' if letter and receipt.get('finished') is True else 'invalid_output'


def verify_hosted_receipt(adapter, receipt, track):
    """Check recorded session and native input routing without audio or API access."""
    raw = receipt.get('raw') or {}
    adapter.validate_session((raw.get('session_updated') or {})['session'])
    response = (raw.get('response_done') or {})['response']
    require(response.get('status') == 'completed', 'Unfinished Realtime response')
    usage = response['usage']
    cost = adapter.usage_cost(usage)
    require(usage['output_tokens'] <= adapter.MAX_OUTPUT_TOKENS, 'Realtime output cap exceeded')
    has_audio = track != 'text_only'
    require(bool(usage['input_token_details']['audio_tokens']) == has_audio, 'Realtime input modality mismatch')
    transport = receipt.get('transport_audio')
    if has_audio:
        require(isinstance(transport, dict) and transport.get('format') == 'pcm_s16le'
                and transport.get('sample_rate') == 24000 and transport.get('channels') == 1
                and 0 < transport.get('seconds', 0) <= 120
                and transport.get('encoded_sha256') == receipt.get('prepared_audio_sha256'),
                'Realtime audio transport metadata differs from prepared input')
    else:
        require(transport is None and receipt.get('prepared_audio_sha256') is None,
                'Text-only Realtime request carries audio metadata')
    return cost


def verify(archive_path, source, model, output):
    archive_path, source, output = map(lambda p: Path(p).resolve(), (archive_path, source, output))
    require(not output.is_relative_to(source), 'Output must be outside frozen source')
    archive_checksum = sha(archive_path.read_bytes())
    member_hashes = {}
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Archive has duplicate member names')
        for name in names:
            path = PurePosixPath(name)
            require(not path.is_absolute() and '..' not in path.parts, 'Unsafe archive member path')
        def payload(name):
            data = archive.read(name)  # ZIP CRC is checked on every read.
            member_hashes[name] = sha(data)
            return data
        def read(name):
            return json.loads(payload(name))
        control = read('full-run.json')
        require(model in control['models'], 'Model is outside the campaign')
        runner, original_parser = frozen_runner(source, control['source_sha256'])
        manifest = read(model+'/manifest.json')
        hosted = manifest['model'].get('backend') == 'openai-realtime'
        if hosted:
            adapter = load_module(source/'realtime_adapter.py', 'verified_realtime_adapter')
            require(adapter.MODEL == model, 'Unexpected Realtime model alias')
            adapter_files = {'realtime_adapter.py', 'realtime_pilot.py'}
            require(adapter_files <= control['source_sha256'].keys(), 'Missing qualified Realtime source')
            runner.MODELS[model] = {'backend': 'openai-realtime', 'identity': adapter.MODEL,
                'adapter_sha256': {name: control['source_sha256'][name] for name in sorted(adapter_files)}}
            old_generation = runner.generation
            runner.generation = lambda name, task: adapter.generation_config() if name == model else old_generation(name, task)
        model_version = manifest['model'].get('revision') or manifest['model'].get('identity')
        require(isinstance(model_version, str) and bool(model_version), 'Missing model version/identity')
        require(manifest['script_sha256'] == control['source_sha256']['unified_bench.py'],
                'Manifest/source script hash mismatch')
        require(manifest['audio_reader_sha256'] == control['source_sha256']['hf_audio_stream.py'],
                'Manifest/source audio-reader hash mismatch')
        require(manifest['answer_parsing']['source_sha256'] == control['source_sha256']['answer_parsing.py']
                and manifest['answer_parsing']['policy'] == original_parser.POLICY,
                'Original parsing-policy provenance mismatch')
        require(manifest['model'] == runner.MODELS[model], 'Checkpoint identity/revision mismatch')
        require(manifest['data_revision'] == runner.DATA_REVISION
                and manifest['legacy_revision'] == runner.BUSRA_REVISION
                and manifest['scope'] == 'full' and manifest['audio_source'] == 'stream',
                'Dataset/protocol scope mismatch')
        require(manifest['generation'] == {task: runner.generation(model, task)
                                          for task in ('interpretation', 'sarcasm')},
                'Generation settings differ from frozen source')
        selection = read('selection.json')
        rows, legacy = runner.load_data()
        expected_selection = dict(protocol=runner.PROTOCOL, scope='full', audio_source='stream',
            tasks=['interpretation', 'sarcasm'], tracks=list(runner.TRACKS),
            data_revision=runner.DATA_REVISION, legacy_revision=runner.BUSRA_REVISION,
            data_digest=runner.digest({'current': rows, 'legacy': legacy}),
            recordings=[r['recording_id'] for r in rows],
            historical_recordings=[r['legacy']['id'] for r in legacy], coverage=runner.coverage(rows, legacy))
        require(selection == expected_selection and manifest['data_digest'] == selection['data_digest'],
                'Selection differs from complete pinned release')
        require(read('prepared.json')['selection_digest'] == runner.digest(selection),
                'Prepared-selection digest mismatch')
        cases = runner.make_cases(rows, legacy, selection['tracks'], selection['tasks'])
        require(len(rows) == 4466 and len(cases) == 27572, 'Full benchmark coverage mismatch')
        records = read(model+'/expanded-predictions.json')
        key = lambda r: (r['task'], r['track'], r['id'], r['order'])
        indexed = {key(r): r for r in records}
        require(len(records) == len(indexed) == len(cases)
                and indexed.keys() == {key(case) for case in cases}, 'Expanded trial identity mismatch')
        identities = {}
        for case in cases:
            identity = runner.request_identity(case, manifest)
            identities[runner.digest(identity)] = identity
        require(len(identities) == 19250, 'Unique request coverage mismatch')
        receipt_members = {name[len(model+'/receipts/'):-5]: name for name in names
                           if name.startswith(model+'/receipts/') and name.endswith('.json')}
        require(receipt_members.keys() == identities.keys(), 'Missing or unexpected raw receipts')
        merge = read(model+'/worker-merge.json')
        workers = control.get('workers_per_model', 1)
        require(type(workers) is int and workers >= 1
                and control.get('partition_policy') == 'sha256-request-first64-modulo-v1',
                'Unknown worker partition configuration')
        require(merge['worker_count'] == workers and merge['saved_unique_requests'] == len(identities)
                and merge['expected_unique_requests'] == len(identities)
                and merge['source_receipts'].keys() == identities.keys(), 'Worker merge coverage mismatch')
        receipts = {}; stops = Counter(); shapes = Counter(); owned = Counter(); hosted_cost = 0.0
        for request_id, name in receipt_members.items():
            data = payload(name); receipt = json.loads(data)
            require(receipt['request_identity'] == identities[request_id], 'Raw request identity mismatch')
            require(receipt['status'] in ('ok', 'invalid_output'), 'Uncollected or failed raw request')
            require(receipt.get('model_version') == model_version, 'Response checkpoint/model identity changed')
            entry = merge['source_receipts'][request_id]
            require(entry['sha256'] == sha(data)
                    and entry['worker'] == runner.request_owner(request_id, workers),
                    'Worker receipt checksum/ownership mismatch')
            owned[entry['worker']] += 1
            track = receipt['request_identity']['track']
            if hosted:
                hosted_cost += verify_hosted_receipt(adapter, receipt, track)
            if receipt['request_identity']['task'] == 'interpretation' and track != 'text_only':
                require(receipt.get('prepared_audio_sha256') == identities[request_id]['source_audio_sha256'],
                        'Prepared interpretation audio hash differs from source')
            feature_key = {'qwen2.5-omni': 'input_features', 'phi4': 'input_audio_embeds'}.get(model)
            feature = receipt.get('input_shapes', {}).get(feature_key) if feature_key else None
            if feature_key:
                has_features = isinstance(feature, list) and bool(feature) and all(v > 0 for v in feature)
                require(has_features == (track != 'text_only'), 'Audio/text feature routing mismatch')
                shapes['audio_features_present' if has_features else 'text_without_audio'] += 1
            ids = receipt.get('generated_token_ids')
            if ids is not None:
                generation = manifest['generation'][receipt['request_identity']['task']]
                require(len(ids) <= generation['max_new_tokens'], 'Generation exceeded the recorded token budget')
                eos = generation.get('eos_token_id')
                if receipt.get('stop_reason') == 'eos' and eos is not None:
                    require(ids and ids[-1] in (eos if isinstance(eos, list) else [eos]),
                            'EOS stop claim does not match generated token IDs')
            stops[str(receipt.get('finished'))+'/'+str(receipt.get('stop_reason'))] += 1
            receipts[request_id] = receipt
        revised = []; strict = []; changed = set(); invalid = {}; methods = Counter()
        for case in cases:
            record = indexed[key(case)]
            request_id = runner.digest(runner.request_identity(case, manifest)); receipt = receipts[request_id]
            for field in ('label', 'pair', 'item', 'speaker'):
                require(record[field] == case[field], 'Expanded metadata mismatch: '+field)
            for field in ('recording_id', 'view', 'category'):
                require(record[field] == case['row'][field], 'Expanded recording metadata mismatch: '+field)
            options = runner.options_for(case['row'], case['task'], case['order'])
            letter = original_parser.parse_choice(receipt.get('answer', ''), case['task'], options)[0]
            old_status = normalized_status(receipt, letter)
            require(receipt['status'] == old_status == record['status'], 'Original saved parsing/status mismatch')
            prediction = runner.canonical(letter, case['order']) if old_status == 'ok' else None
            require(record['job_id'] == request_id and record['prediction'] == prediction
                    and record['correct'] == (prediction == case['label']), 'Saved answer/order mapping mismatch')
            p_a = receipt.get('p_a')
            require(p_a is None or (type(p_a) in (int, float) and math.isfinite(p_a) and 0 <= p_a <= 1),
                    'Invalid continuous score in receipt')
            require(record['p_r1'] == (None if p_a is None else 1-p_a if case['order'] else p_a),
                    'Continuous score/order mapping mismatch')
            new_letter, method = common_parser.parse_choice(receipt.get('answer', ''), case['task'], options)
            status = normalized_status(receipt, new_letter)
            new_prediction = runner.canonical(new_letter, case['order']) if status == 'ok' else None
            revised.append(dict(record, status=status, prediction=new_prediction,
                                correct=new_prediction == case['label']))
            strict_letter = common_parser.strict_answer(receipt.get('answer', ''), case['task'])
            strict_status = normalized_status(receipt, strict_letter)
            strict_prediction = runner.canonical(strict_letter, case['order']) if strict_status == 'ok' else None
            strict.append(dict(record, status=strict_status, prediction=strict_prediction,
                               correct=strict_prediction == case['label']))
            methods[method] += 1
            if (status, new_prediction) != (old_status, prediction):
                changed.add(request_id)
            if status != 'ok':
                invalid[request_id] = dict(request_id=request_id, answer=receipt.get('answer'),
                    prompt=receipt['request_identity']['prompt'], task=case['task'],
                    track=case['track'], category=case['row']['category'], finished=receipt.get('finished'))
        original_scores = read(model+'/scores.json')
        require(original_scores['model'] == model
                and original_scores['observed_model_versions'] == [model_version],
                'Saved score model/revision mismatch')
        require(equivalent(original_scores['results'], runner.make_report(records)), 'Saved score reproduction failed')
        counts = dict(Counter(r['status'] for r in records))
        collection = read(model+'/collection.json'); campaign = read('campaign-readiness.json')
        require(collection == campaign[model] and collection['collection_complete'] is True
                and collection['status_counts'] == counts and collection['expected_unique_requests'] == len(identities)
                and collection['expected_trials'] == len(records) and collection['valid_trials'] == counts.get('ok', 0),
                'Collection/validity report mismatch')
        readiness = read(model+'/readiness.json')
        require(readiness['status_counts'] == counts and readiness['expected_trials'] == len(records)
                and readiness['valid_trials'] == counts.get('ok', 0), 'Readiness report mismatch')
        for name in names:
            if name not in member_hashes:
                payload(name)
    audit = dict(verification_status='passed', model=model, archive=archive_path.name,
        archive_sha256=archive_checksum, archive_members_crc_verified=len(member_hashes),
        frozen_files_sha256_verified=len(control['source_sha256']),
        expanded_trials=len(records), unique_requests=len(receipts), collection_complete=True,
        original_parsing_policy=original_parser.POLICY, common_parsing_policy=common_parser.POLICY,
        original_expanded_status=counts, common_expanded_status=dict(Counter(r['status'] for r in revised)),
        unique_status=dict(Counter(r['status'] for r in receipts.values())),
        common_policy_changed_unique_requests=len(changed), common_parse_methods=dict(methods),
        stop_counts=dict(stops), feature_routing=dict(shapes), worker_request_counts=dict(owned),
        coverage_verified=True, labels_and_orders_verified=True, request_identities_verified=True,
        receipt_checksums_and_ownership_verified=True, saved_scores_reproduced=True,
        checkpoint_revision=manifest['model'].get('revision'), model_identity=model_version,
        inference_source_sha256=manifest['script_sha256'])
    if hosted:
        audit.update(recorded_sessions_and_native_routing_verified=len(receipts),
                     canonical_success_usage_uncached_usd=hosted_cost,
                     provider_identity_kind='alias; no immutable provider checkpoint revision supplied',
                     usage_note='Recorded listed-price estimate for canonical successful calls only; prior uncertain attempts may add charges.')
    marker = output/'audit.json'
    require(not marker.exists() or json.loads(marker.read_text())['archive_sha256'] == archive_checksum,
            'Output belongs to a different source archive')
    require(not output.exists() or not any(output.iterdir()) or marker.exists(),
            'Output is not an existing archive verification directory')
    runner.save(marker, audit)
    runner.save(output/'manifest.json', manifest)
    runner.save(output/'selection.json', selection)
    runner.save(output/'collection.json', collection)
    runner.save(output/'invalid-outputs.json', list(invalid.values()))
    runner.save(output/'scores-original.json', original_scores)
    runner.save(output/'scores-parser-v2.json', dict(model=model, parsing_policy=common_parser.POLICY,
        source_archive_sha256=archive_checksum, parser_sha256=sha(Path(common_parser.__file__).read_bytes()),
        results=runner.make_report(revised)))
    runner.save(output/'scores-strict.json', dict(model=model, parsing_policy='original-strict-format',
        source_archive_sha256=archive_checksum, results=runner.make_report(strict)))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True, help='Trusted frozen source directory matching full-run.json')
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.source, args.model, args.out), indent=2))


if __name__ == '__main__':
    main()
