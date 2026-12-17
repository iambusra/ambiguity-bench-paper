"""Read frozen local exports and preserve main-task predictions for analysis."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import zipfile

SOURCE = Path(__file__).resolve().parents[3]
ARCHIVES = SOURCE / 'analysis-input'
OUT = Path(__file__).resolve().parent
CONFIGS = [
    ('qwen', 'Qwen2-Audio-7B-Instruct', 'analysis-input/qwen-voxtral-full-results.zip', 'qwen/expanded-predictions.json', 'results/unified/qwen-voxtral-full-v4/qwen/scores.json'),
    ('voxtral', 'Voxtral-Mini-3B-2507', 'analysis-input/qwen-voxtral-full-results.zip', 'voxtral/expanded-predictions.json', 'results/unified/qwen-voxtral-full-v4/voxtral/scores.json'),
    ('qwen2.5-omni', 'Qwen2.5-Omni-7B', 'analysis-input/qwen25-omni-full-results.zip', 'qwen2.5-omni/expanded-predictions.json', 'results/unified/qwen25-omni-full-v4/scores-parser-v2.json'),
    ('phi4', 'Phi-4-multimodal-instruct', 'analysis-input/phi4-full-results.zip', 'phi4/expanded-predictions.json', 'results/unified/phi4-full-v4/scores-parser-v2.json'),
    ('gpt-realtime-2.1', 'GPT-Realtime-2.1', 'analysis-input/realtime-complete/realtime-complete-results.zip', 'gpt-realtime-2.1/expanded-predictions.json', 'results/unified/gpt-realtime21-resumable/scores-parser-v2.json'),
]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_partition_helper(repository):
    """Load only the maintained stdlib partition helper from the resolved checkout."""
    path = repository / 'irene-scripts/evaluation_partition.py'
    spec = importlib.util.spec_from_file_location('offline_evaluation_partition', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, path


def main():
    global SOURCE, ARCHIVES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=SOURCE)
    parser.add_argument('--data-root', type=Path, help='External reference root containing release-metadata/; or AMBIGUITY_DATA_ROOT')
    parser.add_argument('--archive-root', type=Path, help='Directory containing the saved November export archives')
    parser.add_argument('--partition', choices=['historical', 'perceived'], default='historical',
                        help='Analysis membership only; original source-score checks stay historical')
    args = parser.parse_args()
    SOURCE = args.repository.resolve()
    ARCHIVES = args.archive_root.resolve() if args.archive_root else SOURCE / 'analysis-input'
    data_root = args.data_root or (Path(os.environ['AMBIGUITY_DATA_ROOT']) if os.environ.get('AMBIGUITY_DATA_ROOT') else None)
    if data_root is None:
        parser.error('Supply --data-root or AMBIGUITY_DATA_ROOT; dataset reference metadata is external.')
    data_root = data_root.expanduser().resolve()
    for view in ('contrast', 'perception'):
        expected = data_root/'release-metadata'/view/'metadata.jsonl'
        if not expected.is_file():
            parser.error('Missing external reference metadata: ' + str(expected))
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = {}
    metadata_sources = []
    for view in ['contrast', 'perception']:
        path = data_root / 'release-metadata' / view / 'metadata.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        for original in rows:
            row = dict(original, view=view)
            key = row['recording_id']
            assert key not in metadata
            metadata[key] = row
        metadata_sources.append({'path': str(path), 'sha256': digest(path), 'view': view, 'rows': len(rows)})
    assert len(metadata) == 4466
    assert Counter(row['view'] for row in metadata.values()) == {'contrast': 1206, 'perception': 3260}
    manifest_models = []
    archive_hashes = {}
    outputs = []
    # Verify the original views and scores before deriving any analysis membership.
    for model, display, archive_name, member, score_name in CONFIGS:
        archive_path = ARCHIVES / Path(archive_name).relative_to('analysis-input')
        if archive_name not in archive_hashes:
            archive_hashes[archive_name] = digest(archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            original = archive.read(member)
            records = json.loads(original)
        assert len(records) == 27572
        main_rows = [r for r in records if r['task'] == 'interpretation']
        assert len(main_rows) == 26796
        assert len(records) - len(main_rows) == 776
        keys = set()
        groups = defaultdict(list)
        for row in main_rows:
            meta = metadata[row['recording_id']]
            assert row['id'] == row['recording_id']
            assert row['label'] == meta['label']
            assert row['speaker'] == meta['speaker_id']
            assert row['pair'] == meta['speaker_pair_id']
            assert row['item'] == meta['pair_id']
            assert row['view'] == meta['view']
            assert row['category'] == meta['category']
            assert row['order'] in [0, 1]
            assert row['prediction'] in ['r1', 'r2', None]
            assert row['correct'] == (row['prediction'] == row['label'])
            key = (row['track'], row['recording_id'], row['order'])
            assert key not in keys
            keys.add(key)
            groups[row['track'], row['view']].append(row)
        saved = json.loads((SOURCE / score_name).read_text())['results']
        checks = []
        assert len(groups) == 6
        for (track, view), rows in sorted(groups.items()):
            expected = saved[f'interpretation/{track}/{view}']
            assert len(rows) == expected['expected_order_trials']
            assert Counter(r['status'] for r in rows) == expected['status_counts']
            assert len({r['recording_id'] for r in rows}) == expected['recordings']
            cats = defaultdict(list)
            for row in rows:
                cats[row['category']].append(float(row['correct']))
            accuracy = {cat: sum(values)/len(values) for cat, values in cats.items()}
            assert len(accuracy) == 4
            for category, value in accuracy.items():
                assert math.isclose(value, expected['category_accuracy'][category], abs_tol=1e-12)
            macro = sum(accuracy.values()) / 4
            micro = sum(float(r['correct']) for r in rows) / len(rows)
            assert math.isclose(macro, expected['four_category_macro_accuracy'], abs_tol=1e-12)
            assert math.isclose(micro, expected['micro_recording_accuracy'], abs_tol=1e-12)
            checks.append({'track': track, 'view': view, 'recordings': expected['recordings'], 'trials': len(rows), 'macro_accuracy': macro, 'micro_accuracy': micro, 'status_counts': dict(Counter(r['status'] for r in rows)), 'saved_scores_matched': True})
        for row in main_rows:
            outputs.append(dict(row, model=model))
        manifest_models.append({'model': model, 'display_name': display, 'archive_path': str(archive_path), 'archive_sha256': archive_hashes[archive_name], 'prediction_member': member, 'prediction_member_sha256': hashlib.sha256(original).hexdigest(), 'scores_path': str(SOURCE / score_name), 'scores_sha256': digest(SOURCE / score_name), 'main_trials': len(main_rows), 'excluded_historical_trials': 776, 'groups': checks})
    written = len(outputs)
    assert written == 133980
    helper, helper_path = load_partition_helper(SOURCE)
    if args.partition not in helper.PARTITION_CHOICES:
        raise ValueError('Unsupported analysis partition: ' + args.partition)
    analysis_rows, partition_audit = helper.repartition_metadata(list(metadata.values()), args.partition)
    analysis_metadata = {row['recording_id']: row for row in analysis_rows}
    assert analysis_metadata.keys() == metadata.keys()
    for key, row in analysis_metadata.items():
        assert {k: v for k, v in row.items() if k != 'view'} == {
            k: v for k, v in metadata[key].items() if k != 'view'}
    with (OUT / 'metadata.jsonl').open('w') as stream:
        for row in sorted(analysis_rows, key=lambda r: r['recording_id']):
            stream.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    with (OUT / 'trials.jsonl').open('w') as stream:
        for original in outputs:
            output = dict(original, view=analysis_metadata[original['recording_id']]['view'])
            stream.write(json.dumps(output, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    analysis_manifest = {
        'partition': args.partition, 'audit': partition_audit,
        'helper_path': str(helper_path), 'helper_sha256': digest(helper_path),
        'builder_sha256': digest(Path(__file__)),
        'arguments': {'repository': str(SOURCE), 'archive_root': str(ARCHIVES), 'partition': args.partition},
        'metadata_sha256': digest(OUT / 'metadata.jsonl'),
        'trials_sha256': digest(OUT / 'trials.jsonl'),
        'source_score_checks_partition': 'historical',
        'predictions_labels_and_request_identifiers_preserved': True,
    }
    (OUT / 'analysis-partition.json').write_text(json.dumps(analysis_manifest, indent=2) + '\n')
    report = {'source_repository': 'https://github.com/iambusra/ambiguity-bench-model-experiments', 'source_commit': '887c18bd4dbafb55280a76ca7e3848cfe264b9da', 'dataset_revision': '835d1459a698eccf884541d6bbba151296b0979c', 'metadata_sources': metadata_sources, 'models': manifest_models, 'total_main_trials': written, 'metadata_recordings': len(metadata), 'oruk_results_included': False, 'historical_diagnostic_included': False, 'parser_note': 'Frozen v1 and v2 parsers implement identical behavior for task=interpretation: v2 changes the option-echo separator only for task=sarcasm. Main-task predictions are preserved; raw receipts are not claimed to have been reparsed. Historical sarcasm remains separate. Omni/Phi4/Realtime raw-receipt audits report zero changes under the common policy; Qwen/Voxtral exports omit raw receipts.', 'verification': 'Original historical views: prediction labels, grouping, both orders, duplicate trial keys, fixed denominator, category means, macro and micro reproduced from expanded saved predictions before analysis repartitioning. No inference or frozen source scripts executed.', 'analysis_partition_manifest': 'analysis-partition.json'}
    (OUT / 'source-manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'recordings':len(metadata), 'models':len(CONFIGS), 'trials':written, 'groups_reproduced':30, 'excluded_historical_per_model':776, 'output_dir':str(OUT)}, indent=2))


if __name__ == '__main__':
    main()
