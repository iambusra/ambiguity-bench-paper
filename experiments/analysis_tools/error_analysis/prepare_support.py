"""Build semantic labels and category summaries from saved predictions offline.

The CLI expects the complete frozen main task: five models, three input
conditions, two answer orders and 4,466 recordings. The functions also accept
small fixtures for tests. Prediction labels are fixed interpretation IDs,
already mapped back from displayed answer letters by the experiment parser.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


MODELS = ('qwen', 'voxtral', 'qwen2.5-omni', 'phi4', 'gpt-realtime-2.1')
TRACKS = ('audio_reference', 'audio_only', 'text_only')
VIEWS = ('contrast', 'perception')
CATEGORIES = ('contrastive_focus', 'question_vs_statement', 'sarcasm', 'syntactic_attachment')
LABELS = ('r1', 'r2')
PARTITION_COUNTS = {
    'historical': {'contrast': 1206, 'perception': 3260},
    'perceived': {'contrast': 1458, 'perception': 3008},
}


def semantic_map(metadata: dict) -> dict[str, str]:
    """Recover the audited question/sarcasm meanings from interpretation text."""
    if metadata['category'] == 'question_vs_statement':
        question = ('r1' if re.search(r'\basks\b|\bquestions\b|question intonation',
                                     metadata['interpretation_1'], re.I) else 'r2')
        return {question: 'question', 'r2' if question == 'r1' else 'r1': 'statement'}
    if metadata['category'] == 'sarcasm':
        sarcastic = 'r1' if 'sarcastic' in metadata['interpretation_1'].lower() else 'r2'
        return {sarcastic: 'sarcastic', 'r2' if sarcastic == 'r1' else 'r1': 'genuine'}
    return {'r1': 'r1', 'r2': 'r2'}


def build_semantic_labels(metadata: dict[str, dict]) -> dict[str, dict]:
    """Only question/statement and sarcasm have common semantic classes here."""
    result = {}
    for recording_id, row in sorted(metadata.items()):
        if row['category'] not in ('question_vs_statement', 'sarcasm'):
            continue
        mapping = semantic_map(row)
        if row['label'] not in LABELS:
            raise ValueError(f'Unexpected gold label for {recording_id}')
        result[recording_id] = {
            'recording_id': recording_id,
            'category': row['category'],
            'item': row['pair_id'],
            'mapping': mapping,
            'semantic_label': mapping[row['label']],
            'label': row['label'],
        }
    return result


def category_summary(rows: list[dict]) -> dict:
    """Summarize one model/view/input/category, retaining invalid responses."""
    if not rows:
        raise ValueError('Cannot summarize an empty category')
    group_fields = ('model', 'view', 'track', 'category')
    if len({tuple(row[key] for key in group_fields) for row in rows}) != 1:
        raise ValueError('Rows must belong to one model/view/track/category')
    recordings = defaultdict(dict)
    for row in rows:
        if row['label'] not in LABELS or row['prediction'] not in (*LABELS, None):
            raise ValueError('Unexpected interpretation label')
        if row['order'] not in (0, 1):
            raise ValueError('Unexpected answer order')
        if row['status'] not in ('ok', 'invalid_output'):
            raise ValueError('Unexpected prediction status')
        if (row['status'] == 'ok') != (row['prediction'] in LABELS):
            raise ValueError('Prediction and status disagree')
        if row['correct'] != (row['prediction'] == row['label']):
            raise ValueError('Saved correctness disagrees with the prediction')
        recording = recordings[row['recording_id']]
        if row['order'] in recording:
            raise ValueError('Duplicate recording/order slot')
        recording[row['order']] = row
    for recording in recordings.values():
        if set(recording) != {0, 1}:
            raise ValueError('Every recording needs both answer orders')
        if recording[0]['label'] != recording[1]['label']:
            raise ValueError('Gold interpretation changed with option order')

    valid = [r for r in recordings.values() if all(r[o]['prediction'] is not None for o in (0, 1))]
    stable = sum(recording[0]['prediction'] == recording[1]['prediction'] for recording in valid)
    per_label_recall = {}
    for label in LABELS:
        labelled = [row for row in rows if row['label'] == label]
        per_label_recall[label] = sum(row['correct'] for row in labelled) / len(labelled) if labelled else None

    strict_pair_accuracy = None
    probabilities = {0: None, 1: None, 2: None}
    if rows[0]['view'] == 'contrast':
        pairs = defaultdict(list)
        for recording in recordings.values():
            if recording[0]['pair'] != recording[1]['pair']:
                raise ValueError('Pair identity changed with option order')
            pairs[recording[0]['pair']].append(recording)
        outcome_counts = Counter()
        strict = 0
        for members in pairs.values():
            if len(members) != 2 or {member[0]['label'] for member in members} != set(LABELS):
                raise ValueError('Contrast pairs require both contrasting gold labels')
            strict += all(member[order]['correct'] for member in members for order in (0, 1))
            for order in (0, 1):
                outcome_counts[sum(int(member[order]['correct']) for member in members)] += 1
        strict_pair_accuracy = strict / len(pairs)
        probabilities = {count: outcome_counts[count] / (2 * len(pairs)) for count in (0, 1, 2)}

    return {
        **{key: rows[0][key] for key in group_fields},
        'recordings': len(recordings),
        'expected_order_trials': len(rows),
        'status_counts': dict(Counter(row['status'] for row in rows)),
        'micro_recording_accuracy': sum(row['correct'] for row in rows) / len(rows),
        'per_label_recall': per_label_recall,
        'valid_both_orders': len(valid),
        'semantic_order_agreement_valid_only': stable / len(valid) if valid else None,
        'strict_both_orders_pair_accuracy': strict_pair_accuracy,
        'P0': probabilities[0], 'P1': probabilities[1], 'P2': probabilities[2],
    }


def build_category_summaries(trials: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in trials:
        groups[tuple(row[key] for key in ('model', 'view', 'track', 'category'))].append(row)
    result = []
    for model in MODELS:
        for view in VIEWS:
            for track in TRACKS:
                for category in CATEGORIES:
                    key = (model, view, track, category)
                    if key in groups:
                        result.append(category_summary(groups.pop(key)))
    if groups:
        raise ValueError('Unexpected model/view/track/category groups')
    return result


def validate_full_dataset(metadata: dict[str, dict], trials: list[dict],
                          partition: str = 'historical') -> None:
    if partition not in PARTITION_COUNTS:
        raise ValueError('Unknown analysis partition: ' + partition)
    if len(metadata) != 4466 or len(trials) != 133980:
        raise ValueError('Expected 4,466 recordings and 133,980 main-task trial slots')
    if Counter(row['view'] for row in metadata.values()) != PARTITION_COUNTS[partition]:
        raise ValueError('Unexpected Contrast/Perception recording counts')
    if Counter(row['model'] for row in trials) != {model: 26796 for model in MODELS}:
        raise ValueError('Expected exactly the five complete November models')
    keys = set()
    for row in trials:
        if row.get('task') != 'interpretation' or row['track'] not in TRACKS:
            raise ValueError('Only main interpretation trials and the three input conditions are accepted')
        if row['recording_id'] not in metadata:
            raise ValueError('Prediction has no matching metadata')
        meta = metadata[row['recording_id']]
        for key in ('label', 'view', 'category'):
            if row[key] != meta[key]:
                raise ValueError(f'Prediction disagrees with metadata: {key}')
        key = (row['model'], row['track'], row['recording_id'], row['order'])
        if key in keys:
            raise ValueError('Duplicate main-task trial slot')
        keys.add(key)
    expected = {(model, track, recording_id, order)
                for model in MODELS for track in TRACKS for recording_id in metadata for order in (0, 1)}
    if keys != expected:
        raise ValueError('Prediction coverage is incomplete or contains unexpected slots')


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--partition', choices=tuple(PARTITION_COUNTS), default='historical')
    args = parser.parse_args(argv)
    workspace = args.workspace.resolve()
    metadata_rows = read_jsonl(workspace / 'data/metadata.jsonl')
    metadata = {row['recording_id']: row for row in metadata_rows}
    if len(metadata) != len(metadata_rows):
        raise ValueError('Duplicate metadata recording IDs')
    trials = read_jsonl(workspace / 'data/trials.jsonl')
    manifest_path = workspace / 'data/analysis-partition.json'
    if manifest_path.exists():
        partition_manifest = json.loads(manifest_path.read_text())
        if partition_manifest['partition'] != args.partition:
            raise ValueError('Requested partition disagrees with the harmonized data manifest')
    elif args.partition != 'historical':
        raise ValueError('Perceived partition requires the harmonized data manifest')
    validate_full_dataset(metadata, trials, args.partition)
    semantic_labels = build_semantic_labels(metadata)
    summaries = build_category_summaries(trials)
    if len(semantic_labels) != 2300 or len(summaries) != 120:
        raise ValueError('Unexpected semantic-label or category-summary coverage')
    output = workspace / 'behavior'
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [('semantic_labels.json', semantic_labels), ('compact_category_summary.json', summaries)]:
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(f'Prepared {len(semantic_labels)} semantic labels and {len(summaries)} category summaries.')


if __name__ == '__main__':
    main()
