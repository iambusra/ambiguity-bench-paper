"""Re-score saved predictions offline; no model calls or input-file changes."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
REPORTS = HERE / 'reports'
DATA = HERE / 'data/trials.jsonl'
SEMANTICS = HERE / 'behavior/semantic_labels.json'
CATEGORIES = ('question_vs_statement', 'sarcasm', 'contrastive_focus', 'syntactic_attachment')
TRACKS = ('audio_only', 'audio_reference', 'text_only')
VIEWS = ('contrast', 'perception')
NAMES = {
    'qwen': 'Qwen2-Audio-7B-Instruct',
    'voxtral': 'Voxtral-Mini-3B-2507',
    'qwen2.5-omni': 'Qwen2.5-Omni-7B',
    'phi4': 'Phi-4-multimodal-instruct',
    'gpt-realtime-2.1': 'GPT-Realtime-2.1',
}


def score(rows, labels, mapping=None):
    actual, predicted, correct = Counter(), Counter(), Counter()
    confusion = {label: Counter() for label in labels}
    for row in rows:
        gold, pred = row['label'], row['prediction']
        if mapping is not None:
            meanings = mapping[row['recording_id']]['mapping']
            gold = meanings[gold]
            pred = meanings[pred] if pred is not None else None
        assert gold in labels and (pred in labels or pred is None)
        actual[gold] += 1
        if pred is not None:
            predicted[pred] += 1
        if pred == gold:
            correct[gold] += 1
        confusion[gold][pred or 'invalid'] += 1
    per_class = {}
    for label in labels:
        tp = correct[label]
        fp = predicted[label] - tp
        fn = actual[label] - tp
        per_class[label] = {
            'support': actual[label], 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': tp / predicted[label] if predicted[label] else 0,
            'recall': tp / actual[label] if actual[label] else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        }
    total = sum(actual.values())
    return {
        'recordings': len({r['recording_id'] for r in rows}),
        'order_trials': total,
        'invalid_trials': sum(r['prediction'] is None for r in rows),
        'accuracy': sum(correct.values()) / total,
        'macro_f1': sum(per_class[label]['f1'] for label in labels) / len(labels),
        'per_class': per_class,
        'confusion': {gold: dict(counts) for gold, counts in confusion.items()},
    }


def main():
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    semantics = json.loads(SEMANTICS.read_text())
    assert len(rows) == 133980
    assert set(r['model'] for r in rows) == set(NAMES)
    assert all(r['task'] == 'interpretation' for r in rows)
    assert all((r['prediction'] in ('r1', 'r2')) == (r['status'] == 'ok') for r in rows)
    order_groups = defaultdict(list)
    groups = defaultdict(list)
    for row in rows:
        order_groups[(row['model'], row['track'], row['recording_id'])].append(row['order'])
        groups[(row['model'], row['view'], row['track'], row['category'])].append(row)
    assert all(sorted(orders) == [0, 1] for orders in order_groups.values())
    existing = json.loads((HERE / 'behavior/compact_category_summary.json').read_text())
    previous_accuracy = {
        (r['model'], r['view'], r['track'], r['category']): r['micro_recording_accuracy']
        for r in existing
    }
    output = {
        'definitions': {
            'headline': 'Macro F1 over fixed benchmark reading IDs r1/r2 in each category; overall = equal mean of four category macro F1 values.',
            'orders': 'Pool both answer-order trials equally after mapping answers back to fixed reading IDs; no vote and no averaging of separately computed F1 values.',
            'invalids': 'Invalid predictions add a false negative for the true class. They remain in the denominator and are not a third gold class.',
            'semantic_diagnostics': 'Separate question/statement and genuine/sarcastic macro F1 aligns actual meanings across items, using the audited semantic mapping.',
            'limitation': 'The content associated with r1/r2 varies by item; the headline metric does not by itself remove item-specific semantic defaults.',
            'baseline': '50% is not a universal chance baseline for macro F1. Compare the matched text-only condition and explicit constant-prediction baselines.',
            'uncertainty': 'Descriptive point estimates only. Accuracy confidence intervals cannot be reused for F1.',
        },
        'sources': {
            'trials_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
            'semantics_sha256': hashlib.sha256(SEMANTICS.read_bytes()).hexdigest(),
            'repository_commit': '887c18bd4dbafb55280a76ca7e3848cfe264b9da',
            'oruk_results_included': False,
            'historical_sarcasm_included': False,
        },
        'models': {},
    }
    for model in NAMES:
        model_results = output['models'][model] = {'name': NAMES[model], 'results': {}}
        for view in VIEWS:
            for track in TRACKS:
                categories = {}
                for category in CATEGORIES:
                    selected = groups[model, view, track, category]
                    result = score(selected, ('r1', 'r2'))
                    assert abs(result['accuracy'] - previous_accuracy[model, view, track, category]) < 1e-12
                    if category in ('question_vs_statement', 'sarcasm'):
                        assert all(r['recording_id'] in semantics for r in selected)
                        labels = ('question', 'statement') if category == 'question_vs_statement' else ('genuine', 'sarcastic')
                        result['semantic'] = score(selected, labels, mapping=semantics)
                        assert abs(result['accuracy'] - result['semantic']['accuracy']) < 1e-12
                    categories[category] = result
                model_results['results'][view + '/' + track] = {
                    'category_mean_macro_f1': sum(r['macro_f1'] for r in categories.values()) / 4,
                    'category_mean_accuracy': sum(r['accuracy'] for r in categories.values()) / 4,
                    'by_category': categories,
                }

    REPORTS.mkdir(parents=True, exist_ok=True)
    target = REPORTS / 'macro-f1-results-2026-11-28.json'
    target.write_text(json.dumps(output, indent=2) + '\n')
    lines = ['Macro F1 from saved November predictions', '',
             'Macro F1 is shown on a 0-100 scale. Each headline value averages the four category macro F1 values equally.',
             'Both answer orders contribute equally. Invalid outputs remain false negatives. No Oruk or historical diagnostic results.', '']
    for view in VIEWS:
        lines += [view.title(), 'Model | Audio without transcript | Audio + transcript | Text only']
        for model in NAMES:
            results = output['models'][model]['results']
            values = [f"{results[view + '/' + track]['category_mean_macro_f1'] * 100:.2f}" for track in TRACKS]
            lines.append(NAMES[model] + ' | ' + ' | '.join(values))
        lines.append('')
    lines += ['Selected diagnostics',
              'Meaning-aligned F1 is listed separately because the r1/r2 reading IDs change semantic content across sentence items.']
    for track in TRACKS:
        result = output['models']['gpt-realtime-2.1']['results']['contrast/' + track]['by_category']['question_vs_statement']
        semantic = result['semantic']
        lines.append(f"GPT-Realtime-2.1, Contrast question/statement, {track}: reading-ID macro F1 {result['macro_f1']*100:.2f}; meaning-aligned macro F1 {semantic['macro_f1']*100:.2f}; question recall {semantic['per_class']['question']['recall']*100:.2f}%.")
    lines += ['', 'Reporting notes',
              'These are point estimates; previously computed accuracy intervals do not describe F1 uncertainty.',
              'F1 has no universal 50% chance level. Compare input conditions against their matched text-only results.',
              'Keep question recall and option-order flip rates as explicitly named diagnostic percentages, rather than calling them F1.',
              'All original prediction and source files remain unchanged. No new inference was run.']
    (REPORTS / 'macro-f1-results-2026-11-28.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
