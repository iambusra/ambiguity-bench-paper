"""Publish compact, reproducible reports from a completed offline workspace."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

MODELS = ('qwen', 'voxtral', 'qwen2.5-omni', 'phi4', 'gpt-realtime-2.1')
NAMES = ('Qwen2-Audio', 'Voxtral Mini', 'Qwen2.5-Omni', 'Phi-4 Multimodal', 'GPT-Realtime-2.1')
TRACKS = ('text_only', 'audio_reference', 'audio_only')
CATEGORIES = ('question_vs_statement', 'contrastive_focus', 'sarcasm', 'syntactic_attachment')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(workspace):
    categories = read(workspace / 'behavior/compact_category_summary.json')
    f1 = read(workspace / 'reports/macro-f1-results-2026-11-28.json')
    groups = defaultdict(list)
    category_rows = []
    for row in categories:
        groups[row['model'], row['view'], row['track']].append(row)
        score = f1['models'][row['model']]['results'][row['view'] + '/' + row['track']]['by_category'][row['category']]
        category_rows.append({
            'model': row['model'], 'view': row['view'], 'track': row['track'], 'category': row['category'],
            'recordings': row['recordings'], 'order_trials': row['expected_order_trials'],
            'recording_accuracy': row['micro_recording_accuracy'], 'reading_id_macro_f1': score['macro_f1'],
            'pair_accuracy': row['P2'], 'strict_pair_success': row['strict_both_orders_pair_accuracy'],
            'order_agreement': row['semantic_order_agreement_valid_only'],
            'valid_both_orders': row['valid_both_orders'],
            'invalid_trials': score['invalid_trials'],
        })
    summaries = []
    for model in MODELS:
        for view in ('contrast', 'perception'):
            for track in TRACKS:
                rows = groups[model, view, track]
                if len(rows) != 4 or {r['category'] for r in rows} != set(CATEGORIES):
                    raise ValueError('Expected every model/view/track/category')
                n = sum(r['recordings'] for r in rows)
                trials = sum(r['expected_order_trials'] for r in rows)
                valid = sum(r['valid_both_orders'] for r in rows)
                invalid = sum(sum(v for k, v in r['status_counts'].items() if k != 'ok') for r in rows)
                weighted = lambda key: sum(r[key] * r['recordings'] for r in rows) / n
                result = {
                    'model': model, 'view': view, 'track': track,
                    'recordings': n, 'pairs': n // 2 if view == 'contrast' else None,
                    'order_trials': trials, 'recording_accuracy': weighted('micro_recording_accuracy'),
                    'category_macro_accuracy': sum(r['micro_recording_accuracy'] for r in rows) / 4,
                    'category_macro_f1': f1['models'][model]['results'][view + '/' + track]['category_mean_macro_f1'],
                    'pair_accuracy': weighted('P2') if view == 'contrast' else None,
                    'strict_pair_success': weighted('strict_both_orders_pair_accuracy') if view == 'contrast' else None,
                    'order_agreement': sum((r['semantic_order_agreement_valid_only'] or 0) * r['valid_both_orders'] for r in rows) / valid if valid else None,
                    'valid_both_orders': valid, 'invalid_trials': invalid,
                    'invalid_rate': invalid / trials,
                }
                if trials != 2 * n:
                    raise ValueError('Wrong recording/order denominator')
                if view == 'contrast' and n != 1458 or view == 'perception' and n != 3008:
                    raise ValueError('This publication requires the revised full partition')
                summaries.append(result)
    if len(categories) != 120 or len(summaries) != 30:
        raise ValueError('Unexpected result coverage')
    return summaries, category_rows, f1


def independent_checks(workspace, summaries):
    """Check summary denominators and correctness directly against saved trials."""
    trials = [json.loads(line) for line in (workspace / 'data/trials.jsonl').read_text().splitlines()]
    if len(trials) != 133980:
        raise ValueError('Expected all five full main-task campaigns')
    groups = defaultdict(list)
    for row in trials:
        groups[row['model'], row['view'], row['track']].append(row)
    for result in summaries:
        rows = groups[result['model'], result['view'], result['track']]
        if len(rows) != result['order_trials']:
            raise ValueError('Summary denominator differs from trials')
        correct = sum(r['prediction'] == r['label'] for r in rows)
        if abs(correct / len(rows) - result['recording_accuracy']) > 1e-12:
            raise ValueError('Summary accuracy differs from trials')
        if result['view'] == 'contrast':
            pairs = defaultdict(dict)
            for row in rows:
                pairs[row['pair']][row['id'], row['order']] = row['correct']
            if len(pairs) != 729 or any(len(p) != 4 for p in pairs.values()):
                raise ValueError('Missing or duplicate pair/order decisions')
            strict = sum(all(p.values()) for p in pairs.values()) / len(pairs)
            both = sum(all(v for (_, o), v in p.items() if o == order) for p in pairs.values() for order in (0, 1)) / (2 * len(pairs))
            if abs(strict - result['strict_pair_success']) > 1e-12 or abs(both - result['pair_accuracy']) > 1e-12:
                raise ValueError('Paired summary differs from raw decisions')
    return trials


def examples(workspace, trials):
    metadata = [json.loads(line) for line in (workspace / 'data/metadata.jsonl').read_text().splitlines()]
    selected = {'speaker_0077_cf_005', 'speaker_0077_qvs_058'}
    pairs = defaultdict(list)
    by_recording = defaultdict(list)
    for row in trials:
        by_recording[row['recording_id']].append({k: row[k] for k in ('model', 'track', 'order', 'prediction', 'status', 'correct', 'job_id')})
    for row in metadata:
        if row['speaker_pair_id'] in selected:
            pairs[row['speaker_pair_id']].append({
                **{k: row[k] for k in ('recording_id', 'speaker_id', 'pair_id', 'speaker_pair_id', 'text', 'category', 'view', 'intended_label', 'label', 'interpretation_1', 'interpretation_2', 'audio_sha256')},
                'predictions': by_recording[row['recording_id']],
            })
    if set(pairs) != selected or any(len(rows) != 2 for rows in pairs.values()):
        raise ValueError('Missing the documented introduction pairs')
    return dict(pairs)


def figures(output, summaries, category_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    directory = output / 'figures'
    directory.mkdir()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.7), layout='constrained')
    fig.suptitle('Audio + reference transcript', fontsize=12)
    for ax, view, title in zip(axes, ('contrast', 'perception'), ('Contrast: 729 pairs', 'Perception: 3,008 recordings')):
        matrix = np.array([[next(r['reading_id_macro_f1'] * 100 for r in category_rows if (r['model'], r['view'], r['track'], r['category']) == (model, view, 'audio_reference', category)) for category in CATEGORIES] for model in MODELS])
        im = ax.imshow(matrix, vmin=0, vmax=100, cmap='YlGnBu', aspect='auto')
        ax.set_xticks(range(4), ['Question/statement', 'Focus', 'Sarcasm', 'Attachment'])
        ax.set_yticks(range(5), NAMES)
        ax.set_title(title, loc='left', fontweight='bold')
        for i in range(5):
            for j in range(4):
                ax.text(j, i, f'{matrix[i,j]:.1f}', ha='center', va='center', color='white' if matrix[i,j] >= 57 else '#17313e')
    fig.colorbar(im, ax=axes, label='Reading-ID macro F1 (%)', fraction=.035, pad=.03)
    fig.savefig(directory / 'contrast_perception.png', dpi=220)
    fig.savefig(directory / 'contrast_perception.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.3), layout='constrained')
    fig.suptitle('Contrast: 729 same-speaker pairs', fontsize=12)
    colors = ('#8894af', '#e8a090', '#5ca99b')
    for ax, key, title in zip(axes, ('category_macro_f1', 'strict_pair_success'), ('Category-macro F1', 'Strict pair success')):
        for i, track in enumerate(TRACKS):
            values = [next(r[key] * 100 for r in summaries if (r['model'], r['view'], r['track']) == (model, 'contrast', track)) for model in MODELS]
            ax.bar(np.arange(5) + (i - 1) * .25, values, width=.24, color=colors[i], label=('Text only', 'Audio + transcript', 'Audio only')[i])
        ax.set_xticks(range(5), ['Qwen2-Audio', 'Voxtral', 'Qwen2.5-Omni', 'Phi-4', 'GPT-Realtime'])
        ax.set_ylim(0, 100)
        ax.set_ylabel('Percent')
        ax.set_title(title, loc='left', fontweight='bold')
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, ncol=3, loc='upper left')
    fig.savefig(directory / 'input_conds.png', dpi=220)
    fig.savefig(directory / 'input_conds.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    return {'matplotlib': matplotlib.__version__, 'numpy': np.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.out.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Choose a new or empty publication directory.')
    summaries, category_rows, f1 = summarize(workspace)
    trials = independent_checks(workspace, summaries)
    output.mkdir(parents=True, exist_ok=True)
    save(output / 'summary.json', {'definitions': f1['definitions'], 'results': summaries})
    write_csv(output / 'summary.csv', summaries)
    write_csv(output / 'category_results.csv', category_rows)
    save(output / 'macro_f1.json', f1)
    save(output / 'behavior_diagnostics.json', read(workspace / 'behavior/behavior-results.json'))
    save(output / 'example_pairs.json', examples(workspace, trials))
    repo = Path(__file__).resolve().parents[2]

    def portable(value):
        if isinstance(value, dict):
            return {k: portable(v) for k, v in value.items()}
        if isinstance(value, list):
            return [portable(v) for v in value]
        if isinstance(value, str) and value.startswith('/'):
            path = Path(value)
            for base, prefix in ((workspace, 'WORKSPACE'), (repo, 'REPOSITORY')):
                if path.is_relative_to(base):
                    return prefix + '/' + str(path.relative_to(base))
            return 'EXTERNAL/' + path.name
        return value

    save(output / 'analysis-partition.json', portable(read(workspace / 'data/analysis-partition.json')))
    save(output / 'source-manifest.json', portable(read(workspace / 'data/source-manifest.json')))
    save(output / 'run-manifest.json', portable(read(workspace / 'run-manifest.json')))
    report = ['# Perceived-reading Contrast partition: rescored main-task results', '',
              '729 pairs / 1,458 Contrast recordings; 3,008 Perception recordings. All 4,466 recordings and gold labels are unchanged.',
              'These are post-hoc analyses of saved model outputs. No inference or audio processing was repeated. Original receipts, requests, manifests and historical reports remain unchanged.',
              'Only the item-specific interpretation task is included. The historical generic sarcasm diagnostic is excluded.', '',
              'Accuracies use all expected recording/order decisions. Pair accuracy is both correct within an order, averaged across orders. Strict success requires four correct decisions. Order agreement uses only valid-both-order recordings; its denominator is in the CSV. Category-macro F1 is an equal mean of the four category macro F1 values, pooling both orders before computing class F1. Estimates are descriptive, without confidence intervals.', '']
    for view in ('contrast', 'perception'):
        report += ['## ' + view.title(), '', '| Model | Input | Accuracy | Macro F1 | Pair | Strict | Order agreement | Invalid |', '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in summaries:
            if r['view'] != view:
                continue
            display = lambda v: '\u2014' if v is None else f'{100*v:.2f}'
            report.append('| ' + ' | '.join([r['model'], r['track'], *[display(r[k]) for k in ('recording_accuracy','category_macro_f1','pair_accuracy','strict_pair_success','order_agreement','invalid_rate')]]) + ' |')
        report.append('')
    if not args.no_figures:
        report += ['## Figures', '',
                   '![Category results](figures/contrast_perception.png)', '',
                   'Reading-ID macro F1 within each category, using audio plus the reference transcript. Both answer orders contribute; invalid outputs remain false negatives.', '',
                   '![Input conditions](figures/input_conds.png)', '',
                   'Contrast category-macro F1 and strict pair success across the three input conditions. Strict success requires all four decisions correct; these are different measures. No confidence intervals are shown.', '']
    report += ['## Reproduce', '', 'Run the offline behavior workflow with `--scope behavior --partition perceived`, then run `publish_results.py --workspace WORKSPACE --out NEW_DIRECTORY`.', '', 'See the run manifest for source checksums and partition provenance. Parsing equivalence for the main task is documented in `irene-scripts/PARSER-EQUIVALENCE.md`; equivalence is not a claim that missing raw receipts were reparsed. Balanced-80 is unchanged.']
    (output / 'README.md').write_text('\n'.join(report) + '\n')
    dependencies = figures(output, summaries, category_rows) if not args.no_figures else {}
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    inputs = ['data/metadata.jsonl', 'data/trials.jsonl', 'data/source-manifest.json', 'run-manifest.json']
    manifest = {'analysis_source_commit': commit, 'python': platform.python_version(), 'figure_dependencies': dependencies,
                'input_sha256': {name: sha(workspace / name) for name in inputs},
                'code_sha256': sha(Path(__file__)), 'original_predictions_reused': True,
                'network_or_model_calls': False, 'source_audio_changed': False, 'gold_labels_changed': False,
                'output_sha256': {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*')) if p.is_file()}}
    save(output / 'publication-manifest.json', manifest)
    print(json.dumps({'results': len(summaries), 'category_results': len(category_rows), 'out': str(output)}))


if __name__ == '__main__':
    main()
