from pathlib import Path
from collections import defaultdict
import json
import math
import warnings

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
MODELS = ['qwen', 'voxtral', 'qwen2.5-omni', 'phi4', 'gpt-realtime-2.1']
TRACKS = ['audio_only', 'audio_reference', 'text_only']
PRIMARY = {
    'question_vs_statement': 'terminal_rise_difference_st',
    'contrastive_focus': 'word_duration_rmse',
    'syntactic_attachment': 'boundary_pause_rmse_sec',
    'sarcasm': 'pitch_level_difference_st',
}
RNG = np.random.default_rng(20261128)


def load_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def finite(value):
    return value is not None and np.isfinite(value)


def difference(a, b, name):
    x, y = a.get(name), b.get(name)
    return abs(x - y) if finite(x) and finite(y) else None


def rms_difference(x, y, min_values=1):
    pairs = [(a, b) for a, b in zip(x, y) if finite(a) and finite(b)]
    return float(np.sqrt(np.mean([(a - b) ** 2 for a, b in pairs]))) if len(pairs) >= min_values else None


def association(x, y):
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        value = float(spearmanr(x, y).statistic)
    return value if np.isfinite(value) else None


def centered_rank_association(x, y, groups):
    rx, ry = rankdata(x).astype(float), np.asarray(y, dtype=float).copy()
    used = np.zeros(len(x), dtype=bool)
    for group in sorted(set(groups)):
        take = np.asarray([g == group for g in groups])
        if take.sum() >= 2:
            rx[take] -= rx[take].mean()
            ry[take] -= ry[take].mean()
            used |= take
    if used.sum() < 8 or np.std(rx[used]) == 0 or np.std(ry[used]) == 0:
        return {'correlation': None, 'pairs_in_repeated_groups': int(used.sum())}
    return {'correlation': float(np.corrcoef(rx[used], ry[used])[0, 1]), 'pairs_in_repeated_groups': int(used.sum())}


def bootstrap_difference(units, high, values, replicates=2000):
    speakers = sorted({u['speaker'] for u in units})
    items = sorted({u['item'] for u in units})
    si = {x: i for i, x in enumerate(speakers)}
    ii = {x: i for i, x in enumerate(items)}
    sidx = np.array([si[u['speaker']] for u in units])
    iidx = np.array([ii[u['item']] for u in units])
    sw = RNG.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), size=replicates)
    iw = RNG.multinomial(len(items), np.full(len(items), 1 / len(items)), size=replicates)
    weights = sw[:, sidx] * iw[:, iidx]
    wh, wl = weights[:, high], weights[:, ~high]
    dh, dl = wh.sum(axis=1), wl.sum(axis=1)
    valid = (dh > 0) & (dl > 0)
    draws = (wh[valid] @ values[high]) / dh[valid, None] - (wl[valid] @ values[~high]) / dl[valid, None]
    low, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return low, upper, draws


def main():
    metadata = {r['recording_id']: r for r in load_jsonl(ROOT / 'data/metadata.jsonl')}
    features = {r['recording_id']: r for r in load_jsonl(ROOT / 'acoustic-discovery/acoustic_features.jsonl')}
    profiles = json.loads((ROOT / 'acoustic-discovery/word_profiles.json').read_text())
    trials = {(r['model'], r['track'], r['recording_id'], r['order']): r for r in load_jsonl(ROOT / 'data/trials.jsonl')}
    for rid, row in metadata.items():
        assert features[rid]['audio_sha256'] == row['audio_sha256']
    grouped = defaultdict(list)
    for row in metadata.values():
        if row['view'] == 'contrast':
            grouped[row['speaker_pair_id']].append(row)
    assert len(grouped) == 603
    units = []
    for pair_id, rows in sorted(grouped.items()):
        assert len(rows) == 2 and {r['label'] for r in rows} == {'r1', 'r2'}
        rows.sort(key=lambda r: r['label'])
        a, b = rows
        assert a['text'] == b['text'] and a['speaker_id'] == b['speaker_id']
        assert (a['interpretation_1'], a['interpretation_2']) == (b['interpretation_1'], b['interpretation_2'])
        fa, fb = features[a['recording_id']], features[b['recording_id']]
        u = {
            'pair': pair_id, 'speaker': a['speaker_id'], 'item': a['pair_id'],
            'category': a['category'], 'recording_ids': [r['recording_id'] for r in rows],
            'text': a['text'], 'interpretations': [a['interpretation_1'], a['interpretation_2']],
            'strict_alignment': fa['strict_alignment_ok'] and fb['strict_alignment_ok'],
            'both_unflagged': not (a['noisy_but_understandable'] or b['noisy_but_understandable']),
            'features': {}, 'outcomes': {},
        }
        f = u['features']
        for name, source in [
            ('terminal_rise_difference_st', 'terminal_rise_clean_st'),
            ('terminal_rise_loose_difference_st', 'terminal_rise_st'),
            ('terminal_rise_cc_difference_st', 'cc_terminal_rise_st'),
            ('terminal_rise_raw_difference_st', 'raw_terminal_rise_st'),
            ('pitch_range_difference_st', 'pitch_range_st'),
            ('max_pause_difference_sec', 'max_pause_sec'),
            ('pause_fraction_difference', 'pause_fraction'),
        ]:
            f[name] = difference(fa, fb, source)
        if finite(fa['f0_median_hz_qc']) and finite(fb['f0_median_hz_qc']):
            f['pitch_level_difference_st'] = abs(12 * math.log2(fa['f0_median_hz_qc'] / fb['f0_median_hz_qc']))
        f['log_speech_duration_ratio'] = abs(math.log(fa['speech_span_sec'] / fb['speech_span_sec']))
        pa, pb = profiles.get(a['recording_id']), profiles.get(b['recording_id'])
        if pa and pb and [w['word'] for w in pa['words']] == [w['word'] for w in pb['words']]:
            wa, wb = pa['words'], pb['words']
            f['word_duration_rmse'] = rms_difference([w['rel_duration'] for w in wa], [w['rel_duration'] for w in wb])
            f['word_pitch_rmse_st'] = rms_difference([w['pitch'] for w in wa], [w['pitch'] for w in wb], min_values=3)
            f['word_energy_rmse_db'] = rms_difference([w['rel_energy'] for w in wa], [w['rel_energy'] for w in wb], min_values=3)
            f['boundary_pause_rmse_sec'] = rms_difference(pa['pause_boundaries'], pb['pause_boundaries'])
            f['boundary_pause_max_difference_sec'] = max(abs(x-y) for x,y in zip(pa['pause_boundaries'],pb['pause_boundaries'])) if pa['pause_boundaries'] else None
        for model in MODELS:
            for track in TRACKS:
                rs = [trials[model, track, r['recording_id'], order] for r in rows for order in (0, 1)]
                u['outcomes'][model + '/' + track] = {
                    'accuracy': sum(r['correct'] for r in rs) / 4,
                    'strict': int(all(r['correct'] for r in rs)),
                    'all_valid': all(r['status'] == 'ok' for r in rs),
                    'same_reading_both_orders': int(all(rs[order]['prediction'] == rs[2+order]['prediction'] for order in (0,1)) and all(r['status'] == 'ok' for r in rs)),
                }
        units.append(u)
    (ROOT / 'cue-pairs.json').write_text(json.dumps(units, indent=2, allow_nan=False) + '\n')
    results = []
    columns = [(m, t, outcome) for m in MODELS for t in TRACKS for outcome in ('accuracy', 'strict')]
    for category, cue in PRIMARY.items():
        for subset in ['all_measurable', 'strict_alignment', 'both_unflagged']:
            selected = [u for u in units if u['category'] == category and finite(u['features'].get(cue)) and (subset == 'all_measurable' or u[subset])]
            x = np.array([u['features'][cue] for u in selected])
            median = float(np.median(x))
            high = x > median
            if high.sum() < 3 or (~high).sum() < 3:
                continue
            values = np.array([[u['outcomes'][m + '/' + t][outcome] for m,t,outcome in columns] for u in selected])
            lo, hi, draws = bootstrap_difference(selected, high, values)
            for j, (model, track, outcome) in enumerate(columns):
                y = values[:, j]
                low_mean, high_mean = float(y[~high].mean()), float(y[high].mean())
                results.append({
                    'category': category, 'cue': cue, 'subset': subset, 'model': model, 'track': track, 'outcome': outcome,
                    'pairs': len(selected), 'speakers': len({u['speaker'] for u in selected}), 'items': len({u['item'] for u in selected}),
                    'median_threshold': median, 'low_pairs': int((~high).sum()), 'high_pairs': int(high.sum()),
                    'low_mean': low_mean, 'high_mean': high_mean, 'high_minus_low': high_mean-low_mean,
                    'bootstrap_low': float(lo[j]), 'bootstrap_high': float(hi[j]), 'bootstrap_replicates': len(draws),
                    'spearman': association(x, y),
                    'sentence_centered_rank_association': centered_rank_association(x, y, [u['item'] for u in selected]),
                    'speaker_centered_rank_association': centered_rank_association(x, y, [u['speaker'] for u in selected]),
                })
            print('Completed', category, subset, 'pairs', len(selected), flush=True)
    secondary = []
    for category in PRIMARY:
        for cue in sorted({k for u in units if u['category']==category for k in u['features']}):
            selected = [u for u in units if u['category']==category and finite(u['features'].get(cue))]
            x = np.array([u['features'][cue] for u in selected])
            if len(x) < 10:
                continue
            for model in MODELS:
                for track in ['audio_only', 'audio_reference']:
                    for outcome in ['accuracy','strict']:
                        y = np.array([u['outcomes'][model+'/'+track][outcome] for u in selected])
                        secondary.append({'category':category,'cue':cue,'pairs':len(selected),'model':model,'track':track,'outcome':outcome,'spearman':association(x,y)})
    report = {
        'method': 'Category-specific median groups, same pair examples across models, 2000 crossed speaker/item bootstrap resamples. Exploratory intervals are not corrected for multiple comparisons. Centered rank diagnostics are separate one-way sensitivities, not simultaneous adjustment.',
        'primary': results, 'secondary_exploratory': secondary,
        'models': MODELS, 'oruk_excluded': True, 'historical_excluded': True,
    }
    (ROOT / 'cue-analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved',len(results),'primary estimates and',len(secondary),'secondary diagnostics.',flush=True)


if __name__ == '__main__':
    main()
