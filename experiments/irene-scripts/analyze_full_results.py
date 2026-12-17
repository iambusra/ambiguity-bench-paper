#!/usr/bin/env python3
"""Audit exported full-run JSONs and produce an offline, self-contained report.

No model imports, audio reads, network access, or changes to source results.
Plot/report dependencies: numpy and matplotlib. Existing benchmark code is used
only to reconstruct case identities and recompute its descriptive metrics.
"""
import argparse
import base64
import collections
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path

import numpy as np
import unified_bench as b
import classification_metrics as classification

MODELS = ('qwen', 'voxtral')
TRACKS = ('audio_reference', 'text_only', 'audio_only')
VIEWS = ('contrast', 'perception')
CATS = ('question_vs_statement', 'contrastive_focus', 'sarcasm', 'syntactic_attachment')
NAMES = {'qwen': 'Qwen2-Audio-7B', 'voxtral': 'Voxtral-Mini-3B',
         'audio_reference': 'Audio + text', 'text_only': 'Text only',
         'audio_only': 'Audio only', 'question_vs_statement': 'Question',
         'contrastive_focus': 'Focus', 'sarcasm': 'Sarcasm',
         'syntactic_attachment': 'Syntax', 'all': 'Overall'}


def equivalent(a, c):
    if isinstance(a, dict) and isinstance(c, dict):
        return a.keys() == c.keys() and all(equivalent(a[k], c[k]) for k in a)
    if isinstance(a, list) and isinstance(c, list):
        return len(a) == len(c) and all(equivalent(x, y) for x, y in zip(a, c))
    if isinstance(a, float) and isinstance(c, (float, int)):
        return math.isclose(a, c, rel_tol=0, abs_tol=1e-12)
    return a == c


def audit(root):
    previous = b.OFFLINE
    b.OFFLINE = True
    try:
        rows, legacy = b.load_data()
    finally:
        b.OFFLINE = previous
    cases = b.make_cases(rows, legacy, list(TRACKS))
    key = lambda r: (r['task'], r['track'], r['id'], r['order'])
    expected = {key(c): c for c in cases}
    selection = json.loads((root/'selection.json').read_text())
    assert selection['scope'] == 'full'
    assert selection['data_digest'] == b.digest({'current': rows, 'legacy': legacy})
    assert set(selection['recordings']) == {r['recording_id'] for r in rows}
    assert len(cases) == len(expected) == 27572
    data, scores, checks = {}, {}, {}
    campaign = json.loads((root/'campaign-readiness.json').read_text())
    for name in MODELS:
        records = json.loads((root/name/'expanded-predictions.json').read_text())
        manifest = json.loads((root/name/'manifest.json').read_text())
        score = json.loads((root/name/'scores.json').read_text())
        collection = json.loads((root/name/'collection.json').read_text())
        assert collection == campaign[name]
        assert collection['collection_complete'] is True
        assert manifest['data_digest'] == selection['data_digest']
        assert manifest['model'] == b.MODELS[name]
        assert len(records) == len(expected)
        assert {key(r) for r in records} == expected.keys()
        jobs = collections.defaultdict(list)
        for r in records:
            case = expected[key(r)]
            for field in ('label', 'pair', 'item', 'speaker'):
                assert r[field] == case[field], (name, key(r), field)
            for field in ('view', 'category', 'recording_id'):
                assert r[field] == case['row'][field], (name, key(r), field)
            assert r['status'] in ('ok', 'invalid_output')
            assert (r['status'] == 'ok') == (r['prediction'] in ('r1', 'r2'))
            assert r['correct'] == (r['prediction'] == r['label'])
            assert r['p_r1'] is None or (math.isfinite(r['p_r1']) and 0 <= r['p_r1'] <= 1)
            assert r['job_id'] == b.digest(b.request_identity(case, manifest))
            jobs[r['job_id']].append(r)
        assert len(jobs) == collection['expected_unique_requests'] == 19250
        assert all(len({(r['status'], r['prediction']) for r in group}) == 1 for group in jobs.values())
        assert equivalent(score['results'], b.make_report(records))
        counts = dict(collections.Counter(r['status'] for r in records))
        assert counts == collection['status_counts']
        assert counts.get('ok', 0) == collection['valid_trials']
        checks[name] = dict(expanded_trials=len(records), unique_requests=len(jobs),
                            expanded_status=counts,
                            unique_status=dict(collections.Counter(g[0]['status'] for g in jobs.values())),
                            coverage_verified=True, request_identity_verified=True,
                            metadata_verified=True, saved_scores_reproduced=True)
        data[name], scores[name] = records, score['results']
    print('Verified complete coverage, labels, request identities and all saved scores.', flush=True)
    return data, scores, checks


def interval(point, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(estimate=float(point), low=float(lo), high=float(hi))


def bootstrap(records, replicates, seed):
    """Independent multinomial speaker/item weights, paired across six cells.

    Collapse the two answer orders first. Within Contrast, both opposite-label
    recordings have the same speaker/item weight, preserving the pair as well.
    Each category analysis resamples levels observed in that subset. Overall
    analyses resample all levels in a view; category macro scores are descriptive.
    """
    lookup = {}
    for model, rs in records.items():
        for r in rs:
            if r['task'] == 'interpretation':
                lookup[model, r['track'], r['id'], r['order']] = r
    base = {r['id']: r for r in records['qwen'] if r['task'] == 'interpretation'}
    cells = [(m, t) for m in MODELS for t in TRACKS]
    rng = np.random.default_rng(seed)
    summaries, comparisons = [], []
    for view in VIEWS:
        for category in ('all', *CATS):
            units = sorted((r for r in base.values() if r['view'] == view and
                            (category == 'all' or r['category'] == category)), key=lambda r:r['id'])
            speakers = sorted({r['speaker'] for r in units})
            items = sorted({r['item'] for r in units})
            si = {s: i for i, s in enumerate(speakers)}
            ii = {s: i for i, s in enumerate(items)}
            sidx = np.array([si[r['speaker']] for r in units])
            iidx = np.array([ii[r['item']] for r in units])
            values = np.array([[sum(lookup[m,t,r['id'],o]['correct'] for o in (0,1))/2
                                for m,t in cells] for r in units], dtype=float)
            draws = []
            for start in range(0, replicates, 100):
                count = min(100, replicates-start)
                sw = rng.multinomial(len(speakers), np.full(len(speakers), 1/len(speakers)), size=count)
                iw = rng.multinomial(len(items), np.full(len(items), 1/len(items)), size=count)
                weights = sw[:,sidx] * iw[:,iidx]
                denom = weights.sum(axis=1)
                assert np.all(denom > 0), 'Empty bootstrap replicate; increase cluster support.'
                draws.append((weights @ values) / denom[:,None])
            draws = np.concatenate(draws)
            point = values.mean(axis=0)
            common = dict(view=view, category=category, recordings=len(units),
                          speakers=len(speakers), items=len(items))
            for j, (model, track) in enumerate(cells):
                summaries.append(dict(common, model=model, track=track, **interval(point[j], draws[:,j])))
            pairs = [(f'{m}: audio+text minus text', cells.index((m,'audio_reference')), cells.index((m,'text_only')))
                     for m in MODELS]
            pairs += [(f'{m}: audio-only minus text', cells.index((m,'audio_only')), cells.index((m,'text_only')))
                      for m in MODELS]
            pairs += [(f'{m}: audio-only minus audio+text', cells.index((m,'audio_only')), cells.index((m,'audio_reference')))
                      for m in MODELS]
            pairs += [(f'voxtral minus qwen: {t}', cells.index(('voxtral',t)), cells.index(('qwen',t))) for t in TRACKS]
            for label, a, c in pairs:
                comparisons.append(dict(common, comparison=label, **interval(point[a]-point[c], draws[:,a]-draws[:,c])))
            print(f'Bootstrap: {view}/{category} ({len(units)} recordings)', flush=True)
    return summaries, comparisons


def table(headers, rows):
    th = ''.join(f'<th>{html.escape(str(x))}</th>' for x in headers)
    tr = ''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)
    return '<div class="table"><table><thead><tr>'+th+'</tr></thead><tbody>'+tr+'</tbody></table></div>'


def pct(x):
    return f'{100*x:.1f}' if x is not None else '—'


def ci(x):
    return f"{100*x['estimate']:+.2f} [{100*x['low']:+.2f}, {100*x['high']:+.2f}]"


def classification_section(result):
    cells=result['interpretation']
    parts=['<h2>Class-balanced evaluation</h2>',
           '<p>Use macro F1 within each category (equal weight to r1/r2), then average the four category scores with equal weight. Report category-averaged balanced accuracy alongside it. Balanced accuracy averages the two label recalls: a constant-class predictor scores 50% when both labels are present. Macro F1 of a majority-only predictor is lower and depends on the observed prevalence; 50% is not a universal chance level for F1. Weighted F1 remains available in the data export, but is not the headline because it weights the frequent label more heavily.</p>',
           '<p>The original “category macro accuracy” balanced category sizes only; it did not balance labels within categories. Canonical semantic r1/r2 predictions are used after undoing the A/B choice swap. Metrics pool both answer-order slots with equal weight, without majority voting. Invalid responses remain false negatives for their gold label; they are not removed or treated as a third gold class. New classification metrics are descriptive point estimates, without confidence intervals.</p>']
    for view in VIEWS:
        rows=[]
        for model in MODELS:
            for track in TRACKS:
                x=cells[model][f'{view}/{track}']
                rows.append([NAMES[model],NAMES[track],pct(x['category_macro_f1']),pct(x['category_balanced_accuracy']),pct(x['macro_f1']),pct(x['category_mean_balanced_accuracy_within_identical_inputs'])])
        parts += [f'<h3>{view.title()}</h3>',table(['Model','Input','Mean category macro F1 %','Mean category balanced accuracy %','Pooled label macro F1 %','Within identical inputs: balanced accuracy %'],rows)]
    parts += ['<p>The final column is a supplementary diagnostic on a restricted subset, not a replacement score for the entire view. Group by linguistic item, exact transcript and exact two interpretation strings; retain groups containing both gold labels. Compute balanced accuracy inside each group, average groups equally within each category, then average categories equally. A model choosing one fixed interpretation per group scores 50%. Both opposite-label recordings in matched Contrast pairs remain the stronger control for speaker differences.</p>',
              '<h3>Where Perception imbalance occurs</h3>',
              '<p>Aggregate label imbalance is moderate, but imbalance within individual text/choice groups is severe. In Perception, 180 of 301 groups have only one gold label. The within-group diagnostic covers the remaining 121 groups / 1,321 recordings (40.5% of Perception), with category coverage shown below. Item-level grouping alone also finds 161 of 280 linguistic items have only one label. Exact groups avoid mixing revised interpretation wording.</p>']
    rows=[]
    for view in VIEWS:
        x=cells['qwen'][f'{view}/audio_reference']
        for cat,z in x['by_category'].items():
            g=z['within_identical_inputs'];baseline=z['baselines']['majority']
            rows.append([view.title(),NAMES[cat],int(z['per_label']['r1']['support']/2),int(z['per_label']['r2']['support']/2),pct(z['gold_distribution']['r1']),pct(baseline['accuracy']),pct(baseline['macro_f1']),f"{g['both_label_groups']}/{g['total_groups']}",g['eligible_recordings'],pct(g['oracle_constant_per_group_accuracy'])])
    parts += [table(['View','Category','r1 recordings','r2 recordings','Gold r1 %','Category-majority accuracy %','Category-majority macro F1 %','Groups with both labels / all','Covered recordings','Oracle constant/group accuracy %'],rows),
              '<p>Category-majority baselines always choose the most frequent canonical label in that category, selected from evaluation labels for descriptive comparison. The oracle constant/group column independently chooses the best constant label for each group using the evaluation gold. It uses no audio and illustrates the maximum available to such a lookup strategy; it is not a deployable or independently evaluated model baseline. Neither these oracle values nor a high ordinary macro F1 establish acoustic understanding.</p>']
    for view in VIEWS:
        rows=[]
        for model in MODELS:
            for track in TRACKS:
                x=cells[model][f'{view}/{track}']
                for cat,z in x['by_category'].items():
                    rows.append([NAMES[model],NAMES[track],NAMES[cat],pct(z['macro_f1']),pct(z['balanced_accuracy']),pct(z['per_label']['r1']['recall']),pct(z['per_label']['r2']['recall']),pct(z['gold_distribution']['r1']),pct(z['prediction_distribution']['r1']),pct(z['prediction_distribution']['r2']),pct(z['prediction_distribution']['invalid']),pct(z['within_identical_inputs']['balanced_accuracy']),pct(z['within_identical_inputs']['constant_prediction_fraction_valid_only'])])
        parts += [f'<details><summary>{view.title()}: category F1, recalls and prediction behavior</summary>',
                  table(['Model','Input','Category','Macro F1 %','Balanced accuracy %','Recall r1 %','Recall r2 %','Gold r1 %','Predicted r1 %','Predicted r2 %','Invalid %','Within-group balanced accuracy %','Constant within group/order %'],rows),'</details>']
    parts += ['<p>Prediction percentages include invalid outputs in the denominator. The constant-prediction diagnostic considers both-label groups separately at each choice order, and reports the fraction with identical semantic predictions across recordings among fully valid groups. Precision, recall and F1 for each label, confusion matrices, both always-r1/always-r2 baselines and group coverage are included in the downloads.</p>',
              '<p>Metric definitions follow the <a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html">macro F1 definition</a> and <a href="https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html">balanced accuracy definition</a>. Because r1/r2 index interpretations whose content varies across items, the per-group and matched-pair diagnostics are essential alongside aggregate label scores.</p>']
    return parts


def classification_csvs(result):
    summary=[];labels=[]
    for model,groups in result['interpretation'].items():
        for key,x in groups.items():
            view,track=key.split('/')
            for category,z in [('all',x),*x['by_category'].items()]:
                common=dict(model=model,view=view,track=track,category=category)
                row=dict(common,trials=z['trials'],accuracy=z['accuracy'],macro_f1=z['macro_f1'],balanced_accuracy=z['balanced_accuracy'],weighted_f1=z['weighted_f1'],gold_r1=z['gold_distribution']['r1'],predicted_r1=z['prediction_distribution']['r1'],predicted_r2=z['prediction_distribution']['r2'],invalid_rate=z['prediction_distribution']['invalid'])
                row.update(category_macro_f1=z.get('category_macro_f1'),category_balanced_accuracy=z.get('category_balanced_accuracy'),
                           category_majority_baseline_macro_f1=z.get('category_majority_baseline_macro_f1'),
                           majority_baseline_macro_f1=z['baselines']['majority']['macro_f1'],
                           majority_baseline_accuracy=z['baselines']['majority']['accuracy'],
                           balanced_accuracy_within_identical_inputs=z.get('category_mean_balanced_accuracy_within_identical_inputs') if category=='all' else z['within_identical_inputs']['balanced_accuracy'])
                row.update({f'true_{g}_pred_{p}':z['confusion'][i][j] for i,g in enumerate(('r1','r2')) for j,p in enumerate(('r1','r2','invalid'))})
                summary.append(row)
                for label,metric in z['per_label'].items(): labels.append(dict(common,label=label,**metric))
    result={}
    for name,rows in [('classification-summary.csv',summary),('classification-by-label.csv',labels)]:
        s=io.StringIO();writer=csv.DictWriter(s,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        result[name]=s.getvalue()
    return result


def plot_svg(summaries, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'svg.fonttype':'none'})
    colors = {'qwen':'#4169a1', 'voxtral':'#b95b3d'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, layout='constrained')
    for ax, view in zip(axes,VIEWS):
        for model, offset in [('qwen',-.11), ('voxtral',.11)]:
            vals = [next(s for s in summaries if s['view']==view and s['category']=='all' and s['model']==model and s['track']==t) for t in TRACKS]
            points = np.array([s['estimate']*100 for s in vals])
            errors = np.array([[s['estimate']*100-s['low']*100 for s in vals], [s['high']*100-s['estimate']*100 for s in vals]])
            ax.errorbar(np.arange(3)+offset, points, yerr=errors, fmt='o', capsize=4, color=colors[model], label=NAMES[model], markersize=7)
        ax.set_xticks(np.arange(3), [NAMES[t] for t in TRACKS])
        ax.set_title(f'{view.title()} · '+('1,206 recordings' if view=='contrast' else '3,260 recordings'))
        ax.set_ylim(40,100)
        ax.set_yticks(np.arange(40,101,10))
        ax.axhline(50,color='#999999',linestyle=':',linewidth=1)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Accuracy (%) · invalid outputs counted incorrect')
    axes[0].legend(frameon=False,loc='upper left')
    fig.suptitle('Full-run accuracy with 95% crossed speaker × item bootstrap intervals',fontsize=13)
    fig.savefig(out/'overview.png',dpi=160)
    buf=io.StringIO();fig.savefig(buf,format='svg');plt.close(fig)
    return buf.getvalue()[buf.getvalue().index('<svg'):]


def report(root, out, data, scores, checks, summaries, comparisons, reps, seed):
    metadata={}
    for view in VIEWS:
        for line in (b.ROOT/'release-metadata'/view/'metadata.jsonl').read_text().splitlines():
            row=json.loads(line);metadata[row['recording_id']]=row
    classification_result=classification.analyze(data,metadata)
    parts = ['<p class="eyebrow">AMBIGUITY-BENCH · FULL BASELINE RUNS</p>',
             '<h1>Qwen2-Audio &amp; Voxtral</h1>',
             '<p class="lead">Collection is complete. Class-balanced scores remain high on Perception, but balancing labels within identical text/choice groups produces results near 50%. Macro F1 alone does not remove sentence-specific label priors.</p>',
             '<p>Both answer orders receive equal weight. Accuracy uses fixed denominators with invalid outputs counted as incorrect. Classification metrics pool the semantic predictions from both orders and keep invalid responses as false negatives for their gold label.</p>',
             '<h2>Integrity and scope</h2>']
    parts += [table(['Model','Expanded trials','Distinct requests','Invalid trials','Invalid distinct requests','Missing'],
                    [[NAMES[m],checks[m]['expanded_trials'],checks[m]['unique_requests'],
                      f"{checks[m]['expanded_status']['invalid_output']} ({checks[m]['expanded_status']['invalid_output']/27572:.2%})",
                      checks[m]['unique_status']['invalid_output'],0] for m in MODELS])]
    parts += ['<p>Verified every case against the frozen metadata, labels, speaker/item IDs and request hashes; checked cached aliases; recomputed every saved metric (agreement within 10⁻¹²). Both models have 27,572 expanded trials from 19,250 distinct requests. The main task covers 4,466 recordings × 3 conditions × 2 answer orders; a separate historical sarcasm diagnostic adds 776 trials.</p>',
              '<p>The archive contains normalized predictions and run manifests, but no raw response receipts. Raw answer text, generation completion/truncation, parser recovery type and worker provenance cannot be independently audited here. “Invalid output” is an observed response failure, not missing collection.</p>',
              *classification_section(classification_result),
              '<h2>Overall accuracy</h2>', plot_svg(summaries,out)]
    main_rows=[]
    for view in VIEWS:
        for track in TRACKS:
            row=[view.title(),NAMES[track]]
            for m in MODELS:
                s=scores[m][f'interpretation/{track}/{view}']
                z=next(x for x in summaries if (x['view'],x['category'],x['model'],x['track'])==(view,'all',m,track))
                row.extend([f"{pct(s['micro_recording_accuracy'])} [{pct(z['low'])}, {pct(z['high'])}]",pct(s['four_category_macro_accuracy'])])
            main_rows.append(row)
    parts += [table(['View','Condition','Qwen micro [95% CI]','Qwen category macro','Voxtral micro [95% CI]','Voxtral category macro'],main_rows),
              '<p>Micro accuracy gives each recording equal weight. Category macro gives each of the four categories equal weight. Category sizes differ substantially, especially in Contrast; macro estimates are descriptive here. Binary uniform guessing has expected accuracy 50%. Perception labels are moderately imbalanced (1,803 r1 vs 1,457 r2 recordings), so always predicting r1 would score 55.3% overall.</p>',
              '<h2>Accuracy by category</h2>']
    for view in VIEWS:
        rs=[]
        for m in MODELS:
            for t in TRACKS:
                s=scores[m][f'interpretation/{t}/{view}']
                rs.append([NAMES[m],NAMES[t]]+[pct(s['category_accuracy'][c]) for c in CATS])
        parts += [f'<h3>{view.title()}</h3>',table(['Model','Condition',*[NAMES[c] for c in CATS]],rs)]
    parts += ['<h2>Does audio improve accuracy?</h2>',
              '<p>Paired percentage-point differences: audio + text minus text only. Each resample preserves the pairing between conditions. Brackets are exploratory 95% intervals, without multiplicity correction.</p>']
    for view in VIEWS:
        rs=[]
        for category in ('all',*CATS):
            vals=[next(x for x in comparisons if x['view']==view and x['category']==category and x['comparison']==f'{m}: audio+text minus text') for m in MODELS]
            rs.append([NAMES[category]]+[ci(x) for x in vals])
        parts += [f'<h3>{view.title()}</h3>',table(['Category','Qwen gain [95% CI], pp','Voxtral gain [95% CI], pp'],rs)]
    parts += ['<p>Perception audio + text gains are +0.86 points for Qwen and +9.08 for Voxtral. Their final audio + text accuracies are essentially identical (78.68% vs 78.67% micro); the larger Voxtral gain starts from a weaker text baseline. Contrast gains are +4.64 and +3.40 points.</p>',
              '<h3>Audio only versus audio + text</h3>',
              table(['View','Qwen difference [95% CI], pp','Voxtral difference [95% CI], pp'],
                    [[v.title()]+[ci(next(x for x in comparisons if x['view']==v and x['category']=='all' and x['comparison']==f'{m}: audio-only minus audio+text')) for m in MODELS] for v in VIEWS]),
              '<p>Positive values favor audio only. These paired differences compare the actual evaluation conditions, whose prompt wording and input format also differ.</p>',
              '<h2>Paired model differences</h2>',
              '<p>Voxtral minus Qwen, in percentage points; matched recordings and resampling weights.</p>',
              table(['View','Condition','Difference [95% CI], pp'],
                    [[v.title(),NAMES[t],ci(next(x for x in comparisons if x['view']==v and x['category']=='all' and x['comparison']==f'voxtral minus qwen: {t}'))] for v in VIEWS for t in TRACKS]),
              '<h2>Contrast pairs and answer-order sensitivity</h2>',
              '<p>Contrast contains 603 matched pairs with the same speaker, transcript and choices but opposite labels. P2 is the share with both recordings correct, averaged across the two choice orders. The stricter score requires all four pair × order trials to be correct.</p>']
    rs=[]
    for m in MODELS:
        for t in TRACKS:
            s=scores[m][f'interpretation/{t}/contrast']
            rs.append([NAMES[m],NAMES[t],pct(s['P0']),pct(s['P1']),pct(s['P2']),pct(s['strict_both_orders_pair_accuracy'])])
    parts += [table(['Model','Condition','P0: neither %','P1: one %','P2: both %','All four correct %'],rs),
              '<p>Most Contrast pairs yield exactly one correct answer, which is compatible with choosing the same interpretation for both recordings. Text-only pair success is zero by construction: identical inputs receive the same cached prediction. Qwen text-only accuracy falls below 50% because invalid responses count incorrect; Voxtral text-only is exactly 50%. The low audio pair success provides stronger evidence of limited disambiguation than the higher Perception totals alone.</p>']
    rs=[]
    for m in MODELS:
        for v in VIEWS:
            for t in TRACKS:
                s=scores[m][f'interpretation/{t}/{v}']
                rs.append([NAMES[m],v.title(),NAMES[t],s['valid_both_orders'],pct(1-s['semantic_order_agreement_valid_only'])])
    parts += [table(['Model','View','Condition','Recordings valid in both orders','Interpretation flips after swapping choices %'],rs),
              '<p>Order flips compare semantic interpretations, not literal A/B tokens. The denominator excludes recordings with an invalid answer in either order. High flip rates mean accuracy depends materially on how the options are displayed.</p>',
              '<h2>Output validity</h2>']
    rs=[]
    for m in MODELS:
        for v in VIEWS:
            for t in TRACKS:
                s=scores[m][f'interpretation/{t}/{v}']
                n=s['expected_order_trials'];bad=s['status_counts'].get('invalid_output',0)
                rs.append([NAMES[m],v.title(),NAMES[t],f'{bad}/{n}',f'{100*bad/n:.2f}',pct(s['micro_recording_accuracy']),pct(s['micro_recording_accuracy']+bad/n)])
    parts += [table(['Model','View','Condition','Invalid trials','Invalid %','Observed accuracy %','Hypothetical maximum if all invalid were correct %'],rs),
              '<p>The last column is only a sensitivity bound. It does not establish that invalid answers are recoverable or correct. Failures are concentrated in some cells: Voxtral Perception audio + text has 130/1,654 invalid Focus trials (7.86%) and 72/1,938 invalid Syntax trials (3.72%). Inspect those raw responses before changing parsing or generation limits. Preserve the original results and do not regenerate answers merely to obtain valid responses.</p>',
              '<h2>Historical sarcasm diagnostic</h2>',
              table(['Model','Historical cohort','Recordings','Accuracy %','Macro F1 %','Balanced accuracy %','AUROC'],
                    [[NAMES[m],c,scores[m][f'sarcasm/audio_only/historical/{c}']['recordings'],pct(scores[m][f'sarcasm/audio_only/historical/{c}']['micro_recording_accuracy']),pct(classification_result['historical_sarcasm'][m][c]['macro_f1']),pct(classification_result['historical_sarcasm'][m][c]['balanced_accuracy']),f"{scores[m][f'sarcasm/audio_only/historical/{c}']['auroc']:.3f}"] for m in MODELS for c in ('primary','primary_uninspected','secondary')]),
              '<p>All historical trials have valid outputs. These are separate generic sarcastic/genuine prompts on 388 recordings already included in the release, not extra independent audio. The primary_uninspected cohort is a subset of primary. AUROC uses first-step A/B probability scores, which are not calibrated confidence estimates. The diagnostic remains near chance and should stay separate from the main interpretation task.</p>',
              '<h2>Uncertainty and interpretation limits</h2>',
              f'<p>{reps:,} bootstrap replicates; NumPy default_rng seed {seed}. Resample speaker IDs and linguistic item IDs independently with replacement within each view/subset, then weight recordings by the product of their resampling counts. Average both choice orders before resampling; retain opposite-label Contrast pairs and all model/condition comparisons together. Overall support: Contrast 109 speakers / 216 items; Perception 122 speakers / 280 items. Category intervals resample the levels observed in that category.</p>',
              '<p>This is an exploratory pigeonhole bootstrap for crossed data (Owen, 2007). Its variance can be conservative, and no exact general bootstrap exists for arbitrary crossed effects (Owen &amp; Eckles, 2012). Intervals describe sensitivity to resampling these observed speakers/items; they do not make the curated release representative of a broader population. They do not measure generation randomness or run-to-run hardware variation. No p-values or confirmatory significance claims are made. See <a href="https://doi.org/10.1214/07-AOAS122">Owen (2007)</a> and <a href="https://doi.org/10.1214/12-AOAS547">Owen &amp; Eckles (2012)</a>.</p>',
              '<p>Audio conditions change input format and prompt wording as well as modality. Their differences characterize this evaluation protocol; they are not a controlled causal estimate of prosodic information alone. Training exposure to the dataset is unknown. This comparison covers two model checkpoints and does not establish a general capability ranking.</p>',
              '<h2>Recommended next steps</h2>',
              '<ol><li>Keep these full runs as the frozen baselines. Back up raw receipts, manifests and the frozen runner on the cluster.</li><li>Audit invalid raw responses, especially Voxtral Focus/Syntax, and inspect a sample of Contrast pairs and order flips. Any parser change should be output-only, gold-independent, documented and applied uniformly to all affected outputs.</li><li>Retain all four categories, both views, both option orders and the three input conditions for future models. Use Contrast pair success and order stability alongside accuracy.</li><li>Plan disk space and adapter compatibility before piloting Qwen2.5-Omni and Phi-4 multimodal in experiment2. Qualify each small pilot before another full run. No additional model downloads are needed for this analysis.</li></ol>']
    payload=dict(audit=checks,bootstrap=dict(replicates=reps,seed=seed,method='independent-multinomial-speaker-item-pigeonhole-percentile'),
                 accuracy=summaries,paired_differences=comparisons,scores=scores,classification=classification_result,
                 inputs_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.json'))})
    raw=json.dumps(payload,indent=2)
    (out/'analysis.json').write_text(raw+'\n')
    csvbuf=io.StringIO();writer=csv.DictWriter(csvbuf,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    parts += ['<h2>Machine-readable results</h2>',
              '<p><a download="analysis.json" href="data:application/json;base64,'+base64.b64encode(raw.encode()).decode()+'">Download the complete analysis JSON</a> · '+
              '<a download="accuracy.csv" href="data:text/csv;base64,'+base64.b64encode(csvbuf.getvalue().encode()).decode()+'">Download accuracy and intervals CSV</a></p>']
    for name,text in classification_csvs(classification_result).items():
        (out/name).write_text(text)
        parts.append('<p><a download="'+name+'" href="data:text/csv;base64,'+base64.b64encode(text.encode()).decode()+'">Download '+name+'</a></p>')
    css='body{font:16px/1.6 system-ui,sans-serif;color:#233141;background:#f8f8f4;margin:0}main{max-width:1130px;margin:0 auto;padding:44px 28px 70px}.eyebrow{color:#67756e;font-size:12px;letter-spacing:.14em;font-weight:700}h1{font-size:40px;margin:8px 0}h2{font-size:25px;margin-top:40px}h3{font-size:19px}.lead{font-size:21px;max-width:900px}.table{overflow:auto;margin:15px 0 24px}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;background:white}th{text-align:left;color:#354f5c;background:#eaf0ee}td,th{padding:9px 12px;border-bottom:1px solid #dce3df;white-space:nowrap}tr:nth-child(even){background:#f4f6f3}a{color:#2c618b}svg{max-width:100%;height:auto;background:white}p{max-width:1050px}details{margin:18px 0}summary{cursor:pointer;font-weight:650}@media print{body{background:white}main{padding:0}.table{overflow:visible}table{font-size:10px}td,th{padding:4px;white-space:normal}h2{break-after:avoid}tr{break-inside:avoid}}'
    document='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen &amp; Voxtral — full-run analysis</title><style>'+css+'</style><main>'+''.join(parts)+'</main></html>'
    target=out/'qwen-voxtral-full-analysis.html';target.write_text(document)
    print('Report:',target.resolve(),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--replicates',type=int,default=5000)
    p.add_argument('--seed',type=int,default=20261116)
    args=p.parse_args()
    assert args.results.resolve()!=args.out.resolve(), 'Keep source results unchanged.'
    assert args.replicates>=1000
    args.out.mkdir(parents=True,exist_ok=True)
    data,scores,checks=audit(args.results)
    summaries,comparisons=bootstrap(data,args.replicates,args.seed)
    report(args.results,args.out,data,scores,checks,summaries,comparisons,args.replicates,args.seed)


if __name__=='__main__':
    main()
