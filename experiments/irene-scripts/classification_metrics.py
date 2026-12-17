"""Offline classification metrics for saved semantic predictions.

The gold space is exactly r1/r2. Invalid responses stay in their true-label
denominator as abstentions: they add a false negative, but are not a third
gold class and are never silently removed. Counts use recording x order slots.
"""
import collections
import hashlib
import json

LABELS = ('r1', 'r2')
CATEGORIES = ('question_vs_statement', 'contrastive_focus', 'sarcasm', 'syntactic_attachment')
TRACKS = ('audio_reference', 'text_only', 'audio_only')
VIEWS = ('contrast', 'perception')


def from_confusion(matrix):
    """Rows r1/r2; columns predicted r1/r2/invalid. Zero precision/F1 -> 0.

    Balanced accuracy is undefined if either true class has zero support.
    Macro F1 always explicitly fixes the two labels; subgroup diagnostics
    requiring both labels exclude one-label groups before calling this.
    """
    assert len(matrix) == 2 and all(len(row) == 3 for row in matrix)
    assert all(x >= 0 for row in matrix for x in row)
    support = [sum(row) for row in matrix]
    total = sum(support)
    assert total > 0
    predicted = [sum(row[j] for row in matrix) for j in range(3)]
    per_label = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        fp = predicted[i]-tp
        fn = support[i]-tp
        per_label[label] = dict(support=support[i], predicted=predicted[i],
            tp=tp, fp=fp, fn=fn,
            precision=tp/predicted[i] if predicted[i] else 0.0,
            recall=tp/support[i] if support[i] else None,
            f1=2*tp/(support[i]+predicted[i]) if support[i]+predicted[i] else 0.0)
    return dict(trials=total, accuracy=(matrix[0][0]+matrix[1][1])/total,
                balanced_accuracy=sum(per_label[l]['recall'] for l in LABELS)/2 if all(support) else None,
                macro_f1=sum(per_label[l]['f1'] for l in LABELS)/2,
                weighted_f1=sum(per_label[l]['f1']*support[i] for i,l in enumerate(LABELS))/total,
                per_label=per_label,
                gold_distribution={l:support[i]/total for i,l in enumerate(LABELS)},
                prediction_distribution={l:predicted[i]/total for i,l in enumerate((*LABELS,'invalid'))},
                invalid_trials=predicted[2], confusion=matrix,
                confusion_rows=list(LABELS), confusion_columns=[*LABELS,'invalid'])


def metrics(records, fixed_prediction=None):
    matrix = [[0,0,0],[0,0,0]]
    for r in records:
        assert r['label'] in LABELS
        pred = fixed_prediction if fixed_prediction is not None else r['prediction']
        assert pred in (*LABELS,None)
        matrix[LABELS.index(r['label'])][LABELS.index(pred) if pred in LABELS else 2] += 1
    return from_confusion(matrix)


def baselines(records):
    counts=collections.Counter(r['label'] for r in records)
    majority=max(LABELS,key=lambda l:(counts[l],l=='r1'))
    return dict(always_r1=metrics(records,'r1'), always_r2=metrics(records,'r2'),
                majority_label=majority, majority=metrics(records,majority))


def within_groups(records, key):
    """Equal-group, equal-label recall on groups with both true labels only."""
    groups=collections.defaultdict(list)
    for r in records: groups[key(r)].append(r)
    eligible={k:rs for k,rs in groups.items() if {r['label'] for r in rs}==set(LABELS)}
    scores=[metrics(rs)['balanced_accuracy'] for rs in eligible.values()]
    order_groups=[sorted((r for r in rs if r.get('order',0)==o),key=lambda r:r['recording_id'])
                  for rs in eligible.values() for o in sorted({r.get('order',0) for r in rs})]
    valid_groups=[rs for rs in order_groups if all(r['prediction'] in LABELS for r in rs)]
    constant=sum(len({r['prediction'] for r in rs})==1 for rs in valid_groups)
    majority_correct=sum(max(collections.Counter(r['label'] for r in rs).values()) for rs in groups.values())
    return dict(total_groups=len(groups), both_label_groups=len(eligible),
                excluded_one_label_groups=len(groups)-len(eligible),
                eligible_recordings=len({r['recording_id'] for rs in eligible.values() for r in rs}),
                balanced_accuracy=sum(scores)/len(scores) if scores else None,
                constant_per_group_baseline=0.5 if scores else None,
                oracle_constant_per_group_accuracy=majority_correct/sum(len(rs) for rs in groups.values()),
                eligible_group_order_slots=len(order_groups),
                fully_valid_group_order_slots=len(valid_groups),
                constant_prediction_group_order_slots=constant,
                constant_prediction_fraction_valid_only=constant/len(valid_groups) if valid_groups else None,
                by_group={k:dict(balanced_accuracy=metrics(rs)['balanced_accuracy'],
                                recordings=len({r['recording_id'] for r in rs})) for k,rs in eligible.items()})


def input_key(row):
    """Exact metadata text/choices within a linguistic item, no normalization."""
    payload=[row['category'],row['pair_id'],row['text'],row['interpretation_1'],row['interpretation_2']]
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest()


def analyze(data, metadata):
    enriched={m:[dict(r,input_group=input_key(metadata[r['recording_id']]))
                 for r in rs if r['task']=='interpretation'] for m,rs in data.items()}
    results={}
    for model, records in enriched.items():
        results[model]={}
        for view in VIEWS:
            for track in TRACKS:
                selected=[r for r in records if r['view']==view and r['track']==track]
                by_category={}
                for category in CATEGORIES:
                    rows=[r for r in selected if r['category']==category]
                    by_category[category]=dict(metrics(rows),baselines=baselines(rows),
                        within_item=within_groups(rows,lambda r:r['item']),
                        within_identical_inputs=within_groups(rows,lambda r:r['input_group']))
                overall=metrics(selected)
                overall['category_macro_f1']=sum(x['macro_f1'] for x in by_category.values())/4
                overall['category_balanced_accuracy']=sum(x['balanced_accuracy'] for x in by_category.values())/4
                overall['category_mean_accuracy']=sum(x['accuracy'] for x in by_category.values())/4
                overall['category_majority_baseline_macro_f1']=sum(x['baselines']['majority']['macro_f1'] for x in by_category.values())/4
                overall['category_majority_baseline_accuracy']=sum(x['baselines']['majority']['accuracy'] for x in by_category.values())/4
                vals=[x['within_identical_inputs']['balanced_accuracy'] for x in by_category.values()]
                overall['category_mean_balanced_accuracy_within_identical_inputs']=sum(vals)/4 if all(x is not None for x in vals) else None
                overall['by_category']=by_category
                overall['baselines']=baselines(selected)
                results[model][f'{view}/{track}']=overall
    historical={}
    for model, records in data.items():
        historical[model]={}
        for cohort in ('primary','primary_uninspected','secondary'):
            rows=[r for r in records if r['task']=='sarcasm' and cohort in r['cohorts']]
            historical[model][cohort]=dict(metrics(rows),baselines=baselines(rows))
    return dict(definition='macro-F1 = mean of per-label F1; category macro = mean of four category macro-F1 scores',
                order_handling='Pool the two order slots with equal weight. Each recording contributes two slots; scaling both by 0.5 leaves these metrics unchanged. No majority vote.',
                invalid_policy='Invalid predictions remain false negatives for the gold label; only r1/r2 enter macro averages.',
                uncertainty='New classification metrics are descriptive point estimates. Existing bootstrap intervals in the report apply only to the accuracy comparisons explicitly labeled there.',
                interpretation=results,historical_sarcasm=historical)
