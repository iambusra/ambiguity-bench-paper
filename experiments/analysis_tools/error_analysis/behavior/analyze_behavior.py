from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import json, re, statistics, hashlib

ROOT=Path(__file__).resolve().parents[3]
WORK=Path(__file__).resolve().parent
DATA=WORK.parent/'data'
META={r['recording_id']:r for r in map(json.loads,(DATA/'metadata.jsonl').read_text().splitlines())}
TRIALS=list(map(json.loads,(DATA/'trials.jsonl').read_text().splitlines()))
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
TRACKS=['audio_reference','audio_only','text_only']

def semantic_map(m):
    if m['category']=='question_vs_statement':
        question='r1' if re.search(r'\basks\b|\bquestions\b|question intonation',m['interpretation_1'],re.I) else 'r2'
        return {question:'question',('r2' if question=='r1' else 'r1'):'statement'}
    if m['category']=='sarcasm':
        sarcastic='r1' if 'sarcastic' in m['interpretation_1'].lower() else 'r2'
        return {sarcastic:'sarcastic',('r2' if sarcastic=='r1' else 'r1'):'genuine'}
    return {'r1':'r1','r2':'r2'}

for r in TRIALS:
    m=META[r['id']]
    r['semantic_label']=semantic_map(m)[r['label']]
    r['semantic_prediction']=semantic_map(m).get(r['prediction'])
    r['displayed_prediction']=None if r['prediction'] is None else ('A' if (r['prediction']=='r1')==(r['order']==0) else 'B')

RECORDINGS={}
for r in TRIALS:
    key=(r['model'],r['track'],r['id'])
    RECORDINGS.setdefault(key,[]).append(r)
for key, rs in RECORDINGS.items():
    rs.sort(key=lambda r:r['order'])
    assert len(rs)==2 and [r['order'] for r in rs]==[0,1]

semantic=[]
order=[]
pair_summaries=[]
changes=[]
for model in MODELS:
  for track in TRACKS:
    allr=[r for r in TRIALS if r['model']==model and r['track']==track]
    for view in ['contrast','perception']:
      for cat in sorted({r['category'] for r in allr}):
        rows=[r for r in allr if r['view']==view and r['category']==cat]
        recs=[RECORDINGS[(model,track,id)] for id in sorted({r['id'] for r in rows})]
        valid=[r for r in rows if r['prediction'] is not None]
        stable=[rs for rs in recs if all(r['prediction'] is not None for r in rs) and rs[0]['prediction']==rs[1]['prediction']]
        bothvalid=[rs for rs in recs if all(r['prediction'] is not None for r in rs)]
        label_metrics={}
        for label in sorted({r['semantic_label'] for r in rows}):
          group=[r for r in rows if r['semantic_label']==label]
          label_metrics[label]={'recordings':len(group)//2,'order_trials':len(group),'correct':sum(r['correct'] for r in group),'recall':statistics.mean(r['correct'] for r in group)}
        semantic.append({'model':model,'track':track,'view':view,'category':cat,'recordings':len(recs),'order_trials':len(rows),'semantic_gold':dict(Counter(r['semantic_label'] for r in rows)),'semantic_predictions':dict(Counter(r['semantic_prediction'] or 'invalid' for r in rows)),'label_metrics':label_metrics,'accuracy':statistics.mean(r['correct'] for r in rows),'stable_wrong_recordings':sum(not rs[0]['correct'] for rs in stable),'stable_correct_recordings':sum(rs[0]['correct'] for rs in stable)})
        order.append({'model':model,'track':track,'view':view,'category':cat,'recordings':len(recs),'both_orders_valid':len(bothvalid),'stable_semantic':len(stable),'semantic_flips':len(bothvalid)-len(stable),'semantic_flip_rate_valid_only':(len(bothvalid)-len(stable))/len(bothvalid) if bothvalid else None,'display_A':sum(r['displayed_prediction']=='A' for r in valid),'valid_trials':len(valid),'display_A_rate':sum(r['displayed_prediction']=='A' for r in valid)/len(valid) if valid else None})
        if view=='contrast':
          pair_groups=defaultdict(list)
          for rs in recs: pair_groups[rs[0]['pair']].append(rs)
          assert all(len(v)==2 for v in pair_groups.values())
          same_count=valid_pairorders=stable_same=0
          strict=0
          onecorrect=0
          for pid, members in pair_groups.items():
            assert set(r[0]['label'] for r in members)=={'r1','r2'}
            strict+=all(r['correct'] for rs in members for r in rs)
            allpred=[r['prediction'] for rs in members for r in rs]
            stable_same+=all(p is not None for p in allpred) and len(set(allpred))==1
            for i in (0,1):
              a,b=members[0][i],members[1][i]
              if a['prediction'] is not None and b['prediction'] is not None:
                valid_pairorders+=1
                same_count+=a['prediction']==b['prediction']
                onecorrect+=int(a['correct'])+int(b['correct'])==1
          pair_summaries.append({'model':model,'track':track,'category':cat,'pairs':len(pair_groups),'strict_both_orders_correct':strict,'strict_pair_rate':strict/len(pair_groups),'valid_pair_order_trials':valid_pairorders,'same_reading_pair_order_trials':same_count,'same_reading_rate_valid_only':same_count/valid_pairorders if valid_pairorders else None,'stable_same_reading_both_clips_both_orders':stable_same,'one_correct_pair_order_trials':onecorrect})
    for view in ['contrast','perception']:
      for cat in sorted({r['category'] for r in allr}):
        ids=sorted({r['id'] for r in allr if r['view']==view and r['category']==cat})
        if track=='text_only': continue
        matched=[]
        statuses=Counter()
        for id in ids:
          for orderid in (0,1):
            a=RECORDINGS[(model,track,id)][orderid]
            t=RECORDINGS[(model,'text_only',id)][orderid]
            if a['prediction'] is None or t['prediction'] is None:
              statuses['invalid_comparison']+=1
              continue
            matched.append((t['correct'],a['correct']))
        counts={'correct_both':sum(t and a for t,a in matched),'wrong_both':sum(not t and not a for t,a in matched),'corrections':sum(not t and a for t,a in matched),'regressions':sum(t and not a for t,a in matched)}
        changes.append({'model':model,'track':track,'view':view,'category':cat,'total_order_trials':len(ids)*2,'valid_comparisons':len(matched),**counts,**dict(statuses)})

# Full condition comparison on each same-speaker same-item pair.
condition_pair=[]
for model in MODELS:
 for cat in sorted({m['category'] for m in META.values()}):
  pairs=defaultdict(list)
  for m in META.values():
   if m['view']=='contrast' and m['category']==cat: pairs[m['speaker_pair_id']].append(m['recording_id'])
  outcomes=Counter()
  for pid,ids in pairs.items():
   success={track:all(r['correct'] for id in ids for r in RECORDINGS[(model,track,id)]) for track in ['audio_only','audio_reference']}
   outcomes[(success['audio_reference'],success['audio_only'])]+=1
  condition_pair.append({'model':model,'category':cat,'pairs':len(pairs),'correct_both_conditions':outcomes[(True,True)],'reference_only_success':outcomes[(True,False)],'audio_only_success':outcomes[(False,True)],'fail_both_conditions':outcomes[(False,False)]})

# Consensus candidates based only on five November models.
candidates=[]
for track in ['audio_only','audio_reference']:
 for id,m in META.items():
  states={}
  for model in MODELS:
   rs=RECORDINGS[(model,track,id)]
   valid=all(r['prediction'] is not None for r in rs)
   states[model]={'both_correct':all(r['correct'] for r in rs),'stable_wrong':valid and rs[0]['prediction']==rs[1]['prediction'] and not rs[0]['correct'],'semantic_predictions':[r['semantic_prediction'] for r in rs]}
  wrong=sum(v['stable_wrong'] for v in states.values())
  right=sum(v['both_correct'] for v in states.values())
  if wrong>=4 or (wrong>=2 and right>=2):
   candidates.append({'recording_id':id,'track':track,'view':m['view'],'category':m['category'],'text':m['text'],'audio_sha256':m['audio_sha256'],'speaker_pair_id':m['speaker_pair_id'],'item':m['pair_id'],'speaker':m['speaker_id'],'label':m['label'],'semantic_gold':semantic_map(m)[m['label']],'interpretation_1':m['interpretation_1'],'interpretation_2':m['interpretation_2'],'noisy':m['noisy_but_understandable'],'models_stable_wrong':wrong,'models_both_correct':right,'models':states})

result={'scope':'Five November models only; main interpretation task; no historical or Oruk-derived result','models':MODELS,'semantic_mapping':'All question and sarcasm option variants manually inspected. Question mapping uses asks/questions/question intonation in option1; sarcasm mapping uses sarcastic in option1. Other categories retain row-specific r1/r2.','semantic':semantic,'order':order,'pairs':pair_summaries,'audio_text_changes':changes,'reference_vs_audio_only_pairs':condition_pair}
(WORK/'behavior-results.json').write_text(json.dumps(result,indent=2)+'\n')
(WORK/'example-candidates.json').write_text(json.dumps(sorted(candidates,key=lambda r:(-r['models_stable_wrong'],-r['models_both_correct'],r['text'])),indent=2)+'\n')
print('wrote',len(semantic),'semantic groups,',len(pair_summaries),'pair groups,',len(changes),'change groups and',len(candidates),'candidate examples')
for model in MODELS:
 print('\n',model)
 for track in ['audio_reference','audio_only']:
  for cat in ['question_vs_statement','sarcasm']:
   r=next(x for x in semantic if x['model']==model and x['track']==track and x['view']=='contrast' and x['category']==cat)
   print(track,cat,'recalls',{k:round(v['recall']*100,1) for k,v in r['label_metrics'].items()},'predictions',r['semantic_predictions'])
