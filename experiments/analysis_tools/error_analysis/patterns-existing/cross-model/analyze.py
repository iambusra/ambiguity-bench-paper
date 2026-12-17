from pathlib import Path
from collections import defaultdict, Counter
import json
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
TRACKS=['audio_only','audio_reference','text_only']
meta={r['recording_id']:r for r in map(json.loads,(ROOT/'data/metadata.jsonl').open())}
feat={r['recording_id']:r for r in map(json.loads,(ROOT/'acoustic-discovery/acoustic_features.jsonl').open())}
sem=json.loads((ROOT/'behavior/semantic_labels.json').read_text())
trials={(r['model'],r['track'],r['recording_id'],r['order']):r for r in map(json.loads,(ROOT/'data/trials.jsonl').open())}
ids=sorted(meta)

def outcomes(rid,track):
    result=[]
    for model in MODELS:
        rs=[trials[model,track,rid,o] for o in [0,1]]
        result.append({'accuracy':sum(r['correct'] for r in rs)/2,'stable_correct':all(r['correct'] for r in rs),'stable_wrong':all(r['status']=='ok' and not r['correct'] for r in rs),'valid':all(r['status']=='ok' for r in rs),'prediction':rs[0]['prediction'] if rs[0]['prediction']==rs[1]['prediction'] else None})
    return result

data={(rid,track):outcomes(rid,track) for rid in ids for track in TRACKS}
shared=[];unique=[];echo=[]
for view in ['contrast','perception']:
 for cat in ['question_vs_statement','contrastive_focus','sarcasm','syntactic_attachment']:
  group=[rid for rid in ids if (meta[rid]['view'],meta[rid]['category'])==(view,cat)]
  for track in TRACKS[:2]:
   counts=Counter()
   coh=[]
   for rid in group:
    ds=data[rid,track];wrong=sum(x['stable_wrong'] for x in ds);correct=sum(x['stable_correct'] for x in ds)
    counts['recordings']+=1;counts['all_five_stable_wrong']+=wrong==5;counts['at_least_four_stable_wrong']+=wrong>=4;counts['all_five_stable_correct']+=correct==5
    if wrong>=4:
     coh.append(rid)
     counts['majority_wrong_semantic_'+sem.get(rid,{}).get('semantic_label',meta[rid]['label'])]+=1
    for mi,model in enumerate(MODELS):
     if ds[mi]['stable_correct'] and sum(x['stable_wrong'] for i,x in enumerate(ds) if i!=mi)>=3:
      unique.append({'model':model,'track':track,'view':view,'category':cat,'recording_id':rid,'text':meta[rid]['text'],'label':sem.get(rid,{}).get('semantic_label',meta[rid]['label']), 'noise':meta[rid]['noisy_but_understandable'],'acoustics':feat[rid]})
   shared.append({'view':view,'category':cat,'track':track,**dict(counts),'hard_ids':coh})
   for mi,model in enumerate(MODELS):
    rs=[rid for rid in group if data[rid,track][mi]['stable_wrong']]
    ec=sum(data[rid,'text_only'][mi]['stable_wrong'] and data[rid,'text_only'][mi]['prediction']==data[rid,track][mi]['prediction'] for rid in rs)
    correctedtext=sum(data[rid,'text_only'][mi]['stable_correct'] for rid in rs)
    echo.append({'model':model,'track':track,'view':view,'category':cat,'stable_wrong':len(rs),'same_wrong_as_text':ec,'text_had_been_stable_correct':correctedtext})

# Exact text/options/gold groups, separately within view and category. Compare residual acoustic/error association.
feature_names=['speech_span_sec','words_per_active_second','pitch_range_st','terminal_rise_clean_st','pause_fraction','max_pause_sec','intensity_range_db','word_duration_spread','word_pitch_spread_st','character_error_rate']
associations=[]
for view in ['contrast','perception']:
 for cat in ['question_vs_statement','contrastive_focus','sarcasm','syntactic_attachment']:
  group=[rid for rid in ids if (meta[rid]['view'],meta[rid]['category'])==(view,cat)]
  for name in feature_names+['noisy_but_understandable']:
   rs=[rid for rid in group if feat[rid].get(name) is not None and np.isfinite(feat[rid][name])]
   x=np.array([float(feat[rid][name]) for rid in rs])
   keys=[(meta[rid]['text'],meta[rid]['interpretation_1'],meta[rid]['interpretation_2'],meta[rid]['label']) for rid in rs]
   speakers=[meta[rid]['speaker_id'] for rid in rs]
   for track in TRACKS[:2]:
    Y=np.array([[d['accuracy'] for d in data[rid,track]] for rid in rs])
    for adjustment,gids in [('exact_input_and_gold',keys),('speaker',speakers)]:
     xx=x.copy(); yy=Y.copy();keep=np.zeros(len(rs),dtype=bool)
     for key in set(gids):
      take=np.array([k==key for k in gids])
      if take.sum()>=2:
       xx[take]-=xx[take].mean();yy[take]-=yy[take].mean(axis=0);keep|=take
     for mi,model in enumerate(MODELS):
      if keep.sum()>10 and np.std(xx[keep])>0 and np.std(yy[keep,mi])>0:
       corr=float(np.corrcoef(xx[keep],yy[keep,mi])[0,1])
      else:corr=None
      associations.append({'view':view,'category':cat,'feature':name,'track':track,'model':model,'adjustment':adjustment,'n':int(keep.sum()),'correlation':corr})

report={'scope':{'models':MODELS,'recordings':len(meta),'trials':len(trials),'historical_excluded':True,'oruk_excluded':True},'shared':shared,'unique':unique,'wrong_echoes':echo,'centered_acoustic_correlations':associations}
(OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for r in shared:print('SHARED', {k:v for k,v in r.items() if k!='hard_ids'})
print('UNIQUE',dict(Counter((r['model'],r['track'],r['view'],r['category']) for r in unique)))
print('TOP ADJUSTED ASSOCIATIONS')
for r in sorted([r for r in associations if r['correlation'] is not None and r['n']>=80 and r['track']=='audio_only'],key=lambda r:abs(r['correlation']),reverse=True)[:25]:print(r)
