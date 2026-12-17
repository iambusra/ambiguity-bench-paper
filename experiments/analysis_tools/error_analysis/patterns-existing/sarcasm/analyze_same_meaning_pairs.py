from pathlib import Path
import json
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
TRACKS=['audio_only','audio_reference','text_only']
FEATURES=['median_pitch_st','pitch_range_st','terminal_rise_clean_st','log_rate','pause_fraction','intensity_range_db','word_pitch_spread_st','word_duration_spread']
RNG=np.random.default_rng(20261128)


def bootstrap(units,values):
    speakers=sorted({u['speaker'] for u in units})
    items=sorted({u['item'] for u in units})
    si={s:i for i,s in enumerate(speakers)};ii={s:i for i,s in enumerate(items)}
    sidx=np.array([si[u['speaker']] for u in units]);iidx=np.array([ii[u['item']] for u in units])
    sw=RNG.multinomial(len(speakers),np.full(len(speakers),1/len(speakers)),size=3000)
    iw=RNG.multinomial(len(items),np.full(len(items),1/len(items)),size=3000)
    weights=sw[:,sidx]*iw[:,iidx]
    denom=weights.sum(axis=1);valid=denom>0
    draws=(weights[valid]@values)/denom[valid,None]
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return lo,hi,draws


frame=pd.read_json(OUT/'analysis-frame.jsonl',lines=True)
metadata={r['recording_id']:r for r in map(json.loads,(ROOT/'data/metadata.jsonl').open())}
acoustics={r['recording_id']:r for r in map(json.loads,(ROOT/'acoustic-discovery/acoustic_features.jsonl').open())}
frame['pair']=[metadata[rid]['speaker_pair_id'] for rid in frame.recording_id]
allunits=[]
for pair,g in frame[frame.view=='perception'].groupby('pair'):
    if len(g)!=2 or len(set(g.gold))!=1:
        continue
    a,b=g.iloc[0],g.iloc[1]
    ma,mb=metadata[a.recording_id],metadata[b.recording_id]
    assert ma['text']==mb['text'] and ma['speaker_id']==mb['speaker_id']
    assert (ma['interpretation_1'],ma['interpretation_2'])==(mb['interpretation_1'],mb['interpretation_2'])
    u={'pair':pair,'speaker':a['speaker'],'item':a['item'],'gold':a['gold'],'unflagged':not(a['noisy'] or b['noisy']),'strict_alignment':acoustics[a['recording_id']]['strict_alignment_ok'] and acoustics[b['recording_id']]['strict_alignment_ok'],'recording_ids':[a['recording_id'],b['recording_id']],'values':{},'outcomes':{}}
    for feature in FEATURES:
        x,y=a[feature],b[feature]
        if np.isfinite(x) and np.isfinite(y):u['values'][feature]=[float(x),float(y)]
    for m in MODELS:
        for t in TRACKS:
            k=m+'/'+t
            u['outcomes'][k]=[float(a[k]),float(b[k])]
            u['outcomes'][k+'/valid']=[bool(a[k+'/valid']),bool(b[k+'/valid'])]
    allunits.append(u)
results=[]
for gold in ['genuine','sarcastic']:
 for feature in FEATURES:
  units=[u for u in allunits if u['gold']==gold and feature in u['values'] and abs(u['values'][feature][0]-u['values'][feature][1])>1e-10]
  if len(units)<20:continue
  difference_median=float(np.median([abs(u['values'][feature][0]-u['values'][feature][1]) for u in units]))
  for subset in ['all_measurable','both_unflagged','strict_alignment','larger_half_differences']:
   selected=[u for u in units if subset=='all_measurable' or (subset=='both_unflagged' and u['unflagged']) or (subset=='strict_alignment' and u['strict_alignment']) or (subset=='larger_half_differences' and abs(u['values'][feature][0]-u['values'][feature][1])>difference_median)]
   if len(selected)<20:continue
   high=np.array([int(u['values'][feature][1]>u['values'][feature][0]) for u in selected])
   scores=np.array([[u['outcomes'][m+'/'+t] for m in MODELS for t in TRACKS] for u in selected])
   highvalues=np.array([v[:,h] for v,h in zip(scores,high)])
   lowvalues=np.array([v[:,1-h] for v,h in zip(scores,high)])
   delta=highvalues-lowvalues
   lo,hi,draws=bootstrap(selected,delta)
   for j,(m,t) in enumerate([(m,t) for m in MODELS for t in TRACKS]):
    k=m+'/'+t
    result={'gold':gold,'feature':feature,'subset':subset,'model':m,'track':t,'pairs':len(selected),'speakers':len({u['speaker'] for u in selected}),'items':len({u['item'] for u in selected}),'low_accuracy':float(lowvalues[:,j].mean()),'high_accuracy':float(highvalues[:,j].mean()),'high_minus_low':float(delta[:,j].mean()),'ci_low':float(lo[j]),'ci_high':float(hi[j]),'discordant_accuracy_pairs':int(np.sum(delta[:,j]!=0)),'median_absolute_feature_difference':difference_median,'valid_pairs':sum(all(u['outcomes'][k+'/valid']) for u in selected)}
    results.append(result)
print('UNITS',dict(pd.Series([u['gold'] for u in allunits]).value_counts()),flush=True)
(OUT/'same-meaning-pair-results.json').write_text(json.dumps({'scope':'Perception only, two recordings with identical speaker, text/options and supported semantic human label. Higher versus lower measured cue within each pair. All models evaluated on identical pair cohort. Accuracy averages both orders and retains invalids.','method':'3000 crossed speaker/item bootstrap percentile intervals; exploratory multiple analyses. No experimental manipulation.','units':allunits,'results':results},indent=2)+'\n')
print('DONE',len(results),flush=True)
