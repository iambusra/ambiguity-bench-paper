from pathlib import Path
from collections import defaultdict
import json
import numpy as np

B=Path(__file__).resolve().parents[2]
O=Path(__file__).resolve().parent
M={r['recording_id']:r for r in map(json.loads,(B/'data/metadata.jsonl').open())}
F={r['recording_id']:r for r in map(json.loads,(B/'acoustic-discovery/acoustic_features.jsonl').open())}
S=json.loads((B/'behavior/semantic_labels.json').read_text())
T={(r['model'],r['track'],r['recording_id'],r['order']):r for r in map(json.loads,(B/'data/trials.jsonl').open())}
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
TRACKS=['audio_only','audio_reference']
COL=[(m,t) for m in MODELS for t in TRACKS]
rng=np.random.default_rng(427931)

def score(m,t,r):return sum(T[m,t,r,o]['correct'] for o in [0,1])/2
def metric(ids,model,track):
 rs=[T[model,track,r,o] for r in ids for o in [0,1]]
 return {'recordings':len(ids),'correct':sum(r['correct'] for r in rs),'order_trials':len(rs),'accuracy':float(np.mean([r['correct'] for r in rs])) if rs else None,'both_correct':sum(all(T[model,track,r,o]['correct'] for o in [0,1]) for r in ids),'invalid':sum(r['status']!='ok' for r in rs)}

def bstrap(units,values):
 sp=sorted({u['speaker'] for u in units});it=sorted({u['item'] for u in units});si=np.array([sp.index(u['speaker']) for u in units]);ii=np.array([it.index(u['item']) for u in units])
 sw=rng.multinomial(len(sp),np.full(len(sp),1/len(sp)),size=4000);iw=rng.multinomial(len(it),np.full(len(it),1/len(it)),size=4000);w=sw[:,si]*iw[:,ii];good=w.sum(axis=1)>0;w=w[good];draw=w@values/w.sum(axis=1)[:,None]
 return np.quantile(draw,[.025,.975],axis=0)

statement_ids=sorted(rid for rid,r in M.items() if r['view']=='perception' and r['category']=='question_vs_statement' and S[rid]['semantic_label']=='statement')
variants=[('clean','terminal_rise_clean_st',True,False),('clean_unflagged','terminal_rise_clean_st',True,True),('cc_common','cc_terminal_rise_st',True,False),('raw_common','raw_terminal_rise_st',True,False),('cc_full','cc_terminal_rise_st',False,False),('raw_full','raw_terminal_rise_st',False,False)]
bins=[];paired=[]
for variant,feature,common,unflagged in variants:
 ids=[r for r in statement_ids if F[r]['pitch_ok'] and F[r].get(feature) is not None and (not common or F[r]['terminal_rise_clean_st'] is not None) and (not unflagged or not M[r]['noisy_but_understandable'])]
 for name,low,high in [('falling',-np.inf,-2),('level',-2,2),('moderate_rise',2,6),('large_rise',6,np.inf)]:
  # Falling includes -2; level excludes both limits; rising includes 2.
  chosen=[r for r in ids if (F[r][feature]<=-2 if name=='falling' else -2<F[r][feature]<2 if name=='level' else low<=F[r][feature]<high)]
  for model,track in COL:bins.append({'variant':variant,'contour':name,'model':model,'track':track,'speakers':len({M[r]['speaker_id'] for r in chosen}),'items':len({M[r]['pair_id'] for r in chosen}),**metric(chosen,model,track)})
 groups=defaultdict(list)
 for rid in ids:groups[M[rid]['speaker_pair_id']].append(rid)
 for pairing in ['rising_vs_level','rising_vs_nonrising']:
  pairs=[]
  for pid,rs in groups.items():
   if len(rs)!=2:continue
   a,c=rs;xa,xc=F[a][feature],F[c][feature]
   if xa>=2 and xc<2 and (pairing.endswith('nonrising') or xc>-2):rise,other=a,c
   elif xc>=2 and xa<2 and (pairing.endswith('nonrising') or xa>-2):rise,other=c,a
   else:continue
   assert all(M[a][k]==M[c][k] for k in ['text','speaker_id','pair_id','interpretation_1','interpretation_2','label'])
   pairs.append({'pair':pid,'rise':rise,'other':other,'speaker':M[a]['speaker_id'],'item':M[a]['pair_id']})
  if not pairs:continue
  values=np.array([[score(m,t,p['rise'])-score(m,t,p['other']) for m,t in COL] for p in pairs]);ci=bstrap(pairs,values)
  for j,(model,track) in enumerate(COL):
   paired.append({'variant':variant,'pairing':pairing,'model':model,'track':track,'pairs':len(pairs),'speakers':len({p['speaker'] for p in pairs}),'items':len({p['item'] for p in pairs}),'rising_accuracy':float(np.mean([score(model,track,p['rise']) for p in pairs])),'other_accuracy':float(np.mean([score(model,track,p['other']) for p in pairs])),'rising_minus_other':float(values[:,j].mean()),'interval':[float(ci[0,j]),float(ci[1,j])]})
  if variant=='clean' and pairing=='rising_vs_nonrising':
   (O/'rising-statement-pair-units.json').write_text(json.dumps(pairs,indent=2)+'\n')

# Distribution of source items/speakers driving the main unpaired cohort.
clean=[r for r in statement_ids if F[r]['pitch_ok'] and F[r]['terminal_rise_clean_st'] is not None]
rise=[r for r in clean if F[r]['terminal_rise_clean_st']>=2]
def errors_by(ids,key):
 d=defaultdict(list)
 for rid in ids:d[M[rid][key]].append(rid)
 return sorted([{'group':g,'recordings':len(rs),'error_equivalent_recordings':sum(1-score('gpt-realtime-2.1','audio_only',r) for r in rs)} for g,rs in d.items()],key=lambda x:x['error_equivalent_recordings'],reverse=True)
leverage={'rising_statement_speakers':errors_by(rise,'speaker_id'),'rising_statement_items':errors_by(rise,'pair_id')}
(O/'rising-statements-results.json').write_text(json.dumps({'note':'Existing Perception statements only; same gold meaning. Pair comparisons hold speaker, exact text, options and human label fixed. Crossed speaker/item bootstrap intervals use 4000 resamples. No acoustic editing or new model calls.','bins':bins,'paired':paired,'leverage':leverage},indent=2)+'\n')
for r in bins:
 if r['model']=='gpt-realtime-2.1' and r['track']=='audio_only':print('BINS',r)
for r in paired:
 if r['variant'] in ['clean','clean_unflagged','cc_common','raw_common'] and r['track']=='audio_only':print('PAIR',r)
print('LEVERAGE',leverage)
