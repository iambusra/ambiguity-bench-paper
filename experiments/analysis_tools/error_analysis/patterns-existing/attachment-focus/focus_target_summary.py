from pathlib import Path
from collections import defaultdict
import json,math
import numpy as np
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

HERE=Path(__file__).resolve().parent
models=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
units=json.loads((HERE/'focus-target-units.json').read_text())
grouped=defaultdict(list)
for r in units:
 if r['view']=='contrast':grouped[r['pair']].append(r)
paired=[]
for key,rows in grouped.items():
 if len(rows)!=2 or {r['gold'] for r in rows}!={0,1}:continue
 rows.sort(key=lambda r:r['gold'],reverse=True)
 if not all('target_duration_difference' in r['features'] for r in rows):continue
 a,b=rows
 paired.append({'pair':key,'item':a['item'],'speaker':a['speaker'],'strict':a['strict_alignment']and b['strict_alignment'],'duration_delta':a['features']['target_duration_difference']-b['features']['target_duration_difference'],'units':rows})

plain=[]
for strict in [False,True]:
 pairs=[p for p in paired if not strict or p['strict']]
 supported=[p for p in pairs if p['duration_delta']>0]
 for model in models:
  for track in ['audio_only','audio_reference']:
   key=model+'/'+track
   valid=[p for p in supported if all(r['outcomes'][key]['r1_rate'] is not None for r in p['units'])]
   stableconstant=[p for p in valid if len({r['outcomes'][key]['r1_rate'] for r in p['units']})==1 and all(r['outcomes'][key]['stable'] for r in p['units'])]
   discriminated=[p for p in valid if p['units'][0]['outcomes'][key]['r1_rate']>p['units'][1]['outcomes'][key]['r1_rate']]
   strictcorrect=[p for p in valid if all(r['outcomes'][key]['accuracy']==1 for r in p['units'])]
   plain.append({'strict_alignment':strict,'model':model,'track':track,'all_mapped_pairs':len(pairs),'duration_supports_human_shift':len(supported),'speakers':len({p['speaker'] for p in supported}),'items':len({p['item'] for p in supported}),'valid_pairs':len(valid),'same_stable_reading_both_recordings':len(stableconstant),'some_correct_direction_discrimination':len(discriminated),'both_recordings_both_orders_correct':len(strictcorrect)})

def scorevar(scores,groups):
 gs={g:i for i,g in enumerate(sorted(set(groups)))}
 s=np.zeros(len(gs))
 for i,g in enumerate(groups):s[gs[g]]+=scores[i]
 return (s*s).sum()*len(gs)/(len(gs)-1),len(gs)

matched=[]
for strict in [False,True]:
 for view in ['contrast','perception','both']:
  for feature in ['target_duration_difference','target_energy_difference_db','target_pitch_difference_st']:
   for model in models:
    for track in ['audio_only','audio_reference']:
     key=model+'/'+track
     rows=[r for r in units if (view=='both'or r['view']==view) and (not strict or r['strict_alignment']) and feature in r['features'] and r['outcomes'][key]['r1_rate'] is not None]
     if len(rows)<80:continue
     x=np.array([r['features'][feature] for r in rows]);x=(x-x.mean())/x.std()
     y=np.array([r['outcomes'][key]['r1_rate']-r['gold'] for r in rows])
     z=[np.ones(len(rows))]
     for grouping in [[r['item'] for r in rows],[r['speaker'] for r in rows]]:
      for label in sorted(set(grouping))[1:]:z.append(np.array([g==label for g in grouping],float))
     Z=np.array(z).T
     c,_,rank,_=np.linalg.lstsq(Z,np.column_stack([x,y]),rcond=1e-9)
     residual=np.column_stack([x,y])-Z@c
     xr,yr=residual[:,0],residual[:,1];xx=xr@xr
     beta=xr@yr/xx;e=yr-xr*beta;score=xr*e
     vs,ns=scorevar(score,[r['speaker'] for r in rows]);vi,ni=scorevar(score,[r['item'] for r in rows]);vint,_=scorevar(score,[(r['speaker'],r['item']) for r in rows])
     variance=(vs+vi-vint)/xx**2*(len(rows)-1)/(len(rows)-rank-1)
     if variance<=0:continue
     se=math.sqrt(variance);df=min(ns,ni)-1;critical=float(t.ppf(.975,df))
     matched.append({'strict_alignment':strict,'view':view,'feature':feature,'model':model,'track':track,'n':len(rows),'items':ni,'speakers':ns,'model_minus_human_slope':float(beta),'ci_low':float(beta-critical*se),'ci_high':float(beta+critical*se),'p':float(2*t.sf(abs(beta/se),df))})
q=multipletests([r['p'] for r in matched],method='fdr_bh')[1]
for r,v in zip(matched,q):r['q_all']=float(v)
(HERE/'focus-target-summary.json').write_text(json.dumps({'plain_paired_counts':plain,'direct_model_vs_reference':matched},indent=2)+'\n')
for r in plain:
 if r['track']=='audio_only':print('PAIRS',r,flush=True)
for r in matched:
 if r['view']=='contrast' and r['feature']=='target_duration_difference' and r['track']=='audio_only':print('MATCHED',r,flush=True)
