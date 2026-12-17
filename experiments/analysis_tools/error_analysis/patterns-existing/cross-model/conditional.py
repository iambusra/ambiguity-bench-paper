from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
M={r['recording_id']:r for r in map(json.loads,(ROOT/'data/metadata.jsonl').open())}
F={r['recording_id']:r for r in map(json.loads,(ROOT/'acoustic-discovery/acoustic_features.jsonl').open())}
T={(r['model'],r['track'],r['recording_id'],r['order']):r for r in map(json.loads,(ROOT/'data/trials.jsonl').open())}
FEATURES=['speech_span_sec','words_per_active_second','pitch_range_st','terminal_rise_clean_st','pause_fraction','max_pause_sec','intensity_range_db','word_duration_spread','word_pitch_spread_st','character_error_rate','noisy_but_understandable']
rng=np.random.default_rng(73471)

def encode(values):
    levels=sorted(set(values)); d={s:i for i,s in enumerate(levels)}
    return np.array([d[s] for s in values]),len(levels)

def residualize(values,groups):
    r=values.copy()
    for _ in range(1000):
        before=r.copy()
        for gi,k in groups:
            counts=np.bincount(gi,minlength=k)
            for j in range(r.shape[1]):
                means=np.bincount(gi,weights=r[:,j],minlength=k)/counts
                r[:,j]-=means[gi]
        if np.max(abs(r-before))<1e-9: break
    return r

reports=[]
for view in ['contrast','perception']:
 for category in ['all','question_vs_statement','contrastive_focus','sarcasm','syntactic_attachment']:
  for feature in FEATURES:
   ids=sorted(rid for rid,row in M.items() if row['view']==view and (category=='all' or row['category']==category) and F[rid].get(feature) is not None and np.isfinite(F[rid][feature]))
   if len(ids)<50:continue
   x=np.array([float(F[rid][feature]) for rid in ids]);sd=x.std()
   if sd==0:continue
   x=(x-x.mean())/sd
   groups,ng=encode([(M[r]['text'],M[r]['interpretation_1'],M[r]['interpretation_2'],M[r]['label']) for r in ids])
   sp,ns=encode([M[r]['speaker_id'] for r in ids]);it,ni=encode([M[r]['pair_id'] for r in ids])
   values=[]
   for track in ['audio_only','audio_reference']:
    for model in MODELS:
     values.append([sum(T[model,track,r,o]['correct'] for o in [0,1])/2 for r in ids])
   y=np.array(values).T
   residual=residualize(np.column_stack([x,y]),[(groups,ng),(sp,ns)])
   xr,yr=residual[:,0],residual[:,1:]
   support=int((abs(xr)>1e-6).sum())
   if support<20 or np.dot(xr,xr)<1e-7:continue
   denom=np.dot(xr,xr)
   beta=xr@yr/denom
   sw=rng.multinomial(ns,np.full(ns,1/ns),size=1000)
   iw=rng.multinomial(ni,np.full(ni,1/ni),size=1000)
   w=sw[:,sp]*iw[:,it]
   ds=w@(xr*xr);good=ds>1e-7
   draws=(w[good]@(xr[:,None]*yr))/ds[good,None]
   ci=np.quantile(draws,[.025,.975],axis=0)
   for j in range(10):
    track=['audio_only','audio_reference'][j//5]; model=MODELS[j%5]
    own=beta[j];other=np.mean(np.delete(beta[(j//5)*5:(j//5+1)*5],j%5))
    draw_own=draws[:,j];draw_others=np.delete(draws[:,(j//5)*5:(j//5+1)*5],j%5,axis=1).mean(axis=1)
    diffci=np.quantile(draw_own-draw_others,[.025,.975])
    reports.append({'view':view,'category':category,'feature':feature,'model':model,'track':track,'recordings':len(ids),'residual_x_support':support,'speakers':ns,'items':ni,'coefficient_per_feature_sd':float(own),'bootstrap_low':float(ci[0,j]),'bootstrap_high':float(ci[1,j]),'coefficient_minus_other_models':float(own-other),'relative_low':float(diffci[0]),'relative_high':float(diffci[1])})
  print('Completed',view,category,flush=True)
(OUT/'conditional-results.json').write_text(json.dumps({'note':'Exploratory simultaneous fixed-effect residualization of exact transcript/options/gold and speaker. Coefficients are accuracy difference per original feature SD. Bootstrap resamples crossed speaker/item weights on residuals, holding nuisance estimates fixed, so these are descriptive bootstrap sensitivities not full re-fit inferential intervals. Many comparisons.','estimates':reports},indent=2)+'\n')
for r in sorted([r for r in reports if r['track']=='audio_only' and r['bootstrap_low']*r['bootstrap_high']>0],key=lambda r:abs(r['coefficient_per_feature_sd']),reverse=True)[:30]:print(r)
print('CROSS MODEL DIFFERENCES')
for r in sorted([r for r in reports if r['track']=='audio_only' and r['relative_low']*r['relative_high']>0],key=lambda r:abs(r['coefficient_minus_other_models']),reverse=True)[:25]:print(r)
