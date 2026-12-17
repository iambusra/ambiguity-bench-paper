from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE))
from analyze_cues import bootstrap_difference
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
OUT=Path(__file__).resolve().parent
metadata={r['recording_id']:r for r in map(json.loads,(BASE/'data/metadata.jsonl').open())}
features={r['recording_id']:r for r in map(json.loads,(BASE/'acoustic-discovery/acoustic_features.jsonl').open())}
sem=json.loads((BASE/'behavior/semantic_labels.json').read_text())
trials={(r['model'],r['track'],r['recording_id'],r['order']):r for r in map(json.loads,(BASE/'data/trials.jsonl').open())}
def score(model,track,rid):return sum(trials[model,track,rid,o]['correct'] for o in [0,1])/2

# Descriptive contour contrast within human-labeled questions, same clips for
# every model; cluster resampling retains repeated speakers and sentences.
ids=[rid for rid,r in metadata.items() if r['view']=='contrast' and r['category']=='question_vs_statement' and sem[rid]['semantic_label']=='question' and features[rid]['pitch_ok'] and features[rid]['terminal_rise_clean_st'] is not None and features[rid]['terminal_rise_clean_st']>-2]
high=np.array([features[r]['terminal_rise_clean_st']>=2 for r in ids])
units=[{'speaker':metadata[r]['speaker_id'],'item':metadata[r]['pair_id']} for r in ids]
columns=[(model,track) for model in MODELS for track in ['audio_only','audio_reference']]
Y=np.array([[score(m,t,r) for m,t in columns] for r in ids])
lo,hi,draws=bootstrap_difference(units,high,Y,replicates=4000)
contour=[]
for j,(model,track) in enumerate(columns):
 contour.append({'model':model,'track':track,'rising_n':int(high.sum()),'level_n':int((~high).sum()),'rising_accuracy':float(Y[high,j].mean()),'level_accuracy':float(Y[~high,j].mean()),'rise_minus_level':float(Y[high,j].mean()-Y[~high,j].mean()),'interval':[float(lo[j]),float(hi[j])]})

# Within-speaker, within-sentence, same human meaning. A paired observational
# comparison uses the two naturally recorded takes, without changing any audio.
groups=defaultdict(list)
for rid,r in metadata.items():
 if r['view']=='perception' and r['category']=='question_vs_statement':groups[r['speaker_pair_id']].append(rid)
pairs=[]
for pid,rs in groups.items():
 if len(rs)!=2 or any(sem[r]['semantic_label']!='statement' for r in rs):continue
 a,b=rs
 if metadata[a]['text']!=metadata[b]['text'] or any(metadata[a][k]!=metadata[b][k] for k in ['interpretation_1','interpretation_2','speaker_id','pair_id']):continue
 ra,rb=features[a]['words_per_active_second'],features[b]['words_per_active_second']
 if abs(ra-rb)<1e-9:continue
 slow,fast=(a,b) if ra<rb else (b,a)
 pairs.append({'pair':pid,'speaker':metadata[a]['speaker_id'],'item':metadata[a]['pair_id'],'slow':slow,'fast':fast,'rate_difference':abs(ra-rb),'both_unflagged':not(metadata[a]['noisy_but_understandable'] or metadata[b]['noisy_but_understandable'])})

def paired_bootstrap(ps):
 ss=sorted({p['speaker'] for p in ps});ii=sorted({p['item'] for p in ps})
 sidx=np.array([ss.index(p['speaker']) for p in ps]);iidx=np.array([ii.index(p['item']) for p in ps])
 rng=np.random.default_rng(20261201)
 sw=rng.multinomial(len(ss),np.full(len(ss),1/len(ss)),size=4000)
 iw=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),size=4000)
 W=sw[:,sidx]*iw[:,iidx];valid=W.sum(axis=1)>0;W=W[valid]
 values=np.array([[score(m,t,p['fast'])-score(m,t,p['slow']) for m,t in columns] for p in ps])
 ds=W@values/W.sum(axis=1)[:,None]
 lower,upper=np.quantile(ds,[.025,.975],axis=0)
 return [{'model':m,'track':t,'pairs':len(ps),'speakers':len(ss),'items':len(ii),'fast_accuracy':float(np.mean([score(m,t,p['fast']) for p in ps])),'slow_accuracy':float(np.mean([score(m,t,p['slow']) for p in ps])),'fast_minus_slow':float(values[:,j].mean()),'interval':[float(lower[j]),float(upper[j])]} for j,(m,t) in enumerate(columns)]

paired=paired_bootstrap(pairs)
unflagged=paired_bootstrap([p for p in pairs if p['both_unflagged']])
data={'question_contour':contour,'same_statement_pairs':paired,'same_statement_pairs_unflagged':unflagged,'pair_units':pairs,'note':'Exploratory observational error patterns in existing clips; no edited audio, new humans, or model calls. Intervals resample repeated speakers and sentence items.'}
(OUT/'matched-patterns.json').write_text(json.dumps(data,indent=2)+'\n')
print('Question contour contrasts')
for r in contour:
 if r['track']=='audio_only':print(r['model'],r['level_n'],r['rising_n'],round(100*r['level_accuracy'],1),round(100*r['rising_accuracy'],1),[round(100*x,1) for x in r['interval']])
print('Same-word, same-speaker, both-statement pairs')
for r in paired:
 print(r['model'],r['track'],r['pairs'],round(100*r['slow_accuracy'],1),round(100*r['fast_accuracy'],1),[round(100*x,1) for x in r['interval']])
