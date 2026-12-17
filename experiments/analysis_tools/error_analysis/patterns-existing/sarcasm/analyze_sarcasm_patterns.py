from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
MODELS = ['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
TRACKS = ['audio_only','audio_reference','text_only']
FEATURES = ['median_pitch_st','pitch_range_st','terminal_rise_clean_st','log_rate','pause_fraction','intensity_range_db','word_pitch_spread_st','word_duration_spread']


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def cluster_meat(scores, groups):
    codes, labels = pd.factorize(groups)
    sums = np.zeros((len(labels), scores.shape[1]))
    np.add.at(sums, codes, scores)
    return np.sum(sums*sums, axis=0), len(labels)


def fixed_effect_slopes(data, features, ys):
    n = len(data)
    dummies = pd.get_dummies(data[['speaker','exact_input','view']],drop_first=True,dtype=float)
    D=np.column_stack([np.ones(n),dummies.to_numpy()])
    Q,R,piv=qr(D,mode='economic',pivoting=True)
    rank=int(np.sum(np.abs(np.diag(R)) > max(D.shape)*np.finfo(float).eps*np.abs(R[0,0])))
    Q=Q[:,:rank]
    Y=data[ys].to_numpy(dtype=float)
    RY=Y-Q@(Q.T@Y)
    records=[]
    for feature in features:
        X=data[feature].to_numpy(dtype=float)
        X=(X-X.mean())/X.std()
        RX=X-Q@(Q.T@X)
        xx=float(RX@RX)
        if xx<1e-10 or n-rank-1<20:
            continue
        beta=(RX@RY)/xx
        residual=RY-RX[:,None]*beta
        scores=RX[:,None]*residual
        sm,ns=cluster_meat(scores,data['speaker'])
        im,ni=cluster_meat(scores,data['item'])
        jm,nj=cluster_meat(scores,list(zip(data['speaker'],data['item'])))
        scale=(n-1)/(n-rank-1)
        variance=(sm*ns/(ns-1)+im*ni/(ni-1)-jm*nj/(nj-1))*scale/(xx*xx)
        se=np.sqrt(np.maximum(variance,0))
        for j,y in enumerate(ys):
            raw=spearmanr(data[feature],data[y]).statistic if data[y].std()>1e-10 else None
            records.append({'outcome':y,'cue':feature,'n':n,'speakers':ns,'items':ni,'fixed_effect_rank':rank,'residual_df':n-rank-1,'raw_spearman':float(raw) if raw is not None and np.isfinite(raw) else None,'slope_per_sd':float(beta[j]),'ci_low':float(beta[j]-1.96*se[j]),'ci_high':float(beta[j]+1.96*se[j]),'two_way_variance_negative':bool(variance[j]<0),'cue_variance_remaining_after_controls':xx/n})
    return records


metadata={r['recording_id']:r for r in read(ROOT/'data/metadata.jsonl')}
acoustics={r['recording_id']:r for r in read(ROOT/'acoustic-discovery/acoustic_features.jsonl')}
semantics=json.loads((ROOT/'behavior/semantic_labels.json').read_text())
trials=read(ROOT/'data/trials.jsonl')
lookup=defaultdict(list)
for r in trials:
    if r['category']=='sarcasm':
        lookup[r['model'],r['track'],r['recording_id']].append(r)
rows=[]
for rid,m in metadata.items():
    if m['category']!='sarcasm':
        continue
    f=acoustics[rid]
    assert m['audio_sha256']==f['audio_sha256']
    group=hashlib.sha256(json.dumps([m['text'],m['interpretation_1'],m['interpretation_2']],ensure_ascii=False).encode()).hexdigest()
    row={'recording_id':rid,'view':m['view'],'gold':semantics[rid]['semantic_label'],'speaker':m['speaker_id'],'item':m['pair_id'],'exact_input':group,'text':m['text'],'noisy':m['noisy_but_understandable'],'median_pitch_st':12*math.log2(f['f0_median_hz_qc']) if f['f0_median_hz_qc'] is not None else None,'pitch_range_st':f['pitch_range_st'],'terminal_rise_clean_st':f['terminal_rise_clean_st'],'log_rate':math.log(f['words_per_active_second']),'pause_fraction':f['pause_fraction'],'intensity_range_db':f['intensity_range_db'],'word_pitch_spread_st':f['word_pitch_spread_st'],'word_duration_spread':f['word_duration_spread']}
    for model in MODELS:
        for track in TRACKS:
            rs=lookup[model,track,rid]
            assert len(rs)==2 and {r['order'] for r in rs}=={0,1}
            row[model+'/'+track]=sum(r['correct'] for r in rs)/2
            row[model+'/'+track+'/valid']=all(r['status']=='ok' for r in rs)
            row[model+'/'+track+'/stable']=len({r['prediction'] for r in rs})==1 and row[model+'/'+track+'/valid']
    rows.append(row)
df=pd.DataFrame(rows)
ys=[m+'/'+t for m in MODELS for t in TRACKS]
regressions=[]
summaries=[]
for gold in ['sarcastic','genuine']:
    for view in ['all','contrast','perception']:
        data=df[(df.gold==gold)&((df.view==view) if view!='all' else True)].copy()
        complete=data.dropna(subset=FEATURES)
        print('Regressions',gold,view,'n',len(complete),flush=True)
        results=fixed_effect_slopes(complete,FEATURES,ys)
        for r in results:r.update(gold=gold,view=view)
        regressions.extend(results)
        for feature in FEATURES:
            selected=data.dropna(subset=[feature])
            median=float(selected[feature].median())
            lo=selected[selected[feature]<=median]
            hi=selected[selected[feature]>median]
            if len(lo)<10 or len(hi)<10:continue
            for y in ys:
                summaries.append({'gold':gold,'view':view,'cue':feature,'outcome':y,'threshold':median,'low_n':len(lo),'high_n':len(hi),'low_accuracy':float(lo[y].mean()),'high_accuracy':float(hi[y].mean()),'high_minus_low':float(hi[y].mean()-lo[y].mean())})
(OUT/'cue-slopes.json').write_text(json.dumps({'method':'OLS per cue with exact transcript/options group, speaker and view fixed effects, split by semantic gold. Accuracy averages both orders; invalid remains incorrect. Approximate two-way speaker/item cluster sandwich intervals with fixed-effect degrees correction. Exploratory multiple analyses, not causal effects.','features':FEATURES,'regressions':regressions,'median_descriptives':summaries},indent=2)+'\n')
(OUT/'analysis-frame.jsonl').write_text('\n'.join(json.dumps(r,allow_nan=True) for r in rows)+'\n')
print('DONE',len(regressions),len(summaries),flush=True)
