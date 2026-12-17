from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from scipy.stats import spearmanr

BASE=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
metadata={r['recording_id']:r for r in map(json.loads,(BASE/'data/metadata.jsonl').open())}
features={r['recording_id']:r for r in map(json.loads,(BASE/'acoustic-discovery/acoustic_features.jsonl').open())}
semantic=json.loads((BASE/'behavior/semantic_labels.json').read_text())
trials={(r['model'],r['track'],r['recording_id'],r['order']):r for r in map(json.loads,(BASE/'data/trials.jsonl').open())}

def scores(model,track,rid):
    rows=[trials[model,track,rid,o] for o in [0,1]]
    return np.mean([r['correct'] for r in rows])

def dummy(values):
    levels=sorted(set(values))
    return np.array([[float(v==level) for level in levels[1:]] for v in values])

results=[];partial=[]
for view in ['contrast','perception']:
    for meaning in ['question','statement']:
        ids=[rid for rid,r in metadata.items() if r['view']==view and r['category']=='question_vs_statement' and semantic[rid]['semantic_label']==meaning and features[rid]['pitch_ok'] and features[rid]['terminal_rise_clean_st'] is not None]
        if not ids:continue
        x=np.array([features[rid]['terminal_rise_clean_st'] for rid in ids])
        bins=[('falling',x<=-2),('level', (x>-2)&(x<2)),('moderate_rise',(x>=2)&(x<6)),('large_rise',x>=6)]
        for name,mask in bins:
            selected=[rid for rid,take in zip(ids,mask) if take]
            if not selected:continue
            for model in MODELS:
                for track in ['audio_only','audio_reference']:
                    rows=[trials[model,track,rid,o] for rid in selected for o in [0,1]]
                    results.append({'view':view,'human_meaning':meaning,'contour':name,'model':model,'track':track,'recordings':len(selected),'speakers':len({metadata[r]['speaker_id'] for r in selected}),'items':len({metadata[r]['pair_id'] for r in selected}),'correct':sum(r['correct'] for r in rows),'order_trials':len(rows),'accuracy':float(np.mean([r['correct'] for r in rows])),'both_orders_correct':sum(all(trials[model,track,rid,o]['correct'] for o in [0,1]) for rid in selected)})
        if len(ids)<50:continue
        # One fixed design controls exact written inputs and speaker before
        # assessing existing acoustic associations within a human meaning.
        inputgroups=[json.dumps([metadata[r]['text'],metadata[r]['interpretation_1'],metadata[r]['interpretation_2']],ensure_ascii=False) for r in ids]
        speaker=[metadata[r]['speaker_id'] for r in ids]
        C=np.column_stack([np.ones(len(ids)),dummy(inputgroups),dummy(speaker)])
        raw=np.array([[features[r]['terminal_rise_clean_st'],np.log(features[r]['speech_span_sec']),np.log(features[r]['f0_median_hz_qc']),features[r]['intensity_range_db'],float(metadata[r]['noisy_but_understandable'])] for r in ids])
        mu=raw.mean(axis=0);sd=raw.std(axis=0);sd[sd==0]=1
        X=(raw-mu)/sd
        residual=lambda a:a-C@np.linalg.lstsq(C,a,rcond=None)[0]
        XR=residual(X)
        for track in ['audio_only','audio_reference']:
            Y=np.array([[scores(model,track,r) for model in MODELS] for r in ids])
            YR=residual(Y)
            beta=np.linalg.lstsq(XR,YR,rcond=None)[0]
            for j,model in enumerate(MODELS):
                for k,name in enumerate(['terminal_rise','log_speech_duration','log_pitch_level','intensity_range','noisy']):
                    partial.append({'view':view,'human_meaning':meaning,'model':model,'track':track,'feature':name,'recordings':len(ids),'rank_controls':int(np.linalg.matrix_rank(C)),'residual_df':int(len(ids)-np.linalg.matrix_rank(np.column_stack([C,X]))),'accuracy_change_per_feature_sd':float(beta[k,j]),'raw_spearman':float(spearmanr(raw[:,k],Y[:,j]).statistic) if np.ptp(raw[:,k])>0 and np.ptp(Y[:,j])>0 else None,'interpretation':'Exploratory partial linear association; not a causal estimate or confirmatory test.'})
(OUT/'results.json').write_text(json.dumps({'contour_bins':results,'partial_associations':partial},indent=2)+'\n')
for r in results:
    if r['view']=='contrast' and r['human_meaning']=='question' and r['track']=='audio_only':
        print(r['contour'],r['model'],r['recordings'],round(r['accuracy']*100,1),flush=True)
print('PARTIAL ASSOCIATIONS Contrast questions',flush=True)
for r in partial:
    if r['view']=='contrast' and r['human_meaning']=='question' and r['track']=='audio_only' and r['feature'] in ['terminal_rise','log_speech_duration']:
        print(r['model'],r['feature'],round(r['accuracy_change_per_feature_sd']*100,2),'df',r['residual_df'],flush=True)
