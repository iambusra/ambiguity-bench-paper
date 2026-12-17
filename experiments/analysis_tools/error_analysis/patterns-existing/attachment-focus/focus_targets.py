from pathlib import Path
from collections import defaultdict
import json,math,re
import numpy as np
from scipy.stats import t,spearmanr

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
MODELS=['qwen','voxtral','qwen2.5-omni','phi4','gpt-realtime-2.1']
TRACKS=['audio_only','audio_reference','text_only']

# Analyst coding from explicit contrast descriptions, without inspecting outcomes.
# Ambiguous cf004,013,024,047,063 omitted. Target spans are candidate focus loci,
# not independently validated stress annotations.
ANCHORS={
1:('he','yankee lines'),2:('doctor','people'),3:('killed','money'),
5:('ran away','violence'),6:('you','harvest festival'),7:('mormons','have to'),
8:('this','before'),9:('my experience','wi fi'),11:('transcript','themselves'),
12:('he','was'),14:('definitely','i'),15:('one','supermarket'),16:('little','chin'),
17:('law','state'),18:('guard house issue','village'),19:('her','immediately'),
20:('lot','that letter'),21:('country','we'),22:('delegates','minute'),23:('i','bullies'),
25:('cuffs','young lady'),26:('i',"doctor's"),27:('him','emotionally'),28:('green','casket'),
29:('better','underwear'),30:('other','island'),31:('my','you'),32:('baby','never'),
33:('two','hour later'),34:('homicide','we'),35:('room','this motherfucker'),
36:('dancing','probably'),37:('mission','good'),38:('eyes','child'),39:('one','elevators'),
40:('tickle lock','mouth'),41:('you','same'),42:('kind of','glad'),43:('lady','me'),
44:('someone','that room'),45:('human','bag'),46:('flaw','middle'),48:('you','stand'),
49:('not','crime'),50:('mom','book'),51:('noah','last minute'),52:('left','coffin'),
53:('nursery','me'),54:('heroic','my book'),55:('park','nice'),56:('casino','area'),
57:('great','everything'),58:('always','he'),59:('you','kaibab forest road'),
60:('legal','have'),61:('refill','xanax'),62:('water','chlorine'),64:('marked','wardrobe'),
65:('floor','laying'),66:('huddled','top room'),67:('killing','house'),68:('urgent','office'),
69:('fist','you'),70:('several','speech'),71:('press conference','yesterday morning')}

def tokens(s):return re.findall('[a-z0-9]+',s.lower().replace('\u2019',"'").replace("'",''))
def locate(words,phrase):
 target=tokens(phrase)
 source=[tokens(w['word']) for w in words]
 flat=[x for z in source for x in z]
 owners=[i for i,z in enumerate(source) for _ in z]
 matches=[list(dict.fromkeys(owners[j:j+len(target)])) for j in range(len(flat)-len(target)+1) if flat[j:j+len(target)]==target]
 return matches[0] if len(matches)==1 else None

meta={r['recording_id']:r for r in map(json.loads,(BASE/'data/metadata.jsonl').open())}
feat={r['recording_id']:r for r in map(json.loads,(BASE/'acoustic-discovery/acoustic_features.jsonl').open())}
profiles=json.loads((BASE/'acoustic-discovery/word_profiles.json').read_text())
trials={(r['model'],r['track'],r['recording_id'],r['order']):r for r in map(json.loads,(BASE/'data/trials.jsonl').open())}
units=[];skipped=defaultdict(int)
for rid,m in meta.items():
 if m['category']!='contrastive_focus':continue
 code=int(m['pair_id'].split('_')[-1])
 if code not in ANCHORS:skipped['no_unambiguous_target_coding']+=1;continue
 if rid not in profiles:skipped['no_accepted_alignment']+=1;continue
 words=profiles[rid]['words']
 locations=[locate(words,target) for target in ANCHORS[code]]
 if not all(locations):skipped['target_missing_or_repeated']+=1;continue
 row={'recording_id':rid,'item':m['pair_id'],'speaker':m['speaker_id'],'pair':m['speaker_pair_id'],'view':m['view'],'gold':int(m['label']=='r1'),'strict_alignment':feat[rid]['strict_alignment_ok'],'noisy':m['noisy_but_understandable'],'targets':ANCHORS[code],'features':{},'outcomes':{}}
 for metric,name in [('pitch','target_pitch_difference_st'),('rel_duration','target_duration_difference'),('rel_energy','target_energy_difference_db')]:
  vals=[[words[i][metric] for i in ix if words[i][metric] is not None and np.isfinite(words[i][metric])] for ix in locations]
  if all(vals):row['features'][name]=float(max(vals[0])-max(vals[1]))
 for model in MODELS:
  for track in TRACKS:
   rs=[trials[model,track,rid,o] for o in [0,1]]
   row['outcomes'][model+'/'+track]={'accuracy':sum(r['correct'] for r in rs)/2,'r1_rate':sum(r['prediction']=='r1' for r in rs)/2 if all(r['status']=='ok' for r in rs) else None,'stable':len({r['prediction'] for r in rs})==1 and all(r['status']=='ok' for r in rs)}
 units.append(row)

def gs(scores,groups):
 labels={g:i for i,g in enumerate(sorted(set(groups)))}
 v=np.zeros((len(labels),scores.shape[1]))
 for i,g in enumerate(groups):v[labels[g]]+=scores[i]
 return (v*v).sum(axis=0)*len(labels)/(len(labels)-1),len(labels)

results=[]
for view in ['contrast','perception','both']:
 for feature in ['target_pitch_difference_st','target_duration_difference','target_energy_difference_db']:
  for outcome in ['r1_rate','accuracy']:
   for strict in [False,True]:
    rows=[r for r in units if (view=='both' or r['view']==view) and feature in r['features'] and (not strict or r['strict_alignment'])]
    if len(rows)<80:continue
    for model in ['human']+MODELS:
     for track in (['reference_label'] if model=='human' else TRACKS):
      selected=[r for r in rows if model=='human' or r['outcomes'][model+'/'+track][outcome] is not None]
      if model=='human' and outcome=='accuracy':continue
      x=np.array([r['features'][feature] for r in selected]); x=(x-x.mean())/x.std()
      y=np.array([r['gold'] if model=='human' else r['outcomes'][model+'/'+track][outcome] for r in selected])
      if outcome=='accuracy':x=x*np.array([1 if r['gold']==1 else -1 for r in selected])
      z=[np.ones(len(selected))]
      for grouping in [[r['item'] for r in selected],[r['speaker'] for r in selected]]:
       for label in sorted(set(grouping))[1:]:z.append(np.array([g==label for g in grouping],float))
      if outcome=='accuracy':z.append(np.array([r['gold'] for r in selected],float))
      Z=np.array(z).T
      c,_,rank,_=np.linalg.lstsq(Z,np.column_stack([x,y]),rcond=1e-9)
      residual=np.column_stack([x,y])-Z@c
      xr,yr=residual[:,0],residual[:,1];xx=xr@xr
      if xx<1e-8:continue
      beta=(xr@yr)/xx;e=yr-xr*beta
      s=(xr*e)[:,None]
      vs,ns=gs(s,[r['speaker'] for r in selected]);vi,ni=gs(s,[r['item'] for r in selected]);vint,_=gs(s,[(r['speaker'],r['item']) for r in selected])
      variance=float((vs+vi-vint)[0]/xx**2*(len(selected)-1)/(len(selected)-rank-1))
      se=math.sqrt(max(0,variance));critical=float(t.ppf(.975,min(ns,ni)-1))
      results.append({'view':view,'feature':feature,'outcome':outcome,'strict_alignment':strict,'model':model,'track':track,'n':len(selected),'items':ni,'speakers':ns,'beta':float(beta),'low':float(beta-critical*se),'high':float(beta+critical*se),'p':float(2*t.sf(abs(beta/se),min(ns,ni)-1)) if se>1e-12 else 1.0,'residual_y_sd':float(yr.std())})

report={'method':'Analyst-coded candidate focus loci inferred from existing interpretation wording; no new listener labels. Targets without a unique exact aligned token span excluded. Features compare max pitch/relative duration/relative energy across two candidate target spans. Item and speaker fixed effects; two-way clustered uncertainty. R1-choice analysis tests alignment of choice with relative prominence; accuracy analysis signs cue difference by gold and controls label. Exploratory, target-coding is not an independently validated annotation.','targets':{f'cf_{k:03d}':v for k,v in ANCHORS.items()},'coverage':{'units':len(units),'items':len({r['item'] for r in units}),'skipped':dict(skipped)},'results':results}
(HERE/'focus-target-results.json').write_text(json.dumps(report,indent=2)+'\n')
(HERE/'focus-target-units.json').write_text(json.dumps(units,indent=2)+'\n')
print('Coverage',report['coverage'],flush=True)
for r in results:
 if r['view']=='both' and r['outcome']=='r1_rate' and not r['strict_alignment'] and (r['model']=='human' or (r['p']<.05 and r['residual_y_sd']>1e-8)):
  print(r,flush=True)
