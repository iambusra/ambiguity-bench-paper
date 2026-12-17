import pathlib,json,collections,importlib.util,random,math
b=pathlib.Path('work/core-results-complete');gold=json.load(open('outputs/sarcasm-cluster/data/gold.json'));g={x['id']:x for x in gold if x['split']=='primary'}
spec=importlib.util.spec_from_file_location('ev','outputs/core-update/experiment.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
scores={};checks={};hashes=collections.defaultdict(set);problems=[]
for m in ['resonance1','resonance2','qwen','voxtral']:
 items=[];preds=collections.Counter();shapes=collections.Counter();protocols=set();revisions=set();mass=[];positions=collections.Counter();changes=0
 for rid,ref in g.items():
  if m.startswith('resonance'):
   r=json.load(open(b/m/(rid+'.json')));hashes[rid].add(r['audio_sha256']);body=r['raw'];prediction,value=ev.parse_oruk(m,body)
   if (prediction,value)!=(r['prediction'],r['sarcasm_score']):problems.append('Oruk parse mismatch')
   if r['http_status']!=200:problems.append('HTTP error')
   if m=='resonance2':revisions.add((body['model_revision'],body['calibration_revision']))
   preds[r['prediction']]+=1;items.append((ref,r))
  else:
   rows=[json.load(open(b/'v2'/m/f'{rid}-{i}.json')) for i in [0,1]]
   for i,r in enumerate(rows):
    hashes[rid].add(r['audio_sha256']);protocols.add(r['protocol']);revisions.add(r['checkpoint_revision']);mass.append(r['answer_token_mass']);positions[(i,r['raw_text'])]+=1;preds[(i,r['prediction'])]+=1
    shapes[tuple(r['audio_input_shapes'].keys())]+=1
    if not r['audio_input_shapes'].get('input_features') or any(v<=0 for v in r['audio_input_shapes']['input_features']):problems.append('Audio shape missing')
    if m=='qwen' and 'feature_attention_mask' not in r['audio_input_shapes']:problems.append('Qwen audio mask missing')
    if abs(sum(r['answer_probabilities'].values())-1)>1e-5:problems.append('Probability sum')
    if abs(r['answer_probabilities']['A' if i==0 else 'B']-r['sarcasm_score'])>1e-6:problems.append('Semantic mapping')
    if ev.parse_answer(r['raw_text'],['sarcastic','genuine'] if i==0 else ['genuine','sarcastic'])!=r['prediction']:problems.append('Answer parsing')
   changes+=rows[0]['prediction']!=rows[1]['prediction'];items.append((ref,{'sarcasm_score':sum(r['sarcasm_score'] for r in rows)/2}))
 scores[m]=items
 checks[m]={'coverage':len(items),'predictions':str(dict(preds)),'revisions':list(revisions),'protocols':list(protocols),'audio_input_keys':str(dict(shapes)),'order_changes':changes,'min_answer_mass':min(mass) if mass else None,'mean_answer_mass':sum(mass)/len(mass) if mass else None,'raw_answer_counts':str(dict(positions))}
 if m in ['qwen','voxtral']:
  checks[m]['metadata']=[json.load(open(p)) for p in (b/'v2'/m).glob('run-metadata-*.json')]
 print(m,checks[m])
summary=json.load(open(b/'summary-v2-core.json'));mismatch=[]
for m,items in scores.items():
 computed=ev.metrics(items);key=f'{m}/primary_all/'+('order-None' if m.startswith('resonance') else 'main_order_averaged_score')
 for k in ['auroc','ranking_wins','ranking_pairs','pair_ranking_accuracy_half_credit_ties','score_coverage']:
  if abs(computed[k]-summary[key][k])>1e-10:mismatch.append((m,k))
print('metric mismatches',mismatch,'hash mismatches',sum(len(x)!=1 for x in hashes.values()),'problems',problems)
# Paired bootstrap: identical sampled sentence or speaker groups for every model.
diffs={}
for grouping in ['sentence','speaker_group']:
 clusters=collections.defaultdict(list)
 for rid,ref in g.items():clusters[ref[grouping]].append(rid)
 keys=sorted(clusters);maps={m:{ref['id']:r['sarcasm_score'] for ref,r in items} for m,items in scores.items()}
 comparisons=[('resonance1','qwen'),('resonance1','voxtral'),('resonance1','resonance2')]
 values={(a,c,metric):[] for a,c in comparisons for metric in ['auroc','pair_rank']};rng=random.Random(20261015)
 for _ in range(3000):
  ids=[]
  for i,k in enumerate(rng.choices(keys,k=len(keys))):ids.extend((i,rid) for rid in clusters[k])
  metrics={}
  for m in maps:
   y=[g[rid]['label']=='sarcastic' for i,rid in ids];s=[maps[m][rid] for i,rid in ids];pairs=collections.defaultdict(dict)
   for i,rid in ids:pairs[(i,g[rid]['pair'])][g[rid]['label']]=maps[m][rid]
   vv=[p for p in pairs.values() if len(p)==2]
   metrics[m]={'auroc':ev.auc(y,s),'pair_rank':sum((p['sarcastic']>p['genuine'])+.5*(p['sarcastic']==p['genuine']) for p in vv)/len(vv)}
  for a,c,metric in values:values[(a,c,metric)].append(metrics[a][metric]-metrics[c][metric])
 for (a,c,metric),v in values.items():
  v.sort();diffs[f'{grouping}/{a}-minus-{c}/{metric}']=[v[int(.025*(len(v)-1))],v[int(.975*(len(v)-1))]]
print('PAIRED DIFFERENCE INTERVALS',json.dumps(diffs,indent=2))
l=json.load(open(b/'oruk-ledger-v2.json'));requests=l['requests'];usage={'requests':len(requests),'statuses':dict(collections.Counter(r['status'] for r in requests)),'reported_usd':sum(float(r['usage']['estimated_cost_usd']) for r in requests),'reserved_usd':sum(r['reserved_usd'] for r in requests)}
print('usage',usage)
for m in ['resonance1','resonance2']:
 old=pathlib.Path('work/cluster-pilot-results')/m;print('reused',m,sum(json.load(open(p))['request_id']==json.load(open(b/m/p.name))['request_id'] for p in old.glob('*.json')))
report={'checks':checks,'metric_mismatches':mismatch,'audio_hash_mismatches':sum(len(x)!=1 for x in hashes.values()),'problems':problems,'paired_bootstrap_difference_95pct':diffs,'usage':usage,'limitations':'Bootstrap separately clusters sentences or speakers; it does not fully model crossed dependencies. Saved tensor shapes establish processor output, not causal audio reliance.'}
pathlib.Path('outputs/core-audit.json').write_text(json.dumps(report,indent=2)+'\n')
