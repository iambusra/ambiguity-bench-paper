from pathlib import Path
p=Path('outputs/core-update/experiment.py');s=p.read_text()
a=s.index('def score(args):');b=s.index('def main():')
s=s[:a]+'''def auc(labels,scores):
 # Mann-Whitney AUROC, average ranks for ties; no heavy imports.
 positives=sum(labels);negatives=len(labels)-positives
 if not positives or not negatives:return None
 ordered=sorted(zip(scores,labels));rank_sum=0.;i=0
 while i<len(ordered):
  j=i+1
  while j<len(ordered) and ordered[j][0]==ordered[i][0]:j+=1
  rank_sum+=sum(y for _,y in ordered[i:j])*((i+1+j)/2);i=j
 return (rank_sum-positives*(positives+1)/2)/(positives*negatives)
def metrics(items):
 pairs={};scored=[];correct=0;valid=0
 for g,r in items:
  pred=r.get('prediction');ok=pred==g['label'];correct+=ok;valid+=pred in ['genuine','sarcastic']
  pairs.setdefault(g['pair'],[]).append((g,r,ok))
  value=r.get('sarcasm_score')
  if value is not None and math.isfinite(value):scored.append((g,value))
 comparable=[]
 for values in pairs.values():
  ss={g['label']:r.get('sarcasm_score') for g,r,_ in values}
  if len(values)==2 and all(ss.get(k) is not None for k in ['sarcastic','genuine']):comparable.append(ss)
 wins=sum(v['sarcastic']>v['genuine'] for v in comparable);ties=sum(v['sarcastic']==v['genuine'] for v in comparable)
 return {'expected_recordings':len(items),'valid_predictions':valid,'accuracy_invalid_as_wrong':correct/len(items),'both_correct_pair_accuracy':sum(len(v)==2 and all(x[2] for x in v) for v in pairs.values())/len(pairs),'score_coverage':len(scored),'auroc':auc([g['label']=='sarcastic' for g,v in scored],[v for g,v in scored]),'ranking_pairs':len(comparable),'ranking_wins':wins,'ranking_ties':ties,'pair_ranking_accuracy_half_credit_ties':(wins+.5*ties)/len(comparable) if comparable else None}
def score(args):
 gold=read(ROOT/'data/gold.json');ids={r['id'] for r in selected(args.scope)};gold=[g for g in gold if g['id'] in ids]
 pilot=set(read(ROOT/'data/pilot.json'));summary={'protocol':PROTOCOL,'scope':args.scope,'note':'Main local-model score averages the two order-specific normalized A/B sarcasm probabilities. Provider scores and normalized A/B probabilities are not calibrated probabilities. No fitted thresholds.'}
 groups={'primary_all':[g for g in gold if g['split']=='primary'],'primary_uninspected':[g for g in gold if g['split']=='primary' and g['id'] not in pilot],'secondary':[g for g in gold if g['split']=='secondary']}
 for name,group in groups.items():
  if not group:continue
  for model in ['resonance1','resonance2','qwen','voxtral']:
   orders=[None] if model.startswith('resonance') else [0,1];perorder={}
   for order in orders:
    items=[]
    for g in group:
     suffix='' if order is None else f'-{order}';directory=ROOT/'results'/model if order is None else ROOT/'results/v2'/model
     path=directory/f"{g['id']}{suffix}.json";r=read(path) if path.exists() else {}
     if r and order is not None and r.get('protocol')!=PROTOCOL:raise RuntimeError('Wrong scoring protocol')
     items.append((g,r))
    perorder[order]=items
    summary[f'{model}/{name}/order-{order}']=metrics(items)
   if not model.startswith('resonance'):
    combined=[];consistent=0;valid_both=0;masses=[]
    for (g,r0),(_,r1) in zip(perorder[0],perorder[1]):
     values=[r.get('sarcasm_score') for r in [r0,r1]]
     avg=sum(values)/2 if all(v is not None for v in values) else None
     combined.append((g,{'sarcasm_score':avg}))
     preds=[r.get('prediction') for r in [r0,r1]]
     if all(p in ['genuine','sarcastic'] for p in preds):valid_both+=1;consistent+=preds[0]==preds[1]
     masses.extend(r['answer_token_mass'] for r in [r0,r1] if 'answer_token_mass' in r)
    main=metrics(combined)
    # No generated prediction is defined for a mean continuous score.
    for k in ['valid_predictions','accuracy_invalid_as_wrong','both_correct_pair_accuracy']:main.pop(k)
    main.update(valid_both_orders=valid_both,semantic_order_consistency=consistent/valid_both if valid_both else None,minimum_AB_token_mass=min(masses) if masses else None,mean_AB_token_mass=sum(masses)/len(masses) if masses else None)
    summary[f'{model}/{name}/main_order_averaged_score']=main
   else:combined=perorder[None]
   # Sentence-cluster bootstrap for score metrics. Keeps pairs together.
   complete=[(g,r) for g,r in combined if r.get('sarcasm_score') is not None]
   if len(complete)==len(group):
    import random
    bysentence={}
    for g,r in complete:bysentence.setdefault(g['sentence'],[]).append((g,r))
    keys=sorted(bysentence);rng=random.Random(20261015);samples={'auroc':[],'pair_ranking_accuracy_half_credit_ties':[]}
    for _ in range(1000):
     sampled=[]
     for j,key in enumerate(rng.choices(keys,k=len(keys))):
      sampled.extend((dict(g,pair=f"{j}:{g['pair']}"),r) for g,r in bysentence[key])
     mm=metrics(sampled)
     for key in samples:
      if mm[key] is not None:samples[key].append(mm[key])
    summary[f'{model}/{name}/sentence_bootstrap_95pct']={key:[sorted(v)[int(.025*(len(v)-1))],sorted(v)[int(.975*(len(v)-1))]] for key,v in samples.items() if v}
 summary['uncertainty_note']='1000 sentence-cluster bootstrap samples. Repeated speakers across sentences remain a dependence limitation. Primary_uninspected excludes four inspected pilot pairs, not necessarily their sentences or speakers.'
 save(ROOT/'results'/f'summary-v2-{args.scope}.json',summary);print(json.dumps(summary,indent=2))
''' + s[b:]
# Budget migration preserves original ledger; unknown/pending charges never released.
s=s.replace("ledgerpath=ROOT/'results/oruk-ledger.json'\n  ledger=read(ledgerpath) if ledgerpath.exists() else {'cap_usd':50.0,'requests':[]}", """ledgerpath=ROOT/'results/oruk-ledger-v2.json'
  if not ledgerpath.exists():
   oldpath=ROOT/'results/oruk-ledger.json'
   ledger=read(oldpath) if oldpath.exists() else {'cap_usd':50.0,'requests':[]}
   for entry in ledger['requests']:
    if entry['status']!='completed':continue
    path=ROOT/'results'/entry['model']/f"{entry['id']}.json"
    if not path.exists():raise RuntimeError('Legacy ledger missing response; stop')
    response=read(path)
    if response.get('http_status')!=200 or response.get('request_id')!=entry['request_id']:raise RuntimeError('Legacy response mismatch')
    usage=response['raw']['usage'];seconds=float(usage['billable_seconds']);cost=float(usage['estimated_cost_usd'])
    if not math.isfinite(cost) or cost<0:raise RuntimeError('Invalid usage')
    entry['legacy_reserved_usd']=entry['reserved_usd']
    entry['reserved_usd']=max(reservation(seconds),cost)
   ledger['budget_protocol']='v2: $0.10/min plus $0.01/request, or higher reported cost; legacy successful responses reconciled, unknown reservations retained'
   save(ledgerpath,ledger)
  ledger=read(ledgerpath)""")
s=s.replace("save(ROOT/'results'/f'pricing-{args.model}.json',pricing.json())", """price=pricing.json()
  published=[float(x['usd_per_audio_minute']) for x in price.get('rates',[]) if x.get('model')=='oruk-resonance' and x.get('task') in ['style','affect']]
  published.extend(float(x['overage_usd_per_audio_minute']) for x in price.get('subscription_plans',[]))
  if not published or any(not math.isfinite(v) or v<0 or v>.1 for v in published):raise RuntimeError('Unrecognized or higher pricing; stop before inference')
  save(ROOT/'results'/f'pricing-v2-{args.model}.json',price)""")
s=s.replace("if out.exists():continue\n   duration", """if out.exists():
    cached=read(out)
    if cached.get('http_status')!=200 or cached.get('audio_sha256')!=meta[r['id']]['prepared_sha256']:raise RuntimeError('Cached Oruk response mismatch or error; stop')
    pred,score=parse_oruk(args.model,cached['raw'])
    cached.update(prediction=pred,sarcasm_score=score);save(out,cached)
    print(args.model,'reused saved response',flush=True)
    continue
   duration""")
s=s.replace("# Conservative reservation: at least $1 per attempt, or $1/audio minute.","# Reserve above published reference/standard overage rates; includes rounding buffer.")
p.write_text(s)
