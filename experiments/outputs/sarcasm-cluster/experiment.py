#!/usr/bin/env python3
"""Private sarcasm evaluation. Inference reads inputs, never gold.json."""
import argparse, contextlib, hashlib, json, os, pathlib, re, time, uuid
ROOT=pathlib.Path(__file__).resolve().parent
MODELS={'qwen':'Qwen/Qwen2-Audio-7B-Instruct','voxtral':'mistralai/Voxtral-Mini-3B-2507'}
def read(p): return json.loads(pathlib.Path(p).read_text())
def save(p,obj):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)
def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def selected(scope):
 rows=read(ROOT/'data/inputs.json')
 if scope=='pilot': ids=set(read(ROOT/'data/pilot.json'));rows=[r for r in rows if r['id'] in ids]
 return rows
def audio_path(r):return ROOT/'audio'/f"{r['id']}.wav"
def prepare(args):
 from huggingface_hub import hf_hub_download, HfApi
 import soundfile as sf
 import numpy as np
 from scipy.signal import resample_poly
 from math import gcd
 provenance=read(ROOT/'data/provenance.json'); audio=[]
 manifest_path=hf_hub_download(provenance['dataset'],provenance['manifest_path'],repo_type='dataset',revision=provenance['manifest_revision'])
 if digest(manifest_path)!=provenance['manifest_sha256']:raise RuntimeError('Remote pinned manifest hash mismatch')
 manifest=read(manifest_path)
 if manifest['data_revision']!=provenance['audio_revision']:raise RuntimeError('Audio revision mismatch')
 remote={hashlib.sha256(x['id'].encode()).hexdigest()[:20]:x for x in manifest['recordings']}
 for r in selected(args.scope):
  target=audio_path(r)
  if target.exists():
   print('Already prepared',r['id']);continue
  source=remote[r['id']]
  if source['audio_sha256']!=r['sha256']:raise RuntimeError('Manifest recording hash mismatch')
  p=hf_hub_download(provenance['dataset'],source['hf_path'],repo_type='dataset',revision=provenance['audio_revision'])
  if digest(p)!=r['sha256']:raise RuntimeError('Source audio hash mismatch')
  wave,sr=sf.read(p,dtype='float32',always_2d=True);wave=wave.mean(axis=1)
  if not np.isfinite(wave).all():raise RuntimeError('Nonfinite audio')
  if sr!=16000:
   g=gcd(sr,16000);wave=resample_poly(wave,16000//g,sr//g)
  duration=len(wave)/16000
  if not .1<=duration<=120:raise RuntimeError('Audio duration outside common API limits')
  target.parent.mkdir(exist_ok=True);sf.write(target,wave,16000,subtype='PCM_16')
  audio.append({'id':r['id'],'source_sha256':r['sha256'],'prepared_sha256':digest(target),'seconds':duration,'source_rate':sr})
 previous=read(ROOT/'data/audio-metadata.json') if (ROOT/'data/audio-metadata.json').exists() else []
 merged={r['id']:r for r in previous+audio};save(ROOT/'data/audio-metadata.json',list(merged.values()))
 # Resolve immutable checkpoints once, then reuse on all subsequent jobs.
 lock=ROOT/'data/model-lock.json'
 if not lock.exists():
  save(lock,{name:{'repo':repo,'revision':HfApi().model_info(repo).sha} for name,repo in MODELS.items()})
 print('Selected audio minutes:',sum(merged[r['id']]['seconds'] for r in selected(args.scope))/60)
 print('Both Oruk models, estimated billable minutes:',2*sum(max(merged[r['id']]['seconds'],1) for r in selected(args.scope))/60)
 if args.download_models:
  from huggingface_hub import snapshot_download
  for spec in read(lock).values():snapshot_download(spec['repo'],revision=spec['revision'])
 print('Prepared audio and checkpoint revisions. No inference performed.')
def validate_audio(rows):
 meta={r['id']:r for r in read(ROOT/'data/audio-metadata.json')}
 for r in rows:
  p=audio_path(r)
  if r['id'] not in meta or not p.exists() or digest(p)!=meta[r['id']]['prepared_sha256']:
   raise RuntimeError('Missing or changed prepared audio; run prepare first')
 return meta
def labels(items):
 if not isinstance(items,list):raise ValueError('Expected label array')
 return {x if isinstance(x,str) else x['label'] for x in items}
def parse_oruk(model,body):
 if body.get('abstained'):return None,None
 if model=='resonance2':
  chosen=labels(body['labels']);score=float(body['scores']['sarcastic'])
 else:
  chosen=labels(body['styles'])
  segments=body['segments']
  if not segments:raise ValueError('No segment scores returned')
  score=max(float(x['scores']['sarcastic']) for x in segments)
 if not 0<=score<=1:raise ValueError('Invalid sarcasm score')
 return ('sarcastic' if 'sarcastic' in chosen else 'genuine'),score
def parse_answer(text,order):
 match=re.fullmatch(r'\s*([AB])[.!]?\s*',text)
 return order[ord(match[1])-ord('A')] if match else None
@contextlib.contextmanager
def lock_file(path):
 import fcntl
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  try:yield
  finally:fcntl.flock(f,fcntl.LOCK_UN)
def reservation(seconds):
 if not 0 < seconds <= 120:raise ValueError('Invalid duration')
 return max(1.0,max(seconds,1)/60)
def oruk(args):
 import requests
 rows=selected(args.scope);meta=validate_audio(rows)
 base='https://speech-api.oruk.ai';key=os.environ['ORUK_API_KEY']
 session=requests.Session();session.headers['Authorization']='Bearer '+key
 # Lock the entire runner so both model jobs share one budget safely.
 with lock_file(ROOT/'results/oruk.lock'):
  ledgerpath=ROOT/'results/oruk-ledger.json'
  ledger=read(ledgerpath) if ledgerpath.exists() else {'cap_usd':50.0,'requests':[]}
  if ledger['cap_usd']!=50.0:raise RuntimeError('Unexpected pilot budget')
  if any(x['status']=='pending' for x in ledger['requests']):
   raise RuntimeError('Uncertain prior request. Reconcile with Oruk account before rerunning; no automatic retry.')
  if args.model=='resonance2':
   access=session.get(base+'/v1/models/oruk-resonance-2/access',timeout=30);access.raise_for_status()
   if not access.json().get('approved'):raise RuntimeError('Resonance 2 not approved; no access request was submitted')
  pricing=session.get(base+'/v1/pricing',timeout=30);pricing.raise_for_status()
  save(ROOT/'results'/f'pricing-{args.model}.json',pricing.json())
  for r in rows:
   out=ROOT/'results'/args.model/f"{r['id']}.json"
   if out.exists():continue
   duration=meta[r['id']]['seconds']
   # Conservative reservation: at least $1 per attempt, or $1/audio minute.
   reserve=reservation(duration)
   spent=sum(x['reserved_usd'] for x in ledger['requests'])
   if spent+reserve>50:raise RuntimeError('Shared $50 conservative reservation cap reached')
   request_id=str(uuid.uuid4());entry={'id':r['id'],'model':args.model,'request_id':request_id,'reserved_usd':reserve,'status':'pending'}
   ledger['requests'].append(entry);save(ledgerpath,ledger)
   api_model='oruk-resonance' if args.model=='resonance1' else 'oruk-resonance-2'
   endpoint='/v1/audio/styles' if args.model=='resonance1' else '/v1/audio/resonance-2?regime=f1'
   fields={'model':api_model}
   if args.model=='resonance1':fields['include_logits']='true'
   try:
    with audio_path(r).open('rb') as f:
     response=session.post(base+endpoint,headers={'X-Request-ID':request_id},data=fields,files={'file':('clip.wav',f,'audio/wav')},timeout=(30,180))
   except requests.RequestException:
    raise RuntimeError('Request outcome uncertain. Reservation retained; no automatic retry.') from None
   # Save the complete response before parsing, so schema errors never trigger repeats.
   try:body=response.json()
   except ValueError:body={'unparsed_response':response.text[:20000]}
   save(out,{'id':r['id'],'model':args.model,'request_id':request_id,'http_status':response.status_code,'raw':body,'timestamp':time.time(),'audio_sha256':meta[r['id']]['prepared_sha256']})
   entry['status']='completed' if response.ok else 'http_error';entry['usage']=body.get('usage');save(ledgerpath,ledger)
   if not response.ok:raise RuntimeError(f'HTTP {response.status_code}; response saved. No automatic retry.')
   pred,score=parse_oruk(args.model,body)
   item=read(out);item.update(prediction=pred,sarcasm_score=score);save(out,item)
   usage=body.get('usage',{});cost=usage.get('estimated_cost_usd')
   if cost is not None and float(cost)>reserve:raise RuntimeError('Reported cost exceeds reservation. Stop and reconcile billing.')
   print(args.model, 'completed', sum(x['status']=='completed' for x in ledger['requests']))
def local(args):
 import torch, soundfile as sf
 from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration, VoxtralForConditionalGeneration
 rows=selected(args.scope);meta=validate_audio(rows)
 spec=read(ROOT/'data/model-lock.json')[args.model]
 torch.manual_seed(20261015)
 processor=AutoProcessor.from_pretrained(spec['repo'],revision=spec['revision'])
 cls=Qwen2AudioForConditionalGeneration if args.model=='qwen' else VoxtralForConditionalGeneration
 model=cls.from_pretrained(spec['repo'],revision=spec['revision'],torch_dtype=torch.bfloat16,device_map='auto',attn_implementation='eager').eval()
 save(ROOT/'results'/args.model/'run-metadata.json',{'model':spec,'torch':torch.__version__,'transformers':__import__('transformers').__version__,'generation':{'do_sample':False,'max_new_tokens':8},'scope':args.scope})
 with lock_file(ROOT/'results'/f'{args.model}.lock'):
  for r in rows:
   for order_index,order in enumerate([['sarcastic','genuine'],['genuine','sarcastic']]):
    out=ROOT/'results'/args.model/f"{r['id']}-{order_index}.json"
    if out.exists():continue
    prompt=f"Classify the speaker's delivery in this recording. Choose the best answer.\nA. {order[0].capitalize()}\nB. {order[1].capitalize()}\nRespond with only A or B."
    path=str(audio_path(r))
    if args.model=='qwen':
     conversation=[{'role':'user','content':[{'type':'audio','audio_url':path},{'type':'text','text':prompt}]}]
     text=processor.apply_chat_template(conversation,add_generation_prompt=True,tokenize=False)
     wave,sr=sf.read(path,dtype='float32'); assert sr==processor.feature_extractor.sampling_rate
     inputs=processor(text=text,audios=[wave],return_tensors='pt',padding=True).to(model.device)
    else:
     conversation=[{'role':'user','content':[{'type':'audio','path':path},{'type':'text','text':prompt}]}]
     inputs=processor.apply_chat_template(conversation).to(model.device,dtype=torch.bfloat16)
    with torch.inference_mode():generated=model.generate(**inputs,max_new_tokens=8,do_sample=False)
    text=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
    save(out,{'id':r['id'],'model':args.model,'order':order_index,'raw_text':text,'prediction':parse_answer(text,order),'checkpoint_revision':spec['revision'],'audio_sha256':meta[r['id']]['prepared_sha256']})
   print(args.model,'completed recording')
def score(args):
 from sklearn.metrics import roc_auc_score
 gold=read(ROOT/'data/gold.json'); ids={r['id'] for r in selected(args.scope)};gold=[g for g in gold if g['id'] in ids];summary={}
 for model in ['resonance1','resonance2','qwen','voxtral']:
  for split in ['primary','secondary']:
   group=[g for g in gold if g['split']==split]
   if not group:continue
   orders=[None] if model.startswith('resonance') else [0,1]
   for order in orders:
    items=[];pairs={}
    for g in group:
     suffix='' if order is None else f'-{order}'
     p=ROOT/'results'/model/f"{g['id']}{suffix}.json"
     result=read(p) if p.exists() else {};pred=result.get('prediction')
     correct=pred==g['label'];pairs.setdefault(g['pair'],[]).append(correct)
     items.append((g,result,correct))
    n=len(items);valid=sum(x[1].get('prediction') in ['sarcastic','genuine'] for x in items)
    recalls=[sum(c for g,r,c in items if g['label']==lab)/sum(g['label']==lab for g,r,c in items) for lab in ['sarcastic','genuine']]
    stats={'expected_recordings':n,'valid_predictions':valid,'missing_invalid_or_abstained':n-valid,'accuracy_invalid_as_wrong':sum(c for g,r,c in items)/n,'balanced_accuracy_invalid_as_wrong':sum(recalls)/2,'both_correct_pair_accuracy':sum(len(v)==2 and all(v) for v in pairs.values())/len(pairs)}
    if order is None:
     scored=[(g,r) for g,r,c in items if r.get('sarcasm_score') is not None]
     stats['score_coverage']=len(scored)
     if len({g['label'] for g,r in scored})==2:stats['auroc_available_scores']=roc_auc_score([g['label']=='sarcastic' for g,r in scored],[r['sarcasm_score'] for g,r in scored])
     bypair={}
     for g,r in scored:bypair.setdefault(g['pair'],{})[g['label']]=r['sarcasm_score']
     comparable=[v for v in bypair.values() if len(v)==2]
     stats['ranking_pairs']=len(comparable);stats['ranking_correct']=sum(v['sarcastic']>v['genuine'] for v in comparable);stats['ranking_ties']=sum(v['sarcastic']==v['genuine'] for v in comparable)
    summary[f'{model}/{split}/order-{order}']=stats
   if not model.startswith('resonance'):
    both=[]
    for g in group:
     paths=[ROOT/'results'/model/f"{g['id']}-{i}.json" for i in [0,1]]
     if all(p.exists() for p in paths):
      preds=[read(p).get('prediction') for p in paths]
      if all(p in ['sarcastic','genuine'] for p in preds):both.append(preds[0]==preds[1])
    summary[f'{model}/{split}/order-consistency']={'valid_both_orders':len(both),'consistent':sum(both)}
 save(ROOT/'results'/f'summary-{args.scope}.json',summary);print(json.dumps(summary,indent=2))
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 for cmd in ['prepare','oruk','local','score']:
  s=sub.add_parser(cmd);s.add_argument('--scope',choices=['pilot','all'],default='pilot')
  if cmd=='prepare':s.add_argument('--download-models',action='store_true')
  if cmd in ['oruk','local']:s.add_argument('--model',required=True,choices=['resonance1','resonance2'] if cmd=='oruk' else list(MODELS))
 args=p.parse_args();globals()[args.command](args)
if __name__=='__main__':main()
