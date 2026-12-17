#!/usr/bin/env python3
"""Private sarcasm evaluation. Inference reads inputs, never gold.json."""
import argparse, contextlib, hashlib, json, os, pathlib, re, time, uuid, math, tempfile
PROTOCOL = 'sarcasm-v2-first-token-AB'
ROOT=pathlib.Path(__file__).resolve().parent
MODELS={'qwen':'Qwen/Qwen2-Audio-7B-Instruct','voxtral':'mistralai/Voxtral-Mini-3B-2507'}
REVISIONS={'qwen':'0a095220c30b7b31434169c3086508ef3ea5bf0a','voxtral':'3060fe34b35ba5d44202ce9ff3c097642914f8f3'}
RESULTS_OVERRIDE=None
def results_root():return RESULTS_OVERRIDE if RESULTS_OVERRIDE is not None else ROOT/'results'
def read(p): return json.loads(pathlib.Path(p).read_text())
def save(p,obj):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 fd,name=tempfile.mkstemp(prefix=p.name+'.',suffix='.tmp',dir=p.parent);tmp=pathlib.Path(name)
 try:
  with os.fdopen(fd,'w') as f:
   f.write(json.dumps(obj,indent=2,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
  tmp.replace(p)
 finally:tmp.unlink(missing_ok=True)
def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def selected(scope):
 rows=read(ROOT/'data/inputs.json')
 if scope in ['pilot','core']:
  requested=read(ROOT/'data'/('pilot.json' if scope=='pilot' else 'core.json'));ids=set(requested)
  if len(ids)!=len(requested) or not ids or not ids<={r['id'] for r in rows}:raise RuntimeError('Invalid or missing selected input IDs')
  rows=[r for r in rows if r['id'] in ids]
 if len({r['id'] for r in rows})!=len(rows):raise RuntimeError('Duplicate input IDs')
 return rows
def audio_path(r):return ROOT/'audio'/f"{r['id']}.wav"
def model_lock():
 lock=read(ROOT/'data/model-lock.json')
 if set(lock)!=set(MODELS) or any(spec.get('repo')!=MODELS[name] or not re.fullmatch('[0-9a-f]{40}',spec.get('revision','')) for name,spec in lock.items()):raise RuntimeError('Model lock must contain the expected repositories and immutable checkpoint SHAs')
 return lock
def prepare(args):
 # Serialize preparation so interrupted/concurrent invocations cannot lose metadata.
 with lock_file(ROOT/'data/prepare.lock'):return _prepare(args)
def _prepare(args):
 from huggingface_hub import hf_hub_download
 import soundfile as sf
 import numpy as np
 from scipy.signal import resample_poly
 from math import gcd
 provenance=read(ROOT/'data/provenance.json')
 metadata_path=ROOT/'data/audio-metadata.json'
 previous=read(metadata_path) if metadata_path.exists() else []
 merged={r['id']:r for r in previous}
 manifest_path=hf_hub_download(provenance['dataset'],provenance['manifest_path'],repo_type='dataset',revision=provenance['manifest_revision'])
 if digest(manifest_path)!=provenance['manifest_sha256']:raise RuntimeError('Remote pinned manifest hash mismatch')
 manifest=read(manifest_path)
 if manifest['data_revision']!=provenance['audio_revision']:raise RuntimeError('Audio revision mismatch')
 remote={hashlib.sha256(x['id'].encode()).hexdigest()[:20]:x for x in manifest['recordings']}
 for r in selected(args.scope):
  target=audio_path(r)
  old=merged.get(r['id'],{})
  if target.exists() and old.get('source_sha256')==r['sha256'] and digest(target)==old.get('prepared_sha256'):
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
  target.parent.mkdir(exist_ok=True)
  temp=target.with_suffix('.wav.tmp')
  try:
   sf.write(temp,wave,16000,subtype='PCM_16',format='WAV')
   info=sf.info(temp)
   if info.samplerate!=16000 or info.channels!=1 or info.frames!=len(wave) or info.subtype!='PCM_16':raise RuntimeError('Prepared audio format mismatch')
   prepared_hash=digest(temp);temp.replace(target)
  finally:temp.unlink(missing_ok=True)
  merged[r['id']]={'id':r['id'],'source_sha256':r['sha256'],'prepared_sha256':prepared_hash,'seconds':duration,'source_rate':sr}
  save(metadata_path,list(merged.values()))
 # Resolve immutable checkpoints once, then reuse on all subsequent jobs.
 lock=ROOT/'data/model-lock.json'
 if not lock.exists():
  save(lock,{name:{'repo':repo,'revision':REVISIONS[name]} for name,repo in MODELS.items()})
 locked=model_lock()
 print('Selected audio minutes:',sum(merged[r['id']]['seconds'] for r in selected(args.scope))/60)
 print('Both Oruk models, estimated billable minutes:',2*sum(max(merged[r['id']]['seconds'],1) for r in selected(args.scope))/60)
 if args.download_models:
  from huggingface_hub import snapshot_download
  for spec in locked.values():snapshot_download(spec['repo'],revision=spec['revision'],max_workers=1)
 print('Prepared audio and checkpoint revisions. No inference performed.')
def validate_audio(rows):
 meta={r['id']:r for r in read(ROOT/'data/audio-metadata.json')}
 for r in rows:
  p=audio_path(r)
  if r['id'] not in meta or not p.exists() or digest(p)!=meta[r['id']]['prepared_sha256'] or meta[r['id']].get('source_sha256')!=r['sha256']:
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
def probability(value):
 return isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1
def validate_result(result,rid,model,order=None,metadata=None,revision=None):
 if result.get('id')!=rid or result.get('model')!=model:raise RuntimeError(f'Result identity mismatch: {model}/{rid}')
 audio_hash=result.get('audio_sha256')
 if not isinstance(audio_hash,str) or not re.fullmatch('[0-9a-f]{64}',audio_hash):raise RuntimeError(f'Invalid audio provenance: {model}/{rid}')
 if metadata is not None and audio_hash!=metadata[rid]['prepared_sha256']:raise RuntimeError(f'Audio hash mismatch: {model}/{rid}')
 if model.startswith('resonance'):
  if result.get('http_status')!=200:raise RuntimeError(f'Cached provider HTTP error: {model}/{rid}')
  prediction,value=parse_oruk(model,result['raw'])
  if 'prediction' in result and result['prediction']!=prediction:raise RuntimeError('Provider prediction mismatch')
  if 'sarcasm_score' in result and result['sarcasm_score']!=value:raise RuntimeError('Provider score mismatch')
  return dict(result,prediction=prediction,sarcasm_score=value)
 if result.get('protocol')!=PROTOCOL or type(result.get('order')) is not int or result['order']!=order:raise RuntimeError(f'Wrong protocol or order: {model}/{rid}')
 checkpoint=result.get('checkpoint_revision')
 if not isinstance(checkpoint,str) or not re.fullmatch('[0-9a-f]{40}',checkpoint) or (revision is not None and checkpoint!=revision):raise RuntimeError(f'Checkpoint mismatch: {model}/{rid}')
 probs=result.get('answer_probabilities',{})
 if set(probs)!={'A','B'} or not all(probability(v) for v in probs.values()) or abs(sum(probs.values())-1)>1e-5:raise RuntimeError('Invalid A/B probabilities')
 value=result.get('sarcasm_score')
 if not probability(value) or abs(value-probs['A' if order==0 else 'B'])>1e-6 or not probability(result.get('answer_token_mass')):raise RuntimeError('Invalid answer score or mass')
 shapes=result.get('audio_input_shapes',{})
 for key in (['input_features','feature_attention_mask'] if model=='qwen' else ['input_features']):
  if not shapes.get(key) or not all(type(v) is int and v>0 for v in shapes[key]):raise RuntimeError('Missing audio input shape')
 labels_order=['sarcastic','genuine'] if order==0 else ['genuine','sarcastic']
 if not isinstance(result.get('raw_text'),str) or result.get('prediction')!=parse_answer(result['raw_text'],labels_order):raise RuntimeError('Generated answer mapping mismatch')
 return result
def check_provider_revisions(results):
 versions={(r['raw'].get('model_revision'),r['raw'].get('calibration_revision')) for r in results}
 if any(not all(v) for v in versions) or len(versions)>1:raise RuntimeError('Resonance 2 model/calibration revision mismatch; use a separate results directory for a new version')
def local_runtime():
 import importlib.metadata, platform
 names=['torch','transformers','accelerate','numpy','scipy','soundfile','librosa','huggingface-hub','mistral-common']
 return {'python':platform.python_version(),'packages':{name:importlib.metadata.version(name) for name in names}}
def checked_results(rows,require_complete=False):
 metadata_path=ROOT/'data/audio-metadata.json';lockpath=ROOT/'data/model-lock.json'
 metadata={r['id']:r for r in read(metadata_path)} if metadata_path.exists() else None
 lock=model_lock() if lockpath.exists() else {}
 allresults={};hashes={};missing=[]
 for model in ['resonance1','resonance2','qwen','voxtral']:
  records=[];runtimes=set();revisions=set()
  directory=results_root()/model if model.startswith('resonance') else results_root()/'v2'/model
  config=read(directory/'run-config.json') if (directory/'run-config.json').exists() else None
  for row in rows:
   rid=row['id']
   for order in ([None] if model.startswith('resonance') else [0,1]):
    path=directory/(f'{rid}.json' if order is None else f'{rid}-{order}.json')
    if not path.exists():missing.append(str(path.relative_to(results_root())));continue
    result=validate_result(read(path),rid,model,order,metadata,lock.get(model,{}).get('revision'))
    allresults[model,rid,order]=result;records.append(result)
    hashes.setdefault(rid,set()).add(result['audio_sha256'])
    if model.startswith('resonance'):
     if result['sarcasm_score'] is None:missing.append(f'{model}/{rid}: abstained/no score')
    else:
     revisions.add(result['checkpoint_revision']);runtimes.add(json.dumps(result.get('runtime'),sort_keys=True))
     if config and (result.get('runtime')!=config['runtime'] or result['checkpoint_revision']!=config['model']['revision']):raise RuntimeError('Local run configuration mismatch')
  if model=='resonance2':check_provider_revisions(records)
  if len(revisions)>1 or len(runtimes)>1:raise RuntimeError(f'Mixed checkpoint or runtime: {model}')
  if not model.startswith('resonance'):
   metas=[read(p) for p in directory.glob('run-metadata-*.json')]
   if len({(m['model']['revision'],m['torch'],m['transformers']) for m in metas})>1:raise RuntimeError(f'Mixed saved runtime metadata: {model}')
   if records and metas and any(m['model']['repo']!=MODELS[model] or m['model']['revision'] not in revisions for m in metas):raise RuntimeError(f'Result/metadata checkpoint mismatch: {model}')
 if any(len(v)>1 for v in hashes.values()):raise RuntimeError('Models received different prepared audio for the same recording')
 if require_complete and missing:raise RuntimeError('Incomplete results ('+str(len(missing))+'):\n'+'\n'.join(missing))
 return allresults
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
 return round(.01 + max(seconds,1)*.10/60,8)
def reconcile_usage(entry,response):
 # A successful response is not cleared for further spending until usage is checked.
 reserve=entry['reserved_usd']
 try:
  usage=response['raw']['usage'];cost=float(usage['estimated_cost_usd']);seconds=float(usage['billable_seconds'])
  if not math.isfinite(cost) or cost<0:raise ValueError('Invalid reported cost')
  charge=max(reservation(seconds),cost)
 except (KeyError,TypeError,ValueError,OverflowError):
  entry['status']='billing_review';entry['billing_error']='Missing or invalid provider usage';return
 entry['usage']=usage;entry['reserved_usd']=max(reserve,charge)
 if cost>reserve:
  entry['status']='billing_review';entry['billing_error']='Reported cost exceeds reservation; reconcile billing before resuming'
 else:entry['status']='completed'
def ledger_response_path(entry):
 path=pathlib.Path(entry.get('response_path',str(pathlib.Path('results')/entry['model']/f"{entry['id']}.json")))
 return path if path.is_absolute() else ROOT/path
def oruk(args):
 import requests
 rows=selected(args.scope);meta=validate_audio(rows);resultroot=results_root();ledgerroot=ROOT/'results'
 base='https://speech-api.oruk.ai';key=os.environ['ORUK_API_KEY']
 session=requests.Session();session.headers['Authorization']='Bearer '+key
 with lock_file(ledgerroot/'oruk.lock'):
  ledgerpath=ledgerroot/'oruk-ledger-v2.json'
  if not ledgerpath.exists():
   oldpath=ledgerroot/'oruk-ledger.json'
   ledger=read(oldpath) if oldpath.exists() else {'cap_usd':50.0,'requests':[]}
   for entry in ledger['requests']:
    if entry['status']!='completed':continue
    path=ledger_response_path(entry)
    if not path.exists():raise RuntimeError('Legacy ledger missing response; stop')
    response=read(path)
    if response.get('http_status')!=200 or response.get('request_id')!=entry['request_id']:raise RuntimeError('Legacy response mismatch')
    entry['legacy_reserved_usd']=entry['reserved_usd']
    # Historical successful reservations were deliberately much larger.
    entry['reserved_usd']=reservation(float(response['raw']['usage']['billable_seconds']))
    reconcile_usage(entry,response)
   ledger['budget_protocol']='v2: checked usage; max(reservation, reported cost); persistent billing review on overrun'
   save(ledgerpath,ledger)
  ledger=read(ledgerpath)
  if ledger['cap_usd']!=50.0:raise RuntimeError('Unexpected budget cap')
  # Also reconcile completed entries created by an older runner before it stopped.
  for entry in ledger['requests']:
   if not probability(entry['reserved_usd']/50):raise RuntimeError('Invalid ledger reservation')
   if entry['status']!='completed':continue
   path=ledger_response_path(entry)
   if not path.exists():raise RuntimeError('Ledger missing saved response; reconcile before resuming')
   response=read(path)
   if response.get('http_status')!=200 or response.get('request_id')!=entry['request_id']:raise RuntimeError('Ledger response mismatch')
   reconcile_usage(entry,response)
  save(ledgerpath,ledger)
  if any(x['status'] in ['pending','billing_review'] for x in ledger['requests']):raise RuntimeError('Uncertain request or billing review required. Reconcile with Oruk account before resuming; no automatic retry.')
  if sum(x['reserved_usd'] for x in ledger['requests'])>=50:raise RuntimeError('Shared $50 cap reached; reconcile billing')
  # Validate every cached selected response before ANY network call.
  cache={}
  for row in rows:
   path=resultroot/args.model/f"{row['id']}.json"
   if path.exists():cache[row['id']]=validate_result(read(path),row['id'],args.model,metadata=meta)
  provider_versions=[]
  if args.model=='resonance2':
   for path in (resultroot/'resonance2').glob('*.json'):
    saved=read(path)
    provider_versions.append(validate_result(saved,path.stem,'resonance2'))
   check_provider_revisions(provider_versions)
  if len(cache)==len(rows):
   print(args.model,'reused all saved responses',flush=True);return
  # Every reused successful response must be accounted for before new spending.
  accounted={(x['model'],x['id'],x['request_id']) for x in ledger['requests']}
  for root in {ledgerroot,resultroot}:
   for name in ['resonance1','resonance2']:
    for path in (root/name).glob('*.json'):
     saved=read(path)
     if (name,saved['id'],saved['request_id']) not in accounted:raise RuntimeError('Cached response missing from spending ledger; reconcile before new requests')
  if args.model=='resonance2':
   access=session.get(base+'/v1/models/oruk-resonance-2/access',timeout=30);access.raise_for_status()
   if not access.json().get('approved'):raise RuntimeError('Resonance 2 not approved; no access request was submitted')
  pricing=session.get(base+'/v1/pricing',timeout=30);pricing.raise_for_status();price=pricing.json()
  published=[float(x['usd_per_audio_minute']) for x in price.get('rates',[]) if x.get('model')=='oruk-resonance' and x.get('task') in ['style','affect']]
  published.extend(float(x['overage_usd_per_audio_minute']) for x in price.get('subscription_plans',[]))
  if not published or any(not math.isfinite(v) or v<0 or v>.1 for v in published):raise RuntimeError('Unrecognized or higher pricing; stop before inference')
  save(resultroot/f'pricing-v2-{args.model}.json',price)
  for row in rows:
   rid=row['id']
   if rid in cache:continue
   reserve=reservation(meta[rid]['seconds'])
   if sum(x['reserved_usd'] for x in ledger['requests'])+reserve>50:raise RuntimeError('Shared $50 conservative reservation cap reached')
   request_id=str(uuid.uuid4());entry={'id':rid,'model':args.model,'request_id':request_id,'reserved_usd':reserve,'status':'pending'}
   response_path=(resultroot/args.model/f'{rid}.json').resolve()
   entry['response_path']=os.path.relpath(response_path,ROOT.resolve())
   ledger['requests'].append(entry);save(ledgerpath,ledger)
   api_model='oruk-resonance' if args.model=='resonance1' else 'oruk-resonance-2'
   endpoint='/v1/audio/styles' if args.model=='resonance1' else '/v1/audio/resonance-2?regime=f1'
   fields={'model':api_model}
   if args.model=='resonance1':fields['include_logits']='true'
   try:
    with audio_path(row).open('rb') as f:
     response=session.post(base+endpoint,headers={'X-Request-ID':request_id},data=fields,files={'file':('clip.wav',f,'audio/wav')},timeout=(30,180))
   except requests.RequestException:
    raise RuntimeError('Request outcome uncertain. Reservation retained; no automatic retry.') from None
   try:body=response.json()
   except ValueError:body={'unparsed_response':response.text[:20000]}
   out=resultroot/args.model/f'{rid}.json'
   item={'id':rid,'model':args.model,'request_id':request_id,'http_status':response.status_code,'raw':body,'timestamp':time.time(),'audio_sha256':meta[rid]['prepared_sha256']}
   save(out,item)
   if not response.ok:
    entry['status']='http_error';save(ledgerpath,ledger)
    raise RuntimeError(f'HTTP {response.status_code}; response saved. No automatic retry.')
   reconcile_usage(entry,item);save(ledgerpath,ledger)
   if entry['status']=='billing_review':raise RuntimeError(entry['billing_error'])
   if args.model=='resonance2':
    provider_versions.append(item);check_provider_revisions(provider_versions)
   item=validate_result(item,rid,args.model,metadata=meta);save(out,item)
   print(args.model,'completed',sum(x['status']=='completed' for x in ledger['requests']),flush=True)
def local(args):
 import torch, soundfile as sf
 from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration, VoxtralForConditionalGeneration
 rows=selected(args.scope);meta=validate_audio(rows)
 spec=model_lock()[args.model]
 torch.manual_seed(20261015)
 cls=Qwen2AudioForConditionalGeneration if args.model=='qwen' else VoxtralForConditionalGeneration
 with lock_file(results_root()/f'{args.model}.lock'):
  resultroot=results_root()/'v2'/args.model
  runtime=local_runtime();config={'protocol':PROTOCOL,'model':spec,'runtime':runtime}
  configpath=resultroot/'run-config.json'
  cached=[];missing=False
  for row in rows:
   for order in [0,1]:
    path=resultroot/f"{row['id']}-{order}.json"
    if path.exists():cached.append(validate_result(read(path),row['id'],args.model,order,meta,spec['revision']))
    else:missing=True
  if configpath.exists() and read(configpath)!=config:raise RuntimeError('Runtime/checkpoint changed; use --results-dir for a separate run')
  all_cached=[read(p) for p in resultroot.glob('*.json') if not p.name.startswith(('run-metadata','run-config'))]
  if any(r.get('runtime')!=runtime for r in all_cached):
   if missing:raise RuntimeError('Cannot extend legacy/different-runtime results; use --results-dir for a separate run')
   metas=[read(p) for p in resultroot.glob('run-metadata-*.json')]
   if any(m['torch']!=torch.__version__ or m['transformers']!=__import__('transformers').__version__ for m in metas):raise RuntimeError('Cached runtime metadata mismatch')
  if not missing:
   print(args.model,'reused all validated results',flush=True);return
  save(configpath,config)
  processor=AutoProcessor.from_pretrained(spec['repo'],revision=spec['revision'])
  model=cls.from_pretrained(spec['repo'],revision=spec['revision'],torch_dtype=torch.bfloat16,device_map='auto',attn_implementation='eager').eval()
  ids=[processor.tokenizer.encode(c,add_special_tokens=False) for c in ['A','B']]
  if any(len(x)!=1 for x in ids) or ids[0]==ids[1]:raise RuntimeError('A/B are not distinct single tokens; stop rather than change scoring')
  token_ids=[x[0] for x in ids]
  save(resultroot/f'run-metadata-{args.scope}.json',{'protocol':PROTOCOL,'model':spec,'torch':torch.__version__,'transformers':__import__('transformers').__version__,'generation':{'do_sample':False,'max_new_tokens':8},'scope':args.scope,'answer_token_ids':token_ids,'score_definition':'P(sarcastic answer token | answer token is A or B), first generated position; averaged across orders for main score'})
  for r in rows:
   for order_index,order in enumerate([['sarcastic','genuine'],['genuine','sarcastic']]):
    out=resultroot/f"{r['id']}-{order_index}.json"
    if out.exists():
     validate_result(read(out),r['id'],args.model,order_index,meta,spec['revision'])
     continue
    prompt=f"Classify the speaker's delivery in this recording. Choose the best answer.\nA. {order[0].capitalize()}\nB. {order[1].capitalize()}\nRespond with only A or B."
    path=str(audio_path(r))
    if args.model=='qwen':
     conversation=[{'role':'user','content':[{'type':'audio','audio_url':path},{'type':'text','text':prompt}]}]
     text=processor.apply_chat_template(conversation,add_generation_prompt=True,tokenize=False)
     wave,sr=sf.read(path,dtype='float32')
     if sr!=processor.feature_extractor.sampling_rate:raise RuntimeError('Unexpected audio sample rate')
     inputs=processor(text=text,audio=[wave],return_tensors='pt',padding=True).to(model.device)
    else:
     conversation=[{'role':'user','content':[{'type':'audio','path':path},{'type':'text','text':prompt}]}]
     inputs=processor.apply_chat_template(conversation).to(model.device,dtype=torch.bfloat16)
    if 'input_features' not in inputs or inputs['input_features'].numel()==0:raise RuntimeError('No audio features reached processor output')
    if not torch.isfinite(inputs['input_features']).all():raise RuntimeError('Nonfinite audio features')
    if args.model=='qwen' and ('feature_attention_mask' not in inputs or inputs['feature_attention_mask'].sum()==0):raise RuntimeError('No valid audio frames')
    shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')}
    with torch.inference_mode():generated=model.generate(**inputs,max_new_tokens=8,do_sample=False,return_dict_in_generate=True,output_scores=True)
    logits=generated.scores[0][0].float()
    if not torch.isfinite(logits[token_ids]).all():raise RuntimeError('Invalid answer logits')
    ab=logits[token_ids];relative=torch.softmax(ab,dim=0).cpu().tolist()
    answer_mass=float(torch.exp(torch.logsumexp(ab,dim=0)-torch.logsumexp(logits,dim=0)))
    text=processor.batch_decode(generated.sequences[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
    save(out,{'runtime':runtime,'protocol':PROTOCOL,'id':r['id'],'model':args.model,'order':order_index,'raw_text':text,'prediction':parse_answer(text,order),'sarcasm_score':relative[order.index('sarcastic')],'answer_probabilities':dict(zip(['A','B'],relative)),'answer_token_mass':answer_mass,'audio_input_shapes':shapes,'checkpoint_revision':spec['revision'],'audio_sha256':meta[r['id']]['prepared_sha256']})
   print(args.model,'completed recording',flush=True)
def auc(labels,scores):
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
  if len(values)==2 and all(probability(ss.get(k)) for k in ['sarcastic','genuine']):comparable.append(ss)
 wins=sum(v['sarcastic']>v['genuine'] for v in comparable);ties=sum(v['sarcastic']==v['genuine'] for v in comparable)
 return {'expected_recordings':len(items),'valid_predictions':valid,'accuracy_invalid_as_wrong':correct/len(items),'balanced_accuracy_invalid_as_wrong':sum(sum(r.get('prediction')==g['label'] for g,r in items if g['label']==lab)/sum(g['label']==lab for g,r in items) for lab in ['sarcastic','genuine'])/2,'both_correct_pair_accuracy':sum(len(v)==2 and all(x[2] for x in v) for v in pairs.values())/len(pairs),'score_coverage':len(scored),'auroc':auc([g['label']=='sarcastic' for g,v in scored],[v for g,v in scored]),'ranking_pairs':len(comparable),'ranking_wins':wins,'ranking_ties':ties,'pair_ranking_accuracy_half_credit_ties':(wins+.5*ties)/len(comparable) if comparable else None}
def score(args):
 rows=selected(args.scope);ids={r['id'] for r in rows}
 gold=[g for g in read(ROOT/'data/gold.json') if g['id'] in ids]
 if len(gold)!=len(ids) or {g['id'] for g in gold}!=ids:raise RuntimeError('Selected inputs and reference IDs differ')
 pairs={}
 for g in gold:pairs.setdefault(g['pair'],[]).append(g)
 if any(len(v)!=2 or {g['label'] for g in v}!={'sarcastic','genuine'} or any(len({g[k] for g in v})!=1 for k in ['sentence','speaker_group','split']) for v in pairs.values()):raise RuntimeError('Invalid reference pair structure')
 results=checked_results(rows,getattr(args,'require_complete',False))
 pilot=set(read(ROOT/'data/pilot.json'));summary={'protocol':PROTOCOL,'scope':args.scope,'note':'Main local-model score averages the two order-specific normalized A/B sarcasm probabilities. Provider scores and normalized A/B probabilities are not calibrated probabilities. No fitted thresholds.'}
 groups={'primary_all':[g for g in gold if g['split']=='primary'],'primary_uninspected':[g for g in gold if g['split']=='primary' and g['id'] not in pilot],'secondary':[g for g in gold if g['split']=='secondary']}
 for name,group in groups.items():
  if not group:continue
  for model in ['resonance1','resonance2','qwen','voxtral']:
   orders=[None] if model.startswith('resonance') else [0,1];perorder={}
   for order in orders:
    items=[]
    for g in group:
     r=results.get((model,g['id'],order),{})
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
    for k in ['valid_predictions','accuracy_invalid_as_wrong','balanced_accuracy_invalid_as_wrong','both_correct_pair_accuracy']:main.pop(k)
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
 save(results_root()/f'summary-v2-{args.scope}.json',summary);print(json.dumps(summary,indent=2))
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
 for cmd in ['prepare','oruk','local','score']:
  s=sub.add_parser(cmd);s.add_argument('--scope',choices=['pilot','core','all'],default='pilot')
  if cmd=='prepare':s.add_argument('--download-models',action='store_true')
  else:s.add_argument('--results-dir',type=pathlib.Path,help='Separate result/ledger directory for a new configuration')
  if cmd=='score':s.add_argument('--require-complete',action='store_true',help='Fail unless every selected recording has all finite main scores')
  if cmd in ['oruk','local']:s.add_argument('--model',required=True,choices=['resonance1','resonance2'] if cmd=='oruk' else list(MODELS))
 args=p.parse_args()
 global RESULTS_OVERRIDE
 RESULTS_OVERRIDE=args.results_dir.resolve() if getattr(args,'results_dir',None) else None
 globals()[args.command](args)
if __name__=='__main__':main()
