import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {HfSource,digest} from './hf-source.mjs';
const root=path.dirname(fileURLToPath(import.meta.url));

export async function createAlternativeAudit({source,plan,directory,token}){
 const items=new Map(plan.items.map(x=>[x.id,x])),judgments=new Map(),revealed=new Map();
 if(items.size!==plan.items.length)throw Error('Duplicate audit ID');
 for(const e of items.values()){const r=source.recordings.get(e.recording_id);if(!r||!['r1','r2'].includes(e.choice_a)||e.votes.length<2||e.votes[0]!==e.votes[1]||e.votes[0]===r.intended_interpretation||!['r1','r2'].includes(e.votes[0]))throw Error('Invalid alternative-agreement audit item');}
 await fs.mkdir(directory,{recursive:true,mode:0o700});const journal=path.join(directory,'audit-events.jsonl');
 let text='';try{text=await fs.readFile(journal,'utf8');}catch(e){if(e.code!=='ENOENT')throw e;}
 for(const line of text.split('\n').filter(Boolean)){const e=JSON.parse(line);if(!items.has(e.id))throw Error('Journal does not match sample');if(e.type==='judgment')judgments.set(e.id,e);if(e.type==='reveal')revealed.set(e.id,e);}
 const append=async e=>{const f=await fs.open(journal,'a',0o600);try{await f.writeFile(JSON.stringify(e)+'\n');await f.sync();}finally{await f.close();}};
 const publicJudgment=id=>{const j=judgments.get(id);return j?{revision:j.revision,choice:j.choice,confidence:j.confidence,note:j.note,reason:j.reason,saved_at:j.at}:null;};
 const choices=e=>{const r=source.recordings.get(e.recording_id);return [{id:'a',text:r[e.choice_a==='r1'?'interpretation_1':'interpretation_2']},{id:'b',text:r[e.choice_a==='r1'?'interpretation_2':'interpretation_1']}];};
 const disclosure=id=>{const e=items.get(id),r=source.recordings.get(e.recording_id),map=o=>o==='unusable'?'unusable':o===e.choice_a?'a':'b';
  return {intended_choice:map(r.intended_interpretation),intended_text:r[r.intended_interpretation==='r1'?'interpretation_1':'interpretation_2'],first_two:e.votes.slice(0,2).map(map),all_votes:e.votes.map(map),snapshot_at:plan.snapshot_at,revealed_at:revealed.get(id)?.at};};
 const app=express();app.disable('x-powered-by');
 app.use((_req,res,next)=>{res.set({'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",'Referrer-Policy':'no-referrer','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});next();});
 app.use(express.json({limit:'16kb'}));app.use('/api',(req,res,next)=>{if(req.get('authorization')!==`Bearer ${token}`)return res.status(403).json({error:'Use the private local listening link.'});next();});
 app.get('/api/queue',(_req,res)=>res.json({snapshot_at:plan.snapshot_at,items:plan.items.map(e=>{const r=source.recordings.get(e.recording_id);return {id:e.id,text:r.text,category:r.ambiguity_type,choices:choices(e),judgment:publicJudgment(e.id),revealed:revealed.has(e.id)};})}));
 const cache=new Map();
 app.get('/api/audio/:id',async(req,res,next)=>{try{const e=items.get(req.params.id);if(!e)return res.sendStatus(404);if(!cache.has(e.id))cache.set(e.id,source.audio(e.recording_id,source.manifest.data_revision).catch(err=>{cache.delete(e.id);throw err;}));const audio=await cache.get(e.id);res.type(audio.mimeType).send(audio.bytes);}catch(e){next(e);}});
 let writing=Promise.resolve();const serialized=operation=>(req,res,next)=>{const task=writing.then(()=>operation(req,res));writing=task.catch(()=>{});task.catch(next);};
 app.post('/api/judgment',serialized(async(req,res)=>{const {id,revision,choice,confidence,note='',reason=''}=req.body||{};
  if(!items.has(id))return res.sendStatus(404);if(revealed.has(id))return res.status(409).json({error:'This blind judgment is locked because labels have been revealed.'});
  if(revision!==(judgments.get(id)?.revision||0))return res.status(409).json({error:'Saved judgment changed in another tab. Reload before editing.'});
  if(!['a','b','ambiguous','unusable'].includes(choice)||!['high','medium','low'].includes(confidence)||typeof note!=='string'||note.length>2000)return res.status(400).json({error:'Choose your interpretation and confidence.'});
  if(choice==='unusable'&&!['no_speech','disruption','cut_off','text_mismatch','other'].includes(reason))return res.status(400).json({error:'Choose why the recording is unusable.'});
  const e=items.get(id),interpretation=choice==='a'?e.choice_a:choice==='b'?(e.choice_a==='r1'?'r2':'r1'):choice;
  const row={type:'judgment',id,recording_id:e.recording_id,revision:revision+1,choice,interpretation,confidence,note:note.trim(),reason:choice==='unusable'?reason:null,blind:true,at:new Date().toISOString(),manifest_sha256:plan.manifest_sha256,dataset_revision:plan.dataset_revision};
  await append(row);judgments.set(id,row);res.json({ok:true,judgment:publicJudgment(id)});
 }));
 app.post('/api/reveal',serialized(async(req,res)=>{const id=req.body?.id;if(!items.has(id))return res.sendStatus(404);
  if(!judgments.has(id))return res.status(403).json({error:'Save your own interpretation before revealing labels or votes.'});
  if(!revealed.has(id)){const e={type:'reveal',id,judgment_revision:judgments.get(id).revision,at:new Date().toISOString()};await append(e);revealed.set(id,e);}
  res.json(disclosure(id));
 }));
 app.get('/api/export',(_req,res)=>res.json({schema_version:1,snapshot_at:plan.snapshot_at,judgments:[...judgments.values()].map(j=>({...publicJudgment(j.id),id:j.id,revealed:revealed.has(j.id),...(revealed.has(j.id)?{disclosure:disclosure(j.id)}:{})}))}));
 app.use(express.static(path.join(root,'alternative-audit-ui')));
 app.use((e,_req,res,_next)=>{console.error('Audit error:',e.name);res.status(500).json({error:'Could not load or save. Previous judgments are preserved. Please retry.'});});return app;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const [manifestFile,planFile,directory,port='8768']=process.argv.slice(2);if(!directory)throw Error('Usage: node alternative-audit.mjs MANIFEST PLAN DIRECTORY [PORT]');
 const bytes=await fs.readFile(manifestFile),plan=JSON.parse(await fs.readFile(planFile));if(digest(bytes)!==plan.manifest_sha256)throw Error('Pinned manifest mismatch');
 const hfToken=process.env.HF_TOKEN||(await fs.readFile(path.join(os.homedir(),'.cache/huggingface/token'),'utf8')).trim();
 const source=new HfSource({repository:'oruk/oruk-ambiguity-bench-v1',token:hfToken,manifestSha256:digest(bytes)},JSON.parse(bytes));
 const token=crypto.randomBytes(32).toString('base64url'),app=await createAlternativeAudit({source,plan,directory,token});
 app.listen(Number(port),'127.0.0.1',()=>console.log(`Listening audit: http://127.0.0.1:${port}/#token=${token}`));
}
