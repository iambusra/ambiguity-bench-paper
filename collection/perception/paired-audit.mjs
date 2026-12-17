import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {HfSource,digest} from './hf-source.mjs';
const root=path.dirname(fileURLToPath(import.meta.url));
export async function createPairedAudit({source,plan,directory,token}){
 const pairs=new Map(),clips=new Map(),judgments=new Map(),comparisons=new Map(),reveals=new Map();
 for(const p of plan.items){
  if(pairs.has(p.id)||!['r1','r2'].includes(p.choice_a)||p.clips.length!==2)throw Error('Invalid pair');
  const rs=p.clips.map(c=>source.recordings.get(c.recording_id));
  if(rs.some(r=>!r)||rs[0].speaker_id!==rs[1].speaker_id||rs[0].pair_id!==rs[1].pair_id||new Set(rs.map(r=>r.intended_interpretation)).size!==2)throw Error('Unmatched pair');
  pairs.set(p.id,p);
  for(const c of p.clips){if(clips.has(c.id)||c.votes.length<2||c.votes.some(v=>!['r1','r2','unusable'].includes(v)))throw Error('Invalid clip');clips.set(c.id,{...c,pair:p});}
 }
 await fs.mkdir(directory,{recursive:true,mode:0o700});const journal=path.join(directory,'paired-events.jsonl');
 let data='';try{data=await fs.readFile(journal,'utf8');}catch(e){if(e.code!=='ENOENT')throw e;}
 for(const line of data.split('\n').filter(Boolean)){const e=JSON.parse(line);if(!pairs.has(e.pair_id))throw Error('Mismatched journal');if(e.type==='clip'){if(!clips.has(e.id))throw Error('Unknown clip');judgments.set(e.id,e);}else if(e.type==='comparison')comparisons.set(e.pair_id,e);else if(e.type==='reveal')reveals.set(e.pair_id,e);else throw Error('Unknown event');}
 const append=async e=>{const f=await fs.open(journal,'a',0o600);try{await f.writeFile(JSON.stringify(e)+'\n');await f.sync();}finally{await f.close();}};
 const publicJ=id=>{const j=judgments.get(id);return j?{choice:j.choice,confidence:j.confidence,reason:j.reason,note:j.note,revision:j.revision,saved_at:j.at}:null;};
 const publicC=id=>{const c=comparisons.get(id);return c?{contrast:c.contrast,note:c.note,revision:c.revision,saved_at:c.at}:null;};
 const fresh=p=>{const c=comparisons.get(p.id);return Boolean(c&&p.clips.every((r,i)=>judgments.has(r.id)&&c.clip_revisions[i]===judgments.get(r.id).revision));};
 const mapChoice=(p,x)=>['unusable','ambiguous'].includes(x)?x:x===p.choice_a?'a':'b';
 const disclosure=p=>({snapshot_at:plan.snapshot_at,revealed_at:reveals.get(p.id)?.at,selection_group:p.selection_group,clips:p.clips.map(c=>{const r=source.recordings.get(c.recording_id);return {id:c.id,intended_choice:mapChoice(p,r.intended_interpretation),intended_text:r[r.intended_interpretation==='r1'?'interpretation_1':'interpretation_2'],first_two:c.votes.slice(0,2).map(x=>mapChoice(p,x)),all_votes:c.votes.map(x=>mapChoice(p,x))};})});
 const app=express();app.disable('x-powered-by');app.use((_req,res,next)=>{res.set({'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",'Cache-Control':'no-store','Referrer-Policy':'no-referrer','X-Content-Type-Options':'nosniff'});next();});
 app.use(express.json({limit:'20kb'}));app.use('/api',(req,res,next)=>req.get('authorization')===`Bearer ${token}`?next():res.status(403).json({error:'Open the private paired-review link.'}));
 app.get('/api/queue',(_req,res)=>res.json({items:plan.items.map(p=>{const r=source.recordings.get(p.clips[0].recording_id);return {id:p.id,text:r.text,category:r.ambiguity_type,choices:[{id:'a',text:r[p.choice_a==='r1'?'interpretation_1':'interpretation_2']},{id:'b',text:r[p.choice_a==='r1'?'interpretation_2':'interpretation_1']}],clips:p.clips.map(c=>({id:c.id,judgment:publicJ(c.id)})),comparison:publicC(p.id),comparison_current:fresh(p),revealed:reveals.has(p.id)};})}));
 const cache=new Map();app.get('/api/audio/:id',async(req,res,next)=>{try{const c=clips.get(req.params.id);if(!c)return res.sendStatus(404);if(!cache.has(c.id))cache.set(c.id,source.audio(c.recording_id,source.manifest.data_revision).catch(e=>{cache.delete(c.id);throw e;}));const a=await cache.get(c.id);res.type(a.mimeType).send(a.bytes);}catch(e){next(e);}});
 let writing=Promise.resolve();const serial=fn=>(req,res,next)=>{const t=writing.then(()=>fn(req,res));writing=t.catch(()=>{});t.catch(next);};
 const bad=(res,message,status=400)=>res.status(status).json({error:message});
 const noteOk=n=>typeof n==='string'&&n.length<=2000;
 app.post('/api/clip',serial(async(req,res)=>{
  const {id,revision,choice,confidence,reason='',note=''}=req.body||{},c=clips.get(id);if(!c)return res.sendStatus(404);const p=c.pair;
  if(reveals.has(p.id))return bad(res,'Judgments are locked after reveal.',409);
  if(c.id===p.clips[1].id&&!judgments.has(p.clips[0].id))return bad(res,'Save Recording 1 first.',409);
  if(revision!==(judgments.get(id)?.revision||0))return bad(res,'This judgment changed in another tab. Reload before editing.',409);
  if(!['a','b','ambiguous','unusable'].includes(choice)||!['high','medium','low'].includes(confidence)||!noteOk(note))return bad(res,'Choose an interpretation and confidence.');
  if(choice==='unusable'&&!['no_speech','disruption','cut_off','text_mismatch','other'].includes(reason))return bad(res,'Choose why the recording is unusable.');
  const interpretation=choice==='a'?p.choice_a:choice==='b'?(p.choice_a==='r1'?'r2':'r1'):choice;
  const row={type:'clip',pair_id:p.id,id,recording_id:c.recording_id,revision:revision+1,choice,interpretation,confidence,reason:choice==='unusable'?reason:null,note:note.trim(),blind:true,at:new Date().toISOString()};
  await append(row);judgments.set(id,row);res.json({judgment:publicJ(id),comparison_current:fresh(p)});
 }));
 app.post('/api/comparison',serial(async(req,res)=>{
  const {id,revision,clip_revisions,contrast,note=''}=req.body||{},p=pairs.get(id);if(!p)return res.sendStatus(404);
  if(reveals.has(id))return bad(res,'Judgments are locked after reveal.',409);
  if(!p.clips.every(c=>judgments.has(c.id)))return bad(res,'Save both recordings first.',409);
  if(revision!==(comparisons.get(id)?.revision||0)||!Array.isArray(clip_revisions)||p.clips.some((c,i)=>clip_revisions[i]!==judgments.get(c.id).revision))return bad(res,'Judgments changed. Reload before saving the comparison.',409);
  if(!['different','same','unclear','unusable'].includes(contrast)||!noteOk(note))return bad(res,'Choose how the meanings compare.');
  const row={type:'comparison',pair_id:id,revision:revision+1,clip_revisions,contrast,note:note.trim(),blind:true,at:new Date().toISOString()};await append(row);comparisons.set(id,row);res.json({comparison:publicC(id),comparison_current:true});
 }));
 app.post('/api/reveal',serial(async(req,res)=>{const p=pairs.get(req.body?.id);if(!p)return res.sendStatus(404);if(!fresh(p))return bad(res,'Save both recording judgments and an up-to-date comparison before revealing.',403);
  if(!reveals.has(p.id)){const row={type:'reveal',pair_id:p.id,clip_revisions:p.clips.map(c=>judgments.get(c.id).revision),comparison_revision:comparisons.get(p.id).revision,at:new Date().toISOString()};await append(row);reveals.set(p.id,row);}res.json(disclosure(p));}));
 app.get('/api/export',(_req,res)=>res.json({schema_version:1,kind:'paired-review-judgments',snapshot_at:plan.snapshot_at,items:plan.items.map(p=>({id:p.id,clips:p.clips.map(c=>({id:c.id,judgment:publicJ(c.id)})),comparison:publicC(p.id),comparison_current:fresh(p),revealed:reveals.has(p.id),...(reveals.has(p.id)?{disclosure:disclosure(p)}:{})}))}));
 app.use(express.static(path.join(root,'paired-audit-ui')));app.use((e,_req,res,_next)=>{console.error('Paired audit:',e.name);res.status(500).json({error:'Could not load or save. Saved judgments are preserved. Please retry.'});});return app;
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const [manifestFile,planFile,directory,port='8769']=process.argv.slice(2);if(!directory)throw Error('Usage: paired-audit.mjs MANIFEST PLAN DIRECTORY [PORT]');
 const bytes=await fs.readFile(manifestFile),plan=JSON.parse(await fs.readFile(planFile));if(digest(bytes)!==plan.manifest_sha256)throw Error('Manifest mismatch');
 const hfToken=process.env.HF_TOKEN||(await fs.readFile(path.join(os.homedir(),'.cache/huggingface/token'),'utf8')).trim();
 const source=new HfSource({repository:'oruk/oruk-ambiguity-bench-v1',token:hfToken,manifestSha256:digest(bytes)},JSON.parse(bytes));
 const tokenPath=path.join(directory,'.access-token');let token;try{token=(await fs.readFile(tokenPath,'utf8')).trim();}catch(e){if(e.code!=='ENOENT')throw e;token=crypto.randomBytes(32).toString('base64url');await fs.writeFile(tokenPath,token,{flag:'wx',mode:0o600});}
 const app=await createPairedAudit({source,plan,directory,token});app.listen(Number(port),'127.0.0.1',()=>console.log(`Paired listening: http://127.0.0.1:${port}/#token=${token}`));
}
