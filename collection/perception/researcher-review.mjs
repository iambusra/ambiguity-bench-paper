import express from 'express';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {HfSource,digest} from './hf-source.mjs';

const root=path.dirname(fileURLToPath(import.meta.url));
export function validateResearcherAnswer(value) {
  const {usability,reason,interpretation,confidence,note}=value || {};
  if(!['yes','no','unsure'].includes(usability))throw Error('Choose whether the recording can be evaluated.');
  if(usability!=='yes'&&!['no_speech','disruption','cut_off','text_mismatch','other'].includes(reason))throw Error('Select the audio problem.');
  if(usability==='yes'&&!['r1','r2','ambiguous'].includes(interpretation))throw Error('Select a meaning or ambiguous.');
  if(!['high','medium','low'].includes(confidence))throw Error('Select your confidence.');
  if(typeof note!=='string'||!note.trim()||note.trim().length>2000)throw Error('Add a short justification, up to 2,000 characters.');
  return {usability,reason:usability==='yes'?null:reason,interpretation:usability==='yes'?interpretation:null,confidence,note:note.trim(),
    outcome:usability==='no'?'unusable':usability==='unsure'?'needs_another_reviewer':interpretation==='ambiguous'?'usable_ambiguous':'usable_clear'};
}

export async function createResearcherReview({source,plan,directory,token}) {
  const reviewIds=new Set([...plan.researcher_review,...plan.researcher_remainder]);
  const latest=new Map(),journal=path.join(directory,'researcher-annotations.jsonl');
  await fs.mkdir(directory,{recursive:true,mode:0o700});
  let text='';try{text=await fs.readFile(journal,'utf8');}catch(e){if(e.code!=='ENOENT')throw e;}
  for(const line of text.split('\n').filter(Boolean)){const r=JSON.parse(line);latest.set(r.recording_id,r);}
  const app=express();app.disable('x-powered-by');
  app.use((req,res,next)=>{res.set({'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",'Referrer-Policy':'no-referrer','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});next();});
  app.use(express.json({limit:'16kb'}));
  app.use('/api',(req,res,next)=>{if(req.get('authorization')!==`Bearer ${token}`)return res.status(403).json({error:'Open the private local review link.'});next();});
  const view=id=>{const r=source.recordings.get(id);if(!r)throw Error('Unknown researcher recording');return {id,text:r.text,category:r.ambiguity_type,
    choices:[{id:'r1',text:r.interpretation_1},{id:'r2',text:r.interpretation_2}],annotation:latest.get(id)||null};};
  app.get('/api/queue',(_req,res)=>res.json({snapshot_at:plan.snapshot_at,queues:{researcher_review:plan.researcher_review.map(view),researcher_remainder:plan.researcher_remainder.map(view)}}));
  app.get('/api/audio/:id',async(req,res,next)=>{try{if(!reviewIds.has(req.params.id))return res.sendStatus(404);const audio=await source.audio(req.params.id,source.manifest.data_revision);res.type(audio.mimeType).send(audio.bytes);}catch(e){next(e);}});
  let writing=Promise.resolve();
  app.post('/api/annotation',(req,res,next)=>{
    const operation=writing.then(async()=>{const {recording_id,revision,answer}=req.body||{};
      if(!reviewIds.has(recording_id))return res.status(404).json({error:'Recording is not in this review queue.'});
      const previous=latest.get(recording_id);if(revision!==(previous?.revision||0))return res.status(409).json({error:'This annotation changed in another tab. Reload before editing.'});
      let fields;try{fields=validateResearcherAnswer(answer);}catch(e){return res.status(400).json({error:e.message});}
      const row={recording_id,revision:revision+1,reviewer:'researcher',review_type:plan.researcher_review.includes(recording_id)?'three_way_adjudication':'remaining_tiebreaker',
        dataset_revision:source.manifest.data_revision,manifest_sha256:source.config.manifestSha256,reviewed_at:new Date().toISOString(),...fields};
      const file=await fs.open(journal,'a',0o600);try{await file.writeFile(JSON.stringify(row)+'\n');await file.sync();}finally{await file.close();}
      latest.set(recording_id,row);res.json({ok:true,annotation:row});
    });writing=operation.catch(()=>{});operation.catch(next);
  });
  app.get('/api/export',(_req,res)=>res.json({schema_version:1,annotations:[...latest.values()]}));
  app.use(express.static(path.join(root,'researcher-ui')));
  app.use((error,_req,res,_next)=>{console.error('Researcher review error:',error.name);res.status(500).json({error:'Could not load or save this item. Your previous annotations are preserved. Retry or contact the study team.'});});
  return app;
}

if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [manifestFile,planFile,directory,port='8767']=process.argv.slice(2);
  if(!directory)throw Error('Usage: node researcher-review.mjs MANIFEST PLAN OUTPUT_DIRECTORY [PORT]');
  const bytes=await fs.readFile(manifestFile),plan=JSON.parse(await fs.readFile(planFile,'utf8'));
  if(digest(bytes)!==plan.manifest_sha256)throw Error('Researcher manifest mismatch');
  const hfToken=process.env.HF_TOKEN||(await fs.readFile(path.join(os.homedir(),'.cache/huggingface/token'),'utf8')).trim();
  const source=new HfSource({repository:'oruk/oruk-ambiguity-bench-v1',token:hfToken,manifestSha256:digest(bytes)},JSON.parse(bytes));
  const token=crypto.randomBytes(32).toString('base64url');
  const app=await createResearcherReview({source,plan,directory,token});
  app.listen(Number(port),'127.0.0.1',()=>console.log(`Researcher review: http://127.0.0.1:${port}/#token=${token}`));
}
