import fs from 'node:fs/promises';
import crypto from 'node:crypto';
import path from 'node:path';
import {sentenceKey} from '../validation-logic.mjs';
const [snapshotFile,manifestFile,directory]=process.argv.slice(2);
if(!directory)throw Error('Usage: node scripts/prepare_alternative_audit.mjs SNAPSHOT MANIFEST OUTPUT_DIRECTORY');
const bytes=await fs.readFile(manifestFile),manifest=JSON.parse(bytes),snapshot=JSON.parse(await fs.readFile(snapshotFile));
const digest=x=>crypto.createHash('sha256').update(x).digest('hex');
const byId=new Map(manifest.recordings.map(r=>[r.id,r])),votes=new Map();
// Snapshot rows are ordered by completion timestamp and assignment ID.
for(const r of snapshot.rows){if(r.status!=='completed'||r.attention_passed!==true||!r.responded_at)continue;
 const id=r.validator_id.trim().toLowerCase(),list=votes.get(r.source_recording_id)||[];
 if(!list.some(v=>v.person===id))list.push({person:id,outcome:r.unusable?'unusable':r.selected_interpretation});votes.set(r.source_recording_id,list);}
const candidates=new Map();
for(const [id,list]of votes){const r=byId.get(id);if(!r||list.length<2)continue;
 if(list.slice(0,2).some(v=>v.outcome==='unusable'||v.outcome===r.intended_interpretation))continue;
 if(list[0].outcome!==list[1].outcome)throw Error('Unexpected first-two outcomes');
 if(!candidates.has(r.ambiguity_type))candidates.set(r.ambiguity_type,[]);candidates.get(r.ambiguity_type).push(r);}
const categories=['syntactic_attachment','contrastive_focus','sarcasm','question_vs_statement'];
const seed=crypto.randomBytes(32).toString('hex'),rank=id=>digest(seed+id),selected=[],speakerCounts=new Map(),texts=new Set();
for(let round=0;round<10;round++)for(const category of categories){const list=(candidates.get(category)||[]).filter(r=>!texts.has(sentenceKey(r.text))&&!selected.some(x=>x.id===r.id));
 list.sort((a,b)=>(speakerCounts.get(a.speaker_id)||0)-(speakerCounts.get(b.speaker_id)||0)||rank(a.id).localeCompare(rank(b.id)));
 const r=list[0];if(!r)throw Error('Not enough distinct sentences for balanced sample');selected.push(r);texts.add(sentenceKey(r.text));speakerCounts.set(r.speaker_id,(speakerCounts.get(r.speaker_id)||0)+1);}
selected.sort((a,b)=>rank('order'+a.id).localeCompare(rank('order'+b.id)));
const plan={schema_version:1,kind:'alternative-meaning-blinded-audit',created_at:new Date().toISOString(),snapshot_at:snapshot.at,dataset_revision:manifest.data_revision,manifest_sha256:digest(bytes),sampling_seed:seed,
 selection:'First two independent completed attention-passing listeners both chose the alternative interpretation; 10 per category; unique sentence text; prefer different speakers; randomized presentation and A/B options.',
 items:selected.map(r=>({id:crypto.randomUUID(),recording_id:r.id,choice_a:crypto.randomInt(2)?'r1':'r2',votes:votes.get(r.id).map(v=>v.outcome)}))};
await fs.mkdir(directory,{recursive:true,mode:0o700});await fs.writeFile(path.join(directory,'audit-plan.json'),JSON.stringify(plan,null,2),{flag:'wx',mode:0o600});
console.log(JSON.stringify({count:plan.items.length,categories:Object.fromEntries(categories.map(c=>[c,selected.filter(r=>r.ambiguity_type===c).length])),distinct_speakers:speakerCounts.size,distinct_sentences:texts.size,candidate_count:[...candidates.values()].reduce((n,l)=>n+l.length,0),snapshot_at:snapshot.at}));
