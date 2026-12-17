import fs from 'node:fs/promises';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
const [analysisFile,manifestFile,previousPlanFile,directory]=process.argv.slice(2);
if(!directory)throw Error('Usage: prepare_paired_audit.mjs ANALYSIS MANIFEST PREVIOUS_PLAN DIRECTORY');
const analysis=JSON.parse(await fs.readFile(analysisFile)),bytes=await fs.readFile(manifestFile),manifest=JSON.parse(bytes),prior=JSON.parse(await fs.readFile(previousPlanFile));
const source=new Map(manifest.recordings.map(r=>[r.id,r])),excluded=new Set(prior.items.map(r=>r.recording_id));
const categories=['syntactic_attachment','contrastive_focus','sarcasm','question_vs_statement'];
const candidates=analysis.details.filter(r=>['same_meaning','intended_contrast'].includes(r.result)&&!excluded.has(r.recording_r1)&&!excluded.has(r.recording_r2));
const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
let selected,seed;
for(let attempt=0;attempt<200;attempt++){
 seed=crypto.randomBytes(32).toString('hex');const rank=r=>hash(seed+r.recording_r1),speakers=new Set(),sentences=new Set(),out=[];
 // Choose the smaller control pools first, then the target pairs.
 for(const [result,n] of [['intended_contrast',2],['same_meaning',8]])for(let round=0;round<n;round++)for(const category of categories){
  const list=candidates.filter(r=>r.category===category&&r.result===result&&!speakers.has(r.speaker_id)&&!sentences.has(source.get(r.recording_r1).sentence_key)).sort((a,b)=>rank(a).localeCompare(rank(b)));
  const r=list[0];if(!r)continue;out.push(r);speakers.add(r.speaker_id);sentences.add(source.get(r.recording_r1).sentence_key);
 }
 if(out.length===40){selected=out;break;}
}
assert(selected,'Could not build a balanced sample with unique speakers and sentences');
for(const c of categories){assert.equal(selected.filter(x=>x.category===c&&x.result==='same_meaning').length,8);assert.equal(selected.filter(x=>x.category===c&&x.result==='intended_contrast').length,2);}
selected.sort((a,b)=>hash(seed+'order'+a.recording_r1).localeCompare(hash(seed+'order'+b.recording_r1)));
const plan={schema_version:1,kind:'paired-blind-audit',created_at:new Date().toISOString(),snapshot_at:analysis.snapshot_at,manifest_sha256:hash(bytes),dataset_revision:manifest.data_revision,sampling_seed:seed,
 selection:'Per category: 8 same-consensus pairs plus 2 intended-contrast controls. 40 distinct speakers and sentence texts. Excludes all clips from the earlier 40-clip audit. Random pair order, recording order and A/B mapping. No intended labels or votes until both clip judgments and pair comparison are saved.',
 items:selected.map(r=>{const clips=[{id:crypto.randomUUID(),recording_id:r.recording_r1,votes:r.votes_r1},{id:crypto.randomUUID(),recording_id:r.recording_r2,votes:r.votes_r2}];if(crypto.randomInt(2))clips.reverse();return {id:crypto.randomUUID(),choice_a:crypto.randomInt(2)?'r1':'r2',selection_group:r.result,clips};})};
await fs.mkdir(directory,{recursive:true,mode:0o700});await fs.writeFile(directory+'/paired-plan.json',JSON.stringify(plan,null,2),{flag:'wx',mode:0o600});
console.log(JSON.stringify({pairs:40,recordings:80,distinct_speakers:40,distinct_sentences:40,excluded_previous_clips:excluded.size,per_category:{same_meaning:8,controls:2},snapshot_at:analysis.snapshot_at}));
