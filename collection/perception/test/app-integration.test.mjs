import assert from "node:assert/strict";
import { once } from "node:events";
import test from "node:test";
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { PGlite } from "@electric-sql/pglite";
import { createValidationApp } from "../server.mjs";
import { digest,labelDigest,HfSource } from "../hf-source.mjs";
import { validationReport } from "../validation-report.mjs";
import {buildExpertPlan} from '../expert-allocation.mjs';

// Existing experiment tests explicitly pass the new preflight before allocation.
// Dedicated speaker-check tests below use rawPost to exercise denied entry too.
async function rawPost(base, path, data, headers = {}) {
  const r = await fetch(base + path, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body: JSON.stringify(data) });
  return { status: r.status, body: await r.json() };
}
async function checkedPost(base, path, data, headers = {}) {
  if (path === '/api/session') {
    const check = await rawPost(base, '/api/speaker-check/start', data, headers);
    if (check.status !== 200) return check;
    const passed = await rawPost(base, '/api/speaker-check/answer', {
      check_id: check.body.check_id, token: check.body.token, attempt: 1, answer: 3
    }, headers);
    assert.equal(passed.body.status, 'passed');
    data = { ...data, speaker_check_id: check.body.check_id, speaker_check_token: check.body.token };
  }
  return rawPost(base, path, data, headers);
}

function testSource(count = 5) {
  const revision='a'.repeat(40),audio=Buffer.from('original-audio');
  const recordings=Array.from({length:count},(_,i)=>{
    const r={hf_path:`data/native/audio/test${i}.wav`,audio_sha256:digest(audio),audio_bytes:audio.length,mime_type:'audio/wav',
      speaker_id:`s${i}`,pair_id:`p${i}`,ambiguity_type:i%4===0?'syntactic_attachment':'contrastive_focus',sentence_key:`sentence${i}`,text:`Sentence ${i}`,interpretation_1:`One ${i}`,interpretation_2:`Two ${i}`,
      intended_interpretation:i%2?'r1':'r2',label_status:'verified_historical_metadata',
      quality_decision:'keep',noisy_but_understandable:i%2===0,quality_evidence_sha256:'d'.repeat(64),
      label_evidence:{revision,metadata_path:'data/native/metadata.csv',metadata_sha256:'b'.repeat(64)}};
    r.label_version=labelDigest(r);r.id=digest(JSON.stringify([r.hf_path,r.audio_sha256,r.label_version,r.intended_interpretation]));return r;
  });
  return new HfSource({repository:'oruk/oruk-ambiguity-bench-v1',token:'never-expose',manifestSha256:'c'.repeat(64)},
    {schema_version:2,repository:'oruk/oruk-ambiguity-bench-v1',data_revision:revision,recordings,
      quality_evidence:{revision,metadata_path:'quality/clip-review/annotations.jsonl',metadata_sha256:'d'.repeat(64)},
      held_recordings:[{hf_path:'held.wav'}],source_metadata_sha256:{'data/native/metadata.csv':'b'.repeat(64),'quality/clip-review/annotations.jsonl':'d'.repeat(64)}},async()=>new Response(audio));
}

async function answerDueChecks(post, s, position, passes = 3) {
  s.answeredCheckIds ||= new Set();
  for (const check of s.attention_checks.filter(c => c.after_position <= position && !s.answeredCheckIds.has(c.check_id))) {
    const expected = check.sentence.includes('first') ? 'a' : 'b';
    const selected_choice = check.check_number <= passes ? expected : expected === 'a' ? 'b' : 'a';
    assert.equal((await post('/api/attention',{session_id:s.session_id,token:s.token,check_id:check.check_id,selected_choice})).status,200);
    s.answeredCheckIds.add(check.check_id);
  }
}

test('expert phase assigns four disjoint 200-clip batches and preserves legacy sessions',{timeout:120000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){const r=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);return {...r,rowCount:r.rows?.length||r.affectedRows||0};},async connect(){return {...pool,release(){}};}};
  const source=testSource(1400),servers=[];
  const serve=async settings=>{const app=await createValidationApp({source,resultsPool:pool,settings});const s=app.listen(0,'127.0.0.1');await once(s,'listening');servers.push(s);return `http://127.0.0.1:${s.address().port}`;};
  try{
    const legacyBase=await serve({}),old=(await checkedPost(legacyBase,'/api/session',{validator_id:'legacy'})).body;
    assert.equal(old.trials.length,150);
    const oldIds=new Set((await db.query('SELECT source_recording_id FROM validation_hf_assignments WHERE session_id=$1',[old.session_id])).rows.map(r=>r.source_recording_id));
    const candidates=[...source.recordings.values()].filter(r=>!oldIds.has(r.id)),pending=candidates.slice(0,1000);
    const plan=buildExpertPlan([...source.recordings.values()],pending.map(r=>r.id),candidates.slice(1000,1017).map(r=>r.id),{manifest_sha256:source.config.manifestSha256,dataset_revision:source.manifest.data_revision});
    for(const [n,outcome] of [[1,'r1'],[2,'r2']]){
      const id=`00000000-0000-4000-8000-00000000000${n}`;
      await db.query(`INSERT INTO validation_hf_sessions(id,validator_id,token_hash,dataset_revision,manifest_sha256,status,attention_passed,attention_correct,completed_at)
        VALUES ($1,$2,'test',$3,$4,'completed',TRUE,3,NOW())`,[id,`base${n}`,source.manifest.data_revision,source.config.manifestSha256]);
      await db.query(`INSERT INTO validation_hf_assignments(session_id,source_recording_id,source_audio_sha256,source_hf_path,label_version,sentence,interpretation_1,interpretation_2,source_speaker_id,pair_id,intended_interpretation,choice_a_interpretation,position,selected_choice,selected_interpretation,unusable,responded_at,ambiguity_type)
        SELECT $1,r.id,r.audio_sha256,r.hf_path,r.label_version,r.text,r.interpretation_1,r.interpretation_2,r.speaker_id,r.pair_id,r.intended_interpretation,'r1',r.position,'a',$3,FALSE,NOW(),r.ambiguity_type
        FROM jsonb_to_recordset($2::jsonb) AS r(id text,audio_sha256 text,hf_path text,label_version text,text text,interpretation_1 text,interpretation_2 text,speaker_id text,pair_id text,intended_interpretation text,position int,ambiguity_type text)`,[id,JSON.stringify(pending.map((r,i)=>({...r,position:i+1}))),outcome]);
    }
    const dir=await fs.mkdtemp(path.join(os.tmpdir(),'expert-plan-test-')),file=path.join(dir,'plan.json');await fs.writeFile(file,JSON.stringify(plan));
    const settings={ALLOCATION_MODE:'expert-200',TRIALS_PER_SESSION:'200',EXPERT_PLAN_PATH:file};
    const base=await serve(settings),start=id=>checkedPost(base,'/api/session',{validator_id:id});
    const oldCheck=(await db.query('SELECT id FROM validation_hf_speaker_checks WHERE session_id=$1',[old.session_id])).rows[0];
    const resumed=await rawPost(base,'/api/session',{validator_id:'legacy',speaker_check_id:oldCheck.id,speaker_check_token:old.token});
    assert.equal(resumed.body.trials.length,150);assert.deepEqual(resumed.body.trials.map(t=>t.assignment_id),old.trials.map(t=>t.assignment_id));
    const previewBase=await serve({...settings,PREVIEW_ONLY:'true'}),preview=await checkedPost(previewBase,'/api/session',{validator_id:'preview'});
    assert.equal(preview.body.trials.length,200);assert.equal(preview.body.is_demo,true);
    const first=(await start('Expert-One')).body;
    assert.equal(first.trials.length,200);assert.deepEqual(first.attention_checks.map(c=>c.after_position),[50,100,150]);assert.deepEqual(first.steps.filter(s=>s.kind==='break').map(s=>s.after_position),[65,130]);
    assert.equal((await start('expert-one')).status,409);
    const second=(await start('expert-two')).body;
    await db.query("UPDATE validation_hf_sessions SET status='completed',attention_passed=FALSE WHERE id=$1",[first.session_id]);
    const replacement=(await start('replacement')).body;assert.deepEqual(replacement.trials.map(t=>t.sentence),first.trials.map(t=>t.sentence));
    await db.query("UPDATE validation_hf_sessions SET updated_at=NOW()-INTERVAL '61 minutes' WHERE id=$1",[second.session_id]);
    const replacement2=(await start('replacement-two')).body;assert.deepEqual(replacement2.trials.map(t=>t.sentence),second.trials.map(t=>t.sentence));
    const third=(await start('expert-three')).body,fourth=(await start('expert-four')).body;
    assert.equal((await start('fifth')).status,409);
    const ids=(await db.query('SELECT source_recording_id FROM validation_hf_assignments WHERE session_id=ANY($1::uuid[])',[[replacement.session_id,replacement2.session_id,third.session_id,fourth.session_id]])).rows;
    assert.equal(ids.length,800);assert.equal(new Set(ids.map(r=>r.source_recording_id)).size,800);
    assert.ok(ids.every(r=>!plan.researcher_remainder.includes(r.source_recording_id)&&!plan.researcher_review.includes(r.source_recording_id)));
    const all=await db.query('SELECT COUNT(*)::int n FROM validation_hf_assignments WHERE session_id=$1',[first.session_id]);assert.equal(all.rows[0].n,200);
    for(const trial of replacement.trials){assert.equal((await rawPost(base,'/api/response',{session_id:replacement.session_id,token:replacement.token,assignment_id:trial.assignment_id,selected_choice:'a'})).status,200);await answerDueChecks((p,b)=>rawPost(base,p,b),replacement,trial.position);}
    const done=await rawPost(base,'/api/complete',{session_id:replacement.session_id,token:replacement.token});assert.match(done.body.completion_code,/^rah_999_/);
    assert.equal((await rawPost(base,'/api/complete',{session_id:replacement.session_id,token:replacement.token})).body.completion_code,done.body.completion_code);
  }finally{for(const s of servers){const closed=once(s,'close');s.close();s.closeAllConnections();await closed;}await db.close();}
});

test('balanced plan persists; preview isolation, replacements, exhaustion and tiebreakers preserve coverage',{timeout:120000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){const r=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);return {...r,rowCount:r.rows?.length||r.affectedRows||0};},async connect(){return {...pool,release(){}};}};
  const source=testSource(4519),settings={ALLOCATION_MODE:'balanced-62'};
  const app=await createValidationApp({source,resultsPool:pool,settings});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  const start=id=>checkedPost(base,'/api/session',{validator_id:id});
  let previewServer;
  try {
    const originalPlan=(await db.query('SELECT plan FROM validation_hf_allocation_plans')).rows[0].plan;
    const preview=await createValidationApp({source,resultsPool:pool,settings:{...settings,PREVIEW_ONLY:'true'}});
    assert.deepEqual((await db.query('SELECT plan FROM validation_hf_allocation_plans')).rows.map(r=>r.plan),[originalPlan],'restart reuses the persisted plan');
    previewServer=preview.listen(0,'127.0.0.1');await once(previewServer,'listening');
    const previewBase=`http://127.0.0.1:${previewServer.address().port}`;
    const demo=await checkedPost(previewBase,'/api/session',{validator_id:'preview'});
    assert.equal(demo.status,200);assert.equal(demo.body.trials.length,150);
    assert.equal((await db.query('SELECT is_demo FROM validation_hf_sessions WHERE id=$1',[demo.body.session_id])).rows[0].is_demo,true);
    const first=(await start('first')).body,second=(await start('second')).body;
    const slot=async s=>(await db.query('SELECT allocation_slot FROM validation_hf_sessions WHERE id=$1',[s.session_id])).rows[0].allocation_slot;
    assert.equal(await slot(first),0);assert.equal(await slot(second),1,'preview does not reserve real slots');
    assert.equal((await start('first')).status,409,'one real planned slot per username');
    const c=(await db.query('SELECT id FROM validation_hf_speaker_checks WHERE session_id=$1',[first.session_id])).rows[0];
    const resumed=await rawPost(base,'/api/session',{validator_id:'first',speaker_check_id:c.id,speaker_check_token:first.token});
    assert.equal(resumed.body.session_id,first.session_id);
    assert.deepEqual(resumed.body.trials.map(t=>t.assignment_id),first.trials.map(t=>t.assignment_id));
    await db.query("UPDATE validation_hf_sessions SET status='completed',attention_passed=FALSE WHERE id=$1",[first.session_id]);
    await db.query("UPDATE validation_hf_sessions SET updated_at=NOW()-INTERVAL '61 minutes' WHERE id=$1",[second.session_id]);
    const replacement0=(await start('replacement0')).body,replacement1=(await start('replacement1')).body;
    assert.equal(await slot(replacement0),0);assert.equal(await slot(replacement1),1);
    assert.deepEqual(replacement0.trials.map(t=>t.sentence),first.trials.map(t=>t.sentence));
    assert.equal((await db.query('SELECT COUNT(*)::int AS n FROM validation_hf_assignments WHERE session_id=$1',[first.session_id])).rows[0].n,150,'failed session evidence retained');
    assert.equal((await db.query('SELECT status FROM validation_hf_sessions WHERE id=$1',[second.session_id])).rows[0].status,'expired');
    for(let i=2;i<62;i++){const r=await start(`listener${i}`);assert.equal(r.status,200);assert.equal(await slot(r.body),i);}
    assert.equal((await start('too-early')).status,409,'do not overbook occupied base slots');
    // Seed passing completed outcomes to test coverage scheduling independently
    // of the response endpoint, whose full completion flow is covered below.
    await db.query(`UPDATE validation_hf_assignments SET responded_at=NOW(),selected_interpretation='r1',unusable=FALSE
      WHERE session_id IN (SELECT id FROM validation_hf_sessions WHERE status='active' AND is_demo=FALSE)`);
    await db.query("UPDATE validation_hf_sessions SET status='completed',completed_at=NOW(),attention_passed=TRUE,attention_correct=3 WHERE status='active' AND is_demo=FALSE");
    const coverage=(await db.query(`SELECT a.source_recording_id,COUNT(DISTINCT s.validator_id)::int AS n
      FROM validation_hf_assignments a JOIN validation_hf_sessions s ON s.id=a.session_id
      WHERE s.is_demo=FALSE AND s.attention_passed=TRUE GROUP BY a.source_recording_id`)).rows;
    assert.equal(coverage.length,4519);assert.ok(coverage.every(r=>r.n>=2));
    assert.equal((await start('all-resolved')).status,409);
    const two=coverage.find(r=>r.n===2);
    await db.query(`UPDATE validation_hf_assignments SET selected_interpretation='r2' WHERE id=(
      SELECT a.id FROM validation_hf_assignments a JOIN validation_hf_sessions s ON s.id=a.session_id
      WHERE a.source_recording_id=$1 AND s.is_demo=FALSE AND s.attention_passed=TRUE LIMIT 1)`,[two.source_recording_id]);
    const tie=await start('tiebreaker');assert.equal(tie.status,200);assert.equal(tie.body.trials.length,150);
    assert.equal(await slot(tie.body),null,'additional disagreement sessions do not consume a base slot');
    assert.equal((await db.query('SELECT COUNT(*)::int AS n FROM validation_hf_assignments WHERE session_id=$1 AND supplemental=FALSE',[tie.body.session_id])).rows[0].n,1);
    assert.equal((await db.query('SELECT COUNT(*)::int AS n FROM validation_hf_allocation_plans')).rows[0].n,1);
  } finally {
    if(previewServer){const closed=once(previewServer,'close');previewServer.close();previewServer.closeAllConnections();await closed;}
    const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();
  }
});

test('unusable reasons are required, persisted, immutable on retry, and distinct from interpretation votes',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){const r=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);return {...r,rowCount:r.rows?.length||r.affectedRows||0};},async connect(){return {...pool,release(){}};}};
  const app=await createValidationApp({source:testSource(6),resultsPool:pool,settings:{TRIALS_PER_SESSION:'6'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  const post=(path,data)=>checkedPost(base,path,data);
  try {
    const s=(await post('/api/session',{validator_id:'reason-test'})).body;
    const body={session_id:s.session_id,token:s.token,assignment_id:s.trials[0].assignment_id,unusable:true};
    for(const invalid of [{},{unusable_reason:'invented'},{unusable_reason:'other'},
      {unusable_reason:'other',unusable_details:'   '},{unusable_reason:'other',unusable_details:'x'.repeat(501)}]){
      assert.equal((await post('/api/response',{...body,...invalid})).status,400);
    }
    assert.equal((await db.query('SELECT responded_at FROM validation_hf_assignments WHERE id=$1',[body.assignment_id])).rows[0].responded_at,null);
    const reasons=['no_speech','disruption','cut_off','text_mismatch','other'];
    for(const [i,reason] of reasons.entries()){
      const payload={...body,assignment_id:s.trials[i].assignment_id,unusable_reason:reason,
        unusable_details:reason==='other'?'  Audio speed changes abruptly.  ':'stale text must not be saved',selected_choice:'a'};
      assert.equal((await post('/api/response',payload)).status,200);
      assert.equal((await post('/api/response',payload)).status,200);
      assert.equal((await post('/api/response',{...payload,unusable_reason:reason==='cut_off'?'no_speech':'cut_off'})).status,409);
      if(reason==='other')assert.equal((await post('/api/response',{...payload,unusable_details:'changed explanation'})).status,409);
      const row=(await db.query('SELECT * FROM validation_hf_assignments WHERE id=$1',[payload.assignment_id])).rows[0];
      assert.equal(row.unusable_reason,reason);
      assert.equal(row.unusable_details,reason==='other'?'Audio speed changes abruptly.':null);
      assert.equal(row.selected_interpretation,null);assert.equal(row.selected_choice,null);
      await answerDueChecks(post,s,s.trials[i].position);
    }
    const last=s.trials.at(-1);
    assert.equal((await post('/api/response',{...body,assignment_id:last.assignment_id,unusable:false,selected_choice:'a',unusable_reason:'other',unusable_details:'stale'})).status,200);
    const clean=(await db.query('SELECT * FROM validation_hf_assignments WHERE id=$1',[last.assignment_id])).rows[0];
    assert.equal(clean.unusable_reason,null);assert.equal(clean.unusable_details,null);assert.ok(clean.selected_interpretation);
    await answerDueChecks(post,s,last.position);
    assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).status,200);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('end-to-end demo and real assignment/save/complete on isolated embedded Postgres',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){
    const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);
    return {...result,rowCount:result.rows?.length || result.affectedRows || 0};
  },async connect(){return {...pool,release(){}};}};
  const source=testSource();
  const app=await createValidationApp({source,resultsPool:pool,settings:{TRIALS_PER_SESSION:'2'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){return checkedPost(base,path,data);}
  async function finish(s,unusable=false){
    for(const [i,t] of s.trials.entries()){
      const result=await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:t.assignment_id,selected_choice:'a',unusable:unusable&&i===0,unusable_reason:unusable&&i===0?'no_speech':null,response_ms:1200});
      assert.equal(result.status,200);
      await answerDueChecks(post,s,t.position);
    }
    const result=await post('/api/complete',{session_id:s.session_id,token:s.token});assert.equal(result.status,200);return result.body;
  }
  try{
    const health=await(await fetch(base+'/healthz')).json();assert.equal(health.eligible_recordings,5);assert.equal(health.held_recordings,1);
    const demo=(await post('/api/session',{validator_id:'test-demo',demo:true})).body;
    assert.equal(demo.trials.length,2);
    assert.equal(JSON.stringify(demo).includes('never-expose'),false);
    for(const t of demo.trials){assert.equal('intended_interpretation' in t,false);assert.equal('label_version' in t,false);assert.equal('hf_path' in t,false);}
    assert.equal((await post('/api/complete',{session_id:demo.session_id,token:demo.token})).status,409);
    const audioUrl=base+demo.trials[0].audio_url+'?session_id='+demo.session_id;
    assert.equal((await fetch(audioUrl)).status,403);
    assert.equal((await fetch(audioUrl,{headers:{'X-Validation-Token':demo.token}})).status,200);
    assert.equal((await finish(demo)).completion_code,'DEMO-COMPLETE');
    const first=(await post('/api/session',{validator_id:'worker-one'})).body;
    const result=await finish(first,true);assert.match(result.completion_code,/^rah_999_[a-f0-9]{24}$/);
    const rows=(await db.query('SELECT * FROM validation_hf_assignments WHERE session_id=$1 ORDER BY position',[first.session_id])).rows;
    assert.equal(rows[0].unusable,true);assert.equal(rows[0].selected_choice,null);assert.equal(rows[0].selected_interpretation,null);
    assert.equal(rows[1].selected_interpretation,rows[1].choice_a_interpretation);
    for(const r of rows){const original=source.recordings.get(r.source_recording_id);assert.equal(r.sentence,original.text);assert.equal(r.label_version,original.label_version);assert.equal(r.interpretation_1,original.interpretation_1);}
    const repeat=await post('/api/complete',{session_id:first.session_id,token:first.token});assert.equal(repeat.body.completion_code,result.completion_code);
    const second=(await post('/api/session',{validator_id:'worker-one'})).body;
    const secondRows=(await db.query('SELECT source_recording_id FROM validation_hf_assignments WHERE session_id=$1',[second.session_id])).rows;
    assert.ok(secondRows.every(r=>!rows.some(old=>old.source_recording_id===r.source_recording_id)));
    const demoAgain=(await post('/api/session',{validator_id:'test-demo',demo:true})).body;assert.equal(demoAgain.trials.length,2);
    const denied=await post('/api/response',{session_id:second.session_id,token:second.token,assignment_id:first.trials[0].assignment_id,selected_choice:'a',unusable:false,response_ms:100});assert.equal(denied.status,404);
    const tables=(await db.query("SELECT tablename FROM pg_tables WHERE schemaname='public'")).rows.map(r=>r.tablename).sort();
    assert.deepEqual(tables,['validation_hf_allocation_plans','validation_hf_assignments','validation_hf_attention_checks','validation_hf_sessions','validation_hf_speaker_checks']);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('default real sessions require 150 unique sentences, three checks and two breaks; incomplete batches reserve nothing',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){
    const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);
    return {...result,rowCount:result.rows?.length || result.affectedRows || 0};
  },async connect(){return {...pool,release(){}};}};
  const source=testSource(160);
  const app=await createValidationApp({source,resultsPool:pool,settings:{}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){return checkedPost(base,path,data);}
  try {
    const result=await post('/api/session',{validator_id:'sixty-listener'});
    assert.equal(result.status,200);
    const s=result.body;
    assert.equal(s.trials.length,150);
    assert.equal(s.steps.length,155);
    assert.deepEqual(s.attention_checks.map(c=>c.after_position),[40,80,120]);
    assert.deepEqual(s.steps.filter(s=>s.kind==='break').map(s=>s.after_position),[50,100]);
    assert.equal(new Set(s.trials.map(t=>t.sentence)).size,150);
    assert.equal((await db.query('SELECT protocol_version FROM validation_hf_sessions WHERE id=$1',[s.session_id])).rows[0].protocol_version,'150-attention-breaks-v1');
    const categories=s.trials.map(t=>[...source.recordings.values()].find(r=>r.pair_id===t.pair_id).ambiguity_type);
    const firstOther=categories.findIndex(c=>c!=='syntactic_attachment');
    assert.ok(categories.slice(firstOther).every(c=>c!=='syntactic_attachment'));
    for(const t of s.trials) {
      assert.equal(t.choices.length,2);
      assert.equal((await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:t.assignment_id,selected_choice:'a',response_ms:1200})).status,200);
      await answerDueChecks(post,s,t.position);
    }
    assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).status,200);
    const short=await post('/api/session',{validator_id:'sixty-listener'});
    assert.equal(short.status,409);
    assert.match(short.body.error,/full 150-recording session/);
    assert.equal((await db.query('SELECT COUNT(*)::INTEGER AS n FROM validation_hf_sessions')).rows[0].n,1);
    assert.equal((await db.query('SELECT COUNT(*)::INTEGER AS n FROM validation_hf_assignments')).rows[0].n,150);
    const demo=await post('/api/session',{validator_id:'preview',demo:true});
    assert.equal(demo.status,200);assert.equal(demo.body.trials.length,3);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('open preview needs no link key, remains diagnostic, and protects session audio',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){
    const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);
    return {...result,rowCount:result.rows?.length || result.affectedRows || 0};
  },async connect(){return {...pool,release(){}};}};
  const source=testSource(160);
  const app=await createValidationApp({source,resultsPool:pool,settings:{PREVIEW_ONLY:'true'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){return checkedPost(base,path,data);}
  try {
    assert.equal((await(await fetch(base+'/healthz')).json()).preview_only,true);
    const result=await post('/api/session',{validator_id:'preview',demo:false});
    assert.equal(result.status,200);const s=result.body;assert.equal(s.trials.length,150);
    assert.equal((await db.query('SELECT is_demo FROM validation_hf_sessions')).rows[0].is_demo,true);
    const url=base+s.trials[0].audio_url+'?session_id='+s.session_id;
    assert.equal((await fetch(url)).status,403);
    assert.equal((await fetch(url,{headers:{'X-Validation-Token':'wrong'}})).status,403);
    assert.equal((await fetch(url,{headers:{'X-Validation-Token':s.token}})).status,200);
    for(const t of s.trials) {
      assert.equal((await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:t.assignment_id,selected_choice:'a',response_ms:1000})).status,200);
      await answerDueChecks(post,s,t.position);
    }
    assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).body.completion_code,'DEMO-COMPLETE');
    assert.equal((await db.query('SELECT COUNT(*)::INTEGER AS n FROM validation_hf_sessions WHERE is_demo=FALSE')).rows[0].n,0);
    assert.equal((await post('/api/session',{validator_id:'short-preview',demo:true})).body.trials.length,3);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('adaptive assignment reserves two slots, opens one tiebreaker, preserves individual votes',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){
    const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);
    return {...result,rowCount:result.rows?.length || result.affectedRows || 0};
  },async connect(){return {...pool,release(){}};}};
  const source=testSource(1);
  const app=await createValidationApp({source,resultsPool:pool,settings:{TRIALS_PER_SESSION:'1'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){return checkedPost(base,path,data);}
  async function start(id){return post('/api/session',{validator_id:id});}
  async function finish(s,outcome){
    const a=(await db.query('SELECT * FROM validation_hf_assignments WHERE session_id=$1',[s.session_id])).rows[0];
    const body={session_id:s.session_id,token:s.token,assignment_id:a.id,unusable:outcome==='unusable',
      unusable_reason:outcome==='unusable'?'no_speech':null,
      selected_choice:outcome===a.choice_a_interpretation?'a':'b',response_ms:123};
    assert.equal((await post('/api/response',body)).status,200);
    assert.equal((await post('/api/response',body)).status,200);
    assert.equal((await post('/api/response',{...body,unusable:false,selected_choice:body.selected_choice==='a'?'b':'a'})).status,409);
    await answerDueChecks(post,s,a.position);
    const completed=await post('/api/complete',{session_id:s.session_id,token:s.token});assert.equal(completed.status,200);
    assert.equal((await post('/api/response',body)).status,200);
    assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).body.completion_code,completed.body.completion_code);
  }
  try {
    for(const outcomes of [['r1','r1'],['unusable','unusable'],['r1','r2','r2'],['unusable','r1','unusable'],['r1','r2','unusable']]) {
      await db.exec('DELETE FROM validation_hf_speaker_checks; DELETE FROM validation_hf_assignments; DELETE FROM validation_hf_sessions;');
      const one=(await start('one')).body,two=(await start('two')).body;
      assert.equal((await start('three')).status,409); // Both slots reserved, not yet completed.
      assert.equal((await start('one')).status,409); // No repeat participant.
      await finish(one,outcomes[0]);
      assert.equal((await start('three')).status,409); // Need second actual response first.
      await finish(two,outcomes[1]);
      if(outcomes.length===3) {
        const third=await start('three');assert.equal(third.status,200);
        assert.equal((await start('four')).status,409);
        await finish(third.body,outcomes[2]);
      }
      assert.equal((await start('four')).status,409);
      const rows=(await db.query(`SELECT a.*, s.validator_id,s.status,s.is_demo,s.attention_passed FROM validation_hf_assignments a
        JOIN validation_hf_sessions s ON s.id=a.session_id ORDER BY s.completed_at,a.id`)).rows;
      assert.equal(rows.length,outcomes.length);
      const report=validationReport([...source.recordings.values()],rows);
      assert.equal(report.recordings[0].ratings,outcomes.length);
      assert.equal(report.recordings[0].researcher_review,new Set(outcomes).size===3);
      assert.equal(report.recordings[0].available_slots,0);
    }
    // Expired leases release reservations, but answered sentences are not reassigned to that listener.
    await db.exec('DELETE FROM validation_hf_speaker_checks; DELETE FROM validation_hf_assignments; DELETE FROM validation_hf_sessions;');
    const stale=(await start('stale')).body;
    await start('active');
    await db.query("UPDATE validation_hf_sessions SET updated_at=NOW()-INTERVAL '2 hours' WHERE id=$1",[stale.session_id]);
    assert.equal((await start('replacement')).status,200);
    assert.equal((await post('/api/complete',{session_id:stale.session_id,token:stale.token})).status,403);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('repeat listeners cannot see the same sentence via another speaker or pair ID',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);return {...result,rowCount:result.rows?.length || result.affectedRows || 0};},async connect(){return {...pool,release(){}};}};
  const source=testSource(2);
  // A valid second recording of the same sentence with its own source identity.
  const rows=[...source.recordings.values()];rows[1].text='  SENTENCE   0  ';
  const app=await createValidationApp({source,resultsPool:pool,settings:{TRIALS_PER_SESSION:'1'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){return checkedPost(base,path,data);}
  try {
    const s=(await post('/api/session',{validator_id:'repeat'})).body;
    assert.equal((await post('/api/session',{validator_id:'repeat'})).status,409);
    await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:s.trials[0].assignment_id,unusable:true,unusable_reason:'no_speech'});
    await db.query("UPDATE validation_hf_sessions SET updated_at=NOW()-INTERVAL '2 hours' WHERE id=$1",[s.session_id]);
    assert.equal((await post('/api/session',{validator_id:'repeat'})).status,409);
    assert.equal((await post('/api/session',{validator_id:'different-person'})).status,200);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('attention thresholds, unique code prefixes, immutable checks and replacement coverage',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);return {...result,rowCount:result.rows?.length || result.affectedRows || 0};},async connect(){return {...pool,release(){}};}};
  const source=testSource(1);
  const app=await createValidationApp({source,resultsPool:pool,settings:{TRIALS_PER_SESSION:'1'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){return checkedPost(base,path,data);}
  const codes=new Set();
  try {
    for(const passes of [0,1,2,3]) {
      const started=await post('/api/session',{validator_id:`worker-${passes}`});assert.equal(started.status,200);
      const s=started.body,check=s.attention_checks[0];
      assert.equal('expected_choice' in check,false);
      assert.equal((await post('/api/attention',{session_id:s.session_id,token:s.token,check_id:check.check_id,selected_choice:'a'})).status,409);
      const row=(await db.query('SELECT * FROM validation_hf_assignments WHERE session_id=$1',[s.session_id])).rows[0];
      await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:row.id,selected_choice:row.choice_a_interpretation==='r1'?'a':'b'});
      assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).status,409);
      await answerDueChecks(post,s,1,passes);
      const saved=(await db.query('SELECT * FROM validation_hf_attention_checks WHERE id=$1',[check.check_id])).rows[0];
      const body={session_id:s.session_id,token:s.token,check_id:check.check_id,selected_choice:saved.selected_choice};
      assert.equal((await post('/api/attention',body)).status,200);
      assert.equal((await post('/api/attention',{...body,selected_choice:saved.selected_choice==='a'?'b':'a'})).status,409);
      const completed=await post('/api/complete',{session_id:s.session_id,token:s.token});assert.equal(completed.status,200);
      const code=completed.body.completion_code;
      assert.match(code,passes>=2?/^rah_999_[a-f0-9]{24}$/:/^rah_000_[a-f0-9]{24}$/);
      assert.ok(!codes.has(code));codes.add(code);
      assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).body.completion_code,code);
      const session=(await db.query('SELECT * FROM validation_hf_sessions WHERE id=$1',[s.session_id])).rows[0];
      assert.equal(session.attention_passed,passes>=2);assert.equal(session.attention_correct,passes);
    }
    const rows=(await db.query(`SELECT a.*,s.validator_id,s.status,s.is_demo,s.attention_passed FROM validation_hf_assignments a
      JOIN validation_hf_sessions s ON s.id=a.session_id ORDER BY s.completed_at,a.id`)).rows;
    assert.equal(rows.length,4); // Failed workers' raw ratings are preserved.
    const report=validationReport([...source.recordings.values()],rows);
    assert.equal(report.recordings[0].ratings,2);
    assert.equal(report.recordings[0].consensus,'r1');
    assert.equal((await post('/api/session',{validator_id:'no-more-needed'})).status,409);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});

test('one remaining tiebreaker starts a full 75-recording session with 74 marked extra votes',{timeout:30000},async()=>{
  const db=new PGlite();await db.waitReady;
  const pool={async query(sql,params){const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);return {...result,rowCount:result.rows?.length || result.affectedRows || 0};},async connect(){return {...pool,release(){}};}};
  const source=testSource(75);
  const app=await createValidationApp({source,resultsPool:pool,settings:{TRIALS_PER_SESSION:'75'}});
  const server=app.listen(0,'127.0.0.1');await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function start(id){return checkedPost(base,'/api/session',{validator_id:id});}
  try {
    // Seed two completed passing listener histories. Scoring is exercised in the threshold test above.
    for(const id of ['one','two']) {
      const result=await start(id);assert.equal(result.status,200);
      await db.query("UPDATE validation_hf_assignments SET responded_at=NOW(),selected_interpretation='r1',unusable=FALSE WHERE session_id=$1",[result.body.session_id]);
      if(id==='two') await db.query("UPDATE validation_hf_assignments SET selected_interpretation='r2' WHERE session_id=$1 AND position=1",[result.body.session_id]);
      await db.query("UPDATE validation_hf_sessions SET status='completed',completed_at=NOW(),attention_passed=TRUE,attention_correct=3 WHERE id=$1",[result.body.session_id]);
    }
    const third=await start('three');assert.equal(third.status,200);
    assert.equal(third.body.trials.length,75);
    assert.equal(third.body.attention_checks.length,3);
    const saved=(await db.query('SELECT * FROM validation_hf_assignments WHERE session_id=$1',[third.body.session_id])).rows;
    assert.equal(saved.filter(r=>r.supplemental).length,74);
    assert.equal(new Set(saved.map(r=>r.sentence)).size,75);
    // The outstanding slot is now reserved. Do not create all-extra sessions.
    assert.equal((await start('four')).status,409);
  } finally {const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close();}
});
