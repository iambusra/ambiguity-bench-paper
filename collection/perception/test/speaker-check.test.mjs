import assert from 'node:assert/strict';
import { once } from 'node:events';
import test from 'node:test';
import { PGlite } from '@electric-sql/pglite';
import { createValidationApp } from '../server.mjs';

test('speaker check: first pass, retry pass, terminal failure, persisted unique codes, and allocation gate', {timeout:30000}, async () => {
  const db=new PGlite(); await db.waitReady;
  const pool={async query(sql,params){
    const result=params===undefined?(await db.exec(sql)).at(-1):await db.query(sql,params);
    return {...result,rowCount:result.rows?.length || result.affectedRows || 0};
  },async connect(){return {...pool,release(){}};}};
  const source={manifest:{schema_version:2,data_revision:'a'.repeat(40),held_recordings:[]},config:{manifestSha256:'b'.repeat(64)},
    recordings:new Map([['r',{id:'r',speaker_id:'s',pair_id:'p',ambiguity_type:'syntactic_attachment',text:'The sentence',
      intended_interpretation:'r1',audio_sha256:'c'.repeat(64),hf_path:'a.wav',label_version:'v1',interpretation_1:'One',interpretation_2:'Two'}]])};
  const app=await createValidationApp({source,resultsPool:pool,settings:{TRIALS_PER_SESSION:'1'}});
  const server=app.listen(0,'127.0.0.1'); await once(server,'listening');
  const base=`http://127.0.0.1:${server.address().port}`;
  async function post(path,data){const r=await fetch(base+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});return {status:r.status,body:await r.json()};}
  async function begin(validator_id,demo=false){return (await post('/api/speaker-check/start',{validator_id,demo})).body;}
  const answer=(c,attempt,value)=>post('/api/speaker-check/answer',{check_id:c.check_id,token:c.token,attempt,answer:value});
  const enter=(c,validator_id,demo=false)=>post('/api/session',{validator_id,demo,speaker_check_id:c.check_id,speaker_check_token:c.token});
  try {
    assert.equal((await post('/api/session',{validator_id:'bypass'})).status,403);
    const c=await begin('failed');
    assert.equal((await enter(c,'failed')).status,403);
    assert.equal((await answer(c,2,2)).status,409,'cannot skip the first attempt');
    assert.equal((await answer(c,1,0)).status,400);
    assert.equal((await answer({...c,token:'wrong'},1,3)).status,403);
    const first=await answer(c,1,1);
    assert.equal(first.body.status,'pending'); assert.equal(first.body.attempt,2);
    assert.equal((await answer(c,1,1)).body.status,'pending','network retry does not consume attempt 2');
    assert.equal((await answer(c,1,3)).status,409,'cannot change a saved answer');
    const failed=await answer(c,2,3);
    assert.equal(failed.body.status,'failed'); assert.match(failed.body.completion_code,/^rah_111_[a-f0-9]{24}$/);
    assert.equal((await answer(c,2,3)).body.completion_code,failed.body.completion_code);
    assert.equal((await answer(c,2,2)).status,409,'cannot overturn terminal failure');
    assert.equal((await enter(c,'failed')).status,403);
    const count=await db.query('SELECT COUNT(*)::INTEGER AS n FROM validation_hf_assignments');
    assert.equal(count.rows[0].n,0,'failures reserve no recordings');
    assert.equal((await db.query('SELECT COUNT(*)::INTEGER AS n FROM validation_hf_sessions')).rows[0].n,0);
    const saved=(await db.query('SELECT * FROM validation_hf_speaker_checks WHERE id=$1',[c.check_id])).rows[0];
    assert.equal(saved.first_answer,1); assert.equal(saved.second_answer,3);
    assert.equal(saved.completion_code,failed.body.completion_code); assert.equal(saved.is_demo,false);
    const demo=await begin('preview-failed',true); await answer(demo,1,2);
    const demoFailed=await answer(demo,2,1);
    assert.equal(demoFailed.body.is_demo,true); assert.match(demoFailed.body.completion_code,/^rah_111_/);
    assert.notEqual(demoFailed.body.completion_code,failed.body.completion_code);
    const retry=await begin('retry-pass'); await answer(retry,1,2);
    assert.equal((await answer(retry,2,2)).body.status,'passed');
    assert.equal((await enter(retry,'another-user')).status,403);
    assert.equal((await enter(retry,'retry-pass',true)).status,403);
    const session=await enter(retry,'retry-pass'); assert.equal(session.status,200);
    assert.equal(session.body.trials.length,1);
    const repeated=await enter(retry,'retry-pass'); assert.equal(repeated.body.session_id,session.body.session_id);
    assert.equal((await db.query('SELECT COUNT(*)::INTEGER AS n FROM validation_hf_assignments')).rows[0].n,1);
    const s=session.body;
    assert.equal(s.steps[0].answered,false);
    assert.equal((await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:s.trials[0].assignment_id,selected_choice:'a'})).status,200);
    const resumed=(await enter(retry,'retry-pass')).body;
    assert.equal(resumed.steps[0].answered,true,'resume reports saved recording without overwriting it');
    assert.equal(resumed.steps[1].answered,false,'pending attention check remains pending');
    assert.equal((await post('/api/response',{session_id:s.session_id,token:s.token,assignment_id:s.trials[0].assignment_id,selected_choice:'b'})).status,409);
    for(const check of s.attention_checks){
      assert.equal((await post('/api/attention',{session_id:s.session_id,token:s.token,check_id:check.check_id,selected_choice:check.sentence.includes('first')?'a':'b'})).status,200);
    }
    const done=await post('/api/complete',{session_id:s.session_id,token:s.token});
    assert.equal(done.status,200);
    const completedResume=await enter(retry,'retry-pass');
    assert.equal(completedResume.status,200);
    assert.equal(completedResume.body.steps.every(step=>step.answered),true);
    assert.equal((await post('/api/complete',{session_id:s.session_id,token:s.token})).body.completion_code,done.body.completion_code);
    const direct=await begin('first-pass',true);
    assert.equal((await answer(direct,1,3)).body.status,'passed');
    assert.equal((await answer(direct,2,2)).status,409);
    assert.equal((await enter(direct,'first-pass',true)).status,200);
    const anonymous=await begin(undefined,true);
    assert.equal((await db.query('SELECT validator_id FROM validation_hf_speaker_checks WHERE id=$1',[anonymous.check_id])).rows[0].validator_id,null);
    assert.equal((await answer(anonymous,1,3)).body.status,'passed');
    assert.equal((await enter(anonymous,'',true)).status,400,'username required at allocation');
    assert.equal((await enter(anonymous,'later-username',true)).status,200);
    assert.equal((await db.query('SELECT validator_id FROM validation_hf_speaker_checks WHERE id=$1',[anonymous.check_id])).rows[0].validator_id,'later-username');
    assert.equal((await enter(anonymous,'changed-username',true)).status,403,'bound check cannot be reassigned');
    const anonymousFail=await begin(undefined,true);
    await answer(anonymousFail,1,1);
    assert.match((await answer(anonymousFail,2,3)).body.completion_code,/^rah_111_/);
  } finally { const closed=once(server,'close');server.close();server.closeAllConnections();await closed;await db.close(); }
});
