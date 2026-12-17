import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {once} from 'node:events';
import {createResearcherReview,validateResearcherAnswer} from '../researcher-review.mjs';

test('researcher review is private, blinded, durable, versioned and independent of participant data',async()=>{
  const directory=await fs.mkdtemp(path.join(os.tmpdir(),'researcher-review-test-'));
  const r={id:'a',text:'Sentence',ambiguity_type:'sarcasm',interpretation_1:'Meaning 1',interpretation_2:'Meaning 2',intended_interpretation:'r2'};
  const source={recordings:new Map([['a',r]]),manifest:{data_revision:'test'},config:{manifestSha256:'test'},audio:async()=>({bytes:Buffer.from('audio'),mimeType:'audio/wav'})};
  const plan={researcher_review:['a'],researcher_remainder:[],snapshot_at:'test'};
  const start=async()=>{const app=await createResearcherReview({source,plan,directory,token:'private'});const server=app.listen(0,'127.0.0.1');await once(server,'listening');return server;};
  let server=await start();const url=()=>`http://127.0.0.1:${server.address().port}`;
  const headers={Authorization:'Bearer private','Content-Type':'application/json'};
  const post=data=>fetch(url()+'/api/annotation',{method:'POST',headers,body:JSON.stringify(data)});
  const close=async()=>{const closed=once(server,'close');server.close();server.closeAllConnections();await closed;};
  try{
    assert.equal((await fetch(url()+'/api/queue')).status,403);
    const q=await (await fetch(url()+'/api/queue',{headers})).json();assert.equal(q.queues.researcher_review.length,1);assert.equal(JSON.stringify(q).includes('intended_interpretation'),false);
    assert.equal((await fetch(url()+'/api/audio/other',{headers})).status,404);
    assert.equal(await(await fetch(url()+'/api/audio/a',{headers})).text(),'audio');
    const answer={usability:'yes',interpretation:'r1',confidence:'high',note:'Rising intonation.'};
    assert.equal((await post({recording_id:'a',revision:0,answer})).status,200);
    assert.equal((await post({recording_id:'a',revision:0,answer})).status,409);
    assert.equal((await post({recording_id:'a',revision:1,answer:{...answer,confidence:''}})).status,400);
    await close();server=await start();
    const saved=(await(await fetch(url()+'/api/queue',{headers})).json()).queues.researcher_review[0].annotation;
    assert.equal(saved.revision,1);assert.equal(saved.interpretation,'r1');assert.equal(saved.outcome,'usable_clear');
    assert.equal((await post({recording_id:'a',revision:1,answer:{...answer,interpretation:'ambiguous'}})).status,200);
    const journal=(await fs.readFile(path.join(directory,'researcher-annotations.jsonl'),'utf8')).trim().split('\n');assert.equal(journal.length,2);assert.equal(JSON.parse(journal[0]).interpretation,'r1');
    assert.equal(r.intended_interpretation,'r2');
  }finally{await close();}
});
test('unusable requires reason; ambiguous is not silently relabelled or excluded',()=>{
  assert.throws(()=>validateResearcherAnswer({usability:'no',confidence:'high',note:'Silent'}),/audio problem/);
  assert.equal(validateResearcherAnswer({usability:'yes',interpretation:'ambiguous',confidence:'low',note:'Both plausible'}).outcome,'usable_ambiguous');
  assert.equal(validateResearcherAnswer({usability:'no',reason:'no_speech',interpretation:'r1',confidence:'high',note:'Silent'}).interpretation,null);
});
