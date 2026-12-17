import test from 'node:test';import assert from 'node:assert/strict';import fs from 'node:fs/promises';import os from 'node:os';import path from 'node:path';import {once} from 'node:events';
import {createAlternativeAudit} from '../alternative-audit.mjs';
test('audit hides labels and votes until durable blind judgment, locks after reveal, and survives restart',async()=>{
 const directory=await fs.mkdtemp(path.join(os.tmpdir(),'alternative-audit-test-'));
 const r={id:'secret-source-id',text:'Sentence',ambiguity_type:'sarcasm',interpretation_1:'First meaning',interpretation_2:'Second meaning',intended_interpretation:'r1'};
 const source={recordings:new Map([[r.id,r]]),audio:async()=>({bytes:Buffer.from('audio'),mimeType:'audio/wav'}),manifest:{data_revision:'rev'},config:{manifestSha256:'sha'}};
 const plan={items:[{id:'opaque-id',recording_id:r.id,choice_a:'r2',votes:['r2','r2','r1']}],manifest_sha256:'sha',dataset_revision:'rev',snapshot_at:'snapshot'};
 let server;const start=async()=>{server=(await createAlternativeAudit({source,plan,directory,token:'private'})).listen(0,'127.0.0.1');await once(server,'listening');};await start();
 const headers={Authorization:'Bearer private','Content-Type':'application/json'},url=()=>`http://127.0.0.1:${server.address().port}`;
 const get=p=>fetch(url()+p,{headers}),post=(p,b)=>fetch(url()+p,{method:'POST',headers,body:JSON.stringify(b)});
 const close=async()=>{const p=once(server,'close');server.close();server.closeAllConnections();await p;};
 try{
  assert.equal((await fetch(url()+'/api/queue')).status,403);
  const queue=await(await get('/api/queue')).json();const text=JSON.stringify(queue);assert.equal(/intended|votes|secret-source-id/.test(text),false);assert.equal(queue.items[0].choices[0].text,'Second meaning');
  assert.equal((await post('/api/reveal',{id:'opaque-id'})).status,403);
  assert.equal((await get('/api/audio/other')).status,404);assert.equal(await(await get('/api/audio/opaque-id')).text(),'audio');
  assert.equal((await post('/api/judgment',{id:'opaque-id',revision:0,choice:'a'})).status,400);
  const answer={id:'opaque-id',revision:0,choice:'a',confidence:'high',note:'Clear falling pitch.'};
  assert.equal((await post('/api/judgment',answer)).status,200);assert.equal((await post('/api/judgment',answer)).status,409);
  assert.equal(/intended|votes/.test(JSON.stringify(await(await get('/api/export')).json())),false);
  await close();await start();const restored=await(await get('/api/queue')).json();assert.equal(restored.items[0].judgment.choice,'a');assert.equal(restored.items[0].revealed,false);
  const reveal=await(await post('/api/reveal',{id:'opaque-id'})).json();assert.equal(reveal.intended_choice,'b');assert.equal(reveal.intended_text,'First meaning');assert.deepEqual(reveal.first_two,['a','a']);assert.deepEqual(reveal.all_votes,['a','a','b']);
  assert.equal((await post('/api/judgment',{...answer,revision:1,choice:'b'})).status,409);
  await close();await start();assert.equal((await(await get('/api/queue')).json()).items[0].revealed,true);
  const events=(await fs.readFile(path.join(directory,'audit-events.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);assert.equal(events.length,2);assert.equal(events[0].interpretation,'r2');assert.equal(events[0].blind,true);assert.equal(events[1].type,'reveal');
  assert.equal(r.intended_interpretation,'r1');
 }finally{await close();}
});
