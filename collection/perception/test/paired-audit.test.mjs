import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {once} from 'node:events';
import {createPairedAudit} from '../paired-audit.mjs';
test('paired audit preserves blind judgments, gates disclosure, rejects stale edits, restores progress',async()=>{
 const directory=await fs.mkdtemp(path.join(os.tmpdir(),'paired-audit-test-'));
 const common={speaker_id:'secret-speaker',pair_id:'secret-pair',text:'Test sentence',ambiguity_type:'sarcasm',interpretation_1:'Genuine',interpretation_2:'Sarcastic'};
 const records=[{...common,id:'secret-recording-1',intended_interpretation:'r1'},{...common,id:'secret-recording-2',intended_interpretation:'r2'}];
 const source={recordings:new Map(records.map(r=>[r.id,r])),manifest:{data_revision:'rev'},audio:async()=>({bytes:Buffer.from('audio'),mimeType:'audio/wav'})};
 const plan={snapshot_at:'2026-10-14',items:[{id:'opaque-pair',choice_a:'r2',selection_group:'same_meaning',clips:[{id:'clip-one',recording_id:records[1].id,votes:['r1','r1']},{id:'clip-two',recording_id:records[0].id,votes:['r1','r1']}]}]};
 let server;
 const start=async()=>{server=(await createPairedAudit({source,plan,directory,token:'secret'})).listen(0,'127.0.0.1');await once(server,'listening');};
 const close=async()=>{const p=once(server,'close');server.close();server.closeAllConnections();await p;};
 const headers={Authorization:'Bearer secret','Content-Type':'application/json'},url=()=>`http://127.0.0.1:${server.address().port}`;
 const get=p=>fetch(url()+p,{headers}),post=(p,b)=>fetch(url()+p,{headers,method:'POST',body:JSON.stringify(b)});
 const first={id:'clip-one',revision:0,choice:'a',confidence:'high'},second={...first,id:'clip-two',choice:'b'};
 await start();try{
  assert.equal((await fetch(url()+'/api/queue')).status,403);
  const queue=await(await get('/api/queue')).json();assert(!/secret-|intended|votes|same_meaning/.test(JSON.stringify(queue)));assert.equal(queue.items[0].choices[0].text,'Sarcastic');
  assert.equal((await post('/api/reveal',{id:'opaque-pair'})).status,403);
  assert.equal((await post('/api/clip',second)).status,409);
  assert.equal((await post('/api/clip',{...first,choice:'unusable'})).status,400);
  assert.equal((await post('/api/clip',first)).status,200);
  assert.equal((await post('/api/clip',first)).status,409);
  assert.equal((await post('/api/reveal',{id:'opaque-pair'})).status,403);
  assert.equal((await post('/api/clip',second)).status,200);
  assert.equal((await post('/api/reveal',{id:'opaque-pair'})).status,403);
  const comparison={id:'opaque-pair',revision:0,clip_revisions:[1,1],contrast:'different',note:'Different meanings.'};
  assert.equal((await post('/api/comparison',{...comparison,clip_revisions:[0,1]})).status,409);
  assert.equal((await post('/api/comparison',comparison)).status,200);
  assert(!/intended|votes|same_meaning|secret-recording/.test(JSON.stringify(await(await get('/api/export')).json())));
  // A revised clip invalidates the saved comparison until explicitly resaved.
  assert.equal((await post('/api/clip',{...first,revision:1,confidence:'medium'})).status,200);
  assert.equal((await post('/api/reveal',{id:'opaque-pair'})).status,403);
  assert.equal((await post('/api/comparison',{...comparison,revision:1,clip_revisions:[2,1]})).status,200);
  await close();await start();const restored=(await(await get('/api/queue')).json()).items[0];assert(restored.comparison_current);assert.equal(restored.clips[0].judgment.confidence,'medium');assert(!restored.revealed);
  assert.equal(await(await get('/api/audio/clip-one')).text(),'audio');assert.equal((await get('/api/audio/unknown')).status,404);
  const d=await(await post('/api/reveal',{id:'opaque-pair'})).json();assert.equal(d.clips[0].intended_choice,'a');assert.equal(d.clips[1].intended_choice,'b');assert.deepEqual(d.clips[0].first_two,['b','b']);assert.equal(d.selection_group,'same_meaning');
  assert.equal((await post('/api/clip',{...first,revision:2})).status,409);assert.equal((await post('/api/comparison',{...comparison,revision:2,clip_revisions:[2,1]})).status,409);
  await close();await start();assert.equal((await(await get('/api/queue')).json()).items[0].revealed,true);
  const events=(await fs.readFile(path.join(directory,'paired-events.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);assert.equal(events.length,6);assert.equal(events[0].interpretation,'r2');assert.equal(events[1].interpretation,'r1');assert(events.filter(x=>x.type!=='reveal').every(x=>x.blind));
 }finally{await close();}
});
