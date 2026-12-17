import test from 'node:test';
import assert from 'node:assert/strict';
import {buildExpertPlan,auditExpertPlan} from '../expert-allocation.mjs';
import {attentionChecks,sessionSteps} from '../validation-logic.mjs';

test('four expert batches use minimal repeats, distinct speakers, spacing and no clip overlap',()=>{
  const rows=Array.from({length:203},(_,g)=>Array.from({length:g<57?5:g<180?4:1},(_,n)=>({id:`g${g}r${n}`,text:`Sentence ${g}`,pair_id:`p${g}`,speaker_id:`speaker${n}`,ambiguity_type:g<55?'syntactic_attachment':'sarcasm'}))).flat();
  const p=buildExpertPlan(rows,rows.map(r=>r.id),[],{}),audit=auditExpertPlan(p,rows);
  assert.equal(audit.expert_recordings,800);assert.equal(audit.repeated_sentences_per_batch.reduce((a,b)=>a+b,0),57);assert.ok(audit.minimum_intervening_recordings>=30);
  assert.deepEqual(p,buildExpertPlan(rows,rows.map(r=>r.id),[],{}));
  const bad=structuredClone(p);bad.slots[1][0]=bad.slots[0][0];assert.throws(()=>auditExpertPlan(bad,rows),/duplicate/);
  const sameSpeaker=rows.map(r=>({...r,speaker_id:'same'}));assert.throws(()=>buildExpertPlan(sameSpeaker,rows.map(r=>r.id),[],{}),/different speakers/);
  assert.throws(()=>buildExpertPlan(rows,rows.slice(0,100).map(r=>r.id),[],{}),/fit the repeat limits/);
});
test('200 recordings retain three checks and two breaks; legacy sessions unchanged',()=>{
  assert.deepEqual(attentionChecks(200).map(c=>c.after_position),[50,100,150]);
  const trials=Array.from({length:200},(_,i)=>({position:i+1,answered:i<66}));
  const breaks=sessionSteps(trials,attentionChecks(200)).filter(s=>s.kind==='break');
  assert.deepEqual(breaks.map(b=>b.after_position),[65,130]);assert.equal(breaks[0].answered,true);assert.equal(breaks[1].answered,false);
  assert.deepEqual(attentionChecks(150).map(c=>c.after_position),[40,80,120]);
});
