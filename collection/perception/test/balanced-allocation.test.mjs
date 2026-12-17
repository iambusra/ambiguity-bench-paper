import assert from 'node:assert/strict';
import test from 'node:test';
import { buildBalancedPlan, auditBalancedPlan } from '../balanced-allocation.mjs';

function fixture() {
  const sizes = [34,30,30,...Array(270).fill(16),...Array(7).fill(15)];
  return sizes.flatMap((n,g)=>Array.from({length:n},(_,i)=>({id:`${g}-${i}`,pair_id:`p${g}`,
    text:`Sentence ${g}`,speaker_id:`speaker${Math.floor(i/2)}`,
    ambiguity_type:g>2&&g%4===0?'syntactic_attachment':'sarcasm'})));
}

test('balanced plan covers 4519 clips with 62 complete listeners and only six repeated sentences',()=>{
  const rows=fixture();assert.equal(rows.length,4519);
  const plan=buildBalancedPlan(rows,'test-seed');
  const audit=auditBalancedPlan(plan,rows);
  assert.equal(audit.judgments,9300);assert.equal(audit.extra_ratings,262);
  assert.equal(audit.repeated_sentences,6);assert.equal(audit.listeners_with_repeat,6);
  assert.ok(audit.minimum_intervening_recordings>=30);
  assert.deepEqual(buildBalancedPlan(rows,'test-seed'),plan,'deterministic reconstruction');
  assert.notDeepEqual(buildBalancedPlan(rows,'different-seed').slots,plan.slots);
  const broken=structuredClone(plan);broken.slots[0][1]=broken.slots[0][0];
  assert.throws(()=>auditBalancedPlan(broken,rows),/duplicated recording/);
  assert.throws(()=>buildBalancedPlan([...rows,...Array.from({length:132},(_,i)=>({...rows[i],id:`extra${i}`}))],'too-big'),/capacity/);
});

test('audit rejects same-speaker repeats, insufficient spacing and missing independent coverage',()=>{
  const rows=fixture();const plan=buildBalancedPlan(rows,'audit-seed');
  const repeated=plan.slots.find(slot=>new Set(slot.map(e=>rows.find(r=>r.id===e.id).text)).size<150);
  const seen=new Map();let first,second;
  repeated.forEach((e,i)=>{const r=rows.find(r=>r.id===e.id);if(seen.has(r.text)){first=seen.get(r.text);second=i;}else seen.set(r.text,i);});
  const changedRows=rows.map(r=>({...r}));
  changedRows.find(r=>r.id===repeated[second].id).speaker_id=changedRows.find(r=>r.id===repeated[first].id).speaker_id;
  assert.throws(()=>auditBalancedPlan(plan,changedRows),/same speaker/);
  const close=structuredClone(plan), slot=close.slots[plan.slots.indexOf(repeated)];
  [slot[first+1],slot[second]]=[slot[second],slot[first+1]];
  assert.throws(()=>auditBalancedPlan(close,rows),/intervening/);
  const missing=structuredClone(plan);missing.slots[0].find(e=>!e.supplemental).supplemental=true;
  assert.throws(()=>auditBalancedPlan(missing,rows),/two distinct base listeners/);
});
