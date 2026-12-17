import assert from "node:assert/strict";
import test from "node:test";
import { attentionChecks, interpretationForChoice, orderRecordings, publicTrial, selectRecordings, summarizeJudgments, recordingStates, sessionSteps } from "../validation-logic.mjs";

const state = (...outcomes) => summarizeJudgments(outcomes.map((outcome, i) => ({ validator_id: `v${i}`, outcome })));

test("choice mapping stays server-side and reverses correctly", () => {
  assert.equal(interpretationForChoice("r1", "a"), "r1");
  assert.equal(interpretationForChoice("r1", "b"), "r2");
  assert.equal(interpretationForChoice("r2", "a"), "r2");
  assert.equal(interpretationForChoice("r2", "b"), "r1");
  assert.equal(interpretationForChoice("r1", null), null);
});

test("public trials use the saved exact options and omit the intended interpretation", () => {
  const trial = publicTrial({
    id: 19,
    position: 2,
    pair_id: "pair_1",
    intended_interpretation: "r2",
    choice_a_interpretation: "r1",
    sentence: "ambiguous sentence",
    interpretation_1: "meaning one",
    interpretation_2: "meaning two",
    source_hf_path: "private.wav",
    source_audio_sha256: "hidden",
  });
  assert.deepEqual(trial.choices, [
    { id: "a", text: "meaning one" },
    { id: "b", text: "meaning two" },
  ]);
  assert.equal("intended_interpretation" in trial, false);
  assert.equal("source_hf_path" in trial, false);
  assert.equal("source_audio_sha256" in trial, false);
});

test("reused pair IDs keep their own label versions instead of using one global pair map", () => {
  const base={id:1,position:1,pair_id:"same",choice_a_interpretation:"r2",sentence:"same sentence"};
  const old=publicTrial({...base,interpretation_1:"old one",interpretation_2:"old two"});
  const newer=publicTrial({...base,interpretation_1:"new one",interpretation_2:"new two"});
  assert.equal(old.choices[0].text,"old two");
  assert.equal(newer.choices[0].text,"new two");
});

test("a session does not repeat the same sentence under renamed pair IDs", () => {
  const rows=[{id:"a",pair_id:"old",speaker_id:"s1",sentence_key:"identical"},
    {id:"b",pair_id:"new",speaker_id:"s2",sentence_key:"identical"}];
  assert.equal(selectRecordings(rows,new Map(),20,false,()=>0).length,1);
});

test("assignment prioritizes under-reviewed recordings and unique pairs", () => {
  const recordings = [
    { id: 1, pair_id: "p1", speaker_id: "s1" },
    { id: 2, pair_id: "p2", speaker_id: "s2" },
    { id: 3, pair_id: "p3", speaker_id: "s3" },
    { id: 4, pair_id: "p1", speaker_id: "s4" },
  ];
  const counts = new Map([["1", state("r1")], ["2", state()], ["3", state("r2", "r2")], ["4", state()]]);
  const selected = selectRecordings(recordings, counts, 2, false, () => 0);
  assert.deepEqual(selected.map((row) => row.id), [2, 4]);
  assert.equal(new Set(selected.map((row) => row.pair_id)).size, selected.length);
});

test("demo assignments do not stop at the judgment target", () => {
  const recordings = [{ id: 1, pair_id: "p1", speaker_id: "s1" }];
  const counts = new Map([["1", state("r1", "r1")]]);
  assert.equal(selectRecordings(recordings, counts, 1, false, () => 0).length, 0);
  assert.equal(selectRecordings(recordings, counts, 1, true, () => 0).length, 1);
});

test("all outcome combinations use two ratings, then at most one tiebreaker", () => {
  assert.equal(state().available_slots, 2);
  for (const one of ["r1", "r2", "unusable"]) {
    assert.equal(state(one).available_slots, 1);
    for (const two of ["r1", "r2", "unusable"]) {
      const second = state(one, two);
      assert.equal(second.available_slots, one === two ? 0 : 1);
      assert.equal(second.consensus, one === two ? one : null);
      for (const three of ["r1", "r2", "unusable"]) {
        const third = state(one, two, three);
        assert.equal(third.available_slots, 0);
        assert.equal(third.researcher_review, new Set([one, two, three]).size === 3);
      }
    }
  }
});

test("reservations and repeat validators cannot inflate independent ratings", () => {
  assert.equal(summarizeJudgments([], ["a", "b"]).available_slots, 0);
  const votes = [{validator_id:"a",outcome:"r1"},{validator_id:"a",outcome:"r2"}];
  assert.equal(summarizeJudgments(votes, ["a", "b", "b"]).available_slots, 0);
  assert.equal(summarizeJudgments(votes).ratings, 1);
  const states = recordingStates([
    {source_recording_id:"x",validator_id:"a",status:"completed",attention_passed:true,responded_at:"now",selected_interpretation:"r1",unusable:false},
    {source_recording_id:"x",validator_id:"b",status:"expired",responded_at:"now",selected_interpretation:"r2",unusable:false},
  ]);
  assert.equal(states.get("x").ratings, 1);
  assert.equal(states.get("x").available_slots, 1);
});

test("tiebreakers have priority and same text cannot repeat despite whitespace differences", () => {
  const rows = [{id:"a",pair_id:"p1",speaker_id:"s1",text:"  Same   sentence "},
    {id:"b",pair_id:"p2",speaker_id:"s2",text:"same sentence"}];
  const selected = selectRecordings(rows, new Map([["b", state("r1", "r2")]]), 2, false, () => 0);
  assert.deepEqual(selected.map(r => r.id), ["b"]);
});

test("coverage-tail batches are filled with supplemental votes without repeated sentences", () => {
  const rows = Array.from({length:80}, (_,i) => ({id:String(i), pair_id:`p${i}`, speaker_id:`s${i}`, text:`Sentence ${i}`}));
  const states = new Map(rows.slice(1).map(r => [r.id,state('r1','r1')]));
  const batch = selectRecordings(rows,states,75,false,()=>0,true);
  assert.equal(batch.length,75);
  assert.equal(batch.filter(r=>r.supplemental).length,74);
  assert.equal(new Set(batch.map(r=>r.text)).size,75);
  states.set('0',state('r1','r1'));
  assert.equal(selectRecordings(rows,states,75,false,()=>0,true).length,0);
});

test("attachment clips lead, other categories can mix, and checks do not replace recordings", () => {
  const rows=[{id:1,ambiguity_type:'sarcasm'},{id:2,ambiguity_type:'syntactic_attachment'},
    {id:3,ambiguity_type:'contrastive_focus'},{id:4,ambiguity_type:'syntactic_attachment'}];
  const sorted=orderRecordings(rows,()=>0);
  assert.ok(sorted.slice(0,2).every(r=>r.ambiguity_type==='syntactic_attachment'));
  assert.deepEqual(new Set(sorted.map(r=>r.id)),new Set(rows.map(r=>r.id)));
  assert.deepEqual(attentionChecks(75,()=>1).map(r=>r.after_position),[20,40,60]);
  assert.deepEqual(attentionChecks(150,()=>1).map(r=>r.after_position),[40,80,120]);
});

test('150-recording sessions have optional breaks; old sessions and short previews are unchanged',()=>{
  const trials=Array.from({length:150},(_,i)=>({kind:'recording',position:i+1,answered:i<51}));
  const steps=sessionSteps(trials,attentionChecks(150));
  const breaks=steps.filter(s=>s.kind==='break');
  assert.deepEqual(breaks.map(s=>s.after_position),[50,100]);
  assert.equal(breaks[0].answered,true,'resume skips a break when the following recording is saved');
  assert.equal(breaks[1].answered,false);
  assert.equal(steps[steps.indexOf(breaks[0])+1].position,51);
  for(const count of [3,75])assert.equal(sessionSteps(trials.slice(0,count),attentionChecks(count)).some(s=>s.kind==='break'),false);
});

test("failed or missing attention results do not count toward coverage", () => {
  const rows = [true,false,null].map((attention_passed,i)=>({source_recording_id:'x',validator_id:`v${i}`,
    status:'completed',responded_at:'now',selected_interpretation:'r1',unusable:false,attention_passed}));
  const state=recordingStates(rows).get('x');
  assert.equal(state.ratings,1);
  assert.equal(state.available_slots,1);
});
