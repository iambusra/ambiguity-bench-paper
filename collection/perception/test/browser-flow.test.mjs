import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import vm from 'node:vm';
import test from 'node:test';

test('browser flow separates audio recordings from attention checks and displays the returned unique code', async () => {
  const elements = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, {textContent:'',hidden:false,checked:false,value:'',disabled:false,
      handlers:{}, addEventListener(name, handler){this.handlers[name]=handler;}, removeAttribute(){}, load(){}, pause(){}, async play(){}});
    return elements.get(id);
  };
  const radios=['a','b'].map(value=>({value,checked:false,handlers:{},addEventListener(name,fn){this.handlers[name]=fn;}}));
  const speakerRadios=[1,2,3].map(value=>({value:String(value),checked:false}));
  const document={querySelector(selector){
    if(selector==='input[name="interpretation"]:checked') return radios.find(r=>r.checked);
    if(selector==='input[name="speaker-count"]:checked') return speakerRadios.find(r=>r.checked);
    return element(selector);
  },querySelectorAll(selector){return selector.includes('speaker-count')?speakerRadios:radios;}};
  const recording = position => ({kind:'recording',position,assignment_id:position,sentence:'Sentence',
    choices:[{text:'Meaning 1'},{text:'Meaning 2'}],audio_url:`/api/audio/${position}`});
  const check = n => ({kind:'attention',check_id:n,check_number:n,sentence:'Attention check: Please select the second option below.',
    choices:[{text:'First option'},{text:'Second option'}]});
  const trials=[recording(1),recording(2)],checks=[check(1),check(2),check(3)];
  const session={session_id:'local',token:'local',trials,attention_checks:checks,steps:[trials[0],checks[0],trials[1],checks[1],checks[2]]};
  const calls=[];
  const code='rah_999_1234567890abcdef12345678';
  const context=vm.createContext({document, Blob, URLSearchParams, URL:class extends URL {
    static createObjectURL(){return 'blob:local';} static revokeObjectURL(){}
  },window:{location:{search:'?validator_id=test',hash:''}},sessionStorage:{getItem(){return null;},setItem(){}},performance:{now:()=>100},
    fetch:async(path,options)=>{
      calls.push({path,body:options?.body?JSON.parse(options.body):null});
      const body = path === '/api/speaker-check/start' ? {check_id:'check',token:'check-token',attempt:1,status:'pending'}
        : path === '/api/speaker-check/answer' ? {check_id:'check',attempt:1,status:'passed'}
        : path==='/api/session'?session:path==='/api/complete'?{completion_code:code}:{ok:true};
      return {ok:true,blob:async()=>new Blob(['audio']),json:async()=>body};
    }});
  await vm.runInContext(await fs.readFile(new URL('../public/app.js',import.meta.url),'utf8'),context);
  assert.equal(element('#start').disabled,true);
  await vm.runInContext('start()',context);
  assert.equal(calls.length,0,'no assignment before the playback check');
  const wav = await vm.runInContext('makeSpeakerCheck().arrayBuffer()',context);
  assert.equal(Buffer.from(wav).subarray(0,4).toString(),'RIFF');
  assert.equal(Buffer.from(wav).readUInt32LE(24),22050);
  assert.equal(Buffer.from(wav).length,44+22050*2*2);
  element('#speaker-check-audio').play=async()=>{throw new Error('Playback blocked');};
  await vm.runInContext('playSpeakerCheck()',context);
  assert.equal(element('#speaker-check-options').disabled,true);
  assert.equal(element('#play-speaker-check').disabled,false);
  assert.equal(element('#speaker-check-error').hidden,false);
  element('#speaker-check-audio').play=async()=>{};
  await vm.runInContext('playSpeakerCheck()',context);
  assert.equal(element('#speaker-check-options').disabled,true,'cannot answer during playback');
  element('#speaker-check-audio').handlers.ended();
  assert.equal(element('#speaker-check-options').disabled,false);
  assert.equal(element('#start').disabled,true,'playback alone does not confirm audibility');
  speakerRadios[2].checked=true;
  await vm.runInContext('playSpeakerCheck()',context);
  assert.equal(speakerRadios[2].checked,false,'replay clears answer');
  assert.equal(element('#start').disabled,true);
  element('#speaker-check-audio').handlers.ended();
  speakerRadios[2].checked=true;
  await vm.runInContext('submitSpeakerCheck()',context);
  assert.equal(calls.filter(c=>c.path==='/api/session').length,0);
  assert.equal(element('#participant-details').hidden,false);
  await vm.runInContext('start()',context);
  assert.equal(calls.find(c=>c.path==='/api/session').body.speaker_check_token,'check-token');
  assert.equal(element('#choice-legend').textContent,'Which meaning does the speaker convey?');
  assert.equal(element('#position').textContent,'Recording 1 of 2');
  radios[0].checked=true;
  radios[0].handlers.change();
  assert.equal(radios[0].checked,false,'interpretation cannot be selected before playback');
  assert.match(element('#trial-error').textContent,/haven't listened/);
  radios[0].checked=true;
  await vm.runInContext('saveResponse()',context);
  assert.equal(calls.filter(c=>c.path==='/api/response').length,0,'submit also enforces playback');
  element('#audio').handlers.playing();
  assert.equal(element('#trial-error').hidden,true,'playback clears its warning');
  element('#unusable').checked=true;
  element('#unusable').handlers.change();
  assert.equal(element('#unusable-reason-panel').hidden,false);
  assert.equal(element('#unusable-reason').required,true);
  await vm.runInContext('saveResponse()',context);
  assert.equal(calls.filter(c=>c.path==='/api/response').length,0,'reason is required');
  element('#unusable-reason').value='other';
  element('#unusable-reason').handlers.change();
  assert.equal(element('#unusable-other-panel').hidden,false);
  await vm.runInContext('saveResponse()',context);
  assert.equal(calls.filter(c=>c.path==='/api/response').length,0,'Other needs an explanation');
  element('#unusable-details').value='The playback speed changes.';
  element('#unusable').checked=false;
  element('#unusable').handlers.change();
  assert.equal(element('#unusable-reason-panel').hidden,true);
  assert.equal(element('#unusable-reason').disabled,true);
  element('#unusable').checked=true;
  element('#unusable').handlers.change();
  radios[0].checked=true;
  await vm.runInContext('saveResponse()',context);
  const saved=calls.find(c=>c.path==='/api/response').body;
  assert.equal(saved.unusable,true);
  assert.equal(saved.unusable_reason,'other');
  assert.equal(saved.unusable_details,'The playback speed changes.');
  assert.equal(element('#position').textContent,'Attention check 1 of 3');
  await vm.runInContext('start()',context);
  assert.equal(element('#position').textContent,'Attention check 1 of 3','resumed session skips saved recording');
  assert.equal(element('#unusable-reason-panel').hidden,true);
  assert.equal(element('#unusable-reason').value,'');
  assert.equal(element('#unusable-details').value,'');
  assert.equal(element('#sentence-label').hidden,true);
  assert.equal(element('#audio').hidden,true);
  assert.equal(element('#unusable-label').hidden,true);
  assert.equal(element('#choice-a').textContent,'First option');
  assert.equal(element('#choice-b').textContent,'Second option');
  assert.equal(calls.filter(c=>c.path.startsWith('/api/audio')).length,1);
  for(let i=0;i<4;i++) {
    if(i===1) {
      radios[1].checked=true;
      radios[1].handlers.change();
      assert.equal(radios[1].checked,false,'each recording needs its own playback');
      element('#audio').handlers.playing();
    }
    radios[1].checked=true;
    radios[1].handlers.change();
    assert.equal(radios[1].checked,true,'played recordings and attention checks allow selection');
    await vm.runInContext('saveResponse()',context);
    if(i===0) {assert.equal(element('#audio').hidden,false);assert.equal(element('#unusable-label').hidden,false);}
  }
  assert.equal(calls.filter(c=>c.path==='/api/response').length,2);
  assert.equal(calls.filter(c=>c.path==='/api/response')[1].body.unusable_reason,null);
  assert.equal(calls.filter(c=>c.path==='/api/response')[1].body.unusable_details,null);
  assert.equal(calls.filter(c=>c.path==='/api/attention').length,3);
  assert.equal(calls.filter(c=>c.path.startsWith('/api/audio')).length,2);
  assert.equal(element('#completion-code').textContent,code);
  const responsesBefore=calls.filter(c=>c.path==='/api/response').length;
  await vm.runInContext('start()',context);
  assert.equal(element('#completion-code').textContent,code,'completed resume recovers completion code');
  assert.equal(calls.filter(c=>c.path==='/api/response').length,responsesBefore,'completed resume never resubmits judgments');
  context.longTrials=Array.from({length:150},(_,i)=>recording(i+1));
  await vm.runInContext('session={...session,trials:longTrials,steps:[{kind:"break",after_position:50},longTrials[50],{kind:"break",after_position:100},longTrials[100]]}; trialIndex=0; renderTrial()',context);
  assert.equal(element('#optional-break').hidden,false);
  assert.equal(element('#trial').hidden,true);
  assert.match(element('#break-progress').textContent,/50 of 150/);
  await vm.runInContext('saveResponse()',context);
  assert.equal(calls.filter(c=>c.path==='/api/response').length,responsesBefore,'breaks do not submit judgments');
  await element('#continue-after-break').handlers.click();
  assert.equal(element('#optional-break').hidden,true);
  assert.equal(element('#position').textContent,'Recording 51 of 150');
  assert.equal(vm.runInContext('recordingPlayed',context),false,'break continuation still requires playback');
  await vm.runInContext('trialIndex=2; renderTrial()',context);
  assert.match(element('#break-progress').textContent,/100 of 150/);
  await element('#continue-after-break').handlers.click();
  assert.equal(element('#position').textContent,'Recording 101 of 150');
});
