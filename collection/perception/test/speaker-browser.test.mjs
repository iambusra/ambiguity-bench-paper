import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import vm from 'node:vm';
import test from 'node:test';

const script=await fs.readFile(new URL('../public/app.js',import.meta.url),'utf8');

function harness(storage=new Map()) {
  const elements=new Map(), calls=[], speakerRadios=[1,2,3].map(n=>({value:String(n),checked:false}));
  const element=id=>{
    if(!elements.has(id))elements.set(id,{textContent:'',value:'',hidden:false,disabled:false,handlers:{},
      addEventListener(name,fn){this.handlers[name]=fn;},load(){},removeAttribute(){},async play(){}});
    return elements.get(id);
  };
  const recording={kind:'recording',position:1,sentence:'Test',choices:[{text:'One'},{text:'Two'}],audio_url:'/api/audio/1'};
  let failures=0;
  const context=vm.createContext({Blob,URLSearchParams,URL:class extends URL{static createObjectURL(){return 'blob:test';}static revokeObjectURL(){}},
    window:{location:{search:'?validator_id=speaker-browser-test',hash:''}},performance:{now:()=>100},
    sessionStorage:{getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value)},
    document:{querySelector(selector){return selector==='input[name="speaker-count"]:checked'?speakerRadios.find(r=>r.checked):element(selector);},
      querySelectorAll:selector=>selector.includes('speaker-count')?speakerRadios:[]},
    fetch:async(path,options)=>{
      const body=options?.body?JSON.parse(options.body):null;calls.push({path,body});
      if(path==='/api/speaker-check/answer' && failures-->0)throw new Error('Temporary connection failure');
      const payload=path==='/api/speaker-check/start'?{check_id:'c',token:'t',attempt:1,status:'pending'}
        :path==='/api/speaker-check/answer'?{attempt:2,status:body.answer===(body.attempt===1?3:2)?'passed':body.attempt===1?'pending':'failed',
          completion_code:body.attempt===2&&body.answer!==2?'rah_111_1234567890abcdef12345678':null}
        :path==='/api/session'?{session_id:'s',token:'t',trials:[recording],steps:[recording]}:{ok:true};
      return {ok:true,json:async()=>payload,blob:async()=>new Blob(['audio'])};
    }});
  vm.runInContext(script,context);
  return {element,calls,context,storage,setNetworkFailures:n=>{failures=n;},
    async play(){await vm.runInContext('playSpeakerCheck()',context);element('#speaker-check-audio').handlers.ended();},
    async answer(n){speakerRadios.forEach(r=>r.checked=r.value===String(n));await vm.runInContext('submitSpeakerCheck()',context);}};
}

test('speaker UI gives a distinct second sound, then passes or ends without allocation', async()=>{
  for(const finalAnswer of [1,2,3]){
    const h=harness();await h.play();await h.answer(1);
    assert.equal(h.calls.filter(c=>c.path==='/api/session').length,0);
    assert.match(h.element('#speaker-check-status').textContent,/one more chance/);
    assert.equal(h.element('#speaker-check-options').disabled,true);
    await h.play();await h.answer(finalAnswer);
    assert.equal(h.calls.filter(c=>c.path==='/api/session').length,0);
    if(finalAnswer===2){
      assert.equal(h.element('#participant-details').hidden,false);
      await vm.runInContext('start()',h.context);
      assert.equal(h.calls.filter(c=>c.path==='/api/session').length,1);
    }
    if(finalAnswer!==2){
      assert.match(h.element('#completion-code').textContent,/^rah_111_/);
      assert.equal(h.element('#intro').hidden,true);
      assert.equal(h.element('#complete').hidden,false);
      const restored=harness(h.storage);
      assert.equal(restored.element('#complete').hidden,false,'refresh preserves terminal failure');
      assert.match(restored.element('#completion-code').textContent,/^rah_111_/);
    }
  }
});

test('sound plays in the click turn without username or network; username is required only for entry',async()=>{
  const h=harness();h.element('#validator-id').value='';
  let played=false;
  h.element('#speaker-check-audio').play=()=>{played=true;return Promise.resolve();};
  const playing=vm.runInContext('playSpeakerCheck()',h.context);
  assert.equal(played,true,'play runs synchronously before yielding the click gesture');
  assert.equal(h.calls.length,0,'play has no network dependency');
  await playing;h.element('#speaker-check-audio').handlers.ended();
  await h.answer(3);
  assert.equal(h.calls.find(c=>c.path==='/api/speaker-check/start').body.validator_id,undefined);
  assert.equal(h.element('#participant-details').hidden,false);
  await vm.runInContext('start()',h.context);
  assert.equal(h.calls.filter(c=>c.path==='/api/session').length,0);
  assert.match(h.element('#intro-error').textContent,/username/);
  h.element('#validator-id').value='entered-after-playback';
  await vm.runInContext('start()',h.context);
  assert.equal(h.calls.find(c=>c.path==='/api/session').body.validator_id,'entered-after-playback');
});

test('saving retries keep the original answer and do not consume a second attempt', async()=>{
  const h=harness();await h.play();h.setNetworkFailures(1);await h.answer(1);
  assert.equal(h.element('#speaker-check-options').disabled,true);
  assert.equal(h.element('#submit-speaker-check').disabled,false);
  await h.answer(3);
  const answers=h.calls.filter(c=>c.path==='/api/speaker-check/answer').map(c=>c.body);
  assert.deepEqual(answers.map(a=>[a.attempt,a.answer]),[[1,1],[1,1]]);
  assert.match(h.element('#speaker-check-status').textContent,/one more chance/);
});

test('test audio contains three tones first and two different tones on retry; UI does not disclose count',async()=>{
  const h=harness();
  for(const [attempt,expected] of [[1,3],[2,2]]){
    const bytes=await vm.runInContext(`makeSpeakerCheck(${attempt}).arrayBuffer()`,h.context);
    const samples=new Int16Array(bytes,44);
    let count=0,previous=false;
    for(let start=0;start<samples.length;start+=220){
      const audible=samples.slice(start,start+220).some(x=>Math.abs(x)>200);
      if(audible&&!previous)count++;previous=audible;
    }
    assert.equal(count,expected);
  }
  const html=await fs.readFile(new URL('../public/index.html',import.meta.url),'utf8');
  assert.match(html,/How many sounds did you hear\?/);
  assert.doesNotMatch(html,/three short tones/);
  assert.match(html,/You will hear this sentence:/);
  assert.match(html,/Which meaning does the speaker convey\?/);
});
