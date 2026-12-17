import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import vm from 'node:vm';
const script=await fs.readFile(new URL('../public/app.js',import.meta.url),'utf8');
const credentials={check_id:'12345678-1234-4234-8234-123456789012',token:'a'.repeat(43),validator_id:'Natalie Love'};
const fragment=x=>'#recover='+Buffer.from(JSON.stringify(x)).toString('base64url');
function harness(hash,old=null,accept=true){
 const elements=new Map(),calls=[],storage=new Map(old?[['validation-speaker-check',JSON.stringify(old)]]:[]),history=[];
 const element=id=>{if(!elements.has(id))elements.set(id,{hidden:false,value:'',textContent:'',disabled:false,handlers:{},addEventListener(k,f){this.handlers[k]=f;},pause(){},load(){},removeAttribute(){}});return elements.get(id);};
 const r={kind:'recording',position:1,assignment_id:100,sentence:'Test',choices:[{text:'One'},{text:'Two'}],audio_url:'/api/audio/100',answered:false};
 const context=vm.createContext({URLSearchParams,atob,TextDecoder,Blob,Uint8Array,performance:{now:()=>1},
  URL:class extends URL{static createObjectURL(){return 'blob:test';}static revokeObjectURL(){}},
  window:{location:{hash,search:'',pathname:'/'},history:{replaceState(...args){history.push(args);}}},
  sessionStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
  document:{querySelector:element,querySelectorAll:()=>[]},
  fetch:async(path,opts)=>{const body=opts?.body?JSON.parse(opts.body):null;calls.push({path,body});return {ok:accept,status:accept?200:403,json:async()=>accept?{session_id:'existing',token:credentials.token,trials:[r],steps:[r]}:{error:'Invalid validation session'},blob:async()=>new Blob(['test'])};}
 });vm.runInContext(script,context);return {element,calls,storage,history,context};
}
test('private recovery replaces stale nat credentials and resumes the original session without allocation or answers',async()=>{
 const h=harness(fragment(credentials),{check_id:'old',token:'old',validator_id:'nat',status:'passed',short_demo:false});
 assert.equal(h.element('#validator-id').value,'Natalie Love');assert.equal(h.element('#validator-id').readOnly,true);
 assert.equal(h.element('#start').textContent,'Continue experiment');assert.equal(h.element('#start').disabled,false);
 assert.equal(h.history[0][2],'/');assert.equal(h.calls.length,0);
 assert.equal(JSON.parse(h.storage.get('validation-speaker-check')).token,credentials.token);
 await vm.runInContext('start()',h.context);
 assert.deepEqual(h.calls[0],{path:'/api/session',body:{validator_id:'Natalie Love',demo:false,speaker_check_id:credentials.check_id,speaker_check_token:credentials.token}});
 assert.equal(h.calls.some(c=>c.path.includes('speaker-check')||c.path==='/api/response'),false);
 assert.equal(h.element('#trial').hidden,false);
});
test('invalid recovery links fail closed, remove the fragment, and do not use stale credentials',()=>{
 for(const hash of ['#recover=bad!',fragment({...credentials,token:'short'}),fragment({...credentials,check_id:'bad'})]){
  const h=harness(hash,{...credentials,status:'passed',short_demo:false});
  assert.equal(h.element('#start').disabled,true);assert.match(h.element('#intro-error').textContent,/invalid/);assert.equal(h.calls.length,0);assert.equal(h.history[0][2],'/');
 }
});
test('a well-formed forged credential still fails server authorization',async()=>{
 const h=harness(fragment(credentials),null,false);await vm.runInContext('start()',h.context);
 assert.match(h.element('#intro-error').textContent,/Invalid validation session/);assert.equal(h.calls.length,1);
});
test('recovery sound replays in the click turn without resetting the passed check or sending answers',async()=>{
 const h=harness(fragment(credentials));const saved=h.storage.get('validation-speaker-check');let played=false;
 assert.equal(h.element('#play-speaker-check').disabled,false);
 h.element('#speaker-check-audio').play=()=>{played=true;return Promise.resolve();};
 const playing=vm.runInContext('playSpeakerCheck()',h.context);
 assert.equal(played,true,'Safari play stays synchronous with the click');assert.equal(h.calls.length,0);
 await playing;h.element('#speaker-check-audio').handlers.ended();
 assert.equal(h.element('#play-speaker-check').disabled,false);
 assert.equal(h.element('#speaker-check-options').disabled,true);
 assert.equal(h.element('#submit-speaker-check').disabled,true);
 assert.equal(h.element('#start').disabled,false);
 await vm.runInContext('submitSpeakerCheck()',h.context);
 assert.equal(h.calls.length,0);assert.equal(h.storage.get('validation-speaker-check'),saved);
 const refreshed=harness('',JSON.parse(saved));assert.equal(refreshed.element('#play-speaker-check').disabled,false);
 assert.equal(refreshed.element('#validator-id').value,'Natalie Love');
});
test('replay failure does not invalidate an already passed speaker check',async()=>{
 const h=harness(fragment(credentials));h.element('#speaker-check-audio').play=async()=>{throw Error('Playback blocked');};
 await vm.runInContext('playSpeakerCheck()',h.context);
 assert.equal(h.element('#start').disabled,false);assert.equal(h.element('#play-speaker-check').disabled,false);
 assert.equal(h.calls.length,0);assert.equal(JSON.parse(h.storage.get('validation-speaker-check')).status,'passed');
});
