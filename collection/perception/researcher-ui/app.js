const $=id=>document.getElementById(id),token=new URLSearchParams(location.hash.slice(1)).get('token');
let queues={},index=0,blobUrl=null,loaded=false,dirty=false,loading=0,busy=false;
const records=()=>queues[$('queue').value]||[],current=()=>records()[index];
async function request(path,options={}){const response=await fetch(path,{...options,headers:{Authorization:`Bearer ${token}`,'Content-Type':'application/json',...options.headers}});if(!response.ok){let e;try{e=await response.json();}catch{}throw Error(e?.error||`Request failed (${response.status})`);}return response;}
function error(e){$('error').textContent=e?.message||'';}
function conditional(){const yes=$('usability').value==='yes';$('reason-row').hidden=!$('usability').value||yes;$('reason').required=!!$('usability').value&&!yes;$('meaning-row').hidden=!yes;$('interpretation').required=yes;}
function updateList(){const list=records();$('item').replaceChildren(...list.map((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${i+1}. ${r.annotation?'Reviewed · ':''}${r.text}`;return o;}));$('item').value=index;$('progress').textContent=`${list.filter(r=>r.annotation).length} / ${list.length} reviewed · Recording ${list.length?index+1:0} of ${list.length}`;}
async function loadAudio(){const r=current(),version=++loading;loaded=false;$('audio').pause();$('audio').removeAttribute('src');if(blobUrl){URL.revokeObjectURL(blobUrl);blobUrl=null;}$('audio-status').textContent='Loading audio...';
  try{const data=await (await request(`/api/audio/${r.id}`)).blob();if(version!==loading)return;blobUrl=URL.createObjectURL(data);$('audio').src=blobUrl;$('audio').load();loaded=true;$('audio-status').textContent='Ready. Play the recording before judging it.';}catch(e){if(version===loading){error(e);$('audio-status').textContent='Audio could not load. Retry before annotating.';}}}
async function render(){error(null);updateList();const r=current();if(!r)return;$('category').textContent=r.category.replaceAll('_',' ');$('sentence').textContent=r.text;for(const choice of r.choices)$(choice.id).textContent=choice.text;
  for(const field of ['usability','reason','interpretation','confidence','note'])$(field).value=r.annotation?.[field]||'';
  $('save-status').textContent=r.annotation?`Saved (revision ${r.annotation.revision}). You can edit this review.`:'';conditional();dirty=false;$('previous').disabled=index===0;$('next').disabled=index===records().length-1;await loadAudio();}
function canMove(){return !busy&&(!dirty||confirm('Leave without saving the changes to this recording?'));}
$('form').addEventListener('input',()=>{dirty=true;});$('usability').addEventListener('change',conditional);
$('queue').addEventListener('change',async()=>{if(dirty&&!confirm('Leave without saving your changes?')){$('queue').value=lastQueue;return;}lastQueue=$('queue').value;index=Math.max(0,records().findIndex(r=>!r.annotation));await render();});let lastQueue=$('queue').value;
$('item').addEventListener('change',async()=>{const next=Number($('item').value);if(!canMove()){$('item').value=index;return;}index=next;await render();});
for(const [id,delta] of [['previous',-1],['next',1]])$(id).addEventListener('click',async()=>{if(canMove()){index=Math.max(0,Math.min(records().length-1,index+delta));await render();}});
$('retry').addEventListener('click',loadAudio);
$('form').addEventListener('submit',async event=>{event.preventDefault();if(busy)return;if(!loaded)return error(Error('Load the recording before saving a review.'));busy=true;for(const id of ['save','queue','item','previous','next'])$(id).disabled=true;error(null);
  try{const r=current(),answer=Object.fromEntries(['usability','reason','interpretation','confidence','note'].map(k=>[k,$(k).value]));const result=await (await request('/api/annotation',{method:'POST',body:JSON.stringify({recording_id:r.id,revision:r.annotation?.revision||0,answer})})).json();r.annotation=result.annotation;dirty=false;
    if(index<records().length-1){index++;await render();}else{updateList();$('save-status').textContent='Saved. End of this queue.';}}
  catch(e){error(e);}finally{busy=false;for(const id of ['save','queue','item'])$(id).disabled=false;$('previous').disabled=index===0;$('next').disabled=index===records().length-1;}});
$('export').addEventListener('click',async()=>{try{const data=await(await request('/api/export')).blob(),url=URL.createObjectURL(data),a=document.createElement('a');a.href=url;a.download='researcher-annotations.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){error(e);}});
window.addEventListener('beforeunload',event=>{if(dirty||busy){event.preventDefault();event.returnValue='';}});
(async()=>{try{queues=(await(await request('/api/queue')).json()).queues;index=Math.max(0,records().findIndex(r=>!r.annotation));await render();}catch(e){error(e);}})();
