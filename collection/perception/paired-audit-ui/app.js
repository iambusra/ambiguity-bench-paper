const $=id=>document.getElementById(id),token=new URLSearchParams(location.hash.slice(1)).get('token');
let items=[],index=0,busy=false,clipViews=[],pairDirty=false,generation=0;
const current=()=>items[index],dirty=()=>pairDirty||clipViews.some(v=>v.dirty);
async function request(url,body){const r=await fetch(url,{method:body?'POST':'GET',headers:{Authorization:`Bearer ${token}`,'Content-Type':'application/json'},...(body?{body:JSON.stringify(body)}:{})});if(!r.ok){let e;try{e=await r.json();}catch{}throw Error(e?.error||`Request failed (${r.status})`);}return r;}
function error(e){$('error').textContent=e?.message||'';}
function update(){const p=current();if(!p)return;$('progress').textContent=`${items.filter(x=>x.comparison_current).length} / ${items.length} pairs saved · Pair ${index+1} of ${items.length}`;
 $('item').replaceChildren(...items.map((x,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${i+1}. ${x.comparison_current?'Saved · ':''}${x.revealed?'Revealed · ':''}${x.text}`;return o;}));$('item').value=index;
 $('item').disabled=busy;$('previous').disabled=busy||index===0;$('next').disabled=busy||index===items.length-1;
 for(const [i,v]of clipViews.entries()){v.el.hidden=i===1&&!p.clips[0].judgment;v.el.querySelector('fieldset').disabled=busy||p.revealed;v.el.querySelector('.retry').disabled=busy;}
 const both=p.clips.every(x=>x.judgment);$('second-hint').hidden=Boolean(p.clips[0].judgment);$('comparison-section').hidden=!both;$('comparison-fields').disabled=busy||p.revealed||clipViews.some(v=>v.dirty);
 $('reveal').disabled=busy||dirty()||!p.comparison_current;$('reveal-hint').textContent=p.revealed?'Your blind judgments are locked.':dirty()?'Save your changes before revealing.':p.comparison_current?'Saved. Reveal whenever you are ready.':'Save both judgments and the comparison first.';
}
async function loadAudio(v){const g=generation,attempt=++v.attempt;v.ready=false;v.played=false;v.audio.pause();v.audio.removeAttribute('src');if(v.url)URL.revokeObjectURL(v.url);v.url=null;v.status.textContent='Loading audio…';
 try{const blob=await(await request(`/api/audio/${v.clip.id}`)).blob();if(g!==generation||attempt!==v.attempt)return;v.url=URL.createObjectURL(blob);v.audio.src=v.url;v.audio.load();v.ready=true;v.status.textContent='Ready. Listen before judging.';}catch(e){if(g===generation&&attempt===v.attempt){v.status.textContent='Audio unavailable. Use Reload audio.';error(e);}}
}
function createClip(clip,i){const el=$('clip-template').content.firstElementChild.cloneNode(true);el.querySelector('.clip-heading').textContent=`Recording ${i+1}`;
 const form=el.querySelector('form'),field=n=>form.elements.namedItem(n),v={el,clip,form,field,audio:el.querySelector('audio'),status:el.querySelector('.audio-status'),dirty:false,played:false,ready:false,url:null,attempt:0};
 for(const k of ['choice','confidence','reason','note'])field(k).value=clip.judgment?.[k]||'';
 const conditional=()=>{el.querySelector('.reason-row').hidden=field('choice').value!=='unusable';field('reason').required=field('choice').value==='unusable';};conditional();
 el.querySelector('.save-status').textContent=clip.judgment?'Judgment saved.':'';
 form.addEventListener('input',()=>{v.dirty=true;conditional();update();});
 v.audio.addEventListener('playing',()=>{for(const other of clipViews)if(other!==v)other.audio.pause();v.played=true;v.status.textContent='Playing. Replay as often as needed.';});
 v.audio.addEventListener('error',()=>{v.ready=false;v.status.textContent='Playback failed. Use Reload audio.';});
 el.querySelector('.retry').addEventListener('click',()=>loadAudio(v));
 form.addEventListener('submit',async e=>{e.preventDefault();if(busy||current().revealed)return;if(!v.ready||!v.played)return error(Error('Play this recording before saving your judgment.'));busy=true;update();error(null);
  try{const body={id:clip.id,revision:clip.judgment?.revision||0,...Object.fromEntries(['choice','confidence','reason','note'].map(k=>[k,field(k).value]))};const r=await(await request('/api/clip',body)).json();clip.judgment=r.judgment;v.dirty=false;current().comparison_current=r.comparison_current;el.querySelector('.save-status').textContent='Judgment saved.';if(current().comparison&&!r.comparison_current)$('comparison-status').textContent='A recording judgment changed. Save your comparison again.';if(i===0&&!clipViews[1].ready&&!clipViews[1].attempt)void loadAudio(clipViews[1]);}catch(e){error(e);}finally{busy=false;update();}
 });return v;
}
function showDisclosure(d){const box=$('labels');box.replaceChildren();const add=(tag,t)=>{const x=document.createElement(tag);x.textContent=t;box.append(x);};const name=x=>x==='unusable'?'Unusable':`Interpretation ${x.toUpperCase()}`;
 add('h3','Labels and votes');add('p',d.selection_group==='intended_contrast'?'This was a successful-contrast control.':'Listeners assigned the same meaning to both recordings.');
 for(const [i,c]of d.clips.entries()){add('h3',`Recording ${i+1}`);add('p',`Intended: ${name(c.intended_choice)}. ${c.intended_text}`);add('p',`Original listeners: ${c.first_two.map(name).join(' / ')}`);const counts={a:0,b:0,unusable:0};for(const v of c.all_votes)counts[v]++;add('p',`All ${c.all_votes.length} valid snapshot votes: A ${counts.a}, B ${counts.b}, unusable ${counts.unusable}.`);}add('p',`Vote snapshot: ${new Date(d.snapshot_at).toLocaleString()}. Your judgments remain separate.`);box.hidden=false;
}
async function reveal(){if(busy||dirty())return;busy=true;update();error(null);try{const d=await(await request('/api/reveal',{id:current().id})).json();current().revealed=true;showDisclosure(d);}catch(e){error(e);}finally{busy=false;update();}}
async function render(){generation++;for(const v of clipViews){v.audio.pause();if(v.url)URL.revokeObjectURL(v.url);}clipViews=[];pairDirty=false;error(null);$('labels').hidden=true;$('labels').replaceChildren();const p=current();$('category').textContent=p.category.replaceAll('_',' ');$('sentence').textContent=p.text;for(const c of p.choices)$(`meaning-${c.id}`).textContent=c.text;
 clipViews=p.clips.map(createClip);$('clips').replaceChildren(...clipViews.map(v=>v.el));$('contrast').value=p.comparison?.contrast||'';$('pair-note').value=p.comparison?.note||'';$('comparison-status').textContent=p.comparison_current?'Comparison saved.':p.comparison?'Recording judgments changed. Save your comparison again.':'';update();if(p.revealed)await reveal();void loadAudio(clipViews[0]);if(p.clips[0].judgment)void loadAudio(clipViews[1]);
}
$('comparison-form').addEventListener('input',()=>{pairDirty=true;update();});
$('comparison-form').addEventListener('submit',async e=>{e.preventDefault();if(busy||current().revealed||clipViews.some(v=>v.dirty))return;busy=true;update();error(null);try{const p=current(),r=await(await request('/api/comparison',{id:p.id,revision:p.comparison?.revision||0,clip_revisions:p.clips.map(c=>c.judgment?.revision),contrast:$('contrast').value,note:$('pair-note').value})).json();p.comparison=r.comparison;p.comparison_current=r.comparison_current;pairDirty=false;$('comparison-status').textContent='Comparison saved. You can reveal labels or continue.';}catch(e){error(e);}finally{busy=false;update();}});
const canMove=()=>!busy&&(!dirty()||confirm('Leave without saving your changes?'));
for(const [id,d]of [['previous',-1],['next',1]])$(id).addEventListener('click',async()=>{if(!canMove())return;index+=d;await render();});
$('item').addEventListener('change',async()=>{const next=Number($('item').value);if(!canMove()){$('item').value=index;return;}index=next;await render();});
$('reveal').addEventListener('click',reveal);
$('export').addEventListener('click',async()=>{try{const blob=await(await request('/api/export')).blob(),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='paired-listening-judgments.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){error(e);}});
window.addEventListener('beforeunload',e=>{if(dirty()||busy){e.preventDefault();e.returnValue='';}});
(async()=>{try{items=(await(await request('/api/queue')).json()).items;if(!items.length)throw Error('No pairs in this sample');index=Math.max(0,items.findIndex(x=>!x.comparison_current));await render();}catch(e){error(e);}})();
