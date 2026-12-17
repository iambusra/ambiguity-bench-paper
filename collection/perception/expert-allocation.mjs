import crypto from 'node:crypto';
import { sentenceKey } from './validation-logic.mjs';

export const EXPERT_PROTOCOL = 'expert-200-v1';

// Min-cost flow uses the fewest repeated sentences needed for 4 x 200.
// Each expert can hear at most two versions, from different speakers, with
// a maximum of 16 repeated sentences and 30 intervening recordings.
export function buildExpertPlan(recordings, pendingIds, reviewIds, provenance) {
  const byId = new Map(recordings.map(r => [r.id, r]));
  if (new Set(pendingIds).size !== pendingIds.length) throw Error('Duplicate pending clip');
  const groups = new Map();
  for (const id of pendingIds) {
    const r = byId.get(id); if (!r) throw Error('Unknown pending clip');
    const key = sentenceKey(r.text);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(id);
  }
  const entries = [...groups].sort((a,b) => a[1].length-b[1].length || a[0].localeCompare(b[0]));
  const source = 0, slotStart = entries.length+1, duplicateStart=slotStart+4,sink=duplicateStart+4;
  const graph=Array.from({length:sink+1},()=>[]);
  function edge(a,b,cap,cost=0) { const f={to:b,cap,original:cap,cost,rev:graph[b].length};
    graph[a].push(f); graph[b].push({to:a,cap:0,original:0,cost:-cost,rev:graph[a].length-1}); return f; }
  const links=entries.map(([,ids],i)=>{edge(source,i+1,Math.min(8,ids.length));return Array.from({length:4},(_,s)=>[edge(i+1,slotStart+s,1),edge(i+1,duplicateStart+s,1,1)]);});
  for(let s=0;s<4;s++){edge(duplicateStart+s,slotStart+s,16);edge(slotStart+s,sink,200);}
  let flow=0;
  while(true){const previous=Array(graph.length).fill(null),distance=Array(graph.length).fill(Infinity),queue=[source],queued=new Set([source]);distance[source]=0;
    for(let q=0;q<queue.length;q++){const u=queue[q];queued.delete(u);for(let j=0;j<graph[u].length;j++){const e=graph[u][j];if(e.cap>0&&distance[e.to]>distance[u]+e.cost){distance[e.to]=distance[u]+e.cost;previous[e.to]=[u,j];if(!queued.has(e.to)){queue.push(e.to);queued.add(e.to);}}}}
    if(!previous[sink])break;
    for(let v=sink;v!==source;){const [u,j]=previous[v],e=graph[u][j];e.cap--;graph[v][e.rev].cap++;v=u;}flow++;
  }
  if(flow!==800)throw Error(`Only ${flow}/800 assignments fit the repeat limits`);
  const slots=Array.from({length:4},()=>[]),used=new Set();
  entries.forEach(([,ids],i)=>{
    const counts=links[i].map(edges=>edges.filter(e=>e.cap===0).length),chosen=Array.from({length:4},()=>[]),available=new Set(ids);
    const tasks=counts.map((n,s)=>({n,s})).sort((a,b)=>b.n-a.n);
    function assign(t){if(t===tasks.length)return true;const {n,s}=tasks[t];if(n===0)return assign(t+1);
      for(const a of [...available]){available.delete(a);if(n===1){chosen[s]=[a];if(assign(t+1))return true;}
        else for(const b of [...available])if(byId.get(a).speaker_id!==byId.get(b).speaker_id){available.delete(b);chosen[s]=[a,b];if(assign(t+1))return true;available.add(b);}
        available.add(a);}return false;}
    if(!assign(0))throw Error('Cannot allocate repeated sentence across different speakers');
    chosen.forEach((list,s)=>list.forEach(id=>{used.add(id);slots[s].push({id,supplemental:false});}));
  });
  // Stable mixed order within each category block; attachment always first.
  const rank=id=>crypto.createHash('sha256').update(id).digest('hex');
  for(const slot of slots){const ordered=[];for(const attachment of [true,false]){
      const block=slot.filter(e=>(byId.get(e.id).ambiguity_type==='syntactic_attachment')===attachment);
      const groups=new Map();for(const e of block){const key=sentenceKey(byId.get(e.id).text);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(e);}
      const repeated=[...groups.values()].filter(g=>g.length===2).sort((a,b)=>rank(a[0].id).localeCompare(rank(b[0].id)));
      const singles=[...groups.values()].filter(g=>g.length===1).flat().sort((a,b)=>rank(a.id).localeCompare(rank(b.id)));
      const sequence=[...repeated.map(g=>g[0]),...singles,...repeated.map(g=>g[1])];
      if(repeated.length&&sequence.length-repeated.length<31)throw Error('Cannot separate repeated sentences inside category block');ordered.push(...sequence);
    }slot.splice(0,slot.length,...ordered);}
  const plan={protocol:EXPERT_PROTOCOL,...provenance,slots,researcher_remainder:pendingIds.filter(id=>!used.has(id)),researcher_review:reviewIds};
  auditExpertPlan(plan,recordings);return plan;
}

export function auditExpertPlan(plan,recordings) {
  if(plan.protocol!==EXPERT_PROTOCOL||plan.slots?.length!==4)throw Error('Invalid expert plan');
  const byId=new Map(recordings.map(r=>[r.id,r])),all=new Set();
  const repeats=[],gaps=[];
  for(const slot of plan.slots){if(slot.length!==200)throw Error('Expert batch must contain 200 recordings');const sentences=new Map(),pairs=new Map();let leftAttachment=false,repeatCount=0;
    for(const [position,entry] of slot.entries()){const r=byId.get(entry.id);if(!r||all.has(entry.id)||entry.supplemental!==false)throw Error('Unknown, duplicate or supplemental expert clip');
      const key=sentenceKey(r.text),previous=sentences.get(key);
      if(previous){if(previous.repeated||previous.speaker===r.speaker_id||position-previous.position-1<30)throw Error('Expert repeat limit, speaker or spacing violation');previous.repeated=true;repeatCount++;gaps.push(position-previous.position-1);}
      else sentences.set(key,{position,speaker:r.speaker_id});
      pairs.set(r.pair_id,(pairs.get(r.pair_id)||0)+1);if(pairs.get(r.pair_id)>2)throw Error('Too many versions of a pair');
      if(r.ambiguity_type!=='syntactic_attachment')leftAttachment=true;else if(leftAttachment)throw Error('Attachment must be first');
      all.add(entry.id);}if(repeatCount>16)throw Error('Too many repeated sentences');repeats.push(repeatCount);}
  for(const group of ['researcher_remainder','researcher_review']){if(!Array.isArray(plan[group]))throw Error('Missing researcher queue');for(const id of plan[group]){if(!byId.has(id)||all.has(id))throw Error('Overlapping or unknown researcher clip');all.add(id);}}
  return {expert_batches:4,expert_recordings:800,repeated_sentences_per_batch:repeats,minimum_intervening_recordings:gaps.length?Math.min(...gaps):null,researcher_remainder:plan.researcher_remainder.length,researcher_review:plan.researcher_review.length};
}
