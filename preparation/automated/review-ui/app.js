"use strict";
const $ = id => document.getElementById(id);
const token = new URLSearchParams(location.hash.slice(1)).get("token") || "";
let items = [], decisions = {}, visible = [], current = null, dirty = false, saving = false;
let appliedScope = "all";
const noiseLabel = value => value === true ? "noisy but understandable" : value === false ? "noise flag: no" : "noise not assessed";
const names = {very_short:"Under 0.75 seconds",very_quiet:"Very quiet",mostly_silence:"Long low-energy pauses",long_edge_silence:"Long start or end pause",clipping_candidate:"Possible clipping",channel_review:"Stereo layout",silent_audio:"Digital silence",decoded_overload:"Possible overload"};
async function api(path, body) {
  const response = await fetch(path, {method:body ? "POST" : "GET", headers:{"X-Review-Token":token,...(body ? {"Content-Type":"application/json"} : {})}, ...(body ? {body:JSON.stringify(body)} : {})});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}
function notice(text, error=false) { $("notice").textContent=text; $("notice").classList.toggle("error",error); }
function okayToLeave() { return !dirty || confirm("This recording has unsaved changes. Leave without saving them?"); }
function list() {
  const done = visible.filter(r => decisions[r.id]).length;
  $("progress").textContent=`${done} of ${visible.length} reviewed`;
  $("bar").max=visible.length || 1; $("bar").value=done;
  $("queue").replaceChildren();
  visible.forEach((r, i) => {
    const button=document.createElement("button"); button.className="queue-item"; button.type="button";
    button.setAttribute("aria-current",String(r.id===current?.id));
    const label=document.createElement("span"); label.textContent=`${i+1}. ${r.pair_id} · ${r.reading}`;
    const sub=document.createElement("small"); sub.textContent=`${r.duration_sec?.toFixed(2) ?? "?"} s · ${r.source==="railway_snapshot" ? "Railway" : "Earlier collection"}`;
    label.append(sub);
    const status=document.createElement("span"); status.className=`state ${decisions[r.id]?.decision || ""}`; status.textContent=decisions[r.id] ? `${decisions[r.id].decision}${decisions[r.id].noisy_but_understandable === true ? " · noisy" : ""}` : "";
    button.append(label,status); button.addEventListener("click",()=>{if(!saving && okayToLeave()) show(r);}); $("queue").append(button);
  });
}
function show(row) {
  $("audio").pause(); current=row; dirty=false;
  $("workspace").hidden=false;
  $("position").textContent=`Recording ${visible.indexOf(row)+1} of ${visible.length}`;
  $("item-label").textContent=`${row.pair_id} · ${row.reading}`;
  $("target").textContent=row.text;
  $("interpretation").textContent=row.interpretation;
  $("label-status").textContent=row.label_status==="historical_hf_metadata" ? "Intended interpretation · historical metadata" : "Provisional labels · collection version needs confirmation";
  $("flags").replaceChildren();
  for(const flag of row.flags){const tag=document.createElement("span");tag.className="flag";tag.textContent=names[flag] || flag;$("flags").append(tag);}
  $("audio-error").hidden=true;
  $("audio").src=`/audio/${row.id}?token=${encodeURIComponent(token)}`;
  $("metrics").textContent=`${row.duration_sec?.toFixed(2) ?? "?"} seconds · RMS ${row.rms_dbfs?.toFixed(1) ?? "no signal"} dBFS · ${Math.round(100*(row.silence_fraction || 0))}% low-energy silence${row.rail_run>=3 ? ` · ${row.rail_run} consecutive full-scale samples` : ""}`;
  $("speaker").textContent=row.speaker_id; $("source").textContent=row.source; $("filename").textContent=row.hf_path;
  const decision=decisions[row.id];
  document.querySelectorAll('input[name="decision"]').forEach(r=>r.checked=r.value===decision?.decision);
  $("reason").value=decision?.reason || ""; $("notes").value=decision?.notes || "";
  $("noise").value=decision?.noisy_but_understandable == null ? "" : String(decision.noisy_but_understandable);
  $("saved-state").textContent=decision ? `Saved locally: ${decision.decision}; ${noiseLabel(decision.noisy_but_understandable)}. You can revise this decision.` : "Not reviewed yet.";
  $("previous").disabled=visible.indexOf(row)===0;
  $("next").disabled=visible.indexOf(row)===visible.length-1;
  list();
}
function matchesScope(r) {
  const d=decisions[r.id];
  return appliedScope === "all" || (appliedScope === "priority" && r.priority<3) ||
    (appliedScope === "noise-unassessed" && d?.decision === "keep" && d.noisy_but_understandable == null) ||
    (appliedScope === "noisy" && d?.noisy_but_understandable === true);
}
function filter(){appliedScope=$("scope").value;visible=items.filter(matchesScope);if(visible.length)show(visible.find(r=>!decisions[r.id]) || visible[0]);else{current=null;$("workspace").hidden=true;list();notice("No recordings in this queue.");}}
$("scope").addEventListener("change",()=>{if(okayToLeave())filter();else $("scope").value=appliedScope;});
$("decision-form").addEventListener("input",()=>{dirty=true;$("saved-state").textContent="Unsaved changes";});
$("previous").onclick=()=>{if(!saving && okayToLeave())show(visible[visible.indexOf(current)-1]);};
$("next").onclick=()=>{if(!saving && okayToLeave())show(visible[visible.indexOf(current)+1]);};
$("audio").addEventListener("error",()=>{$("audio-error").hidden=false;});
$("decision-form").addEventListener("submit",async event=>{
  event.preventDefault(); if(saving || !current)return;
  const choice=document.querySelector('input[name="decision"]:checked');
  if(!choice){notice("Choose Keep, Exclude, or Unsure first.",true);return;}
  const record=current;
  saving=true; $("save").disabled=true; $("scope").disabled=true; $("decision-form").inert=true;
  try{
    const saved=await api("/api/decision",{id:record.id,decision:choice.value,reason:$("reason").value,notes:$("notes").value,noisy_but_understandable:$("noise").value === "" ? null : $("noise").value === "true",expected_version:decisions[record.id]?.version || 0});
    decisions[record.id]=saved;dirty=false;
    if(appliedScope === "noise-unassessed" || appliedScope === "noisy") {
      const order=[...visible.slice(visible.indexOf(record)+1),...visible.slice(0,visible.indexOf(record))];
      visible=items.filter(matchesScope);
      const next=order.find(matchesScope) || visible[0];
      if(next)show(next);else{current=null;$("workspace").hidden=true;list();}
      notice(`Saved locally: ${saved.decision}; ${noiseLabel(saved.noisy_but_understandable)}. ${visible.length} recordings in this queue. HF is unchanged.`);
      return;
    }
    const index=visible.indexOf(record);
    const next=visible.slice(index+1).find(r=>!decisions[r.id]) || visible.slice(0,index).find(r=>!decisions[r.id]);
    notice(`Saved locally: ${record.pair_id} ${record.reading} → ${saved.decision}; ${noiseLabel(saved.noisy_but_understandable)}. HF is unchanged.`);
    if(next)show(next);else{show(record);notice("This queue is reviewed. Export your decisions or switch to all flagged recordings. HF is unchanged.");}
  }catch(error){notice(error.message,true);}
  finally{saving=false;$("save").disabled=false;$("scope").disabled=false;$("decision-form").inert=false;}
});
$("export").onclick=async()=>{try{const data=await api("/api/export");const blob=new Blob([JSON.stringify(data,null,2)],{type:"application/json"});const url=URL.createObjectURL(blob);const a=document.createElement("a");a.href=url;a.download="oruk-audio-review-decisions.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);notice("Exported saved decisions. Unsaved edits are not included.");}catch(error){notice(error.message,true);}};
window.addEventListener("beforeunload",event=>{if(dirty || saving){event.preventDefault();event.returnValue="";}});
async function start(){
  try{
    const data=await api("/api/queue");
    if(data.noise_flag_supported !== true)throw new Error("The review server needs to be restarted to activate the noise flag. Your saved decisions are unchanged");
    items=data.items;decisions=data.decisions;
    $("scope").options[0].textContent=`Priority recordings (${items.filter(r=>r.priority<3).length})`;
    $("scope").options[1].textContent=`All flagged recordings (${items.length})`;
    filter();notice("Listen, choose a decision, then Save & next. Decisions are stored on this computer only.");
    if(document.modelContext?.registerTool){
      const lifecycle=new AbortController();window.addEventListener("pagehide",()=>lifecycle.abort(),{once:true});
      Promise.resolve(document.modelContext.registerTool({name:"read_current_audio_review",description:"Read the current recording and its saved review decision. Does not play audio or save a decision.",inputSchema:{type:"object",properties:{},additionalProperties:false},annotations:{readOnlyHint:true,untrustedContentHint:true},execute(input){if(!input || Object.keys(input).length)throw new Error("No parameters expected");return {recording:current,decision:decisions[current.id] || null};}},{signal:lifecycle.signal})).catch(()=>{});
    }
  }catch(error){notice(`${error.message}. If the server was restarted, use the new link printed by the launcher.`,true);}
}
start();
