import assert from "node:assert/strict";
import test from "node:test";
import { digest, labelDigest, validateManifest, hfBytes, HfSource, readConfig } from "../hf-source.mjs";

const rev="a".repeat(40), repo="oruk/oruk-ambiguity-bench-v1";
function fixture(){
  const audio=Buffer.from("original bytes");
  const r={hf_path:"data/native/audio/one.wav",audio_sha256:digest(audio),audio_bytes:audio.length,mime_type:"audio/wav",
    pair_id:"pair1",speaker_id:"speaker",sentence_key:"sentence",text:"a sentence",interpretation_1:"meaning one",interpretation_2:"meaning two",
    intended_interpretation:"r1",label_status:"verified_historical_metadata",
    label_evidence:{revision:rev,metadata_path:"data/native/metadata.csv",metadata_sha256:"b".repeat(64)}};
  r.label_version=labelDigest(r);r.id=digest(JSON.stringify([r.hf_path,r.audio_sha256,r.label_version,r.intended_interpretation]));
  return {audio,manifest:{schema_version:1,repository:repo,data_revision:rev,source_metadata_sha256:{"data/native/metadata.csv":"b".repeat(64)},recordings:[r],held_recordings:[]}};
}
test("verified labels accepted; candidates, modified mappings and duplicates blocked",()=>{
  assert.equal(validateManifest(fixture().manifest).recordings.length,1);
  for(const mutate of [m=>m.recordings[0].label_status="candidate_requires_version_confirmation",m=>m.recordings[0].interpretation_1="changed",m=>m.recordings.push(m.recordings[0]),m=>m.held_recordings.push({hf_path:m.recordings[0].hf_path}),m=>m.recordings[0].label_evidence.metadata_sha256="c".repeat(64)]){
    const {manifest}=fixture();mutate(manifest);assert.throws(()=>validateManifest(manifest));
  }
});
test("immutable manifest config required",()=>{
  assert.throws(()=>readConfig({HF_TOKEN:"test",HF_MANIFEST_REVISION:"main",HF_MANIFEST_PATH:"manifest.json",HF_MANIFEST_SHA256:"a".repeat(64)}));
  assert.throws(()=>readConfig({HF_TOKEN:"test",HF_MANIFEST_REVISION:rev,HF_MANIFEST_PATH:"../secret",HF_MANIFEST_SHA256:"a".repeat(64)}));
});
test("reviewed manifests reject exclusions, incomplete noise flags and unbound quality evidence",()=>{
  function reviewed() {
    const {manifest}=fixture();manifest.schema_version=2;
    manifest.quality_evidence={revision:rev,metadata_path:'quality/clip-review/annotations.jsonl',metadata_sha256:'e'.repeat(64)};
    manifest.source_metadata_sha256[manifest.quality_evidence.metadata_path]='e'.repeat(64);
    Object.assign(manifest.recordings[0],{ambiguity_type:'syntactic_attachment',quality_decision:'keep',noisy_but_understandable:true,quality_evidence_sha256:'e'.repeat(64)});
    return manifest;
  }
  assert.equal(validateManifest(reviewed()).recordings.length,1);
  for(const mutate of [m=>m.recordings[0].quality_decision='exclude',m=>m.recordings[0].noisy_but_understandable=null,
    m=>m.recordings[0].quality_evidence_sha256='f'.repeat(64),m=>m.quality_evidence.revision='b'.repeat(40)]) {
    const m=reviewed();mutate(m);assert.throws(()=>validateManifest(m));
  }
});
test("collection history is bound to exact metadata, labels and recording dates",()=>{
  function reconstructed() {
    const {manifest}=fixture(), row=manifest.recordings[0];
    const commit='d'.repeat(40), sha='e'.repeat(64);
    const history={method:'reconstructed_deployment_history',repository:'https://github.com/iambusra/voicedata-collection',
      stimuli_path:'stimuli/study-items.json',stimuli_sha256:sha,
      metadata_path:row.label_evidence.metadata_path,metadata_sha256:row.label_evidence.metadata_sha256,
      recording_start:'2026-08-24T00:00:00Z',recording_end:'2026-09-08T23:59:59Z',
      deployments:[{commit}],versions:{[commit]:{stimuli_sha256:sha}},label_versions:{[row.pair_id]:row.label_version}};
    manifest.collection_evidence=history;
    row.label_status='reconstructed_collection_history';row.recorded_at='2026-08-25T12:00:00Z';
    row.label_evidence.collection_evidence_sha256=digest(JSON.stringify(history));
    return manifest;
  }
  assert.equal(validateManifest(reconstructed()).recordings.length,1);
  for(const mutate of [m=>delete m.collection_evidence,
    m=>m.collection_evidence.label_versions.pair1='f'.repeat(64),
    m=>m.collection_evidence.deployments[0].commit='missing',
    m=>m.recordings[0].recorded_at='2026-10-01T00:00:00Z',
    m=>m.recordings[0].label_evidence.collection_evidence_sha256='f'.repeat(64)]) {
    const m=reconstructed();mutate(m);assert.throws(()=>validateManifest(m));
  }
});
test("private HF token is not forwarded to CDN redirects",async()=>{
  const calls=[];
  const fake=async(url,opts)=>{calls.push({url:String(url),headers:opts.headers});return calls.length===1?
    new Response(null,{status:302,headers:{location:"https://cas-bridge.xethub.hf.co/signed"}}):new Response("wav");};
  const bytes=await hfBytes({repository:repo,token:"secret"},rev,"audio.wav",3,fake);
  assert.equal(bytes.toString(),"wav");assert.equal(calls[0].headers.Authorization,"Bearer secret");assert.deepEqual(calls[1].headers,{});
});
test("untrusted redirects, oversized files and HTTP failures fail closed",async()=>{
  for(const response of [new Response(null,{status:302,headers:{location:"https://attacker.invalid/a"}}),new Response("too big"),new Response("oops",{status:403})]){
    await assert.rejects(hfBytes({repository:repo,token:"secret"},rev,"audio.wav",3,async()=>response));
  }
});
test("audio is served only for eligible pinned recordings and verified bytes",async()=>{
  const {audio,manifest}=fixture();const row=manifest.recordings[0];
  const source=new HfSource({repository:repo,token:"secret"},manifest,async()=>new Response(audio));
  assert.deepEqual((await source.audio(row.id,rev)).bytes,audio);
  await assert.rejects(source.audio("unknown",rev));await assert.rejects(source.audio(row.id,"b".repeat(40)));
  const corrupt=new HfSource({repository:repo,token:"secret"},manifest,async()=>new Response("wrong"));
  await assert.rejects(corrupt.audio(row.id,rev));
});
test("source refuses public repositories and a manifest checksum mismatch",async()=>{
  const config={repository:repo,token:"secret",manifestRevision:rev,manifestPath:"manifest.json",manifestSha256:"c".repeat(64)};
  await assert.rejects(HfSource.load(config,async()=>Response.json({private:false})));
  let count=0;
  await assert.rejects(HfSource.load(config,async()=>++count===1?Response.json({private:true}):Response.json(fixture().manifest)));
});
