import crypto from "node:crypto";
import fs from "node:fs/promises";

const SHA = /^[a-f0-9]{64}$/;
const REV = /^[a-f0-9]{40}$/;
export const digest = data => crypto.createHash("sha256").update(data).digest("hex");
export const labelDigest = row => digest(JSON.stringify([row.text, row.interpretation_1, row.interpretation_2]));

function safePath(value) {
  return typeof value === "string" && value.length < 500 && !value.startsWith("/") &&
    !value.includes("\\") && value.split("/").every(part => part && part !== "." && part !== "..");
}

export function validateManifest(manifest) {
  if (![1, 2].includes(manifest?.schema_version) || manifest.repository !== "oruk/oruk-ambiguity-bench-v1" || !REV.test(manifest.data_revision)) {
    throw new Error("Invalid pinned validation manifest");
  }
  if (!Array.isArray(manifest.recordings) || !manifest.recordings.length || !Array.isArray(manifest.held_recordings)) {
    throw new Error("Manifest needs verified recordings and an explicit holdback list");
  }
  const held = new Set(manifest.held_recordings.map(r => r.hf_path));
  const quality = manifest.quality_evidence;
  if (manifest.schema_version === 2 && (quality?.revision !== manifest.data_revision ||
      quality?.metadata_path !== "quality/clip-review/annotations.jsonl" || !SHA.test(quality?.metadata_sha256) ||
      manifest.source_metadata_sha256?.[quality.metadata_path] !== quality.metadata_sha256)) {
    throw new Error("Manifest requires pinned clip-quality annotations");
  }
  const histories = Array.isArray(manifest.collection_evidence) ? manifest.collection_evidence : manifest.collection_evidence ? [manifest.collection_evidence] : [];
  const historyByDigest = new Map();
  for (const history of histories) {
    if (history.method !== "reconstructed_deployment_history" ||
        history.repository !== "https://github.com/iambusra/voicedata-collection" ||
        history.stimuli_path !== "stimuli/study-items.json" || !SHA.test(history.stimuli_sha256) ||
        !SHA.test(history.metadata_sha256) || manifest.source_metadata_sha256?.[history.metadata_path] !== history.metadata_sha256 ||
        !Array.isArray(history.deployments) || !history.deployments.length ||
        !Number.isFinite(Date.parse(history.recording_start)) || !Number.isFinite(Date.parse(history.recording_end)) ||
        Date.parse(history.recording_start) > Date.parse(history.recording_end) ||
        history.deployments.some(d => !REV.test(d.commit) || history.versions?.[d.commit]?.stimuli_sha256 !== history.stimuli_sha256)) {
      throw new Error("Invalid collection-version evidence");
    }
    historyByDigest.set(digest(JSON.stringify(history)), history);
  }
  const ids = new Set(), paths = new Set();
  for (const row of manifest.recordings) {
    if (manifest.schema_version === 2 && !["syntactic_attachment", "question_vs_statement", "contrastive_focus", "sarcasm", "negation_scope"].includes(row.ambiguity_type)) {
      throw new Error("Reviewed manifest requires a verified ambiguity category");
    }
    if (manifest.schema_version === 2 && (row.quality_decision !== "keep" || typeof row.noisy_but_understandable !== "boolean" ||
        row.quality_evidence_sha256 !== quality.metadata_sha256)) {
      throw new Error("Only reviewed Keep recordings with a completed noise flag are eligible");
    }
    if (!SHA.test(row.id) || ids.has(row.id) || paths.has(row.hf_path) || held.has(row.hf_path) || !safePath(row.hf_path) ||
        !SHA.test(row.audio_sha256) || !Number.isSafeInteger(row.audio_bytes) || row.audio_bytes <= 0 || row.audio_bytes > 64 * 1024 * 1024 ||
        !["audio/wav", "audio/mpeg", "audio/mp4", "audio/webm"].includes(row.mime_type)) {
      throw new Error("Invalid, duplicate, or held-back recording in manifest");
    }
    for (const field of ["pair_id", "speaker_id", "sentence_key", "text", "interpretation_1", "interpretation_2"]) {
      if (typeof row[field] !== "string" || !row[field].trim()) throw new Error("Incomplete recording labels");
    }
    if (row.interpretation_1 === row.interpretation_2 || !["r1", "r2"].includes(row.intended_interpretation) ||
        row.label_version !== labelDigest(row) ||
        row.label_evidence?.revision !== manifest.data_revision || !SHA.test(row.label_evidence?.metadata_sha256) ||
        manifest.source_metadata_sha256?.[row.label_evidence?.metadata_path] !== row.label_evidence.metadata_sha256) {
      throw new Error("Unverified or inconsistent interpretation pair");
    }
    if (row.label_status === "reconstructed_collection_history") {
      const recordedAt = Date.parse(row.recorded_at);
      const history = historyByDigest.get(row.label_evidence.collection_evidence_sha256);
      if (!history ||
          row.label_evidence.metadata_path !== history.metadata_path || history.label_versions?.[row.pair_id] !== row.label_version ||
          !Number.isFinite(recordedAt) || recordedAt < Date.parse(history.recording_start) || recordedAt > Date.parse(history.recording_end)) {
        throw new Error("Recording is not covered by the audited collection history");
      }
    } else if (row.label_status !== "verified_historical_metadata") {
      throw new Error("Unverified interpretation provenance");
    }
    const expectedId = digest(JSON.stringify([row.hf_path, row.audio_sha256, row.label_version, row.intended_interpretation]));
    if (row.id !== expectedId) throw new Error("Recording ID does not bind audio and interpretation version");
    ids.add(row.id); paths.add(row.hf_path);
  }
  return manifest;
}

export function readConfig(env = process.env) {
  const result = {token: env.HF_TOKEN || "", repository: "oruk/oruk-ambiguity-bench-v1",
    manifestRevision: env.HF_MANIFEST_REVISION || "", manifestPath: env.HF_MANIFEST_PATH || "",
    manifestSha256: env.HF_MANIFEST_SHA256 || "", localManifest: env.HF_LOCAL_MANIFEST || ""};
  if (!result.token || !SHA.test(result.manifestSha256) || (!result.localManifest && (!REV.test(result.manifestRevision) || !safePath(result.manifestPath)))) {
    throw new Error("Set a read-only HF_TOKEN, HF_MANIFEST_SHA256, and pinned HF_MANIFEST_REVISION/HF_MANIFEST_PATH");
  }
  return result;
}

export async function hfBytes(config, revision, file, maximum, fetcher = fetch) {
  if (!REV.test(revision) || !safePath(file)) throw new Error("Invalid HF source path/revision");
  let url = new URL(`https://huggingface.co/datasets/${config.repository}/resolve/${revision}/${file.split("/").map(encodeURIComponent).join("/")}`);
  for (let redirects = 0; redirects < 6; redirects++) {
    const response = await fetcher(url, {headers: url.hostname === "huggingface.co" ? {Authorization: `Bearer ${config.token}`} : {},
      redirect: "manual", signal: AbortSignal.timeout(60000)});
    if ([301,302,303,307,308].includes(response.status)) {
      const location = response.headers.get("location");
      if (!location) throw new Error("HF redirect missing destination");
      const next = new URL(location, url);
      if (next.protocol !== "https:" || next.username || next.password ||
          !(next.hostname === "huggingface.co" || next.hostname.endsWith(".huggingface.co") || next.hostname.endsWith(".hf.co"))) {
        throw new Error("Untrusted HF download redirect");
      }
      await response.body?.cancel(); url = next; continue;
    }
    if (!response.ok) { await response.body?.cancel(); throw new Error(`HF read failed (${response.status})`); }
    if (Number(response.headers.get("content-length")) > maximum) { await response.body?.cancel(); throw new Error("HF file exceeds expected size"); }
    const chunks=[]; let size=0;
    for await (const chunk of response.body) {
      size += chunk.length;
      if (size > maximum) { throw new Error("HF file exceeds expected size"); }
      chunks.push(chunk);
    }
    return Buffer.concat(chunks);
  }
  throw new Error("Too many HF redirects");
}

export class HfSource {
  constructor(config, manifest, fetcher = fetch) {
    this.config = config; this.manifest = validateManifest(manifest); this.fetcher = fetcher;
    this.recordings = new Map(manifest.recordings.map(row => [row.id, row]));
  }
  static async load(config, fetcher = fetch) {
    const info = await fetcher(`https://huggingface.co/api/datasets/${config.repository}`, {
      headers: {Authorization: `Bearer ${config.token}`}, redirect: "error", signal: AbortSignal.timeout(30000)});
    if (!info.ok || (await info.json()).private !== true) throw new Error("Expected accessible private HF dataset");
    const data = config.localManifest ? await fs.readFile(config.localManifest) :
      await hfBytes(config, config.manifestRevision, config.manifestPath, 16 * 1024 * 1024, fetcher);
    if (digest(data) !== config.manifestSha256) throw new Error("Validation manifest checksum mismatch");
    return new HfSource(config, JSON.parse(data), fetcher);
  }
  async audio(recordingId, revision) {
    const row = this.recordings.get(recordingId);
    if (!row || revision !== this.manifest.data_revision) throw new Error("Recording not in current pinned source");
    const bytes = await hfBytes(this.config, revision, row.hf_path, row.audio_bytes, this.fetcher);
    if (bytes.length !== row.audio_bytes || digest(bytes) !== row.audio_sha256) throw new Error("Audio integrity check failed");
    return {bytes, mimeType: row.mime_type};
  }
}
