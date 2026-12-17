import crypto from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import pg from "pg";
import { loadStorageConfig, StudyStorage } from "../storage.mjs";

const execFileAsync = promisify(execFile);
const { Pool } = pg;
const AUDIO_EXTENSIONS = new Set([".wav", ".webm", ".m4a", ".mp3", ".ogg", ".flac"]);
const DEFAULT_LOCAL_DIR = process.env.AMBIGUITY_DATA_ROOT ? path.join(process.env.AMBIGUITY_DATA_ROOT, "recordings") : "";
const DEFAULT_OUTPUT_DIR = path.resolve("audio-integrity-reports");
const SILENCE_DBFS = -45;
const MIN_SILENCE_SECONDS = 0.25;

function parseArguments(argv) {
  const [mode = "help", ...rest] = argv;
  const options = {};
  for (let index = 0; index < rest.length; index += 1) {
    const arg = rest[index];
    if (!arg.startsWith("--")) throw new Error(`Unexpected argument: ${arg}`);
    const key = arg.slice(2);
    const value = rest[index + 1];
    if (!value || value.startsWith("--")) throw new Error(`Missing value for --${key}`);
    options[key] = value;
    index += 1;
  }
  return { mode, options };
}

function printHelp() {
  console.log(`Usage:
  node scripts/audit-audio-integrity.mjs local [--dir PATH] [--source LABEL] [--output PATH_PREFIX]
  node scripts/audit-audio-integrity.mjs railway [--output PATH_PREFIX|-]
  node scripts/audit-audio-integrity.mjs combine --local LOCAL.json --railway RAILWAY.json [--output PATH_PREFIX]

Review thresholds:
  very_short          duration < 0.75 seconds
  very_long           duration > 20 seconds
  clipping_candidate  at least one full-scale sample
  very_quiet          RMS < -35 dBFS
  mostly_silence      qualifying silence > 50% of duration
  channel_review      source is not mono

Flags create a review queue. They are not automatic exclusions.`);
}

async function walk(dir) {
  const entries = await fs.readdir(dir, { withFileTypes: true });
  const files = [];
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) files.push(...await walk(fullPath));
    else if (AUDIO_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) files.push(fullPath);
  }
  return files.sort();
}

function dbfs(amplitude) {
  return amplitude > 0 ? 20 * Math.log10(amplitude) : -Infinity;
}

function analyzePcm16Mono(buffer, sampleRate) {
  const sampleCount = Math.floor(buffer.length / 2);
  const frameSamples = Math.max(1, Math.round(sampleRate * 0.02));
  const minimumSilentFrames = Math.ceil(MIN_SILENCE_SECONDS / (frameSamples / sampleRate));
  let peak = 0;
  let sumSquares = 0;
  let clippingSamples = 0;
  let silentRunFrames = 0;
  let qualifyingSilentFrames = 0;
  let frameSquares = 0;
  let frameCount = 0;

  function finishFrame() {
    if (!frameCount) return;
    const frameRms = Math.sqrt(frameSquares / frameCount) / 32768;
    if (dbfs(frameRms) < SILENCE_DBFS) {
      silentRunFrames += 1;
    } else {
      if (silentRunFrames >= minimumSilentFrames) qualifyingSilentFrames += silentRunFrames;
      silentRunFrames = 0;
    }
    frameSquares = 0;
    frameCount = 0;
  }

  for (let index = 0; index < sampleCount; index += 1) {
    const sample = buffer.readInt16LE(index * 2);
    const absolute = Math.abs(sample);
    if (absolute > peak) peak = absolute;
    if (absolute >= 32767) clippingSamples += 1;
    sumSquares += sample * sample;
    frameSquares += sample * sample;
    frameCount += 1;
    if (frameCount === frameSamples) finishFrame();
  }
  finishFrame();
  if (silentRunFrames >= minimumSilentFrames) qualifyingSilentFrames += silentRunFrames;

  const durationSec = sampleCount / sampleRate;
  const silenceSec = Math.min(durationSec, qualifyingSilentFrames * frameSamples / sampleRate);
  const rms = sampleCount ? Math.sqrt(sumSquares / sampleCount) / 32768 : 0;
  return {
    duration_sec: durationSec,
    peak_dbfs: dbfs(peak / 32768),
    rms_dbfs: dbfs(rms),
    clipping_samples: clippingSamples,
    silence_sec: silenceSec,
    silence_fraction: durationSec ? silenceSec / durationSec : null,
  };
}

function parseWav(buffer) {
  if (buffer.length < 44 || buffer.toString("ascii", 0, 4) !== "RIFF" || buffer.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error("Not a RIFF/WAVE file");
  }
  let offset = 12;
  let format = null;
  let audio = null;
  while (offset + 8 <= buffer.length) {
    const id = buffer.toString("ascii", offset, offset + 4);
    const size = buffer.readUInt32LE(offset + 4);
    const start = offset + 8;
    const end = Math.min(buffer.length, start + size);
    if (id === "fmt " && size >= 16) {
      format = {
        audioFormat: buffer.readUInt16LE(start),
        channels: buffer.readUInt16LE(start + 2),
        sampleRate: buffer.readUInt32LE(start + 4),
        bitsPerSample: buffer.readUInt16LE(start + 14),
      };
    } else if (id === "data") {
      audio = buffer.subarray(start, end);
    }
    offset = start + size + (size % 2);
  }
  if (!format || !audio) throw new Error("WAV is missing fmt or data chunk");
  if (format.audioFormat !== 1 || format.bitsPerSample !== 16) {
    throw new Error(`Unsupported WAV encoding: format=${format.audioFormat}, bits=${format.bitsPerSample}`);
  }

  if (format.channels === 1) return { ...format, pcm: audio };
  const bytesPerFrame = format.channels * 2;
  const frameCount = Math.floor(audio.length / bytesPerFrame);
  const mono = Buffer.allocUnsafe(frameCount * 2);
  for (let frame = 0; frame < frameCount; frame += 1) {
    let sum = 0;
    for (let channel = 0; channel < format.channels; channel += 1) {
      sum += audio.readInt16LE(frame * bytesPerFrame + channel * 2);
    }
    mono.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(sum / format.channels))), frame * 2);
  }
  return { ...format, pcm: mono };
}

function buildFlags(row) {
  const flags = [];
  if (row.decode_ok === false) flags.push("decode_error");
  if (row.decode_ok === null) flags.push("signal_analysis_unavailable");
  if (row.checksum_ok === false) flags.push("checksum_mismatch");
  if (row.byte_count_ok === false) flags.push("byte_count_mismatch");
  if (row.metadata_format_ok === false) flags.push("metadata_format_mismatch");
  if (row.channels !== null && row.channels !== 1) flags.push("channel_review");
  if (Number.isFinite(row.duration_sec) && row.duration_sec < 0.75) flags.push("very_short");
  if (Number.isFinite(row.duration_sec) && row.duration_sec > 20) flags.push("very_long");
  if (Number(row.clipping_samples) > 0) flags.push("clipping_candidate");
  if (Number.isFinite(row.rms_dbfs) && row.rms_dbfs < -35) flags.push("very_quiet");
  if (Number.isFinite(row.silence_fraction) && row.silence_fraction > 0.5) flags.push("mostly_silence");
  return flags.join(";");
}

async function inspectLocalFile(filePath, root, source = "local_audio") {
  const relative = path.relative(root, filePath);
  const original = await fs.readFile(filePath);
  const probeResult = await execFileAsync("ffprobe", [
    "-v", "error", "-select_streams", "a:0",
    "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_sample,sample_fmt:format=duration,size",
    "-of", "json", filePath,
  ], { maxBuffer: 4 * 1024 * 1024 });
  const probe = JSON.parse(probeResult.stdout);
  const stream = probe.streams?.[0] ?? {};
  try {
    const decoded = await execFileAsync("ffmpeg", [
      "-v", "error", "-i", filePath, "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-",
    ], { encoding: "buffer", maxBuffer: 64 * 1024 * 1024 });
    const signal = analyzePcm16Mono(decoded.stdout, 48000);
    const row = {
      source,
      file: relative,
      object_key: null,
      speaker_id: null,
      pair_id: null,
      interpretation_id: null,
      finalized: null,
      decode_ok: true,
      mime_type: `audio/${path.extname(filePath).toLowerCase().slice(1)}`,
      codec: stream.codec_name ?? null,
      sample_rate_hz: Number(stream.sample_rate) || null,
      channels: Number(stream.channels) || null,
      bits_per_sample: Number(stream.bits_per_sample) || null,
      sample_format: stream.sample_fmt ?? null,
      bytes: original.length,
      sha256: crypto.createHash("sha256").update(original).digest("hex"),
      checksum_ok: null,
      byte_count_ok: null,
      metadata_format_ok: null,
      ...signal,
      error: null,
    };
    row.review_flags = buildFlags(row);
    return row;
  } catch (error) {
    const row = {
      source, file: relative, object_key: null, speaker_id: null,
      pair_id: null, interpretation_id: null, finalized: null, decode_ok: false,
      mime_type: `audio/${path.extname(filePath).toLowerCase().slice(1)}`,
      codec: stream.codec_name ?? null, sample_rate_hz: Number(stream.sample_rate) || null,
      channels: Number(stream.channels) || null, bits_per_sample: Number(stream.bits_per_sample) || null,
      sample_format: stream.sample_fmt ?? null, bytes: original.length,
      sha256: crypto.createHash("sha256").update(original).digest("hex"), checksum_ok: null,
      byte_count_ok: null, metadata_format_ok: null, duration_sec: null, peak_dbfs: null,
      rms_dbfs: null, clipping_samples: null, silence_sec: null, silence_fraction: null,
      error: String(error.stderr ?? error.message ?? error).slice(0, 500),
    };
    row.review_flags = buildFlags(row);
    return row;
  }
}

async function inspectRailwayRow(recording, storage) {
  try {
    const audio = recording.object_key ? await storage.get(recording.object_key) : recording.audio;
    if (!audio) throw new Error("No bucket object or legacy database audio");
    const actualSha256 = crypto.createHash("sha256").update(audio).digest("hex");
    const checksumOk = recording.sha256 ? actualSha256 === recording.sha256 : null;
    const byteCountOk = recording.byte_size !== null ? audio.length === Number(recording.byte_size) : null;
    const isWav = audio.length >= 12
      && audio.toString("ascii", 0, 4) === "RIFF"
      && audio.toString("ascii", 8, 12) === "WAVE";
    if (!isWav) {
      const row = {
        source: "railway",
        file: recording.filename,
        object_key: recording.object_key,
        speaker_id: recording.speaker_id,
        pair_id: recording.pair_id,
        interpretation_id: recording.interpretation_id,
        finalized: recording.finalized,
        decode_ok: null,
        mime_type: recording.mime_type,
        codec: null,
        sample_rate_hz: recording.sample_rate_hz,
        channels: recording.channels,
        bits_per_sample: recording.bits_per_sample,
        sample_format: null,
        bytes: audio.length,
        sha256: actualSha256,
        checksum_ok: checksumOk,
        byte_count_ok: byteCountOk,
        metadata_format_ok: null,
        duration_sec: null,
        peak_dbfs: null,
        rms_dbfs: null,
        clipping_samples: null,
        silence_sec: null,
        silence_fraction: null,
        error: "Non-WAV object: signal analysis is covered by the corresponding local source file",
      };
      row.review_flags = buildFlags(row);
      return row;
    }
    const wav = parseWav(audio);
    const signal = analyzePcm16Mono(wav.pcm, wav.sampleRate);
    const row = {
      source: "railway",
      file: recording.filename,
      object_key: recording.object_key,
      speaker_id: recording.speaker_id,
      pair_id: recording.pair_id,
      interpretation_id: recording.interpretation_id,
      finalized: recording.finalized,
      decode_ok: true,
      mime_type: recording.mime_type,
      codec: "pcm_s16le",
      sample_rate_hz: wav.sampleRate,
      channels: wav.channels,
      bits_per_sample: wav.bitsPerSample,
      sample_format: "s16",
      bytes: audio.length,
      sha256: actualSha256,
      checksum_ok: checksumOk,
      byte_count_ok: byteCountOk,
      metadata_format_ok: [
        [recording.sample_rate_hz, wav.sampleRate],
        [recording.bits_per_sample, wav.bitsPerSample],
        [recording.channels, wav.channels],
      ].every(([stored, actual]) => stored === null || Number(stored) === actual),
      ...signal,
      error: null,
    };
    row.review_flags = buildFlags(row);
    return row;
  } catch (error) {
    const row = {
      source: "railway", file: recording.filename, object_key: recording.object_key,
      speaker_id: recording.speaker_id, pair_id: recording.pair_id,
      interpretation_id: recording.interpretation_id, finalized: recording.finalized,
      decode_ok: false, mime_type: recording.mime_type, codec: null, sample_rate_hz: recording.sample_rate_hz,
      channels: recording.channels, bits_per_sample: recording.bits_per_sample,
      sample_format: null, bytes: null, sha256: null, checksum_ok: null,
      byte_count_ok: null, metadata_format_ok: null, duration_sec: null, peak_dbfs: null,
      rms_dbfs: null, clipping_samples: null, silence_sec: null, silence_fraction: null,
      error: String(error.message ?? error).slice(0, 500),
    };
    row.review_flags = buildFlags(row);
    return row;
  }
}

async function mapWithConcurrency(items, concurrency, mapper, label) {
  const results = new Array(items.length);
  let cursor = 0;
  let completed = 0;
  async function worker() {
    while (cursor < items.length) {
      const index = cursor;
      cursor += 1;
      results[index] = await mapper(items[index]);
      completed += 1;
      if (completed % 25 === 0 || completed === items.length) {
        process.stderr.write(`${label}: ${completed}/${items.length}\n`);
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length || 1) }, () => worker()));
  return results;
}

function percentile(values, p) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p))];
}

function makeReport(rows, scope) {
  const flagCounts = {};
  for (const row of rows) {
    for (const flag of String(row.review_flags ?? "").split(";").filter(Boolean)) {
      flagCounts[flag] = (flagCounts[flag] ?? 0) + 1;
    }
  }
  const durations = rows.map((row) => row.duration_sec).filter(Number.isFinite);
  return {
    generated_at: new Date().toISOString(),
    scope,
    thresholds: {
      silence_dbfs: SILENCE_DBFS,
      minimum_silence_seconds: MIN_SILENCE_SECONDS,
      note: "Flags create a review queue and are not automatic exclusions.",
    },
    summary: {
      files_checked: rows.length,
      decodable_files: rows.filter((row) => row.decode_ok).length,
      signal_analysis_unavailable: rows.filter((row) => row.decode_ok === null).length,
      files_with_review_flags: rows.filter((row) => row.review_flags).length,
      finalized_railway_files: rows.filter((row) => row.source === "railway" && row.finalized).length,
      flag_counts: flagCounts,
      duration_sec: {
        min: percentile(durations, 0),
        p25: percentile(durations, 0.25),
        median: percentile(durations, 0.5),
        p75: percentile(durations, 0.75),
        max: percentile(durations, 1),
      },
    },
    rows,
  };
}

function csvCell(value) {
  if (value === null || value === undefined) return "";
  if (value === -Infinity) return "-Infinity";
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

async function writeReport(report, outputPrefix) {
  if (outputPrefix === "-") {
    process.stdout.write(`${JSON.stringify(report)}\n`);
    return;
  }
  const resolved = path.resolve(outputPrefix);
  await fs.mkdir(path.dirname(resolved), { recursive: true });
  await fs.writeFile(`${resolved}.json`, `${JSON.stringify(report, null, 2)}\n`);
  const headers = [
    "source", "file", "object_key", "speaker_id", "pair_id", "interpretation_id", "finalized",
    "decode_ok", "mime_type", "codec", "sample_rate_hz", "channels", "bits_per_sample", "sample_format",
    "bytes", "sha256", "checksum_ok", "byte_count_ok", "metadata_format_ok", "duration_sec",
    "peak_dbfs", "rms_dbfs", "clipping_samples", "silence_sec", "silence_fraction",
    "review_flags", "error",
  ];
  const csv = [headers.join(","), ...report.rows.map((row) => headers.map((header) => csvCell(row[header])).join(","))].join("\n");
  await fs.writeFile(`${resolved}.csv`, `${csv}\n`);
  console.log(JSON.stringify({ json: `${resolved}.json`, csv: `${resolved}.csv`, summary: report.summary }, null, 2));
}

async function runLocal(options) {
  if (!options.dir && !DEFAULT_LOCAL_DIR) throw new Error("Set --dir or AMBIGUITY_DATA_ROOT for external recordings");
  const directory = path.resolve(options.dir || DEFAULT_LOCAL_DIR);
  const files = await walk(directory);
  const rows = await mapWithConcurrency(files, 6, (file) => inspectLocalFile(file, directory, options.source || "local_audio"), "Local audio");
  const output = options.output || path.join(DEFAULT_OUTPUT_DIR, "local-audio-integrity");
  await writeReport(makeReport(rows, `Local audio in ${directory}`), output);
}

async function runRailway(options) {
  if (!process.env.DATABASE_URL) throw new Error("DATABASE_URL is required. Run this mode inside the Railway service.");
  const pool = new Pool({ connectionString: process.env.DATABASE_URL });
  const storage = new StudyStorage(loadStorageConfig());
  try {
    const result = await pool.query(`
      SELECT r.speaker_id, r.filename, r.pair_id, r.interpretation_id, r.mime_type,
             r.sha256, r.object_key, r.byte_size, r.sample_rate_hz, r.bits_per_sample,
             r.channels, r.audio,
             EXISTS (
               SELECT 1 FROM ambiguity_study_documents d
               WHERE d.speaker_id = r.speaker_id AND d.kind = 'session'
             ) AS finalized
      FROM ambiguity_recordings r
      ORDER BY r.speaker_id, r.filename
    `);
    const rows = await mapWithConcurrency(result.rows, 4, (row) => inspectRailwayRow(row, storage), "Railway audio");
    const output = options.output || path.join(DEFAULT_OUTPUT_DIR, "railway-audio-integrity");
    await writeReport(makeReport(rows, "Railway recordings table and bucket objects"), output);
  } finally {
    await pool.end();
  }
}

async function runCombine(options) {
  if (!options.local || !options.railway) throw new Error("combine requires --local and --railway JSON reports");
  const local = JSON.parse(await fs.readFile(path.resolve(options.local), "utf8"));
  const railway = JSON.parse(await fs.readFile(path.resolve(options.railway), "utf8"));
  const output = options.output || path.join(DEFAULT_OUTPUT_DIR, "combined-audio-integrity");
  await writeReport(makeReport([...local.rows, ...railway.rows], "Local previous run plus Railway recordings"), output);
}

const { mode, options } = parseArguments(process.argv.slice(2));
if (mode === "local") await runLocal(options);
else if (mode === "railway") await runRailway(options);
else if (mode === "combine") await runCombine(options);
else printHelp();
