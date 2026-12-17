import crypto from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import fs from 'node:fs/promises';
import pg from "pg";
import { HfSource, readConfig } from "./hf-source.mjs";
import { BALANCED_PROTOCOL, buildBalancedPlan, auditBalancedPlan } from "./balanced-allocation.mjs";
import { EXPERT_PROTOCOL, auditExpertPlan } from './expert-allocation.mjs';
import { attentionChecks, interpretationForChoice, orderRecordings, publicCheck, publicTrial, recordingStates, selectRecordings, sentenceKey, sessionSteps } from "./validation-logic.mjs";

const { Pool } = pg;
const root = path.dirname(fileURLToPath(import.meta.url));

export async function createValidationApp({ source, resultsPool, settings = process.env }) {
if (source.manifest.schema_version !== 2) throw new Error("Rebuild the HF manifest from reviewed Keep clips before running validation");
const trialsPerSession = positiveInteger(settings.TRIALS_PER_SESSION, 150);
if ([...source.recordings.values()].some(row => !row.ambiguity_type)) throw new Error("Rebuild the source manifest with verified ambiguity categories");
const leaseMinutes = positiveInteger(settings.SESSION_LEASE_MINUTES, 60);
const previewOnly = settings.PREVIEW_ONLY === "true";
const useBalancedPlan = settings.ALLOCATION_MODE === "balanced-62";
const useExpertPlan = settings.ALLOCATION_MODE === 'expert-200';
if (settings.ALLOCATION_MODE && !['balanced-62', 'adaptive', 'expert-200'].includes(settings.ALLOCATION_MODE)) throw new Error('Unknown ALLOCATION_MODE');
if (useBalancedPlan && trialsPerSession !== 150) throw new Error('Balanced allocation requires 150 recordings per session');
if (useExpertPlan && trialsPerSession !== 200) throw new Error('Expert allocation requires 200 recordings per session');
let expertPlan=null,expertPlanId=null;
let balancedPlan = null;
const balancedPlanId = sha256(JSON.stringify([BALANCED_PROTOCOL, source.manifest.data_revision, source.config.manifestSha256]));
const app = express();

function positiveInteger(value, fallback) {
  const parsed = Number(value);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : fallback;
}

function cleanText(value, maxLength = 200) {
  return String(value || "").trim().slice(0, maxLength);
}

function sha256(value) {
  return crypto.createHash("sha256").update(String(value)).digest("hex");
}

function secureEqual(left, right) {
  if (!left || !right || left.length !== right.length) return false;
  return crypto.timingSafeEqual(Buffer.from(left), Buffer.from(right));
}

async function initializeResultsDatabase() {
  await resultsPool.query(`
    CREATE TABLE IF NOT EXISTS validation_hf_sessions (
      id UUID PRIMARY KEY,
      validator_id TEXT NOT NULL,
      token_hash TEXT NOT NULL,
      dataset_revision TEXT NOT NULL,
      manifest_sha256 TEXT NOT NULL,
      status TEXT NOT NULL CHECK (status IN ('active', 'completed', 'expired')) DEFAULT 'active',
      is_demo BOOLEAN NOT NULL DEFAULT FALSE,
      completion_code TEXT,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      completed_at TIMESTAMPTZ,
      updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    CREATE INDEX IF NOT EXISTS validation_hf_sessions_validator_idx
      ON validation_hf_sessions (validator_id, created_at DESC);

    CREATE TABLE IF NOT EXISTS validation_hf_assignments (
      id BIGSERIAL PRIMARY KEY,
      session_id UUID NOT NULL REFERENCES validation_hf_sessions(id) ON DELETE CASCADE,
      source_recording_id TEXT NOT NULL,
      source_audio_sha256 TEXT NOT NULL,
      source_hf_path TEXT NOT NULL,
      label_version TEXT NOT NULL,
      sentence TEXT NOT NULL,
      interpretation_1 TEXT NOT NULL,
      interpretation_2 TEXT NOT NULL,
      source_speaker_id TEXT NOT NULL,
      pair_id TEXT NOT NULL,
      intended_interpretation TEXT NOT NULL CHECK (intended_interpretation IN ('r1', 'r2')),
      choice_a_interpretation TEXT NOT NULL CHECK (choice_a_interpretation IN ('r1', 'r2')),
      position INTEGER NOT NULL,
      selected_choice TEXT CHECK (selected_choice IN ('a', 'b')),
      selected_interpretation TEXT CHECK (selected_interpretation IN ('r1', 'r2')),
      unusable BOOLEAN,
      response_ms INTEGER,
      responded_at TIMESTAMPTZ,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      UNIQUE (session_id, source_recording_id),
      UNIQUE (session_id, position)
    );
    CREATE INDEX IF NOT EXISTS validation_hf_assignments_recording_idx
      ON validation_hf_assignments (source_recording_id, responded_at);
    ALTER TABLE validation_hf_sessions ADD COLUMN IF NOT EXISTS attention_passed BOOLEAN;
    ALTER TABLE validation_hf_sessions ADD COLUMN IF NOT EXISTS attention_correct INTEGER;
    ALTER TABLE validation_hf_sessions ADD COLUMN IF NOT EXISTS protocol_version TEXT;
    ALTER TABLE validation_hf_assignments ADD COLUMN IF NOT EXISTS ambiguity_type TEXT;
    ALTER TABLE validation_hf_assignments ADD COLUMN IF NOT EXISTS supplemental BOOLEAN NOT NULL DEFAULT FALSE;
    ALTER TABLE validation_hf_assignments ADD COLUMN IF NOT EXISTS unusable_reason TEXT
      CHECK (unusable_reason IN ('no_speech','disruption','cut_off','text_mismatch','other'));
    ALTER TABLE validation_hf_assignments ADD COLUMN IF NOT EXISTS unusable_details TEXT
      CHECK (char_length(unusable_details) <= 500);
    CREATE TABLE IF NOT EXISTS validation_hf_attention_checks (
      id BIGSERIAL PRIMARY KEY,
      session_id UUID NOT NULL REFERENCES validation_hf_sessions(id) ON DELETE CASCADE,
      check_number INTEGER NOT NULL CHECK (check_number BETWEEN 1 AND 3),
      after_position INTEGER NOT NULL,
      expected_choice TEXT NOT NULL CHECK (expected_choice IN ('a','b')),
      selected_choice TEXT CHECK (selected_choice IN ('a','b')),
      correct BOOLEAN,
      response_ms INTEGER,
      responded_at TIMESTAMPTZ,
      UNIQUE(session_id, check_number)
    );
    CREATE TABLE IF NOT EXISTS validation_hf_speaker_checks (
      id UUID PRIMARY KEY,
      validator_id TEXT NOT NULL,
      token_hash TEXT NOT NULL,
      is_demo BOOLEAN NOT NULL,
      short_demo BOOLEAN NOT NULL,
      first_answer INTEGER CHECK (first_answer BETWEEN 1 AND 3),
      second_answer INTEGER CHECK (second_answer BETWEEN 1 AND 3),
      status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','passed','failed')),
      completion_code TEXT UNIQUE,
      session_id UUID UNIQUE REFERENCES validation_hf_sessions(id),
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
      updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    ALTER TABLE validation_hf_speaker_checks ALTER COLUMN validator_id DROP NOT NULL;
    CREATE TABLE IF NOT EXISTS validation_hf_allocation_plans (
      id TEXT PRIMARY KEY,
      manifest_sha256 TEXT NOT NULL,
      dataset_revision TEXT NOT NULL,
      protocol TEXT NOT NULL,
      plan JSONB NOT NULL,
      created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    ALTER TABLE validation_hf_sessions ADD COLUMN IF NOT EXISTS allocation_plan_id TEXT REFERENCES validation_hf_allocation_plans(id);
    ALTER TABLE validation_hf_sessions ADD COLUMN IF NOT EXISTS allocation_slot INTEGER CHECK (allocation_slot >= 0 AND allocation_slot < 62);
    CREATE INDEX IF NOT EXISTS validation_hf_sessions_plan_idx
      ON validation_hf_sessions (allocation_plan_id, allocation_slot, is_demo, status);
  `);
}

async function initializeBalancedPlan() {
  if (!useBalancedPlan) return;
  let result = await resultsPool.query('SELECT plan FROM validation_hf_allocation_plans WHERE id=$1', [balancedPlanId]);
  if (!result.rowCount) {
    const plan = buildBalancedPlan([...source.recordings.values()], balancedPlanId);
    await resultsPool.query(`INSERT INTO validation_hf_allocation_plans
      (id,manifest_sha256,dataset_revision,protocol,plan) VALUES ($1,$2,$3,$4,$5)
      ON CONFLICT (id) DO NOTHING`,
      [balancedPlanId, source.config.manifestSha256, source.manifest.data_revision, BALANCED_PROTOCOL, JSON.stringify(plan)]);
    result = await resultsPool.query('SELECT plan FROM validation_hf_allocation_plans WHERE id=$1', [balancedPlanId]);
  }
  balancedPlan = result.rows[0].plan;
  auditBalancedPlan(balancedPlan, [...source.recordings.values()]);
}

async function loadEligibleRecordings() {
  return [...source.recordings.values()];
}

async function initializeExpertPlan() {
  if(!useExpertPlan)return;
  expertPlan=JSON.parse(await fs.readFile(settings.EXPERT_PLAN_PATH || path.join(root,'expert-plan.json'),'utf8'));
  auditExpertPlan(expertPlan,[...source.recordings.values()]);
  if(expertPlan.manifest_sha256!==source.config.manifestSha256||expertPlan.dataset_revision!==source.manifest.data_revision)throw Error('Expert plan source mismatch');
  expertPlanId=sha256(JSON.stringify(expertPlan));
  await resultsPool.query(`INSERT INTO validation_hf_allocation_plans (id,manifest_sha256,dataset_revision,protocol,plan)
    VALUES ($1,$2,$3,$4,$5) ON CONFLICT(id) DO NOTHING`,[expertPlanId,source.config.manifestSha256,source.manifest.data_revision,EXPERT_PROTOCOL,JSON.stringify(expertPlan)]);
  const saved=(await resultsPool.query('SELECT plan FROM validation_hf_allocation_plans WHERE id=$1',[expertPlanId])).rows[0].plan;
  auditExpertPlan(saved,[...source.recordings.values()]);expertPlan=saved;
}

async function expireOldSessions(client) {
  await client.query(
    `UPDATE validation_hf_sessions
     SET status = 'expired', updated_at = NOW()
     WHERE status = 'active'
       AND updated_at < NOW() - ($1::TEXT || ' minutes')::INTERVAL`,
    [leaseMinutes],
  );
}

async function assignmentCounts(client) {
  const result = await client.query(`
    SELECT a.source_recording_id, a.selected_interpretation, a.unusable, a.responded_at,
           s.validator_id, s.status, s.attention_passed
    FROM validation_hf_assignments a
    JOIN validation_hf_sessions s ON s.id = a.session_id
    WHERE s.is_demo = FALSE AND s.status IN ('active', 'completed')
    ORDER BY s.completed_at ASC NULLS LAST, a.id ASC
  `);
  return recordingStates(result.rows);
}

async function authorizeSession(sessionId, token, { allowCompleted = false, client = resultsPool, lock = false } = {}) {
  if (!sessionId || !token) return null;
  const result = await client.query(
    `SELECT * FROM validation_hf_sessions
     WHERE id = $1 AND status ${allowCompleted ? "IN ('active', 'completed')" : "= 'active'"}${lock ? " FOR UPDATE" : ""}`,
    [sessionId],
  );
  const session = result.rows[0];
  if (!session || !secureEqual(session.token_hash, sha256(token)) ||
      session.dataset_revision !== source.manifest.data_revision || session.manifest_sha256 !== source.config.manifestSha256) return null;
  if (session.status === "active" && Date.now() - new Date(session.updated_at).getTime() > leaseMinutes * 60_000) return null;
  return session;
}

app.disable("x-powered-by");
app.use((_req, res, next) => {
  res.set({
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
  });
  next();
});
app.use(express.json({ limit: "128kb" }));
app.use(express.static(path.join(root, "public"), { index: "index.html" }));
app.use("/api", (_req, res, next) => {
  res.set("Cache-Control", "no-store");
  next();
});

app.get("/healthz", async (_req, res) => {
  try {
    await resultsPool.query("SELECT 1");
    res.json({ ok: true, mode: "human-validation", preview_only: previewOnly, source: "pinned-hf", eligible_recordings: source.recordings.size, held_recordings: source.manifest.held_recordings.length,
      allocation_mode: useExpertPlan ? 'expert-200' : useBalancedPlan ? 'balanced-62' : 'adaptive', trials_per_session: trialsPerSession,
      planned_participants: useExpertPlan ? 4 : useBalancedPlan ? 62 : null });
  } catch (error) {
    res.status(503).json({ ok: false, error: "Validation results database unavailable" });
  }
});

function publicSpeakerCheck(row) {
  return { check_id: row.id, status: row.status, attempt: row.first_answer === null ? 1 : 2,
    completion_code: row.completion_code, is_demo: row.is_demo };
}

app.post("/api/speaker-check/start", async (req, res, next) => {
  const validatorId = cleanText(req.body?.validator_id, 120) || null;
  const id = crypto.randomUUID(), token = crypto.randomBytes(32).toString("base64url");
  const shortDemo = req.body?.demo === true;
  try {
    const result = await resultsPool.query(`INSERT INTO validation_hf_speaker_checks
      (id,validator_id,token_hash,is_demo,short_demo) VALUES ($1,$2,$3,$4,$5) RETURNING *`,
      [id, validatorId, sha256(token), previewOnly || shortDemo, shortDemo]);
    res.json({ ...publicSpeakerCheck(result.rows[0]), token });
  } catch (error) { next(error); }
});

app.post("/api/speaker-check/answer", async (req, res, next) => {
  const { check_id: id, token, attempt, answer } = req.body || {};
  if (![1,2].includes(attempt) || ![1,2,3].includes(answer)) {
    return res.status(400).json({ error: "Select 1, 2, or 3." });
  }
  const client = await resultsPool.connect();
  try {
    await client.query("BEGIN");
    const found = await client.query("SELECT * FROM validation_hf_speaker_checks WHERE id=$1 FOR UPDATE", [id]);
    const row = found.rows[0];
    let result;
    if (!row || !secureEqual(row.token_hash, sha256(token || ""))) {
      result = { status: 403, body: { error: "Invalid speaker check." } };
    } else {
      const saved = attempt === 1 ? row.first_answer : row.second_answer;
      if (saved !== null) {
        result = saved === answer ? { body: publicSpeakerCheck(row) }
          : { status: 409, body: { error: "This answer has already been saved." } };
      } else if (row.status !== "pending" || attempt !== (row.first_answer === null ? 1 : 2)) {
        result = { status: 409, body: { error: "Complete the current speaker check first." } };
      } else {
        const passed = answer === (attempt === 1 ? 3 : 2);
        const status = passed ? "passed" : attempt === 2 ? "failed" : "pending";
        const code = status === "failed" ? `rah_111_${crypto.randomBytes(12).toString("hex")}` : null;
        const updated = await client.query(`UPDATE validation_hf_speaker_checks
          SET ${attempt === 1 ? "first_answer" : "second_answer"}=$2, status=$3, completion_code=$4, updated_at=NOW()
          WHERE id=$1 RETURNING *`, [id, answer, status, code]);
        result = { body: publicSpeakerCheck(updated.rows[0]) };
      }
    }
    await client.query("COMMIT");
    res.status(result.status || 200).json(result.body);
  } catch (error) {
    await client.query("ROLLBACK").catch(() => {});
    next(error);
  } finally { client.release(); }
});

async function sessionPayload(client, sessionId, token, isDemo) {
  const checks = await client.query("SELECT * FROM validation_hf_attention_checks WHERE session_id=$1 ORDER BY check_number", [sessionId]);
  const assigned = await client.query("SELECT * FROM validation_hf_assignments WHERE session_id=$1 ORDER BY position", [sessionId]);
  const trials = assigned.rows.map(row => ({ ...publicTrial(row), answered: Boolean(row.responded_at) }));
  const attention = checks.rows.map(row => ({ ...publicCheck(row), answered: Boolean(row.responded_at) }));
  return { session_id: sessionId, token, is_demo: isDemo,
    trials, attention_checks: attention, steps: sessionSteps(trials, attention) };
}

app.post("/api/session", async (req, res, next) => {
  const validatorId = cleanText(req.body?.validator_id, 120);
  const shortDemo = req.body?.demo === true;
  const isDemo = previewOnly || shortDemo;
  if (!validatorId) return res.status(400).json({ error: "Enter your Rent a Human username before starting the experiment." });
  const speakerCheckId = req.body?.speaker_check_id;
  const token = cleanText(req.body?.speaker_check_token, 200);
  if (!speakerCheckId || !token) return res.status(403).json({ error: "Pass the speaker check before starting." });

  const recordings = await loadEligibleRecordings();
  const requestedCount = shortDemo ? Math.min(3, trialsPerSession) : trialsPerSession;
  const client = await resultsPool.connect();
  const sessionId = crypto.randomUUID();
  try {
    await client.query("BEGIN");
    await client.query("SELECT pg_advisory_xact_lock(86753092)");
    const foundCheck = await client.query("SELECT * FROM validation_hf_speaker_checks WHERE id=$1 FOR UPDATE", [speakerCheckId]);
    const speakerCheck = foundCheck.rows[0];
    if (!speakerCheck || !secureEqual(speakerCheck.token_hash, sha256(token)) || speakerCheck.status !== "passed" ||
        (speakerCheck.validator_id && speakerCheck.validator_id !== validatorId) || speakerCheck.short_demo !== shortDemo || speakerCheck.is_demo !== isDemo) {
      await client.query("ROLLBACK");
      return res.status(403).json({ error: "Pass the speaker check before starting." });
    }
    if (speakerCheck.session_id) {
      const previous = await authorizeSession(speakerCheck.session_id, token, { client, allowCompleted: true });
      if (!previous) {
        await client.query("ROLLBACK");
        return res.status(409).json({ error: "This experiment session has ended. Please contact the study team." });
      }
      const payload = await sessionPayload(client, previous.id, token, isDemo);
      await client.query("COMMIT");
      return res.json(payload);
    }
    await expireOldSessions(client);
    const counts = await assignmentCounts(client);
    const prior = await client.query(`SELECT DISTINCT a.source_recording_id, a.sentence
      FROM validation_hf_assignments a JOIN validation_hf_sessions s ON s.id = a.session_id
      WHERE lower(trim(s.validator_id)) = lower(trim($1)) AND s.is_demo = FALSE`, [validatorId]);
    const seen = new Set(prior.rows.map(row => row.source_recording_id));
    const seenSentences = new Set(prior.rows.map(row => sentenceKey(row.sentence)));
    let allocationSlot = null, selected;
    if(useExpertPlan && !shortDemo) {
      if(!isDemo && prior.rowCount){await client.query('ROLLBACK');return res.status(409).json({error:'You have already participated. Reopen your original session or contact the study team.'});}
      if(isDemo)allocationSlot=crypto.randomInt(4);
      else {
        const occupied=await client.query(`SELECT allocation_slot FROM validation_hf_sessions WHERE allocation_plan_id=$1 AND is_demo=FALSE
          AND (status='active' OR (status='completed' AND attention_passed=TRUE))`,[expertPlanId]);
        const used=new Set(occupied.rows.map(r=>r.allocation_slot));
        allocationSlot=Array.from({length:4},(_,i)=>i).find(i=>!used.has(i)) ?? null;
        if(allocationSlot===null){await client.query('ROLLBACK');return res.status(409).json({error:'All four expert batches are already assigned or completed. Please contact the study team.'});}
        if(expertPlan.slots[allocationSlot].some(e=>counts.get(e.id)?.status!=='needs_tiebreaker'||counts.get(e.id)?.active_reservations>0)){
          await client.query('ROLLBACK');return res.status(409).json({error:'This expert batch needs a researcher check before assignment. Please contact the study team.'});
        }
      }
      selected=expertPlan.slots[allocationSlot].map(e=>({...source.recordings.get(e.id),supplemental:false}));
    }
    if (useBalancedPlan && !shortDemo) {
      if (!isDemo && prior.rowCount) {
        await client.query('ROLLBACK');
        return res.status(409).json({ error: 'You have already participated. Reopen your original session or contact the study team.' });
      }
      if (isDemo) allocationSlot = crypto.randomInt(62);
      else {
        const occupied = await client.query(`SELECT allocation_slot,status FROM validation_hf_sessions
          WHERE allocation_plan_id=$1 AND is_demo=FALSE
          AND (status='active' OR (status='completed' AND attention_passed=TRUE))`, [balancedPlanId]);
        const used = new Set(occupied.rows.map(row => row.allocation_slot));
        allocationSlot = Array.from({length:62}, (_,i)=>i).find(i=>!used.has(i)) ?? null;
        if (allocationSlot === null && occupied.rows.some(row=>row.status==='active')) {
          await client.query('ROLLBACK');
          return res.status(409).json({ error: 'All planned sessions are currently assigned. Please contact the study team before starting another session.' });
        }
        // Once all 62 slots have passing completions, use the existing adaptive
        // allocator for unresolved disagreements. Replacements retain exact slots.
      }
      if (allocationSlot !== null) selected = balancedPlan.slots[allocationSlot].map(entry =>
        ({ ...source.recordings.get(entry.id), supplemental: entry.supplemental }));
    }
    selected ||= selectRecordings(recordings.filter(row => isDemo || (!seen.has(row.id) && !seenSentences.has(sentenceKey(row.text)))), counts, requestedCount, isDemo, crypto.randomInt, true);
    if (!selected.length || (!shortDemo && selected.length < requestedCount)) {
      await client.query("ROLLBACK");
      return res.status(409).json({ error: !selected.length
        ? "No recordings currently need validation"
        : `There are not enough eligible recordings to start a full ${requestedCount}-recording session without repeating sentences. Please contact the study team.` });
    }
    await client.query(
      `INSERT INTO validation_hf_sessions (id, validator_id, token_hash, is_demo, dataset_revision, manifest_sha256, protocol_version, allocation_plan_id, allocation_slot)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)`,
      [sessionId, validatorId, sha256(token), isDemo, source.manifest.data_revision, source.config.manifestSha256,
        allocationSlot !== null ? (useExpertPlan ? EXPERT_PROTOCOL : '150-balanced-62-v1') : selected.length === 150 ? '150-attention-breaks-v1' : `${selected.length}-attention-v1`,
        allocationSlot !== null ? (useExpertPlan ? expertPlanId : balancedPlanId) : null, allocationSlot],
    );
    const ordered = allocationSlot !== null ? selected : orderRecordings(selected);
    for (let index = 0; index < ordered.length; index += 1) {
      const recording = ordered[index];
      const choiceA = crypto.randomInt(2) === 0 ? "r1" : "r2";
      await client.query(
        `INSERT INTO validation_hf_assignments
          (session_id, source_recording_id, source_speaker_id, pair_id,
           intended_interpretation, choice_a_interpretation, position,
           source_audio_sha256, source_hf_path, label_version, sentence, interpretation_1, interpretation_2, ambiguity_type, supplemental)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)`,
        [sessionId, recording.id, recording.speaker_id, recording.pair_id,
          recording.intended_interpretation, choiceA, index + 1, recording.audio_sha256, recording.hf_path,
          recording.label_version, recording.text, recording.interpretation_1, recording.interpretation_2, recording.ambiguity_type, recording.supplemental === true],
      );
    }
    for (const check of attentionChecks(ordered.length)) {
      await client.query(`INSERT INTO validation_hf_attention_checks (session_id, check_number, after_position, expected_choice)
        VALUES ($1,$2,$3,$4)`, [sessionId, check.check_number, check.after_position, check.expected_choice]);
    }
    await client.query("UPDATE validation_hf_speaker_checks SET session_id=$2, validator_id=$3, updated_at=NOW() WHERE id=$1", [speakerCheckId, sessionId, validatorId]);
    const payload = await sessionPayload(client, sessionId, token, isDemo);
    await client.query("COMMIT");
    res.json(payload);
  } catch (error) {
    await client.query("ROLLBACK").catch(() => {});
    next(error);
  } finally {
    client.release();
  }
});

app.get("/api/audio/:assignmentId", async (req, res, next) => {
  const sessionId = cleanText(req.query.session_id, 80);
  const token = cleanText(req.get("x-validation-token"), 200);
  const session = await authorizeSession(sessionId, token, { allowCompleted: true });
  if (!session) return res.status(403).json({ error: "Invalid validation session" });
  try {
    const assigned = await resultsPool.query(
      `SELECT source_recording_id, source_audio_sha256, label_version FROM validation_hf_assignments
       WHERE id = $1 AND session_id = $2`,
      [req.params.assignmentId, sessionId],
    );
    if (!assigned.rowCount) return res.status(404).json({ error: "Recording not assigned" });
    const assignment = assigned.rows[0];
    const row = source.recordings.get(assignment.source_recording_id);
    if (!row || row.audio_sha256 !== assignment.source_audio_sha256 || row.label_version !== assignment.label_version) {
      return res.status(404).json({ error: "Recording is not in this validation snapshot" });
    }
    const { bytes: audio, mimeType } = await source.audio(row.id, session.dataset_revision);
    if (!audio?.length) return res.status(404).json({ error: "Source audio is empty" });
    res.set({
      "Content-Type": mimeType,
      "Content-Length": audio.length,
      "Cache-Control": "private, max-age=300",
      "Accept-Ranges": "none",
    });
    res.send(audio);
  } catch (error) {
    next(error);
  }
});

app.post("/api/response", async (req, res, next) => {
  const sessionId = cleanText(req.body?.session_id, 80);
  const token = cleanText(req.body?.token, 200);
  const selectedChoice = req.body?.unusable === true ? null : (["a", "b"].includes(req.body?.selected_choice) ? req.body.selected_choice : null);
  const unusable = req.body?.unusable === true;
  const unusableReason = unusable && typeof req.body?.unusable_reason === "string" ? req.body.unusable_reason : null;
  const unusableDetails = unusableReason === "other" && typeof req.body?.unusable_details === "string"
    ? req.body.unusable_details.trim() : null;
  const responseMs = Math.max(0, Math.min(Number(req.body?.response_ms) || 0, 60 * 60 * 1000));
  if (!unusable && !selectedChoice) {
    return res.status(400).json({ error: "Choose an interpretation or flag the audio as unusable" });
  }
  try {
    const result = await sessionTransaction(sessionId, token, true, async (client, session) => {
    const assignment = await client.query(
      `SELECT choice_a_interpretation, responded_at, selected_choice, unusable, unusable_reason, unusable_details, position FROM validation_hf_assignments
       WHERE id = $1 AND session_id = $2`,
      [req.body?.assignment_id, sessionId],
    );
    if (!assignment.rowCount) return { status: 404, body: { error: "Assignment not found" } };
    const row = assignment.rows[0];
    if (row.responded_at) {
      return row.selected_choice === selectedChoice && row.unusable === unusable &&
        row.unusable_reason === unusableReason && row.unusable_details === unusableDetails
        ? { body: { ok: true } }
        : { status: 409, body: { error: "This recording already has a saved response" } };
    }
    if (session.status !== "active") return { status: 409, body: { error: "Session is already complete" } };
    if (unusable && !["no_speech", "disruption", "cut_off", "text_mismatch", "other"].includes(unusableReason)) {
      return { status: 400, body: { error: "Select a reason why this recording is unusable." } };
    }
    if (unusableReason === "other" && (!unusableDetails || unusableDetails.length > 500)) {
      return { status: 400, body: { error: "Briefly explain the issue in 1 to 500 characters." } };
    }
    const pending = await client.query(`SELECT id FROM validation_hf_attention_checks
      WHERE session_id=$1 AND after_position < $2 AND responded_at IS NULL`, [sessionId, row.position]);
    if (pending.rowCount) return { status: 409, body: { error: "Answer the attention check before continuing" } };
    const choiceA = row.choice_a_interpretation;
    const selectedInterpretation = interpretationForChoice(choiceA, selectedChoice);
    await client.query(
      `UPDATE validation_hf_assignments
       SET selected_choice = $3, selected_interpretation = $4, unusable = $5,
           response_ms = $6, responded_at = NOW(), unusable_reason = $7, unusable_details = $8
       WHERE id = $1 AND session_id = $2`,
      [req.body?.assignment_id, sessionId, selectedChoice, selectedInterpretation, unusable, responseMs, unusableReason, unusableDetails],
    );
    await client.query(
      "UPDATE validation_hf_sessions SET updated_at = NOW() WHERE id = $1",
      [sessionId],
    );
    return { body: { ok: true } };
    });
    res.status(result.status || 200).json(result.body);
  } catch (error) {
    next(error);
  }
});

app.post("/api/attention", async (req, res, next) => {
  const sessionId = cleanText(req.body?.session_id, 80);
  const token = cleanText(req.body?.token, 200);
  const choice = req.body?.selected_choice;
  if (!["a", "b"].includes(choice)) return res.status(400).json({ error: "Select the first or second option" });
  try {
    const result = await sessionTransaction(sessionId, token, true, async (client, session) => {
      const found = await client.query("SELECT * FROM validation_hf_attention_checks WHERE id=$1 AND session_id=$2", [req.body?.check_id, sessionId]);
      const check = found.rows[0];
      if (!check) return { status: 404, body: { error: "Attention check not found" } };
      if (check.responded_at) return check.selected_choice === choice ? { body: { ok: true } }
        : { status: 409, body: { error: "This attention check already has a saved response" } };
      if (session.status !== "active") return { status: 409, body: { error: "Session is already complete" } };
      const pending = await client.query(`SELECT id FROM validation_hf_assignments
        WHERE session_id=$1 AND position <= $2 AND responded_at IS NULL`, [sessionId, check.after_position]);
      const earlier = await client.query(`SELECT id FROM validation_hf_attention_checks
        WHERE session_id=$1 AND check_number < $2 AND responded_at IS NULL`, [sessionId, check.check_number]);
      if (pending.rowCount || earlier.rowCount) return { status: 409, body: { error: "Complete the preceding items first" } };
      await client.query(`UPDATE validation_hf_attention_checks SET selected_choice=$2, correct=(expected_choice=$2), response_ms=$3, responded_at=NOW() WHERE id=$1`,
        [check.id, choice, Math.round(Math.max(0, Math.min(Number(req.body?.response_ms) || 0, 3600000)))]);
      await client.query("UPDATE validation_hf_sessions SET updated_at=NOW() WHERE id=$1", [sessionId]);
      return { body: { ok: true } };
    });
    res.status(result.status || 200).json(result.body);
  } catch (error) { next(error); }
});

app.post("/api/complete", async (req, res, next) => {
  const sessionId = cleanText(req.body?.session_id, 80);
  const token = cleanText(req.body?.token, 200);
  try {
    const result = await sessionTransaction(sessionId, token, true, async (client, session) => {
    if (session.status === "completed") {
      return { body: { ok: true, completion_code: session.completion_code, is_demo: session.is_demo } };
    }
    const progress = await client.query(
      `SELECT COUNT(*)::INTEGER AS total,
              COUNT(*) FILTER (WHERE responded_at IS NOT NULL)::INTEGER AS answered
       FROM validation_hf_assignments WHERE session_id = $1`,
      [sessionId],
    );
    if (!progress.rows[0].total || progress.rows[0].total !== progress.rows[0].answered) {
      return { status: 409, body: { error: "All assigned recordings must be reviewed first" } };
    }
    const checks = await client.query(`SELECT COUNT(*)::INTEGER AS total,
      COUNT(*) FILTER (WHERE responded_at IS NOT NULL)::INTEGER AS answered,
      COUNT(*) FILTER (WHERE correct=TRUE)::INTEGER AS correct
      FROM validation_hf_attention_checks WHERE session_id=$1`, [sessionId]);
    if (checks.rows[0].total !== 3 || checks.rows[0].answered !== 3) {
      return { status: 409, body: { error: "All three attention checks must be answered first" } };
    }
    const correct = checks.rows[0].correct;
    const passed = correct >= 2;
    const completionCode = session.is_demo ? "DEMO-COMPLETE" : `rah_${passed ? "999" : "000"}_${crypto.randomBytes(12).toString("hex")}`;
    await client.query(
      `UPDATE validation_hf_sessions
       SET status = 'completed', completion_code = $2, completed_at = NOW(), updated_at = NOW(), attention_correct=$3, attention_passed=$4
       WHERE id = $1`,
      [sessionId, completionCode, correct, passed],
    );
    return { body: { ok: true, completion_code: completionCode, is_demo: session.is_demo } };
    });
    res.status(result.status || 200).json(result.body);
  } catch (error) {
    next(error);
  }
});

async function sessionTransaction(sessionId, token, allowCompleted, operation) {
  const client = await resultsPool.connect();
  try {
    await client.query("BEGIN");
    // Same lock as allocation: never allocate a third slot against stale completion state.
    await client.query("SELECT pg_advisory_xact_lock(86753092)");
    const session = await authorizeSession(sessionId, token, { allowCompleted, client, lock: true });
    const result = session ? await operation(client, session)
      : { status: 403, body: { error: "Invalid validation session" } };
    await client.query("COMMIT");
    return result;
  } catch (error) {
    await client.query("ROLLBACK").catch(() => {});
    throw error;
  } finally { client.release(); }
}

app.use((error, req, res, _next) => {
  console.error(JSON.stringify({
    event: "validation.error",
    path: req.path,
    method: req.method,
    error_type: error?.name || "Error",
  }));
  res.status(500).json({ error: "Validation service error" });
});

await initializeResultsDatabase();
await initializeBalancedPlan();
await initializeExpertPlan();
return app;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  if (!process.env.DATABASE_URL) throw new Error("DATABASE_URL is required for validation results");
  const source = await HfSource.load(readConfig());
  const resultsPool = new Pool({ connectionString: process.env.DATABASE_URL });
  const app = await createValidationApp({ source, resultsPool });
  const port = Number(process.env.PORT || 3000);
  app.listen(port, "0.0.0.0", () => console.log(`Human validation service listening on port ${port}`));
}
