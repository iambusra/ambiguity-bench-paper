import fs from "node:fs/promises";
import pg from "pg";
import { digest, validateManifest } from "../hf-source.mjs";
import { validationReport } from "../validation-report.mjs";

const [manifestPath, outputPath] = process.argv.slice(2);
if (!manifestPath || !outputPath || !process.env.DATABASE_URL || !process.env.HF_MANIFEST_SHA256) {
  throw new Error("Usage: DATABASE_URL=... HF_MANIFEST_SHA256=... node scripts/export_validation_results.mjs MANIFEST OUTPUT_NEW_JSON");
}
const bytes = await fs.readFile(manifestPath);
if (digest(bytes) !== process.env.HF_MANIFEST_SHA256) throw new Error("Manifest checksum mismatch");
const manifest = validateManifest(JSON.parse(bytes));
const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL });
try {
  const result = await pool.query(`
    SELECT a.*, s.validator_id, s.status, s.is_demo, s.attention_passed, s.attention_correct, s.protocol_version, s.allocation_plan_id, s.allocation_slot, s.completed_at, s.updated_at AS session_updated_at, s.dataset_revision, s.manifest_sha256
    FROM validation_hf_assignments a JOIN validation_hf_sessions s ON s.id = a.session_id
    ORDER BY s.completed_at ASC NULLS LAST, a.id ASC`);
  const lease = Number(process.env.SESSION_LEASE_MINUTES || 60);
  if (!Number.isInteger(lease) || lease < 1) throw new Error("Invalid session lease");
  // Reporting never expires sessions or writes to the database.
  const expired = new Set(result.rows.filter(row => row.status === 'active' && Date.now() - new Date(row.session_updated_at).getTime() > lease * 60000).map(row => row.session_id));
  const currentIds = new Set(manifest.recordings.map(row => row.id));
  const assignments = result.rows.filter(row => currentIds.has(row.source_recording_id))
    .map(row => ({ ...row, status: expired.has(row.session_id) ? "expired" : row.status }));
  const report = validationReport(manifest.recordings, assignments);
  const checks = await pool.query("SELECT * FROM validation_hf_attention_checks ORDER BY session_id, check_number");
  const includedSessions = new Set(assignments.map(row => row.session_id));
  const output = { generated_at: new Date().toISOString(), data_revision: manifest.data_revision,
    manifest_sha256: digest(bytes), ...report,
    // Stable pseudonyms distinguish listeners without exporting their worker IDs.
    individual_responses: assignments.map(({ validator_id, ...row }) => ({ ...row, validator_key: digest(validator_id) })),
    attention_checks: checks.rows.filter(row => includedSessions.has(row.session_id)) };
  await fs.writeFile(outputPath, JSON.stringify(output, null, 2) + "\n", { flag: "wx", mode: 0o600 });
  console.log(JSON.stringify({ total_recordings: report.total_recordings, counts: report.counts }));
} finally { await pool.end(); }
