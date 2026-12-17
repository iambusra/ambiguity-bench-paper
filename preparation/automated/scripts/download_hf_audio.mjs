// Copy original bucket bytes locally. No Railway or HF writes and no conversion.
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadStorageConfig, StudyStorage } from '../storage.mjs';

export function verifyBytes(buffer, row) {
  if (!Number.isSafeInteger(row.byte_size) || row.byte_size < 1 || buffer.length !== row.byte_size) {
    throw new Error('Byte count mismatch');
  }
  if (!/^[a-f0-9]{64}$/.test(row.sha256 || '') ||
      crypto.createHash('sha256').update(buffer).digest('hex') !== row.sha256) {
    throw new Error('SHA-256 mismatch');
  }
}

export function validateRow(row) {
  if (!/^[A-Za-z0-9_.-]+\.(wav|webm|m4a|mp3|flac|ogg)$/.test(row.filename || '') ||
      row.destination !== `audio/${row.filename}`) throw new Error('Unsafe destination');
  if (typeof row.object_key !== 'string' || !row.object_key.startsWith('recordings/') ||
      /(^|\/)admin(\/|$)/i.test(row.object_key)) throw new Error('Disallowed audio object');
  if (!/^[a-f0-9]{64}$/.test(row.sha256 || '') || !Number.isSafeInteger(row.byte_size) ||
      row.byte_size < 1) throw new Error('Missing integrity metadata');
}

export async function downloadOne(storage, directory, row) {
  validateRow(row);
  const destination = path.join(directory, row.filename);
  try {
    const existing = await fs.lstat(destination);
    if (!existing.isFile() || existing.isSymbolicLink()) throw new Error('Destination is not a regular file');
    verifyBytes(await fs.readFile(destination), row);
    return 'already_verified';
  } catch (error) {
    if (error.code !== 'ENOENT') throw error; // Never overwrite a conflicting file.
  }
  const buffer = await storage.get(row.object_key);
  verifyBytes(buffer, row);
  const temporary = destination + '.' + crypto.randomUUID() + '.part';
  try {
    await fs.writeFile(temporary, buffer, { flag: 'wx', mode: 0o600 });
    // Atomic link fails if another process created the destination in the meantime.
    await fs.link(temporary, destination);
  } finally {
    await fs.unlink(temporary).catch(error => { if (error.code !== 'ENOENT') throw error; });
  }
  return 'downloaded_verified';
}

async function main() {
  const [manifest, output] = process.argv.slice(2);
  if (!manifest || !output || process.argv.length !== 4) {
    throw new Error('Usage: node scripts/download_hf_audio.mjs RECORDINGS_JSON OUTPUT_DIRECTORY');
  }
  const rows = JSON.parse(await fs.readFile(manifest, 'utf8'));
  rows.forEach(validateRow);
  if (new Set(rows.map(r => r.filename)).size !== rows.length) throw new Error('Duplicate destinations');
  const root = path.resolve(output);
  await fs.mkdir(root, { recursive: true, mode: 0o700 });
  if (await fs.realpath(root) !== root) throw new Error('Output path must not contain symlinks');
  const directory = path.join(root, 'audio');
  await fs.mkdir(directory, { mode: 0o700 }).catch(error => { if (error.code !== 'EEXIST') throw error; });
  if ((await fs.lstat(directory)).isSymbolicLink()) throw new Error('Audio directory is a symlink');
  const storage = new StudyStorage(loadStorageConfig());
  let index = 0;
  let completed = 0;
  const results = [];
  async function worker() {
    while (index < rows.length) {
      const row = rows[index++];
      try {
        const status = await downloadOne(storage, directory, row);
        results.push({ filename: row.filename, sha256: row.sha256, byte_size: row.byte_size, status });
      } catch (error) {
        // Keep server responses and credentials out of reports.
        const allowed = ['SHA-256 mismatch', 'Byte count mismatch', 'Destination is not a regular file'];
        results.push({ filename: row.filename, status: 'failed',
                       reason: allowed.includes(error.message) ? error.message : 'Download or filesystem operation failed' });
      }
      completed++;
      if (completed % 50 === 0) console.log(`Verified or checked ${completed}/${rows.length} files`);
    }
  }
  await Promise.all(Array.from({ length: 4 }, worker));
  results.sort((a, b) => a.filename.localeCompare(b.filename));
  const report = path.join(root, `download-report-${crypto.randomUUID()}.json`);
  await fs.writeFile(report, JSON.stringify(results, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  const failed = results.filter(r => r.status === 'failed').length;
  console.log(JSON.stringify({ total: results.length, verified: results.length - failed, failed, report }));
  if (failed) process.exitCode = 1;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(() => { console.error('Audio copy stopped. Check paths, manifest, and bucket configuration.'); process.exitCode = 1; });
}
