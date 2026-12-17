import assert from 'node:assert/strict';
import { test } from 'node:test';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { downloadOne, verifyBytes, validateRow } from '../scripts/download_hf_audio.mjs';

const bytes = Buffer.from('original-audio-fixture');
const row = { filename: 'p_r1_spk_abc.wav', destination: 'audio/p_r1_spk_abc.wav',
              object_key: 'recordings/p_r1_spk_abc.wav', byte_size: bytes.length,
              sha256: crypto.createHash('sha256').update(bytes).digest('hex') };

test('detect corruption and unsafe destinations', () => {
  assert.throws(() => verifyBytes(Buffer.from('bad'), row));
  assert.throws(() => verifyBytes(bytes, { ...row, sha256: 'a'.repeat(64) }));
  assert.throws(() => validateRow({ ...row, filename: '../private.wav' }));
  assert.throws(() => validateRow({ ...row, object_key: 'admin/private.json' }));
});

test('copies exact bytes, resumes, and never overwrites conflicts', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hf-copy-test-'));
  try {
    let calls = 0;
    const storage = { get: async () => { calls++; return bytes; } };
    assert.equal(await downloadOne(storage, dir, row), 'downloaded_verified');
    assert.equal(await downloadOne(storage, dir, row), 'already_verified');
    assert.equal(calls, 1);
    const destination = path.join(dir, row.filename);
    assert.deepEqual(await fs.readFile(destination), bytes);
    await fs.writeFile(destination, 'conflict');
    await assert.rejects(downloadOne(storage, dir, row));
    assert.equal(await fs.readFile(destination, 'utf8'), 'conflict');
  } finally {
    await fs.rm(dir, { recursive: true });
  }
});

test('checksum mismatch leaves no final file', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hf-copy-test-'));
  try {
    await assert.rejects(downloadOne({ get: async () => Buffer.alloc(bytes.length) }, dir, row));
    assert.deepEqual(await fs.readdir(dir), []);
  } finally {
    await fs.rm(dir, { recursive: true });
  }
});
