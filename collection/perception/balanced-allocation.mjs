import crypto from 'node:crypto';
import { sentenceKey } from './validation-logic.mjs';

export const BALANCED_PROTOCOL = 'balanced-62-v1';
const check = (ok, message) => { if (!ok) throw new Error(`Balanced allocation: ${message}`); };

function randomGenerator(seed) {
  let value = crypto.createHash('sha256').update(String(seed)).digest().readUInt32LE(0);
  return () => {
    value |= 0; value = value + 0x6D2B79F5 | 0;
    let t = Math.imul(value ^ value >>> 15, 1 | value);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

function shuffled(rows, random) {
  const out = [...rows];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1)); [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

export function auditBalancedPlan(plan, recordings) {
  check(plan.protocol === BALANCED_PROTOCOL && plan.slots.length === 62, 'invalid plan version or size');
  const byId = new Map(recordings.map(r => [r.id, r]));
  check(byId.size === recordings.length, 'duplicate source IDs');
  const counts = new Map(), baseCounts = new Map();
  let repeats = 0, listenersWithRepeat = 0, minimumGap = Infinity;
  for (const slot of plan.slots) {
    check(slot.length === 150, 'a slot must contain 150 recordings');
    const ids = new Set(), sentences = new Map(), pairs = new Map();
    let otherCategoryStarted = false, localRepeats = 0;
    slot.forEach((entry, position) => {
      const row = byId.get(entry.id);
      check(row && !ids.has(row.id), 'missing or duplicated recording in a slot');
      check(typeof entry.supplemental === 'boolean', 'missing supplemental marker');
      ids.add(row.id); counts.set(row.id, (counts.get(row.id) || 0) + 1);
      if (!entry.supplemental) baseCounts.set(row.id, (baseCounts.get(row.id) || 0) + 1);
      if (row.ambiguity_type !== 'syntactic_attachment') otherCategoryStarted = true;
      else check(!otherCategoryStarted, 'attachment clips must come first');
      const k = sentenceKey(row.text), previous = sentences.get(k) || [];
      check(previous.length < 2, 'more than two versions of one sentence');
      if (previous.length) {
        check(previous[0].speaker !== row.speaker_id, 'repeated sentence uses the same speaker');
        const gap = position - previous[0].position - 1;
        check(gap >= 30, 'fewer than 30 intervening recordings');
        minimumGap = Math.min(minimumGap, gap); localRepeats++;
      }
      sentences.set(k, [...previous, { position, speaker: row.speaker_id }]);
      pairs.set(row.pair_id, (pairs.get(row.pair_id) || 0) + 1);
      check(pairs.get(row.pair_id) <= 2, 'more than two versions of one pair');
    });
    check(localRepeats <= 1, 'more than one repeated sentence for a listener');
    repeats += localRepeats; if (localRepeats) listenersWithRepeat++;
  }
  for (const row of recordings) check(baseCounts.get(row.id) === 2, 'every clip needs two distinct base listeners');
  return { recordings: recordings.length, participants: 62, judgments: 9300,
    extra_ratings: 9300 - recordings.length * 2, repeated_sentences: repeats,
    listeners_with_repeat: listenersWithRepeat,
    minimum_intervening_recordings: minimumGap === Infinity ? null : minimumGap };
}

export function buildBalancedPlan(recordings, seed) {
  check(recordings.length * 2 <= 9300, 'inventory exceeds the two-rating capacity');
  const random = randomGenerator(seed);
  const keys = new Map(recordings.map(r => [r.id, sentenceKey(r.text)]));
  const groups = new Map();
  for (const row of recordings) { const k = keys.get(row.id); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(row); }
  const listeners = Array.from({ length: 62 }, () => ({ clips: [], ids: new Set(), sentences: new Map(), categories: new Map(), repeats: 0 }));
  const counts = new Map();
  function add(person, row, supplemental = false) {
    const k = keys.get(row.id), existing = person.sentences.get(k) || [];
    person.clips.push({ row, supplemental }); person.ids.add(row.id);
    person.sentences.set(k, [...existing, row]); if (existing.length) person.repeats++;
    person.categories.set(row.ambiguity_type, (person.categories.get(row.ambiguity_type) || 0) + 1);
    counts.set(row.id, (counts.get(row.id) || 0) + 1);
  }
  const orderedGroups = shuffled([...groups.values()], random).sort((a, b) => b.length - a.length);
  for (const group of orderedGroups) for (const row of shuffled(group, random)) for (let vote = 0; vote < 2; vote++) {
    const k = keys.get(row.id);
    const eligible = shuffled(listeners, random).filter(p => p.clips.length < 150 && !p.ids.has(row.id) &&
      (p.sentences.get(k) || []).length < 2 && (!p.sentences.has(k) || p.repeats === 0) &&
      (p.sentences.get(k) || []).every(r => r.speaker_id !== row.speaker_id));
    eligible.sort((a, b) => (a.sentences.get(k)?.length || 0) - (b.sentences.get(k)?.length || 0) ||
      a.clips.length - b.clips.length || (a.categories.get(row.ambiguity_type) || 0) - (b.categories.get(row.ambiguity_type) || 0));
    check(eligible.length, 'cannot assign two independent base ratings'); add(eligible[0], row);
  }
  for (const person of shuffled(listeners, random)) while (person.clips.length < 150) {
    const eligible = shuffled(recordings, random).filter(r => !person.sentences.has(keys.get(r.id)));
    eligible.sort((a, b) => counts.get(a.id) - counts.get(b.id));
    check(eligible.length, 'cannot fill a slot without more repeats'); add(person, eligible[0], true);
  }
  const slots = listeners.map(person => {
    const attachment = person.clips.filter(e => e.row.ambiguity_type === 'syntactic_attachment');
    const others = person.clips.filter(e => e.row.ambiguity_type !== 'syntactic_attachment');
    for (let attempt = 0; attempt < 1000; attempt++) {
      const ordered = [...shuffled(attachment, random), ...shuffled(others, random)];
      const positions = new Map(); let valid = true;
      ordered.forEach(({ row }, i) => { const k = keys.get(row.id); if (positions.has(k) && i - positions.get(k) - 1 < 30) valid = false; positions.set(k, i); });
      if (valid) return ordered.map(e => ({ id: e.row.id, supplemental: e.supplemental }));
    }
    throw new Error('Balanced allocation: cannot separate repeated sentences');
  });
  const plan = { protocol: BALANCED_PROTOCOL, slots };
  auditBalancedPlan(plan, recordings);
  return plan;
}
