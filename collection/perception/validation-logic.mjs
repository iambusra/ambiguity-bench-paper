import crypto from "node:crypto";

// A vote is an interpretation, not its randomly placed A/B button.
export function summarizeJudgments(votes = [], activeValidators = []) {
  const people = new Set();
  const independent = [];
  for (const vote of votes) {
    if (!vote.validator_id || !["r1", "r2", "unusable"].includes(vote.outcome)) throw new Error("Invalid validation vote");
    if (people.has(vote.validator_id)) continue;
    people.add(vote.validator_id);
    independent.push(vote);
  }
  const outcomes = independent.slice(0, 3).map(vote => vote.outcome);
  const tally = Object.fromEntries(["r1", "r2", "unusable"].map(key => [key, outcomes.filter(v => v === key).length]));
  const consensus = Object.keys(tally).find(key => tally[key] >= 2) || null;
  const researcherReview = outcomes.length === 3 && !consensus;
  const target = consensus || researcherReview ? outcomes.length : outcomes.length < 2 ? 2 : 3;
  const reserved = new Set(activeValidators.filter(id => !people.has(id))).size;
  return {
    status: researcherReview ? "researcher_review" : consensus ? "resolved" : outcomes.length === 2 ? "needs_tiebreaker" : "needs_initial_ratings",
    consensus,
    researcher_review: researcherReview,
    ratings: outcomes.length,
    independent_ratings: independent.length,
    extra_ratings: Math.max(0, independent.length - 3),
    active_reservations: reserved,
    available_slots: Math.max(0, target - outcomes.length - reserved),
    tally,
  };
}

export function sentenceKey(text) {
  return String(text).normalize("NFKC").trim().replace(/\s+/gu, " ").toLowerCase();
}

export function recordingStates(rows) {
  const groups = new Map();
  // Callers order completed rows by completion time, then assignment ID.
  for (const row of rows) {
    const group = groups.get(row.source_recording_id) || { votes: [], active: [] };
    if (row.status === "completed" && row.attention_passed === true && row.responded_at) {
      group.votes.push({ validator_id: row.validator_id, outcome: row.unusable ? "unusable" : row.selected_interpretation });
    } else if (row.status === "active") group.active.push(row.validator_id);
    groups.set(row.source_recording_id, group);
  }
  return new Map([...groups].map(([id, group]) => [id, summarizeJudgments(group.votes, group.active)]));
}

export function selectRecordings(recordings, states, requestedCount, isDemo, randomInt = crypto.randomInt, allowSupplemental = false) {
  const ranked = recordings
    .map((recording) => ({
      ...recording,
      state: states.get(String(recording.id)) || summarizeJudgments(),
      random: randomInt(1_000_000_000),
    }))
    .sort((left, right) =>
      Number(right.state.status === "needs_tiebreaker") - Number(left.state.status === "needs_tiebreaker") ||
      left.state.ratings + left.state.active_reservations - right.state.ratings - right.state.active_reservations || left.random - right.random);
  const eligible = ranked.filter(recording => isDemo || recording.state.available_slots > 0);

  const selected = [];
  const usedPairs = new Set();
  const usedSpeakers = new Set();
  const usedSentences = new Set();
  for (const recording of eligible) {
    if (usedPairs.has(recording.pair_id) || usedSentences.has(sentenceKey(recording.text || recording.sentence_key || recording.pair_id)) || usedSpeakers.has(recording.speaker_id)) continue;
    selected.push(recording);
    usedPairs.add(recording.pair_id);
    usedSpeakers.add(recording.speaker_id);
    usedSentences.add(sentenceKey(recording.text || recording.sentence_key || recording.pair_id));
    if (selected.length === requestedCount) return selected;
  }
  for (const recording of eligible) {
    if (selected.some((entry) => entry.id === recording.id) || usedPairs.has(recording.pair_id) || usedSentences.has(sentenceKey(recording.text || recording.sentence_key || recording.pair_id))) continue;
    selected.push(recording);
    usedPairs.add(recording.pair_id);
    usedSentences.add(sentenceKey(recording.text || recording.sentence_key || recording.pair_id));
    if (selected.length === requestedCount) return selected;
  }
  // Fill a coverage-tail session with extra votes, not repeated sentences or a shorter workload.
  // Never create a session containing only supplemental ratings.
  if (allowSupplemental && selected.length > 0) {
    const extras = ranked.filter(r => r.state.available_slots === 0)
      .sort((a, b) => a.state.independent_ratings + a.state.active_reservations - b.state.independent_ratings - b.state.active_reservations || a.random - b.random);
    for (const recording of extras) {
      if (usedPairs.has(recording.pair_id) || usedSentences.has(sentenceKey(recording.text || recording.sentence_key || recording.pair_id))) continue;
      selected.push({ ...recording, supplemental: true });
      usedPairs.add(recording.pair_id);
      usedSentences.add(sentenceKey(recording.text || recording.sentence_key || recording.pair_id));
      if (selected.length === requestedCount) return selected;
    }
  }
  return selected;
}

export function orderRecordings(recordings, randomInt = crypto.randomInt) {
  const shuffle = rows => {
    const out = [...rows];
    for (let i = out.length - 1; i > 0; i--) {
      const j = randomInt(i + 1); [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  };
  return [...shuffle(recordings.filter(r => r.ambiguity_type === "syntactic_attachment")),
    ...shuffle(recordings.filter(r => r.ambiguity_type !== "syntactic_attachment"))];
}

export function attentionChecks(recordingCount, randomInt = crypto.randomInt) {
  const positions = recordingCount >= 200 ? [50,100,150] : recordingCount >= 150 ? [40, 80, 120] : recordingCount >= 75 ? [20, 40, 60] : [Math.ceil(recordingCount / 3), Math.ceil(2 * recordingCount / 3), recordingCount];
  return positions.map((after_position, i) => ({ check_number: i + 1, after_position, expected_choice: randomInt(2) ? "b" : "a" }));
}

export function publicCheck(row) {
  return { kind: "attention", check_id: row.id, check_number: row.check_number, after_position: row.after_position,
    sentence: `Attention check: Please select the ${row.expected_choice === "a" ? "first" : "second"} option below.`,
    choices: [{ id: "a", text: "First option" }, { id: "b", text: "Second option" }] };
}

export function sessionSteps(trials, checks) {
  return trials.flatMap(trial => [trial, ...checks.filter(check => check.after_position === trial.position),
    ...((trials.length === 150 ? [50,100] : trials.length === 200 ? [65,130] : []).includes(trial.position)
      ? [{ kind: 'break', after_position: trial.position,
          answered: Boolean(trials.find(next => next.position === trial.position + 1)?.answered) }] : [])]);
}

export function interpretationForChoice(choiceA, selectedChoice) {
  if (!selectedChoice) return null;
  if (!["r1", "r2"].includes(choiceA) || !["a", "b"].includes(selectedChoice)) throw new Error("Invalid interpretation mapping");
  if (selectedChoice === "a") return choiceA;
  return choiceA === "r1" ? "r2" : "r1";
}

export function publicTrial(row) {
  const choiceA = row.choice_a_interpretation;
  const choiceB = choiceA === "r1" ? "r2" : "r1";
  return {
    kind: "recording",
    assignment_id: row.id,
    position: row.position,
    pair_id: row.pair_id,
    sentence: row.sentence,
    choices: [
      { id: "a", text: row[`interpretation_${choiceA === "r1" ? 1 : 2}`] },
      { id: "b", text: row[`interpretation_${choiceB === "r1" ? 1 : 2}`] },
    ],
    audio_url: `/api/audio/${row.id}`,
  };
}
