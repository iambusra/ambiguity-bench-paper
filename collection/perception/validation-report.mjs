import { recordingStates, summarizeJudgments } from "./validation-logic.mjs";

// Researcher-side only. Never include this report in participant API responses.
export function validationReport(recordings, assignments) {
  const states = recordingStates(assignments.filter(row => !row.is_demo));
  const rows = recordings.map(recording => {
    const state = states.get(recording.id) || summarizeJudgments();
    return {
      source_recording_id: recording.id,
      hf_path: recording.hf_path,
      speaker_id: recording.speaker_id,
      pair_id: recording.pair_id,
      ambiguity_type: recording.ambiguity_type,
      intended_interpretation: recording.intended_interpretation,
      noisy_but_understandable: recording.noisy_but_understandable,
      ...state,
      matches_intended: state.consensus && state.consensus !== "unusable"
        ? state.consensus === recording.intended_interpretation : null,
    };
  });
  return {
    total_recordings: rows.length,
    completed_independent_ratings: rows.reduce((n, row) => n + row.independent_ratings, 0),
    counts: Object.fromEntries(["needs_initial_ratings", "needs_tiebreaker", "resolved", "researcher_review"]
      .map(status => [status, rows.filter(row => row.status === status).length])),
    recordings: rows,
  };
}
