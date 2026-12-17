const intro = document.querySelector("#intro");
const trial = document.querySelector("#trial");
const complete = document.querySelector("#complete");
const startButton = document.querySelector("#start");
const nextButton = document.querySelector("#next");
const validatorInput = document.querySelector("#validator-id");
const unusableInput = document.querySelector("#unusable");
const unusableReasonInput = document.querySelector("#unusable-reason");
const unusableDetailsInput = document.querySelector("#unusable-details");
const audio = document.querySelector("#audio");
const speakerAudio = document.querySelector("#speaker-check-audio");
const speakerPlayButton = document.querySelector("#play-speaker-check");
const speakerOptions = document.querySelector("#speaker-check-options");
const speakerSubmitButton = document.querySelector("#submit-speaker-check");
const speakerStatus = document.querySelector("#speaker-check-status");
let speakerPlayed = false;
let speakerCheck = null;
let speakerObjectUrl = null;
let pendingSpeakerAnswer = null;
startButton.disabled = true;

// A local PCM WAV uses the browser's media playback path without microphone access
// or a network dependency. Gentle fades avoid clicks at tone boundaries.
function makeSpeakerCheck(attempt = 1) {
  const rate = 22050;
  const samples = rate * 2;
  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);
  const text = (offset, value) => [...value].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVE");
  text(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples * 2, true);
  for (let i = 0; i < samples; i++) {
    const t = i / rate;
    let amplitude = 0;
    const tones = attempt === 1 ? [[0.15, 440], [0.75, 554], [1.35, 660]] : [[0.25, 660], [1.05, 440]];
    for (const [start, frequency] of tones) {
      const phase = t - start;
      if (phase >= 0 && phase < 0.35) {
        const fade = Math.min(1, phase / 0.025, (0.35 - phase) / 0.025);
        amplitude = 0.2 * fade * Math.sin(2 * Math.PI * frequency * phase);
      }
    }
    view.setInt16(44 + i * 2, Math.round(amplitude * 32767), true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function speakerPlaybackFailed() {
  speakerPlayed = false;
  speakerOptions.disabled = true;
  speakerSubmitButton.disabled = true;
  startButton.disabled = speakerCheck?.status !== "passed";
  speakerPlayButton.disabled = false;
  speakerStatus.textContent = "Playback could not finish. Please try again.";
  showError("#speaker-check-error", "The test sound could not play. Check your audio settings and try again.");
}

async function playSpeakerCheck() {
  if (speakerCheck && !["pending", "passed"].includes(speakerCheck.status)) return;
  speakerPlayed = false;
  speakerOptions.disabled = true;
  speakerSubmitButton.disabled = true;
  document.querySelectorAll('input[name="speaker-count"]').forEach(input => { input.checked = false; });
  startButton.disabled = speakerCheck?.status !== "passed";
  speakerPlayButton.disabled = true;
  showError("#intro-error", "");
  showError("#speaker-check-error", "");
  speakerStatus.textContent = "Preparing the test sound...";
  try {
    if (speakerObjectUrl) URL.revokeObjectURL(speakerObjectUrl);
    speakerObjectUrl = URL.createObjectURL(makeSpeakerCheck(speakerCheck?.status === "passed" ? 1 : speakerCheck?.attempt || 1));
    speakerAudio.src = speakerObjectUrl;
    speakerAudio.currentTime = 0;
    speakerStatus.textContent = "Playing the test sound...";
    // Safari needs play() directly in the click handler, before any network await.
    await speakerAudio.play();
  } catch (error) {
    speakerPlaybackFailed();
    showError("#speaker-check-error", `${error.message || "Playback failed."} Please try playing the sound again. No answer has been submitted.`);
  }
}

function saveSpeakerCheck() {
  try { sessionStorage.setItem("validation-speaker-check", JSON.stringify(speakerCheck)); }
  catch { /* Server-side answers remain authoritative if tab storage is unavailable. */ }
}

function showSpeakerFailure() {
  intro.hidden = true;
  trial.hidden = true;
  complete.hidden = false;
  document.querySelector("#completion-status").textContent = "Session ended";
  document.querySelector("#completion-title").textContent = "The playback check was not passed";
  document.querySelector("#completion-message").textContent = "Your answers did not match either test sound, so the experiment cannot continue. Please return this code to the study team on Rent a Human.";
  document.querySelector("#completion-code").textContent = speakerCheck.completion_code;
}

async function submitSpeakerCheck() {
  if ((speakerCheck && speakerCheck.status !== "pending") || !speakerPlayed) return;
  const answer = Number(document.querySelector('input[name="speaker-count"]:checked')?.value);
  if (!pendingSpeakerAnswer && ![1,2,3].includes(answer)) return showError("#speaker-check-error", "Select 1, 2, or 3.");
  pendingSpeakerAnswer ||= { attempt: speakerCheck?.attempt || 1, answer };
  speakerOptions.disabled = true;
  speakerSubmitButton.disabled = true;
  speakerPlayButton.disabled = true;
  showError("#speaker-check-error", "");
  try {
    if (!speakerCheck) {
      const result = await request("/api/speaker-check/start", { method: "POST",
        body: JSON.stringify({ demo: query.get("DEMO") === "1" }) });
      speakerCheck = { ...result, short_demo: query.get("DEMO") === "1" };
      saveSpeakerCheck();
    }
    pendingSpeakerAnswer.check_id = speakerCheck.check_id;
    pendingSpeakerAnswer.token = speakerCheck.token;
    const result = await request("/api/speaker-check/answer", { method: "POST", body: JSON.stringify(pendingSpeakerAnswer) });
    speakerCheck = { ...speakerCheck, ...result };
    pendingSpeakerAnswer = null;
    saveSpeakerCheck();
    speakerPlayed = false;
    if (speakerCheck.status === "failed") return showSpeakerFailure();
    if (speakerCheck.status === "passed") {
      showParticipantDetails();
      return;
    }
    speakerStatus.textContent = "That answer did not match the sound. You have one more chance. Check your volume and play the new sound below.";
    speakerPlayButton.textContent = "Play the second test sound";
    speakerPlayButton.disabled = false;
    document.querySelectorAll('input[name="speaker-count"]').forEach(input => { input.checked = false; });
  } catch (error) {
    showError("#speaker-check-error", `${error.message} Click Submit answer to retry saving the same answer.`);
    speakerSubmitButton.disabled = false;
  }
}

speakerPlayButton.addEventListener("click", playSpeakerCheck);
speakerAudio.addEventListener("ended", () => {
  if (speakerCheck?.status === "passed") {
    speakerPlayButton.disabled = false;
    speakerPlayButton.textContent = "Play test sound again";
    speakerStatus.textContent = "Playback finished. Your sound check is already passed. Continue to the experiment when ready.";
    startButton.disabled = false;
    return;
  }
  if (speakerCheck && speakerCheck.status !== "pending") return;
  speakerPlayed = true;
  speakerOptions.disabled = false;
  speakerSubmitButton.disabled = false;
  speakerPlayButton.disabled = false;
  speakerPlayButton.textContent = "Play again";
  speakerStatus.textContent = "Select how many sounds you heard, then submit your answer.";
});
speakerAudio.addEventListener("error", speakerPlaybackFailed);
speakerSubmitButton.addEventListener("click", submitSpeakerCheck);
const query = new URLSearchParams(window.location.search);

function showParticipantDetails() {
  speakerPlayButton.disabled = false;
  speakerPlayButton.textContent = "Play test sound again";
  speakerOptions.disabled = true;
  speakerSubmitButton.disabled = true;
  speakerStatus.textContent = "Playback check passed. You may replay the test sound without answering again, or continue below.";
  document.querySelector("#participant-details").hidden = false;
  startButton.disabled = false;
}

let session = null;
let trialIndex = 0;
let trialStartedAt = 0;
let audioObjectUrl = null;
let audioReady = false;
let recordingPlayed = false;
const listenFirstMessage = "You haven't listened to the audio yet. Please play the recording before choosing an interpretation.";

function needsPlayback() {
  return session && currentTrial()?.kind !== "attention" && !recordingPlayed;
}

audio.addEventListener("playing", () => {
  if (!audioReady || currentTrial()?.kind === "attention") return;
  recordingPlayed = true;
  if (document.querySelector("#trial-error").textContent === listenFirstMessage) showError("#trial-error", "");
});

document.querySelectorAll('input[name="interpretation"]').forEach(input => {
  input.addEventListener("change", () => {
    if (!needsPlayback()) return;
    input.checked = false;
    showError("#trial-error", listenFirstMessage);
  });
});

function showError(elementId, message) {
  const element = document.querySelector(elementId);
  element.textContent = message;
  element.hidden = !message;
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request failed with status ${response.status}`);
  return body;
}

function currentTrial() {
  return session.steps[trialIndex];
}

async function renderTrial() {
  audioReady = false;
  recordingPlayed = false;
  nextButton.disabled = true;
  while (trialIndex < session.steps.length && session.steps[trialIndex].answered) trialIndex += 1;
  if (trialIndex >= session.steps.length) return finish();
  const item = currentTrial();
  const breakPanel = document.querySelector("#optional-break");
  if (item.kind === "break") {
    audio.pause();
    trial.hidden = true;
    breakPanel.hidden = false;
    document.querySelector("#break-progress").textContent = `You have completed ${item.after_position} of ${session.trials.length} recordings.`;
    return;
  }
  breakPanel.hidden = true;
  trial.hidden = false;
  const isAttention = item.kind === "attention";
  document.querySelector("#position").textContent = isAttention ? `Attention check ${item.check_number} of 3` : `Recording ${item.position} of ${session.trials.length}`;
  document.querySelector("#progress").max = session.steps.length;
  document.querySelector("#progress").value = trialIndex + 1;
  document.querySelector("#sentence").textContent = item.sentence;
  document.querySelector("#choice-a").textContent = item.choices[0].text;
  document.querySelector("#choice-b").textContent = item.choices[1].text;
  document.querySelectorAll('input[name="interpretation"]').forEach((input) => { input.checked = false; input.disabled = false; });
  unusableInput.checked = false;
  unusableReasonInput.value = "";
  unusableDetailsInput.value = "";
  updateUnusableFields();
  audio.hidden = isAttention;
  document.querySelector("#unusable-label").hidden = isAttention;
  document.querySelector("#unusable-hint").hidden = isAttention;
  document.querySelector("#sentence-label").hidden = isAttention;
  document.querySelector("#interpretation-label").hidden = isAttention;
  document.querySelector("#choice-legend").textContent = isAttention ? "Follow the instruction above." : "Which meaning does the speaker convey?";
  document.querySelector("#retry-audio").hidden = true;
  showError("#trial-error", "");
  if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
  audio.removeAttribute("src");
  audio.load();
  if (isAttention) {
    trialStartedAt = performance.now();
    audioReady = true;
    nextButton.disabled = false;
    return;
  }
  const response = await fetch(`${item.audio_url}?session_id=${encodeURIComponent(session.session_id)}`, {
    headers: { "X-Validation-Token": session.token },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || "The recording could not be loaded");
  }
  audioObjectUrl = URL.createObjectURL(await response.blob());
  audio.src = audioObjectUrl;
  audio.load();
  trialStartedAt = performance.now();
  audioReady = true;
  nextButton.disabled = false;
}

async function start() {
  if (speakerCheck?.status !== "passed") {
    return showError("#intro-error", "Pass the playback check before starting.");
  }
  const validatorId = validatorInput.value.trim();
  if (!validatorId) return showError("#intro-error", "Enter your Rent a Human username.");
  speakerAudio.pause?.();
  showError("#intro-error", "");
  startButton.disabled = true;
  try {
    session = await request("/api/session", {
      method: "POST",
      body: JSON.stringify({ validator_id: validatorId, demo: query.get("DEMO") === "1",
        speaker_check_id: speakerCheck.check_id, speaker_check_token: speakerCheck.token }),
    });
    speakerCheck.validator_id = validatorId;
    saveSpeakerCheck();
    validatorInput.readOnly = true;
    intro.hidden = true;
    trial.hidden = false;
    trialIndex = 0;
    await renderTrial();
  } catch (error) {
    showError(session ? "#trial-error" : "#intro-error", error.message);
    document.querySelector("#retry-audio").hidden = !session;
  } finally {
    startButton.disabled = false;
  }
}

async function saveResponse() {
  if (currentTrial()?.kind === "break") return;
  if (trialIndex >= session.steps.length) return finish();
  if (!audioReady) return showError("#trial-error", "The recording has not loaded. Retry loading it before responding.");
  const selected = document.querySelector('input[name="interpretation"]:checked')?.value || null;
  const isAttention = currentTrial().kind === "attention";
  const unusable = !isAttention && unusableInput.checked;
  if (!unusable && needsPlayback()) return showError("#trial-error", listenFirstMessage);
  const unusableReason = unusable ? unusableReasonInput.value : null;
  const unusableDetails = unusableReason === "other" ? unusableDetailsInput.value.trim() : null;
  if (!selected && !unusable) {
    return showError("#trial-error", isAttention ? "Select the first or second option." : "Choose an interpretation or flag the recording as unusable.");
  }
  if (unusable && !["no_speech", "disruption", "cut_off", "text_mismatch", "other"].includes(unusableReason)) {
    return showError("#trial-error", "Select a reason why this recording is unusable.");
  }
  if (unusableReason === "other" && (!unusableDetails || unusableDetails.length > 500)) {
    return showError("#trial-error", "Briefly explain the issue in 1 to 500 characters.");
  }
  showError("#trial-error", "");
  nextButton.disabled = true;
  try {
    await request(isAttention ? "/api/attention" : "/api/response", {
      method: "POST",
      body: JSON.stringify({
        session_id: session.session_id,
        token: session.token,
        assignment_id: currentTrial().assignment_id,
        check_id: currentTrial().check_id,
        selected_choice: selected,
        unusable,
        unusable_reason: unusableReason,
        unusable_details: unusableDetails,
        response_ms: Math.round(performance.now() - trialStartedAt),
      }),
    });
    currentTrial().answered = true;
    trialIndex += 1;
    if (trialIndex < session.steps.length) {
      await renderTrial();
      return;
    }
    await finish();
  } catch (error) {
    showError("#trial-error", error.message);
    document.querySelector("#retry-audio").hidden = audioReady || trialIndex >= session.steps.length;
  } finally {
    nextButton.disabled = !audioReady && trialIndex < session.steps.length;
  }
}

async function finish() {
  nextButton.disabled = true;
  try {
    const result = await request("/api/complete", {method:"POST",body:JSON.stringify({session_id:session.session_id,token:session.token})});
    trial.hidden = true; complete.hidden = false;
    document.querySelector("#completion-code").textContent = result.completion_code;
  } catch(error) { showError("#trial-error",error.message); }
  finally { nextButton.disabled = false; }
}

document.querySelector("#continue-after-break").addEventListener("click", async () => {
  if (currentTrial()?.kind !== "break") return;
  currentTrial().answered = true;
  trialIndex += 1;
  try { await renderTrial(); }
  catch (error) {
    showError("#trial-error", error.message);
    document.querySelector("#retry-audio").hidden = false;
  }
});

document.querySelector("#retry-audio").addEventListener("click", async () => {
  try { await renderTrial(); document.querySelector("#retry-audio").hidden = true; }
  catch(error) { showError("#trial-error",error.message); }
});
function updateUnusableFields() {
  const unusable = unusableInput.checked;
  document.querySelector("#unusable-reason-panel").hidden = !unusable;
  unusableReasonInput.disabled = !unusable;
  const other = unusable && unusableReasonInput.value === "other";
  document.querySelector("#unusable-other-panel").hidden = !other;
  unusableDetailsInput.disabled = !other;
  unusableReasonInput.required = unusable;
  unusableDetailsInput.required = other;
}
unusableReasonInput.addEventListener("change", updateUnusableFields);
unusableInput.addEventListener("change", () => {
  updateUnusableFields();
  document.querySelectorAll('input[name="interpretation"]').forEach(input => {
    input.disabled = unusableInput.checked;
    if (unusableInput.checked) input.checked = false;
  });
});

// This restores credentials only. /api/session still verifies the token,
// passed speaker check, linked session, username, and session status server-side.
function decodeRecoveryLink(fragment) {
  const encoded = new URLSearchParams(fragment.replace(/^#/, "")).get("recover");
  if (encoded === null) return null;
  if (!/^[A-Za-z0-9_-]{1,2000}$/.test(encoded)) throw new Error("Invalid recovery link");
  const raw = atob(encoded.replace(/-/g, "+").replace(/_/g, "/").padEnd(Math.ceil(encoded.length / 4) * 4, "="));
  const value = JSON.parse(new TextDecoder().decode(Uint8Array.from(raw, c => c.charCodeAt(0))));
  if (!/^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/i.test(value.check_id || "") ||
      !/^[A-Za-z0-9_-]{43}$/.test(value.token || "") ||
      typeof value.validator_id !== "string" || !value.validator_id.trim() || value.validator_id.length > 120) {
    throw new Error("Invalid recovery link");
  }
  return {check_id:value.check_id, token:value.token, validator_id:value.validator_id,
    status:"passed", is_demo:false, short_demo:false};
}
const recoveryRequested = new URLSearchParams((window.location.hash || "").replace(/^#/, "")).has("recover");
let recoveredCheck = null, recoveryInvalid = false;
if (recoveryRequested) {
  try {
    if (query.get("DEMO") === "1") throw new Error("Recovery is not a demo");
    recoveredCheck = decodeRecoveryLink(window.location.hash);
  } catch { recoveryInvalid = true; }
  // Fragments never reach the server. Also remove the credential from the
  // address bar/history before any API or audio request is made.
  window.history.replaceState(null, "", window.location.pathname + window.location.search);
}
const suppliedValidatorId = recoveredCheck?.validator_id || query.get("HUMAN_ID") || query.get("validator_id") || "";
validatorInput.value = suppliedValidatorId;
if (suppliedValidatorId) validatorInput.readOnly = true;

try {
  const saved = recoveryInvalid ? null : recoveredCheck || JSON.parse(sessionStorage.getItem("validation-speaker-check") || "null");
  if (saved?.check_id && saved?.token && saved.short_demo === (query.get("DEMO") === "1") &&
      (!suppliedValidatorId || !saved.validator_id || suppliedValidatorId === saved.validator_id)) {
    speakerCheck = saved;
    if (saved.validator_id) {
      validatorInput.value = saved.validator_id;
      validatorInput.readOnly = true;
    }
    if (saved.status === "failed") showSpeakerFailure();
    else if (saved.status === "passed") {
      showParticipantDetails();
      if (recoveredCheck) {
        saveSpeakerCheck();
        startButton.textContent = "Continue experiment";
        speakerStatus.textContent = "Private recovery link loaded. You may replay the test sound, or select Continue experiment to resume your assigned recordings. Your sound check is already passed.";
      }
    } else if (saved.attempt === 2) {
      speakerStatus.textContent = "You have one more chance. Play the second test sound and count how many sounds you hear.";
      speakerPlayButton.textContent = "Play the second test sound";
    }
  }
} catch { /* An unavailable or invalid saved check requires a new check. */ }
if (recoveryInvalid) {
  showError("#intro-error", "This private recovery link is invalid. Ask the study team for a new link.");
  startButton.disabled = true;
}

startButton.addEventListener("click", start);
nextButton.addEventListener("click", saveResponse);
