SARCASM CLASSIFICATION PILOT

This package contains private dataset reference labels and opaque identifiers. Keep it within
approved lab storage. No audio, credentials, source filenames, participant names, or raw speaker IDs
are bundled. Do not publish this directory or its results.

START HERE
1. Copy and extract sarcasm-cluster.zip into a project directory on the cluster.
   Work from inside sarcasm-cluster for all commands below.
2. Install the separate environment on a node where installation is permitted:
      bash setup.sh
      source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
      conda activate ambiguity-sarcasm
   Environment name: ambiguity-sarcasm. Existing experiment2 is untouched.
   setup.sh assumes a new environment. Do not rerun it to resume experiments.
   CUDA 12.6 wheels require a compatible NVIDIA driver. Jobs print nvidia-smi.
3. Authenticate privately, without putting secrets in a script or shell history:
      read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN
      read -rsp 'Oruk key: ' ORUK_API_KEY; echo; export ORUK_API_KEY
   HF_TOKEN needs read access to the private dataset. Keys are never printed.
   sbatch normally inherits exported variables; do not submit with --export=NONE.
4. Prepare only the pilot audio and download the pinned model checkpoints:
      python experiment.py prepare --scope pilot --download-models
   Run on a node with external internet access and enough disk for both models.
   This downloads 16 recordings, validates original SHA256s, creates the same
   mono 16 kHz PCM16 inputs for all models, and saves immutable model revisions.
   Preparation performs no inference. It prints measured audio-minute totals.
   Keep data/model-lock.json and environment-resolved.txt with your results.
5. Run local checks:
      python -m unittest -v test_experiment.py
6. Submit the pilot:
      mkdir -p logs
      sbatch local.sbatch qwen pilot
      sbatch local.sbatch voxtral pilot
      sbatch oruk.sbatch
   Each local model gets one 48 GB GPU and uses BF16 with batch size one.
   No flash-attention compilation or quantization is required.
   The API job requests no GPU. Its default partition is jag-hi; if GPU-less
   jobs are not allowed there, override --partition with your approved CPU
   partition. Alternatively run bash oruk.sbatch on an approved execution node.
   Compute nodes must reach speech-api.oruk.ai. No cluster login is embedded.
7. Once jobs finish:
      python experiment.py score --scope pilot
   Results: results/summary-pilot.json. Raw responses are saved separately.
   Missing, invalid, and abstained responses are explicitly counted. Partial
   summaries are diagnostic, not final performance estimates.

WHAT IS FROZEN
Snapshot: October 14, 2026. Source manifest SHA256 and audio revision are in
 data/provenance.json. The supplied remote HF manifest revision was not
 independently checked locally. Preparation downloads that pinned remote manifest
and requires its SHA256 to match the verified local manifest before using paths.
Candidate pool: 194 pairs, 388 recordings. Primary subset: 84 unanimous pairs,
168 recordings, 50 sentences. Secondary subset: 110 majority-supported pairs,
220 recordings. These are candidate subsets, not a finalized public release.
Pilot: 8 pairs, 16 recordings, four pairs from each agreement group; fixed seed
20261015 and distinct sentences within each group. No outcome-based selection.

Gold labels are in data/gold.json. Inference runners do not read that file.
The r1/r2 semantic mapping comes from each recording's version-specific
interpretations, including the historical mappings in the saved analysis.
No fixed r1=literal or r2=sarcastic assumption is used. No votes, references,
filenames, or pair IDs enter model prompts. API uploads are named clip.wav.

MODELS AND DECISION RULES
Resonance 1: /v1/audio/styles, model=oruk-resonance, include_logits=true.
Resonance 2: /v1/audio/resonance-2?regime=f1, model=oruk-resonance-2.
Both: sarcastic if the built-in selected labels contain sarcastic, genuine
otherwise. The latter is our binary mapping, not an explicit genuine label.
Digital-silence abstention is invalid, not genuine. Resonance 1 recording scores
use the maximum per-segment sarcasm score, matching its documented aggregation.
Resonance 2 uses its clip-level sarcasm score. No thresholds are fitted.
Resonance 2 access is checked before uploads; no access application is submitted.

Qwen2-Audio-7B-Instruct and Voxtral-Mini-3B-2507 classify delivery independently.
Two A/B orders, fresh conversations, greedy decoding, maximum eight output
tokens. Only a standalone A or B (optionally followed by punctuation) is valid.
Each order is scored separately; order consistency is reported. Do not choose
the better order after seeing results. This package implements audio-only
classification with written instructions; text-only and audio+sentence
conditions are not part of this pilot.

BUDGET AND RESUMING
The two Oruk models share one locked $50 conservative reservation ledger.
Every attempted request permanently reserves at least $1, or $1 per audio
minute for clips longer than a minute. For 32 short pilot requests that reserves
$32, intentionally much higher than currently documented inference rates.
Reservations are not released automatically, even on errors. Returned usage
and a pricing snapshot are saved. Unexpected high reported costs stop the run.
This is a client-side spending guard, not an enforceable provider billing cap.
Set an account-side cap as well if available; changes in provider pricing or
other users of the same account cannot be controlled by these scripts.

Completed output files are skipped on resume. An uncertain network request or
interruption leaves a pending reservation and blocks further API requests.
Reconcile its request ID with account usage before any manual recovery. There
are no automatic paid retries. HTTP errors and raw schema mismatches are saved;
inspect them before any recovery. Do not delete responses or the ledger to
force a rerun. Local GPU jobs can be resubmitted and skip completed generations.

AFTER THE PILOT
Review response coverage, parsing, hardware compatibility and actual usage.
Do not alter prompts or decision rules based on evaluation accuracy. If changes
are outcome-driven, exclude pilot pairs from subsequent confirmatory scoring.
The full reference pool is bundled, but jobs default to pilot and the Oruk job
is intentionally pilot-only. Local full runs are supported:
      python experiment.py prepare --scope all --download-models
      sbatch local.sbatch qwen all
      sbatch local.sbatch voxtral all
      python experiment.py score --scope all
Do not start the full API run until its budget and pilot outcome are reviewed.
The runner accepts --scope all, but the conservative $50 ledger remains active.

METRICS AND LIMITS
Recording accuracy, balanced accuracy, both-correct pair accuracy. Missing or
invalid responses count as wrong in those headline denominators and are listed
separately. Oruk also has AUROC on available scores and within-pair ranking wins
and ties with explicit coverage. Do not interpret missing scores as zero.
Primary and secondary subsets are always separate. No uncertainty intervals
are generated here. For research claims, add sentence/speaker-aware uncertainty
and paired model comparisons after confirming complete responses. These data
contain repeated sentences and speakers, so recordings are not independent.
Live Oruk model changes cannot be pinned through these requests; returned
revision fields and request times are preserved. Keep evaluation runs close in
time and inspect revision consistency before combining results.

VERIFICATION STATUS
Python compilation, shell syntax, parser tests, budget reservation tests, and
frozen-label/pair integrity checks passed locally. No GPU or live API inference
has been run. Cluster dependency installation and end-to-end execution remain
to be checked by the technical pilot.

SOURCES
https://oruk.ai/docs
https://oruk.ai/openapi.json
https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct
https://huggingface.co/mistralai/Voxtral-Mini-3B-2507
