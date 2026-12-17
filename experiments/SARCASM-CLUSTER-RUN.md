# Small pilot in your new bench folder

These instructions start from your current setup: the old `bench` folder was deleted, and you copied the contents of `ambiguity-cluster-experiment2.zip` into a **new** `/nlp/scr/busra/bench` folder. The existing `experiment2` Conda environment is separate from that folder and is the environment we will use.

This first run uses **16 recordings / 8 pairs**, including four primary and four secondary pairs, across all four models. It submits **four jobs**: Qwen, Voxtral, both Oruk models in one job, and a final scoring/check job. It does not submit the 168-recording core run.

## Step 1 — Add the pilot update to the folder you already uploaded

Copy the contents of `bench-pilot-update.zip` directly into `/nlp/scr/busra/bench`. It adds the four pilot helpers, updates the shared job scripts, and replaces this guide:

```text
submit-pilot.sh
oruk-pilot.sbatch
score-pilot.sbatch
check-pilot.py
check_experiment2.py
local-v2.sbatch
oruk-core.sbatch
score-core.sbatch
CLUSTER-RUN.md
```

A refreshed `BUNDLE-SHA256.json` inventory is included too.

Keep `experiment.py`, `setup-experiment2.sh`, and `data/` from the first ZIP; allow the update to replace the listed checker, job scripts, and guide. No repository checkout, staging command, or old `bench` files are needed for these steps. Do not extract the update into an extra nested `bench` folder.

## Step 2 — Enter bench and activate experiment2

On a cluster node where downloads and package installation are allowed, open Bash:

```bash
bash
```

Then run:

```bash
cd /nlp/scr/busra/bench
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
unset BENCH_RESULTS_DIR
mkdir -p logs
ls experiment.py check_experiment2.py setup-experiment2.sh submit-pilot.sh local-v2.sbatch oruk-pilot.sbatch score-pilot.sbatch check-pilot.py data/pilot.json
```

All listed files should exist. `unset BENCH_RESULTS_DIR` makes these instructions consistently use `bench/results/`.

## Step 3 — Check the environment and add missing packages

```bash
bash setup-experiment2.sh --install-missing
```

Continue when it prints:

```text
experiment2 dependency check passed. Existing package versions were preserved.
```

This reads dependency metadata without importing Torch or model classes. If everything needed is installed, it skips installation, a full environment inventory, and `pip check`. It records the required versions under `logs/environment/`. Only when packages are missing does it scan all installed versions to protect them and preview/install additions. It does not recreate the environment or replace installed Torch/CUDA packages. If an installed package conflicts, the helper stops and reports the conflict.

A CPU/download node is sufficient here. Torch/CUDA and audio checks run inside the allocated GPU jobs; model classes are imported by the actual experiment runner. If this step fails, share the error before moving on.

## Step 4 — Enter your Hugging Face token

Still in the same Bash shell:

```bash
read -r -s -p "Hugging Face token: " HF_TOKEN
echo
export HF_TOKEN
```

Paste the token when prompted and press Enter. The token is hidden while you enter it. It must have access to the private dataset and the model repositories you use.

## Step 5 — Prepare only the pilot audio and model checkpoints

```bash
python -u experiment.py prepare --scope pilot --download-models
```

This prepares **only the 16 pilot recordings**, validates source hashes, and creates the checkpoint lock. No model inference or paid API request occurs in this step.

Full checkpoint weights are still needed even for a small audio batch. Existing weights in a shared Hugging Face cache may be reused; anything deleted with the old `bench` folder is not assumed to exist. A cold download can take time. Use your usual tmux session if you need to disconnect while downloading.

Continue when preparation finishes successfully. Then check:

```bash
python check-pilot.py --inputs-only
```

Expected output:

```text
Pilot inputs ready: all 16 WAVs, source/prepared hashes, and checkpoint lock verified.
```

Do not prepare `--scope core` for this first test.

## Step 6 — Set up the submission shell and enter the API key

Use your usual Slurm submission node (`sc` in the earlier workflow). If you changed nodes or opened a new SSH session, environment variables from the download shell do not automatically carry over. Run this block in the shell from which you will submit:

```bash
cd /nlp/scr/busra/bench
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
unset BENCH_RESULTS_DIR
read -r -s -p "Hugging Face token: " HF_TOKEN
echo
export HF_TOKEN
read -r -s -p "Oruk API key: " ORUK_API_KEY
echo
export ORUK_API_KEY
```

The full four-model pilot makes **32 new Oruk requests**: 16 recordings for Resonance 1 and 16 for Resonance 2. Your fresh folder has no old response cache to reuse. A fresh local ledger does not erase earlier charges on the provider account. Keep the new ledger and responses so this pilot's requests can be reused later.

## Step 7 — Submit the small pilot

```bash
bash submit-pilot.sh
```

It checks the prepared inputs first, then submits:

| Job | Work |
|---|---|
| `sarcasm-pilot-qwen` | 16 clips, both A/B option orders: 32 generations |
| `sarcasm-pilot-voxtral` | 16 clips, both A/B option orders: 32 generations |
| `sarcasm-oruk-pilot` | 16 clips per provider model: 32 requests total |
| `sarcasm-score-pilot` | Waits for the other three jobs, scores the pilot, and checks completeness/provenance/answer formatting |

The script prints four job IDs and saves them under `logs/pilot-submission-*.txt`. The scoring job can initially show `PENDING` with reason `Dependency`; that is expected while the model jobs run. No core jobs are chained onto this submission.

If submission fails partway, inspect the submission record before rerunning the whole script:

```bash
cat logs/pilot-submission-*.txt
```

## Step 8 — Monitor the jobs

```bash
squeue -u "$USER"
```

When a job disappears from the queue, check whether it completed or failed:

```bash
sacct -u "$USER" --starttime=today --format=JobID,JobName%28,State,ExitCode,Elapsed
```

Look for the four job names in Step 7. The job-level rows should eventually show `COMPLETED` and exit code `0:0`. If a model job fails, the dependent scoring job may stay pending with `DependencyNeverSatisfied`; inspect the failed job before resubmitting anything.

Logs are in:

```text
logs/v2_JOBID.log                  Qwen/Voxtral output
logs/v2_JOBID.err                  Qwen/Voxtral errors
logs/oruk_pilot_JOBID.log          Provider output
logs/oruk_pilot_JOBID.err          Provider errors
logs/score_pilot_JOBID.log         Scoring and readiness check
logs/score_pilot_JOBID.err         Scoring/check errors
```

`JOBID` denotes the numeric ID printed by submission; it is not part of the literal filename.

## Step 9 — Inspect the completed pilot

After all four jobs complete:

```bash
python check-pilot.py
```

For successful execution and answer formatting, the output includes:

```text
PILOT CHECK: PASSED
  resonance1: 16/16 responses validated
  resonance2: 16/16 responses validated
  qwen: 32/32 responses validated
  voxtral: 32/32 responses validated
```

It also reports invalid A/B generations and A+B token mass. If generated answers do not follow the requested A/B format, it prints `NEEDS_REVIEW` and exits with an error even if continuous scores exist. Performance accuracy is not a pass/fail criterion for this technical pilot.

Print the saved readiness report:

```bash
cat results/pilot-readiness.json
```

The scored metrics are in:

```text
results/summary-v2-pilot.json
```

The summary keeps primary and secondary pilot groups separate. Accuracy from eight pairs is a diagnostic, not a reliable model ranking or a reason to choose prompts after inspecting labels.

## Step 10 — Share the pilot output before expanding the run

Share the output of `python check-pilot.py` and `results/pilot-readiness.json`. If something fails, share the failed command and its error/log. Do not paste tokens or API keys, and do not delete results or spending ledgers to force a retry.

Keep this `bench` folder: the verified pilot audio, checkpoint lock, response files, runtime configuration, and spending ledger are what later jobs will reuse. The next step, after inspecting the pilot, is to prepare the remaining core recordings and submit the larger run separately.
