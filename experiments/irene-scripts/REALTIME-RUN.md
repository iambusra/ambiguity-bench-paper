# Resume the remaining Realtime campaign

One runner handles the bounded test, full resume, progress, scoring and export.
Use the existing `experiment2` environment. Keep all old result folders and
`unified-runs` snapshots. No checkpoint or persistent audio downloads are needed.
Audio continues to use the pinned HF source through bounded reads in memory.

The source is `unified-results/gpt-realtime21-recovery-v3`, with 15,870 saved
distinct answers and 3,380 unresolved requests according to the cluster reports.
The runner validates those counts and identities rather than assuming them.
It preserves original bytes and writes into a separate output.

## 1. Upload and extract

Upload `ambiguity-realtime-resume.zip` to `/nlp/scr/busra/bench`. On `sc`:

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench
unzip -n ambiguity-realtime-resume.zip
cd realtime-resume
```

Use the shell where `HF_TOKEN` and `OPENAI_API_KEY` are exported, as before.
There are no package installation steps.

## 2. Submit the bounded test

```bash
python -u realtime_run.py test \
  --source ../unified-results/gpt-realtime21-recovery-v3 \
  --out ../unified-results/gpt-realtime21-resumable \
  --retry-timeouts-once
```

This submits **one CPU job, with no GPU and no dependent full-run job**. The
submission shell reads small metadata and source files, plus the one diagnosed
failed receipt. The scheduled job imports and validates the saved answers,
printing progress every 500. This import can take time on NFS; it makes no API
calls. An interrupted import can be restarted using this same command.

The job selects unfinished requests across the available input conditions.
Their answers contribute to the full campaign. It pauses after up to five new
attempts, creates a new request-runner instance against the saved output, then
continues within a **persistent cap of 20 new API attempts total**, including
retries and restarts. It verifies the paused answers remain unchanged, that
completed answers were never requested again, that all planned input conditions
were exercised, and that collected test outputs parse correctly.

`--retry-timeouts-once` allows at most one repeat after an uncertain outcome.
Such an attempt may already have been billed; missing usage is not zero usage.
The same bounded permission is recorded for subsequent resume jobs.

## 3. Check status without scanning receipts

```bash
python realtime_run.py progress \
  --out ../unified-results/gpt-realtime21-resumable
```

This reads only small status files. It prints the latest job ID and the
percentage of saved **final answers**; failed/in-flight attempts are excluded.
While the import is running, the state is `validating`; no percentage is shown
until validation finishes. Full collection updates progress every 25 answers.

Check the printed job ID in Slurm:

```bash
rt_run_job_id=$(python -c 'import json; print(json.load(open("../unified-results/gpt-realtime21-resumable/full-run.json"))["jobs"][-1]["id"])')
sacct -X -j "$rt_run_job_id" --format=JobID,State,ExitCode,Elapsed
```

Logs are under `../unified-results/gpt-realtime21-resumable/logs/`.

When the test finishes, progress should show `State: test_passed` and
`Bounded test: passed`. The detailed evidence is:

```bash
cat ../unified-results/gpt-realtime21-resumable/test-report.json
```

If it stopped, run the **same test command** again after checking the error.
It keeps the existing answers and call cap. If the report says `needs_review`,
full expansion is blocked. A completed invalid output remains part of the data
and is never regenerated to make the test pass.

## 4. Resume full collection after the test passes

```bash
python -u realtime_run.py resume \
  --out ../unified-results/gpt-realtime21-resumable
```

This explicitly promotes the tested output to full collection, retaining its
call ledger, retry budget, test answers and imported answers. One CPU job runs
the remaining worker-1 requests, then invokes the unchanged offline scorer.
The source worker 0 must already be complete, as in the supplied v3 reports.

Use the same progress command. If a job is interrupted, the same `resume`
command continues in this output. It blocks duplicate active or uncertain
Slurm submissions. It recovers saved response journals after a final-receipt
write failure, and never overwrites an existing final answer. Authentication,
configuration, source-integrity and exhausted retry limits stop for review;
restarting does not silently reset those limits.

Final success requires Slurm exit code 0, `State: completed`, and
`collection_complete: true` in:

```bash
cat ../unified-results/gpt-realtime21-resumable/campaign-readiness.json
```

Scoring can also be rerun offline on `scdt`, using the same environment:

```bash
python -u realtime_run.py check \
  --out ../unified-results/gpt-realtime21-resumable
```

## 5. Export on scdt

```bash
source /nlp/scr/busra/miniconda3/etc/profile.d/conda.sh
conda activate experiment2
cd /nlp/scr/busra/bench/realtime-resume
python -u realtime_run.py export \
  --out ../unified-results/gpt-realtime21-resumable \
  --archive realtime-complete-results.zip
```

The export retains original receipts, all new attempt journals, prior failed
attempts, source history, logs, scores and frozen code. History traversal is
deferred until export so it cannot delay the start of collection. It refuses
to replace an existing archive. Download the ZIP; no GitHub update is made.

## Evidence and limits

The supplied offline verification report covers the actual adapter with
scripted socket errors, persistence failures, source preservation, partial
imports, pause/resume, call caps, promotion, scoring and export. No live API or
cluster job was run while building this package. The 20-attempt test is what
checks the real cluster environment, network and storage performance.

Bounded retries do not prevent an OS call from blocking inside NFS. A persistent
storage outage before any response can be saved can leave an uncertain attempt.
Those limits are retained explicitly; the runner does not assume success or
silently regenerate a model answer.
