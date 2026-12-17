# Corrected Phi-4 and Qwen2.5-Omni pilots

> Deployment history: this guide describes a particular earlier bundle. For the current repository workflow, start with [CLUSTER-RUN.md](../CLUSTER-RUN.md). Existing runs retain their frozen source and results.

Unzip this bundle inside `/nlp/scr/busra/bench`. It creates the new directory
`next-model-pilot-fix`; keep the existing runner/results unchanged.

On the Slurm submission node **sc**, with the same HF_TOKEN setup as before:

```bash
cd /nlp/scr/busra/bench/next-model-pilot-fix
bash run-corrected-pilots.sh
```

The wrapper activates the existing experiment2 environment, checks the existing
scratch checkpoint caches, prepares the same 108-trial/100-request pilot and
submits two one-GPU jobs plus an afterany CPU check. It does not install
packages, download weights, delete files or submit full runs. Preparation uses
bundled reference metadata, so returning to scdt is unnecessary for this retry.
Results go to `bench/unified-results/next-models-pilot-fix1-v4`, with a separate
directory for each model. The wrapper refuses duplicate submissions into that
corrected output directory. Keep the printed submission record under `logs/`.

## What failed and what changed

- Phi-4 job 18548564 failed during model construction, before any inference.
  PEFT 0.13.2 captures `prepare_inputs_for_generation` on Phi4MMModel; that base
  model inherited the method through PreTrainedModel in its original stack,
  but not in Transformers 4.57.1. The corrected adapter restores that one
  method on the pinned Phi-4 base class in memory. It does not patch installed
  packages or the cached official Python files. The earlier `use_cache=False`
  compatibility setting remains in effect and is saved in its manifest.
- Qwen2.5-Omni job 18548723 collected all 100 requests, but every response hit
  the output limit. Its generation_config.json contains no EOS or padding ID;
  the adapter now explicitly uses its pinned tokenizer/model IDs (EOS 151645,
  padding 151643). A probe with actual Transformers 4.57.1 configuration classes
  reproduced the absent IDs and confirmed that the automatic legacy fallback
  does not run. This fix restores normal EOS stopping, keeps the 32/8-token
  budgets and does not force A/B or loosen parsing. New receipts also retain
  generated token IDs and stop reasons for diagnosis.

The original pilot receipts remain invalid under their original protocol;
their first answer letters are not extracted or silently rescored. The prompts,
sampling, model revisions, answer parser and dataset remain unchanged for the
corrected pilots. The new runner hash and explicit generation settings preserve
the change in provenance. GPU inference still needs the corrected pilot; offline
checks do not establish that both models are fully qualified.

When the new jobs finish, inspect:

```bash
cat ../unified-results/next-models-pilot-fix1-v4/phi4/readiness.json
cat ../unified-results/next-models-pilot-fix1-v4/qwen2.5-omni/readiness.json
```

Package the saved results without inference or downloads:

```bash
python export_corrected_pilot.py
```

Share `next-model-pilot-fix-results.zip` before launching full runs.
