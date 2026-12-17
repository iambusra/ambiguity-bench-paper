# Next model pilots: existing experiment2

> Deployment history: this guide describes a particular earlier bundle. For the current repository workflow, start with [CLUSTER-RUN.md](../CLUSTER-RUN.md). Existing runs retain their frozen source and results.

Keep this bundle in a separate `bench/next-model-pilot` directory. The completed
Qwen/Voxtral results and their frozen runners remain the baseline artifacts.

## 1. Check space and packages on scdt

```bash
cd /nlp/scr/busra/bench/next-model-pilot
conda activate experiment2
export HF_HUB_CACHE=/juice2/scr2/busra/.cache/huggingface/hub
export HF_HOME=/juice2/scr2/busra/.cache/huggingface
python checkpoint_cache.py --models phi4 qwen2.5-omni
python check_dependencies.py --models phi4 qwen2.5-omni
```

The cache plan is offline and reads only the selected checkpoint paths. It
imports no Torch/model classes, downloads nothing and never deletes files.
It reports required additional bytes separately from reusable cached files.
Phi-4 needs about **11.17 GB**; Qwen2.5-Omni needs about **22.38 GB** when absent.
These exclude example media and duplicate Phi-4 adapter exports. The main
Phi-4 checkpoint includes both speech and vision LoRA weights.

If the dependency check lists missing packages, use its constrained additions
on scdt: `python check_dependencies.py --models phi4 --install-missing`.
It stops if installation would replace an installed package. Keep experiment2.
Compatibility is still subject to the actual GPU pilot.

## 2. Prepare Phi-4 only on scdt

```bash
python checkpoint_cache.py --models phi4 --download
export BENCH_UNIFIED_OUT=/nlp/scr/busra/bench/unified-results/phi4-pilot-v4
python unified_bench.py --mode prepare --scope pilot --models phi4 --audio-source stream --out "$BENCH_UNIFIED_OUT"
python check_prepared.py --models phi4 --out "$BENCH_UNIFIED_OUT"
```

Stop if a command fails. The download is explicit, serial, targets the scratch
Hub cache and requires three GiB of spare space beyond the missing files.
It preserves completed and partial files on failure. Preparation stores only
metadata: source audio remains streamed from HF during inference.

## 3. Submit the Phi-4 pilot on the Slurm submission node

Use the same directory and environment/cache exports as step 1. Keep HF_TOKEN
available in the shell so compute nodes can read the private release. Then:

```bash
export BENCH_UNIFIED_OUT=/nlp/scr/busra/bench/unified-results/phi4-pilot-v4
bash submit-unified-pilot.sh phi4
```

This submits one 48 GB GPU job and one CPU check that runs after the GPU job
ends, including if inference fails. It uses the same 108-trial / 100-request
pilot across all four categories, both views, three input conditions and both
choice orders. The original unmodified responses, probabilities, input shapes,
timestamps and request identities are stored under `phi4/receipts/` for later
error analysis. Invalid responses are retained; check their receipts before
expanding. Do not change generation limits or parser rules between models just
to obtain a passing pilot.

Phi-4 uses BF16/eager attention and **use_cache=False**, recorded in its run
manifest. Its pinned official code calls `Cache.get_usable_length`, absent in
Transformers 4.57.1. Disabling the generation KV cache avoids that path without
modifying experiment2 or the model's remote code. This is a compatibility setting
to validate on the GPU, not a claim that the adapter is already qualified.

## 4. Qwen2.5-Omni after Phi-4 qualification and sufficient space

Repeat step 2 with `--models qwen2.5-omni` and output
`/nlp/scr/busra/bench/unified-results/qwen25-omni-pilot-v4`. Submit with
`bash submit-unified-pilot.sh qwen2.5-omni` after exporting that output path.
The model uses the text-output Thinker class, BF16/eager attention and its
default generation KV cache. No speech generation is requested.

The space guard stops an undersized download. Do not delete completed
Qwen/Voxtral result directories or unrelated research caches to make room.
These are pilot jobs only. Full-run expansion follows adapter qualification;
no full run is submitted automatically by this bundle.

## Later analysis

Keep raw receipts, manifests, expanded predictions, scores and frozen source.
Once the model runs are collected, analyze precision, recall, F scores and
accuracy by label and category, pair outcomes, choice-order behavior and errors
in interpreting the audio. The new pilot does not change the scoring protocol
or aggregate completed baseline results.

## Source references

- [Pinned Phi-4 implementation](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/blob/93f923e1a7727d1c4f446756212d9d3e8fcc5d81/modeling_phi4mm.py)
- [Transformers 4.57.1 cache implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/cache_utils.py)
- [Pinned Phi-4 checkpoint index](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/blob/93f923e1a7727d1c4f446756212d9d3e8fcc5d81/model.safetensors.index.json)
