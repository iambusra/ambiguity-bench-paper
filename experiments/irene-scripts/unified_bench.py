#!/usr/bin/env python3
"""
Unified Ambiguity-Bench evaluation — review draft.

No Oruk models. No training or automatic result uploads.
Selected hosted inference sends the chosen inputs to that model provider.

Tasks
-----
1. interpretation:
   Every recording in the release candidate.
   Tracks: audio_reference, text_only, audio_only.
   Report Contrast and Perception separately.

2. sarcasm:
   Busra's frozen 388-recording candidate pool.
   Audio without reference transcript, generic sarcastic/genuine options.
   Report current Contrast/Perception membership AND historical cohorts:
   primary (168), primary_uninspected (160), secondary (220).

The historical sarcasm cohorts are NOT renamed Contrast/Perception.
Their labels and memberships remain a separate evaluation definition.

Usage
-----
python unified_bench.py --mode plan --out ./unified-results
python unified_bench.py --mode run --models qwen --out ./unified-results
python unified_bench.py --mode run --models voxtral --out ./unified-results
python unified_bench.py --mode run --models gemma --out ./unified-results
python unified_bench.py --mode run --models all --out ./unified-results
python unified_bench.py --mode score --models all --out ./unified-results

Dependencies
------------
Shared:
  huggingface_hub fsspec pyarrow requests numpy scipy soundfile
Local models:
  torch transformers accelerate
Vertex:
  google-auth

Use the existing experiment2 environment. Qualify adapters in GPU pilot jobs;
metadata/preparation steps do not load model classes or replace the environment.
Nathan's native harness used Transformers source commit:
  536ecc007387a50e77603bb5d92100e9b07514cc
Busra's Qwen/Voxtral results recorded Transformers 4.57.1.

Authentication
--------------
HF: standard cached login or HF_TOKEN.
GitHub: authenticated gh CLI, or GH_TOKEN.
Vertex: application-default credentials + GOOGLE_CLOUD_PROJECT.
OpenAI: OPENAI_API_KEY.

No credentials are written into result manifests.
"""

import argparse
import base64
import collections
import functools
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import tempfile
from answer_parsing import POLICY as ANSWER_PARSING_POLICY, parse_choice

PROTOCOL = "ambiguity-unified-stream-v4"
SEED = 20261020

DATA_REPO = "oruk/ambiguity-bench-release-candidate"
DATA_REVISION = "835d1459a698eccf884541d6bbba151296b0979c"

BUSRA_REPO = "iambusra/ambiguity-bench-model-experiments"
BUSRA_REVISION = "eee153bb6ab54892db0f00853448db9937cb4978"

VIEWS = ("contrast", "perception")
TRACKS = ("audio_reference", "text_only", "audio_only")
CATEGORIES = (
    "question_vs_statement",
    "contrastive_focus",
    "sarcasm",
    "syntactic_attachment",
)

MODELS = {
    name: {"backend": "vertex", "identity": name}
    for name in (
        "gemini-3.1-flash-lite",
        "gemini-3.1-pro-preview",
        "gemini-3.5-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-4-argon",
    )
}
MODELS.update({
    # Included because Nathan attempted this model; historical run was blocked.
    "gpt-audio-1.5": {
        "backend": "openai",
        "identity": "gpt-audio-1.5",
    },
    "gemma": {
        "backend": "local",
        "identity": "google/gemma-4-E2B-it",
        "revision": "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
        "class": "Gemma4ForConditionalGeneration",
    },
    "qwen": {
        "backend": "local",
        "identity": "Qwen/Qwen2-Audio-7B-Instruct",
        "revision": "0a095220c30b7b31434169c3086508ef3ea5bf0a",
        "class": "Qwen2AudioForConditionalGeneration",
    },
    "voxtral": {
        "backend": "local",
        "identity": "mistralai/Voxtral-Mini-3B-2507",
        "revision": "3060fe34b35ba5d44202ce9ff3c097642914f8f3",
        "class": "VoxtralForConditionalGeneration",
    },
})
MODELS.update({
    "qwen2.5-omni": {"backend": "local", "identity": "Qwen/Qwen2.5-Omni-7B",
        "revision": "ae9e1690543ffd5c0221dc27f79834d0294cba00",
        "class": "Qwen2_5OmniThinkerForConditionalGeneration"},
    "phi4": {"backend": "local", "identity": "microsoft/Phi-4-multimodal-instruct",
        "revision": "93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
        "class": "AutoModelForCausalLM", "trust_remote_code": True},
    "qwen3-omni": {"backend": "local", "identity": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "revision": "26291f793822fb6be9555850f06dfe95f2d7e695",
        "class": "Qwen3OmniMoeThinkerForConditionalGeneration", "recommended_gpus": 2},
})
ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ["AMBIGUITY_DATA_ROOT"]).expanduser() if os.environ.get("AMBIGUITY_DATA_ROOT") else None
OFFLINE = False
STREAM_READER = None
METADATA_HASHES = {
    "contrast": "f5878880515735ea2c11f0c3755c16c3b97d3508dc39186c9d5c3e99210fbea5",
    "perception": "b1c2614774946e7bd40e7256138a9ebe86bcd3ac5e1002f679060988e076c90a",
}
LEGACY_HASHES = {
    "inputs.json": "7182f8906cd95a8146e15648589f69e9e78c8a1769b268b2738811e644fc27e2",
    "gold.json": "5b2242652255c78efa832c20929545118bfc36c438f1dd24018fd4abce39fe97",
    "pilot.json": "c1b26fcfcbbf03f9a5b4342ceb1f67bb53561b3505a799b918d3c1383e661e0a",
    "core.json": "d7ad7b00daf1ab2e53a394e73006a830ee242499b75d6fc6e03a83668f27b1c6",
}


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(
            value, sort_keys=True, ensure_ascii=False,
            allow_nan=False,
        ).encode()
    return hashlib.sha256(value).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read(path):
    return json.loads(Path(path).read_text())


def versions():
    result = {"python": sys.version}
    for name in (
        "torch", "transformers", "datasets", "huggingface_hub",
        "soundfile", "scipy", "numpy", "requests", "peft", "torchvision", "pillow", "google-auth", "pyarrow", "fsspec",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def data_directory(name):
    """Resolve explicit external references or a deliberately staged run copy."""
    if DATA_ROOT is not None:
        return Path(DATA_ROOT).expanduser().resolve() / name
    staged = ROOT / name
    if staged.is_dir():
        return staged
    raise FileNotFoundError(
        "Dataset reference files are external to this repository. Set "
        "AMBIGUITY_DATA_ROOT or pass --data-root to a directory containing "
        "release-metadata/{contrast,perception}/metadata.jsonl and legacy/*.json. "
        "No dataset is downloaded implicitly."
    )


def hf_file(path, allow_download=False):
    if path.startswith("metadata/data/"):
        view = path.split("/")[2]
        try:
            bundled = data_directory("release-metadata") / view / "metadata.jsonl"
        except FileNotFoundError:
            if not allow_download:
                raise
            bundled = None
        if bundled is not None and bundled.is_file():
            if digest(bundled.read_bytes()) != METADATA_HASHES[view]:
                raise ValueError("External release metadata hash mismatch")
            return bundled
        if not allow_download:
            raise FileNotFoundError("Missing external reference metadata: " + str(bundled))
    from huggingface_hub import hf_hub_download
    result = Path(hf_hub_download(
        DATA_REPO, path, repo_type="dataset",
        revision=DATA_REVISION, local_files_only=OFFLINE,
    ))
    if path.startswith("metadata/data/") and digest(result.read_bytes()) != METADATA_HASHES[path.split("/")[2]]:
        raise ValueError("Pinned release metadata hash mismatch")
    return result


def github_json(path):
    """Compatibility name: read hash-checked external historical JSON locally.

    The paper companion never falls back to the older private GitHub repo.
    """
    bundled = data_directory("legacy") / Path(path).name
    if not bundled.is_file():
        raise FileNotFoundError("Missing external historical reference: " + str(bundled))
    if digest(bundled.read_bytes()) != LEGACY_HASHES[bundled.name]:
        raise ValueError("External historical metadata hash mismatch")
    return read(bundled)


def load_data():
    """Canonical release once; legacy metadata only adds cohort definitions."""
    rows = []
    for view in VIEWS:
        path = hf_file(f"metadata/data/{view}/metadata.jsonl")
        rows.extend(
            dict(json.loads(line), view=view)
            for line in path.read_text().splitlines() if line.strip()
        )

    if len(rows) != 4466:
        raise ValueError(
            "Unexpected pinned-release size. Audit a new revision explicitly."
        )

    ids = [r["recording_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate recording IDs across evaluation views.")

    required = {
        "recording_id", "audio_sha256", "audio_bytes",
        "audio_locator", "text", "interpretation_1", "interpretation_2",
        "label", "speaker_pair_id", "speaker_id", "pair_id", "category",
    }
    for row in rows:
        if not required <= row.keys():
            raise ValueError("Missing canonical metadata fields.")
        if row["label"] not in ("r1", "r2"):
            raise ValueError("Invalid resolved label.")
        if row["category"] not in CATEGORIES:
            raise ValueError("Unexpected category.")
        if row["interpretation_1"] == row["interpretation_2"]:
            raise ValueError("Identical interpretation options.")

    contrast_pairs = collections.defaultdict(list)
    for row in rows:
        if row["view"] == "contrast":
            contrast_pairs[row["speaker_pair_id"]].append(row)
    if len(contrast_pairs) != 603:
        raise ValueError("Unexpected Contrast pair count.")
    for pair in contrast_pairs.values():
        if (
            len(pair) != 2
            or {r["label"] for r in pair} != {"r1", "r2"}
            or len({r["text"] for r in pair}) != 1
            or len({r["speaker_id"] for r in pair}) != 1
            or len({
                (r["interpretation_1"], r["interpretation_2"])
                for r in pair
            }) != 1
        ):
            raise ValueError("Invalid Contrast pair.")

    prefix = "outputs/sarcasm-cluster/data/"
    legacy_inputs = github_json(prefix + "inputs.json")
    legacy_gold = github_json(prefix + "gold.json")
    pilot_ids = set(github_json(prefix + "pilot.json"))
    core_ids = set(github_json("outputs/core-update/data/core.json"))

    by_sha = collections.defaultdict(list)
    for row in rows:
        by_sha[row["audio_sha256"]].append(row)
    legacy_input_by_id = {r["id"]: r for r in legacy_inputs}

    legacy = []
    for gold in legacy_gold:
        old = legacy_input_by_id[gold["id"]]
        matches = by_sha.get(old["sha256"], [])
        if len(matches) != 1:
            raise ValueError(
                "Historical audio missing or ambiguously matched: "
                + gold["id"]
                + ". Do not silently discard or append it."
            )
        current = matches[0]
        if current["category"] != "sarcasm":
            raise ValueError("Legacy sarcasm mapped to another category.")
        if gold["label"] not in ("sarcastic", "genuine"):
            raise ValueError("Unknown historical sarcasm label.")
        legacy.append({
            **current,
            "legacy": gold,
            "pilot": gold["id"] in pilot_ids,
            "core": gold["id"] in core_ids,
        })

    if len(legacy) != 388 or sum(r["core"] for r in legacy) != 168:
        raise ValueError("Unexpected historical membership.")
    if {r["legacy"]["id"] for r in legacy if r["core"]} != core_ids:
        raise ValueError("Historical core membership mismatch.")

    return rows, legacy


def pilot_sample(rows, legacy, pairs_per_category=1):
    """Fixed, order-independent coverage sample; no model outcomes consulted."""
    if pairs_per_category < 1:
        raise ValueError("Pilot size must be positive")
    def stable(items, key):
        return sorted(items, key=lambda item: digest([SEED, key(item)]))
    selected = []
    for category in CATEGORIES:
        contrast = collections.defaultdict(list)
        for row in rows:
            if row['view'] == 'contrast' and row['category'] == category:
                contrast[row['speaker_pair_id']].append(row)
        complete = [pair for pair in contrast.values() if len(pair) == 2
                    and {r['label'] for r in pair} == {'r1', 'r2'}
                    and len({r['speaker_id'] for r in pair}) == 1
                    and len({r['text'] for r in pair}) == 1
                    and len({(r['interpretation_1'], r['interpretation_2']) for r in pair}) == 1]
        if len(complete) < pairs_per_category:
            raise ValueError(f'Insufficient complete Contrast pairs: {category}')
        for pair in stable(complete, lambda p: sorted(r['recording_id'] for r in p))[:pairs_per_category]:
            selected.extend(sorted(pair, key=lambda r: r['label']))
        for label in ('r1', 'r2'):
            candidates = [r for r in rows if r['view'] == 'perception'
                          and r['category'] == category and r['label'] == label]
            if len(candidates) < pairs_per_category:
                raise ValueError(f'Insufficient Perception {label} examples: {category}')
            selected.extend(stable(candidates, lambda r: r['recording_id'])[:pairs_per_category])
    historical = []
    # Separate historical diagnostic task, not additional benchmark categories.
    for cohort in ('primary_inspected', 'primary_uninspected', 'secondary'):
        pairs = collections.defaultdict(list)
        for row in legacy:
            member = ((row['core'] and row['pilot']) if cohort == 'primary_inspected'
                      else (row['core'] and not row['pilot']) if cohort == 'primary_uninspected'
                      else row['legacy']['split'] == 'secondary')
            if member:
                pairs[row['legacy']['pair']].append(row)
        complete = [p for p in pairs.values() if len(p) == 2
                    and {r['legacy']['label'] for r in p} == {'sarcastic', 'genuine'}]
        if len(complete) < pairs_per_category:
            raise ValueError(f'Insufficient historical pilot pairs: {cohort}')
        for pair in stable(complete, lambda p: sorted(r['legacy']['id'] for r in p))[:pairs_per_category]:
            historical.extend(sorted(pair, key=lambda r: r['legacy']['label']))
    return selected, historical


def coverage(rows, legacy):
    return {
        'interpretation': {view: {category: dict(collections.Counter(
            r['label'] for r in rows if r['view'] == view and r['category'] == category))
            for category in CATEGORIES} for view in VIEWS},
        'historical_sarcasm': {
            'recordings': len(legacy),
            'primary_inspected': sum(r['core'] and r['pilot'] for r in legacy),
            'primary_uninspected': sum(r['core'] and not r['pilot'] for r in legacy),
            'secondary': sum(r['legacy']['split'] == 'secondary' for r in legacy),
        },
    }


@functools.lru_cache(maxsize=2)
def shard_table(path):
    import pyarrow.parquet as pq
    # Read only the audio column, not all private metadata.
    return pq.read_table(hf_file(path), columns=["audio"])


def original_audio(row):
    location = row["audio_locator"]
    if location["format"] != "parquet_row":
        raise ValueError("Unsupported audio locator.")
    data = shard_table(location["path"])["audio"][
        location["row_index"]
    ].as_py()["bytes"]
    if (
        len(data) != row["audio_bytes"]
        or digest(data) != row["audio_sha256"]
    ):
        raise ValueError("Audio byte/hash mismatch.")
    return data


def streamed_audio(row, task, args):
    global STREAM_READER
    if STREAM_READER is None:
        from hf_audio_stream import HFAudioStream
        STREAM_READER = HFAudioStream(DATA_REPO, DATA_REVISION,
            max_group_bytes=getattr(args, 'stream_group_mb', 256)*1024**2,
            max_clip_bytes=getattr(args, 'stream_clip_mb', 32)*1024**2)
    data = STREAM_READER.read(row)
    mime = row['mime_type']
    if task == 'sarcasm':
        import soundfile as sf
        buffer = io.BytesIO()
        sf.write(buffer, decode_wave(data), 16000, format='WAV', subtype='PCM_16')
        data, mime = buffer.getvalue(), 'audio/wav'
    if len(data) > getattr(args, 'stream_clip_mb', 32)*1024**2:
        raise ValueError('Prepared streaming clip exceeds configured clip bound')
    from hf_audio_stream import AudioBytes
    return AudioBytes(data), mime


def close_stream():
    global STREAM_READER
    if STREAM_READER is not None:
        STREAM_READER.close()
        STREAM_READER = None


def prepare_audio(row, task, directory):
    """
    Interpretation: retain original encoded bytes for hosted APIs.
    Sarcasm: Busra-style mono 16 kHz PCM16 for every backend.
    Local adapters decode interpretation audio to mono 16 kHz separately.
    """
    directory.mkdir(parents=True, exist_ok=True)
    key = digest({'source_sha256': row['audio_sha256'], 'task': task,
                  'preprocessing': 'original-or-mono16k-pcm16-v1'})
    reference = directory / (key + '.input.json')
    if reference.exists():
        cached = read(reference)
        if Path(cached['file']).name != cached['file']:
            raise ValueError('Invalid prepared cache filename')
        path = directory / cached['file']
        if (cached['source_sha256'] != row['audio_sha256'] or cached['task'] != task
                or not path.is_file() or digest(path.read_bytes()) != cached['prepared_sha256']):
            raise ValueError('Cached prepared audio differs from verified source.')
        return path, cached['mime']
    if OFFLINE:
        raise RuntimeError("Missing prepared input; run --mode prepare on the data-transfer node first.")
    data = original_audio(row)
    mime = row["mime_type"]
    if task == "sarcasm":
        import soundfile as sf
        wave = decode_wave(data)
        buffer = io.BytesIO()
        sf.write(buffer, wave, 16000, format="WAV", subtype="PCM_16")
        data, mime = buffer.getvalue(), "audio/wav"
    suffix = ".wav" if mime == "audio/wav" else ".mp3"
    path = directory / (digest(data) + suffix)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Cached prepared audio differs from verified source.")
    else:
        fd, temporary = tempfile.mkstemp(prefix=path.name+'.', dir=directory)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
            Path(temporary).replace(path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    save(reference, {'source_sha256': row['audio_sha256'], 'task': task,
                     'prepared_sha256': digest(data), 'mime': mime, 'file': path.name})
    return path, mime


def decode_wave(data):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    wave, rate = sf.read(
        io.BytesIO(data), dtype="float32", always_2d=True
    )
    wave = wave.mean(axis=1)
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        wave = resample_poly(
            wave, 16000 // divisor, rate // divisor
        ).astype("float32")
    if len(wave) == 0 or not np.isfinite(wave).all():
        raise ValueError("Invalid audio.")
    return wave


def options_for(row, task, order):
    choices = (["Sarcastic", "Genuine"] if task == 'sarcasm'
               else [row['interpretation_1'], row['interpretation_2']])
    return list(reversed(choices)) if order else choices


def prompt_for(row, task, track, order):
    choices = options_for(row, task, order)
    if task == "sarcasm":
        return (
            "Classify the speaker's delivery in this recording. "
            "Choose the best answer.\n"
            f"A. {choices[0]}\nB. {choices[1]}\n"
            "Respond with only A or B."
        )

    instruction = (
        "Choose the interpretation conveyed by this utterance. "
        "If audio is supplied, use the speaker's delivery as well as "
        "the words. If only text is supplied, choose using only that "
        "text. Select exactly one answer. Return only A or B.\n\n"
    )
    transcript = (
        f"Transcript: {row['text']}\n"
        if track != "audio_only" else ""
    )
    return instruction + transcript + f"A: {choices[0]}\nB: {choices[1]}"


def make_cases(rows, legacy, tracks, tasks=('interpretation', 'sarcasm')):
    cases = []
    for task, selected in (("interpretation", rows), ("sarcasm", legacy)):
        if task not in tasks:
            continue
        task_tracks = tracks if task == "interpretation" else ["audio_only"]
        for row in selected:
            for track in task_tracks:
                for order in (0, 1):
                    old = row.get("legacy")
                    cases.append({
                        "row": row,
                        "task": task,
                        "track": track,
                        "order": order,
                        "id": old["id"] if old else row["recording_id"],
                        "label": (
                            "r1" if old["label"] == "sarcastic" else "r2"
                        ) if old else row["label"],
                        "pair": old["pair"] if old else row["speaker_pair_id"],
                        "item": old["sentence"] if old else row["pair_id"],
                        "speaker": (
                            old["speaker_group"] if old else row["speaker_id"]
                        ),
                        "prompt": prompt_for(row, task, track, order),
                    })
    return cases


def generation(name, task):
    spec = MODELS[name]
    if spec["backend"] == "vertex":
        return {
            "temperature": 0,
            "seed": SEED,
            "maxOutputTokens": 1024 if name == "gemini-3.8-flash" else 4096,
            "thinkingConfig": {"thinkingLevel": "LOW"},
            "responseMimeType": "text/x.enum",
            "responseSchema": {"type": "STRING", "enum": ["A", "B"]},
        }
    if spec["backend"] == "openai":
        return {
            "temperature": 0, "max_tokens": 32,
            "modalities": ["text"], "store": False,
        }
    config = {
        "do_sample": False,
        "max_new_tokens": 8 if task == "sarcasm" else 32,
        # Pinned Phi-4 remote code calls Cache.get_usable_length(), removed in
        # experiment2's Transformers 4.57.1. Uncached generation avoids that
        # path without changing installed packages or patching model weights.
        "use_cache": name != 'phi4',
        "num_beams": 1,
        "repetition_penalty": 1.0,
    }
    if name == 'qwen2.5-omni':
        # This pinned checkpoint's generation_config.json contains no token
        # IDs. Transformers 4.57.1 does not recover them from the Thinker config
        # automatically. Use its existing tokenizer/model EOS, not a new stop
        # string or a forced answer, and retain the same generation budget.
        config.update(eos_token_id=151645, pad_token_id=151643)
    if name == 'phi4':
        # The pinned prepare_inputs_for_generation passes its default None
        # through to forward(), which slices with -num_logits_to_keep. New HF
        # generation auto-populates logits_to_keep (a different argument).
        # Explicitly request the final-position logits used for next-token
        # generation and the recorded A/B score.
        config['num_logits_to_keep'] = 1
    return config


def prepare_phi4_compatibility(transformers, spec):
    """Restore one API inherited in the official model's original HF stack.

    Phi4MMForCausalLM passes its non-generative Phi4MMModel into PEFT's causal
    LoRA wrapper during construction. That wrapper captures this method even
    though generation is driven by the outer model. PreTrainedModel stopped
    inheriting GenerationMixin in newer Transformers. Patch only the pinned
    Phi-4 base class, in memory, without editing installed packages/cache files.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.generation import GenerationMixin
    config = transformers.AutoConfig.from_pretrained(
        spec['identity'], revision=spec['revision'], code_revision=spec['revision'],
        trust_remote_code=True, local_files_only=True)
    reference = config.auto_map['AutoModelForCausalLM']
    model_class = get_class_from_dynamic_module(
        reference, spec['identity'], revision=spec['revision'],
        code_revision=spec['revision'], local_files_only=True)
    base = getattr(sys.modules[model_class.__module__], 'Phi4MMModel')
    if not hasattr(base, 'prepare_inputs_for_generation'):
        base.prepare_inputs_for_generation = GenerationMixin.prepare_inputs_for_generation
        print('Applied scoped Phi-4/PEFT compatibility method (no package changes).', flush=True)


def generation_stop(token_ids, limit, eos_token_id=None):
    eos = set(eos_token_id if isinstance(eos_token_id, (tuple, list)) else
              [] if eos_token_id is None else [eos_token_id])
    if token_ids and token_ids[-1] in eos:
        return True, 'eos'
    if len(token_ids) < limit:
        return True, 'other'
    return False, 'length_limit'


class Hosted:
    def __init__(self, name):
        self.name = name
        self.spec = MODELS[name]
        if self.spec["backend"] == "vertex":
            import google.auth
            from google.auth.transport.requests import Request
            self.credentials, inferred_project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            self.project = os.environ.get(
                "GOOGLE_CLOUD_PROJECT", inferred_project
            )
            if not self.project:
                raise RuntimeError("GOOGLE_CLOUD_PROJECT is required.")
            self.refresh_request = Request()
        else:
            self.key = os.environ["OPENAI_API_KEY"]

    def __call__(self, prompt, audio_path, mime, task):
        import requests
        encoded = (
            base64.b64encode(audio_path.read_bytes()).decode()
            if audio_path else None
        )
        config = generation(self.name, task)

        if self.spec["backend"] == "vertex":
            if not self.credentials.valid:
                self.credentials.refresh(self.refresh_request)
            parts = [{"text": prompt}]
            if encoded:
                parts.append({
                    "inlineData": {"mimeType": mime, "data": encoded}
                })
            response = requests.post(
                "https://aiplatform.googleapis.com/v1/projects/"
                f"{self.project}/locations/global/publishers/google/"
                f"models/{self.spec['identity']}:generateContent",
                headers={
                    "Authorization": "Bearer " + self.credentials.token
                },
                json={
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": config,
                },
                timeout=(30, 180),
            )
            body = response.json()
            candidate = (body.get("candidates") or [{}])[0]
            answer = "".join(
                part.get("text", "")
                for part in candidate.get("content", {}).get("parts", [])
                if not part.get("thought")
            )
            version = body.get("modelVersion")
            finished = candidate.get("finishReason") == "STOP"
            for item in body.get("candidates", []):
                for part in item.get("content", {}).get("parts", []):
                    part.pop("thoughtSignature", None)
        else:
            parts = [{"type": "text", "text": prompt}]
            if encoded:
                parts.append({
                    "type": "input_audio",
                    "input_audio": {
                        "data": encoded,
                        "format": "wav" if mime == "audio/wav" else "mp3",
                    },
                })
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": "Bearer " + self.key},
                json={
                    "model": self.spec["identity"],
                    "messages": [{"role": "user", "content": parts}],
                    **config,
                },
                timeout=(30, 180),
            )
            body = response.json()
            choice = (body.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            answer = message.get("content") or ""
            version = body.get("model")
            finished = (
                choice.get("finish_reason") == "stop"
                and not message.get("refusal")
            )

        return {
            "answer": answer,
            "p_a": None,
            "score_note": "Token-score metric unavailable for this adapter.",
            "finished": finished,
            "model_version": version,
            "http_status": response.status_code,
            "raw": body,
        }


class Local:
    def __init__(self, name):
        import torch
        import transformers

        self.name, self.torch = name, torch
        self.spec = MODELS[name]
        if not torch.cuda.is_available():
            raise RuntimeError("Local adapters require CUDA.")
        torch.manual_seed(SEED)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Local adapters require BF16-capable CUDA GPUs.")
        if name == 'qwen3-omni' and torch.cuda.device_count() < 2:
            raise RuntimeError('Qwen3-Omni BF16 pilot requires at least two allocated GPUs; no implicit CPU offload or quantization.')
        if not hasattr(transformers, self.spec['class']):
            raise RuntimeError(f"Installed Transformers lacks {self.spec['class']}; qualify compatibility in experiment2 before this model job.")
        processor_options = {'trust_remote_code': True, 'code_revision': self.spec['revision']} if name == 'phi4' else {}
        self.processor = transformers.AutoProcessor.from_pretrained(
            self.spec['identity'], revision=self.spec['revision'], local_files_only=True, **processor_options)
        cls = getattr(transformers, self.spec['class'])
        options = {'torch_dtype': torch.bfloat16, 'device_map': 'auto', 'local_files_only': True}
        if name == 'phi4':
            options.update(trust_remote_code=True, code_revision=self.spec['revision'], _attn_implementation='eager')
            prepare_phi4_compatibility(transformers, self.spec)
        else:
            options['attn_implementation'] = ({'': 'sdpa', 'text_config': 'sdpa',
                'audio_config': 'eager', 'vision_config': 'eager'} if name == 'gemma' else 'eager')
        print(f'Loading pinned {name} on allocated CUDA GPUs...', flush=True)
        self.model = cls.from_pretrained(self.spec['identity'], revision=self.spec['revision'], **options).eval()
        device_map = getattr(self.model, 'hf_device_map', {})
        if any(str(device) in ('cpu', 'disk') for device in device_map.values()):
            raise RuntimeError('Model does not fit allocated GPU memory; CPU/disk offload is not an implicit benchmark setting.')
        self.device = self.model.get_input_embeddings().weight.device

        ids = [
            self.processor.tokenizer.encode(c, add_special_tokens=False)
            for c in ("A", "B")
        ]
        if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
            raise RuntimeError("A/B must be distinct single tokens.")
        self.answer_ids = [x[0] for x in ids]
        if name == 'qwen2.5-omni':
            config = generation(name, 'interpretation')
            if (self.processor.tokenizer.eos_token_id != config['eos_token_id'] or
                self.processor.tokenizer.pad_token_id != config['pad_token_id']):
                raise RuntimeError('Qwen2.5-Omni tokenizer stop IDs differ from the pinned adapter configuration.')

    def __call__(self, prompt, audio_path, mime, task):
        torch, processor = self.torch, self.processor
        wave = decode_wave(audio_path.read_bytes()) if audio_path else None

        if self.name == "qwen":
            if wave is not None and len(wave) > 480000:
                raise ValueError("Qwen audio exceeds 30s; refusing truncation.")
            content = (
                [{"type": "audio", "audio_url": str(audio_path)},
                 {"type": "text", "text": prompt}]
                if wave is not None else prompt
            )
            text = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True,
            )
            kwargs = {
                "text": text, "return_tensors": "pt",
                "padding": False, "add_special_tokens": False,
            }
            if wave is not None:
                kwargs.update(audio=[wave], sampling_rate=16000)
            batch = dict(processor(**kwargs))

        elif self.name in ('qwen2.5-omni', 'qwen3-omni'):
            content = [{'type': 'text', 'text': prompt}]
            if wave is not None:
                content.insert(0, {'type': 'audio', 'audio': str(audio_path)})
            text = processor.apply_chat_template([{'role': 'user', 'content': content}],
                tokenize=False, add_generation_prompt=True)
            kwargs = {'text': text, 'return_tensors': 'pt', 'padding': False, 'add_special_tokens': False}
            if wave is not None:
                kwargs.update(audio=[wave], sampling_rate=16000)
            batch = dict(processor(**kwargs))

        elif self.name == 'phi4':
            if wave is not None and len(wave) > 40*16000:
                raise ValueError("Phi-4 audio exceeds this adapter's 40s qualification limit.")
            text = '<|user|>' + ('<|audio_1|>' if wave is not None else '') + prompt + '<|end|><|assistant|>'
            kwargs = {'text': text, 'return_tensors': 'pt'}
            if wave is not None:
                kwargs['audios'] = [(wave, 16000)]
            batch = dict(processor(**kwargs))

        elif self.name == "gemma":
            content = [{"type": "text", "text": prompt}]
            if wave is not None:
                content.append({"type": "audio"})
            text = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
            kwargs = {
                "text": text, "return_tensors": "pt",
                "add_special_tokens": False,
            }
            if wave is not None:
                kwargs.update(audio=[wave], sampling_rate=16000)
            batch = dict(processor(**kwargs))

        else:
            # Same Voxtral chat-template pathway as Busra's runner.
            content = [{"type": "text", "text": prompt}]
            if wave is not None:
                # Voxtral reads from path. Use the same decoded waveform
                # explicitly, rather than letting its loader pick preprocessing.
                import soundfile as sf
                import tempfile
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / "clip.wav"
                    sf.write(path, wave, 16000, subtype="FLOAT")
                    content.insert(0, {"type": "audio", "path": str(path)})
                    batch = dict(processor.apply_chat_template(
                        [{"role": "user", "content": content}]
                    ))
            else:
                batch = dict(processor.apply_chat_template(
                    [{"role": "user", "content": content}]
                ))

        if wave is not None:
            features = [
                value for key, value in batch.items()
                if ("input_features" in key or key == "input_audio_embeds") and hasattr(value, "numel")
            ]
            if not features or not all(
                x.numel() and torch.isfinite(x).all() for x in features
            ):
                raise ValueError("Missing/nonfinite audio features.")

        shapes = {
            key: list(value.shape)
            for key, value in batch.items() if hasattr(value, "shape")
        }
        def move(value):
            if hasattr(value, 'to'):
                return value.to(device=self.device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
            if isinstance(value, dict):
                return {key: move(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(move(item) for item in value)
            return value
        batch = {key: move(value) for key, value in batch.items()}
        length = batch["input_ids"].shape[1]
        config = generation(self.name, task)
        with torch.inference_mode():
            output = self.model.generate(
                **batch, **config,
                return_dict_in_generate=True, output_scores=True,
            )
        continuation = output.sequences[:, length:]
        token_ids = continuation[0].tolist()
        answer = processor.tokenizer.decode(
            continuation[0], skip_special_tokens=True
        )
        logits = output.scores[0][0].float()
        answer_logits = logits[self.answer_ids]
        if not torch.isfinite(answer_logits).all():
            raise ValueError("Invalid A/B logits.")
        probabilities = torch.softmax(answer_logits, dim=0)
        mass = torch.exp(
            torch.logsumexp(answer_logits, dim=0)
            - torch.logsumexp(logits, dim=0)
        )
        model_generation = getattr(self.model, 'generation_config', None)
        eos = config.get('eos_token_id', getattr(model_generation, 'eos_token_id', None))
        finished, stop_reason = generation_stop(token_ids, config['max_new_tokens'], eos)
        return {
            "answer": answer,
            "p_a": float(probabilities[0]),
            "answer_token_mass": float(mass),
            "finished": finished,
            "stop_reason": stop_reason,
            "generated_token_ids": token_ids,
            "model_version": self.spec["revision"],
            "input_shapes": shapes,
            "http_status": 200,
            "score_note": (
                "First generated-position A/B-normalized generation scores; "
                "not calibrated probabilities."
            ),
        }


def parse_answer(answer, task, options=None):
    return parse_choice(answer, task, options)[0]


def canonical(letter, order):
    if letter not in ("A", "B"):
        return None
    index = ("A", "B").index(letter)
    if order:
        index = 1 - index
    return ("r1", "r2")[index]


def mean(values):
    return sum(values) / len(values) if values else None


def auc(labels, scores):
    positive = sum(labels)
    negative = len(labels) - positive
    if not positive or not negative:
        return None
    ordered = sorted(zip(scores, labels))
    rank_sum, i = 0.0, 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank_sum += sum(y for _, y in ordered[i:j]) * (i + 1 + j) / 2
        i = j
    return (
        rank_sum - positive * (positive + 1) / 2
    ) / (positive * negative)


def metrics(records, allow_pairs, include_categories=True):
    """Fixed denominators; incomplete coverage is visibly flagged."""
    by_recording = collections.defaultdict(list)
    for record in records:
        by_recording[record["id"]].append(record)
    if any(
        len(group) != 2 or {r["order"] for r in group} != {0, 1}
        for group in by_recording.values()
    ):
        raise ValueError("Every recording must have two order slots.")

    items = []
    for group in by_recording.values():
        group.sort(key=lambda r: r["order"])
        probabilities = [r["p_r1"] for r in group]
        items.append({
            **group[0],
            "orders": group,
            "accuracy": mean([r["correct"] for r in group]),
            "probability": (
                mean(probabilities)
                if all(p is not None for p in probabilities) else None
            ),
        })

    category_scores = {
        category: mean([
            r["accuracy"] for r in items if r["category"] == category
        ])
        for category in sorted({r["category"] for r in items})
    }
    valid_both = [
        r for r in items
        if all(x["prediction"] is not None for x in r["orders"])
    ]
    result = {
        "recordings": len(items),
        "expected_order_trials": len(records),
        "status_counts": dict(collections.Counter(r["status"] for r in records)),
        "complete": all(
            r["status"] not in ("missing", "started") for r in records
        ),
        "micro_recording_accuracy": mean([r["accuracy"] for r in items]),
        "category_accuracy": category_scores,
        "four_category_macro_accuracy": (
            mean(list(category_scores.values()))
            if set(category_scores) == set(CATEGORIES) else None
        ),
        "valid_both_orders": len(valid_both),
        "semantic_order_agreement_valid_only": mean([
            r["orders"][0]["prediction"] == r["orders"][1]["prediction"]
            for r in valid_both
        ]),
        "per_label_recall": {
            label: mean([r["accuracy"] for r in items if r["label"] == label])
            for label in ("r1", "r2")
        },
    }

    if records and records[0]["task"] == "sarcasm":
        scored = [r for r in items if r["probability"] is not None]
        result["score_coverage"] = len(scored)
        result["auroc"] = (
            auc(
                [r["label"] == "r1" for r in scored],
                [r["probability"] for r in scored],
            ) if scored else None
        )

    if allow_pairs:
        groups = collections.defaultdict(list)
        for row in items:
            groups[row["pair"]].append(row)
        pairs = [
            group for group in groups.values()
            if len(group) == 2
            and {r["label"] for r in group} == {"r1", "r2"}
        ]
        outcomes, strict, rankings = [], [], []
        for pair in pairs:
            strict.append(all(
                trial["correct"] for r in pair for trial in r["orders"]
            ))
            for order in (0, 1):
                outcomes.append(sum(
                    r["orders"][order]["correct"] for r in pair
                ))
            scores = {r["label"]: r["probability"] for r in pair}
            if all(v is not None for v in scores.values()):
                rankings.append(
                    1.0 if scores["r1"] > scores["r2"]
                    else 0.5 if scores["r1"] == scores["r2"] else 0.0
                )
        result.update({
            "eligible_pairs": len(pairs),
            "P0": mean([x == 0 for x in outcomes]),
            "P1": mean([x == 1 for x in outcomes]),
            "P2": mean([x == 2 for x in outcomes]),
            "strict_both_orders_pair_accuracy": mean(strict),
            "continuous_pair_ranking": mean(rankings),
            "continuous_pair_score_coverage": len(rankings),
        })
    if include_categories and len(category_scores) > 1:
        result["by_category"] = {
            category: metrics(
                [r for r in records if r["category"] == category],
                allow_pairs=allow_pairs, include_categories=False,
            )
            for category in category_scores
        }
    return result


def make_report(records):
    report = {}
    for task in ("interpretation", "sarcasm"):
        selected = [r for r in records if r["task"] == task]
        for track in sorted({r["track"] for r in selected}):
            track_rows = [r for r in selected if r["track"] == track]
            for view in VIEWS:
                group = [r for r in track_rows if r["view"] == view]
                if group:
                    report[f"{task}/{track}/{view}"] = metrics(
                        group, allow_pairs=(view == "contrast")
                    )
            if task == "sarcasm":
                for cohort in ("primary", "primary_uninspected", "secondary"):
                    group = [
                        r for r in track_rows if cohort in r["cohorts"]
                    ]
                    if group:
                        report[f"sarcasm/{track}/historical/{cohort}"] = metrics(
                            group, allow_pairs=True
                        )

    # Matched reference-audio vs reference-text outcomes, separately by view.
    indexed = {
        (r["view"], r["id"], r["order"], r["track"]): r
        for r in records if r["task"] == "interpretation"
    }
    for view in VIEWS:
        for category in CATEGORIES:
            comparisons = []
            for key, audio in indexed.items():
                if (
                    key[0] != view or key[3] != "audio_reference"
                    or audio["category"] != category
                ):
                    continue
                text = indexed.get((*key[:3], "text_only"))
                if text and audio["prediction"] and text["prediction"]:
                    comparisons.append((text["correct"], audio["correct"]))
            report[f"audio_text_changes/{view}/{category}"] = {
                "valid_comparisons": len(comparisons),
                "corrections": sum(not t and a for t, a in comparisons),
                "regressions": sum(t and not a for t, a in comparisons),
                "unit": "recording × answer-order; invalid/missing excluded here",
            }
    return report


def execute_model(name, cases, args, data_digest):
    try:
        return _execute_model(name, cases, args, data_digest)
    finally:
        close_stream()


def request_identity(case, manifest):
    return {
        'manifest': digest({key: value for key, value in manifest.items() if key != 'software'}),
        'task': case['task'], 'track': case['track'], 'prompt': case['prompt'],
        'source_audio_sha256': case['row']['audio_sha256'] if case['track'] != 'text_only' else None,
    }


def request_owner(request_id, count):
    return int(request_id[:16], 16) % count


def _execute_model(name, cases, args, data_digest):
    import fcntl

    directory = args.out / name
    directory.mkdir(parents=True, exist_ok=True)
    receipt_dir = directory / "receipts"
    receipt_dir.mkdir(exist_ok=True)
    audio_dir = args.out / "prepared-audio"
    audio_source = getattr(args, "audio_source", "cache")
    if audio_source == "cache":
        audio_dir.mkdir(exist_ok=True)

    # Prevent two workers from billing/running the same model simultaneously.
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        manifest = {
            "protocol": PROTOCOL,
            "model": MODELS[name],
            "data_repo": DATA_REPO,
            "data_revision": DATA_REVISION,
            "legacy_revision": BUSRA_REVISION,
            "data_digest": data_digest,
            "tracks": args.tracks,
            "generation": {
                task: generation(name, task)
                for task in ("interpretation", "sarcasm")
            },
            "software": versions(),
            "script_sha256": digest(Path(__file__).read_bytes()),
            "audio_reader_sha256": digest((ROOT / 'hf_audio_stream.py').read_bytes()),
            "answer_parsing": {"policy": ANSWER_PARSING_POLICY,
                "source_sha256": digest((ROOT / 'answer_parsing.py').read_bytes())},
            "training_exposure": "unknown; not certified held out",
            "scope": getattr(args, "scope", "full"),
            "audio_source": audio_source,
            "stream_group_mb": getattr(args, "stream_group_mb", 256),
            "stream_clip_mb": getattr(args, "stream_clip_mb", 32),
            "tasks": getattr(args, "tasks", ["interpretation", "sarcasm"]),
        }
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            old = read(manifest_path)
            # Scoring may run in a lighter environment.
            comparison = {
                k: v for k, v in manifest.items() if k != "software"
            }
            if any(old.get(k) != v for k, v in comparison.items()):
                raise ValueError("Run manifest changed; use a new output directory.")
            if args.mode == "run" and old["software"] != manifest["software"]:
                raise ValueError("Runtime changed; use a new output directory.")
        else:
            if args.mode == "score":
                raise ValueError("No saved run manifest to score.")
            save(manifest_path, manifest)

        adapter = None
        new_calls = 0
        began = time.monotonic()
        runtime_limit = getattr(args, 'max_runtime_seconds', None)
        progress_every = getattr(args, 'progress_every', 0)
        shard_count = getattr(args, 'request_shard_count', 1)
        shard_index = getattr(args, 'request_shard_index', 0)
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError('Invalid request shard')
        expected_requests = None
        if progress_every:
            identities = {digest(request_identity(case, manifest)) for case in cases}
            expected_requests = sum(request_owner(key, shard_count) == shard_index for key in identities)
        completed_requests = set()
        last_progress = 0
        records = []
        observed_versions = set()

        for case in cases:
            row = case["row"]
            has_audio = case["track"] != "text_only"
            identity = request_identity(case, manifest)
            job_id = digest(identity)
            owned = request_owner(job_id, shard_count) == shard_index
            path = receipt_dir / f"{job_id}.json"

            if path.exists():
                receipt = read(path)
                if receipt["request_identity"] != identity:
                    raise ValueError("Cached request identity mismatch.")
                if receipt["status"] == "started" and args.mode == "run":
                    raise RuntimeError(
                        "Uncertain previous call; reconcile receipt before resuming: "
                        + str(path)
                    )
            elif args.mode == "run" and owned and (
                args.max_new_calls is None or new_calls < args.max_new_calls
            ) and (
                runtime_limit is None or time.monotonic() - began < runtime_limit
            ):
                if has_audio:
                    audio_path, mime = (streamed_audio(row, case['task'], args) if audio_source == 'stream'
                                        else prepare_audio(row, case['task'], audio_dir))
                else:
                    audio_path, mime = None, None
                # Check HF audio access before expensive model initialization.
                if adapter is None:
                    adapter = Local(name) if MODELS[name]['backend'] == 'local' else Hosted(name)
                receipt = {
                    "request_identity": identity,
                    "status": "started",
                    "started_at": time.time(),
                    "prepared_audio_sha256": (
                        digest(audio_path.read_bytes()) if audio_path else None
                    ),
                }
                save(path, receipt)  # Durable before inference/transmission.
                try:
                    response = adapter(
                        case["prompt"], audio_path, mime, case["task"]
                    )
                    letter = parse_answer(
                        response.get("answer", ""), case["task"],
                        options_for(row, case['task'], case['order'])
                    )
                    http = response.get("http_status", 200)
                    status = (
                        "api_error" if http != 200 else
                        "ok" if letter and response.get("finished") else
                        "invalid_output"
                    )
                    receipt.update(response, status=status)
                except Exception as exc:
                    # Do not store exception text: it can contain credentials.
                    receipt.update(
                        status="execution_error",
                        error_type=type(exc).__name__,
                    )
                    save(path, receipt)
                    raise
                receipt["completed_at"] = time.time()
                save(path, receipt)
                new_calls += 1
                if receipt.get("http_status") in (400, 401, 403, 404, 429):
                    raise RuntimeError(
                        "Provider/configuration error retained; stopped without retry."
                    )
            else:
                receipt = {"status": "missing"}

            if owned and receipt['status'] not in ('missing', 'started'):
                completed_requests.add(job_id)
            if progress_every and new_calls and new_calls != last_progress and new_calls % progress_every == 0:
                elapsed = time.monotonic() - began
                remaining = expected_requests - len(completed_requests)
                eta = elapsed / new_calls * remaining / 3600
                print(f'Progress {name}: {len(completed_requests)}/{expected_requests} distinct requests saved; '
                      f'{new_calls} new; elapsed {elapsed/3600:.2f} h; estimated remaining {eta:.2f} h', flush=True)
                last_progress = new_calls

            version = receipt.get("model_version")
            if version:
                observed_versions.add(version)
                if len(observed_versions) > 1:
                    raise RuntimeError(
                        "Model version changed within this run; audit before pooling."
                    )

            letter = (
                parse_answer(receipt.get("answer", ""), case["task"],
                             options_for(row, case['task'], case['order']))
                if receipt["status"] == "ok" else None
            )
            prediction = canonical(letter, case["order"])
            p_a = receipt.get("p_a")
            p_r1 = (
                (1 - p_a if case["order"] else p_a)
                if p_a is not None else None
            )
            if p_r1 is not None and not 0 <= p_r1 <= 1:
                raise ValueError("Invalid continuous score.")

            cohorts = []
            if case["task"] == "sarcasm":
                if row["core"]:
                    cohorts.append("primary")
                    if not row["pilot"]:
                        cohorts.append("primary_uninspected")
                elif row["legacy"]["split"] == "secondary":
                    cohorts.append("secondary")

            records.append({
                "id": case["id"],
                "recording_id": row["recording_id"],
                "task": case["task"],
                "track": case["track"],
                "view": row["view"],
                "category": row["category"],
                "pair": case["pair"],
                "item": case["item"],
                "speaker": case["speaker"],
                "order": case["order"],
                "label": case["label"],
                "prediction": prediction,
                "correct": prediction == case["label"],
                "p_r1": p_r1,
                "status": receipt["status"],
                "cohorts": cohorts,
                "job_id": job_id,
            })

        save(directory / "expanded-predictions.json", records)
        save(directory / "scores.json", {
            "protocol": PROTOCOL,
            "model": name,
            "observed_model_versions": sorted(observed_versions),
            "results": make_report(records),
            "notes": [
                "Contrast and Perception are never pooled into a grand score.",
                "Partial runs retain missing trials in denominators.",
                "Pair ranking is not both-correct classification.",
                "Continuous scores are not calibrated probabilities.",
                "No confidence intervals are estimated by this draft scorer.",
                "Historical sarcasm labels are separate from current release labels.",
            ],
        })


def request_count(cases):
    return len({digest({'task': c['task'], 'track': c['track'], 'prompt': c['prompt'],
                        'audio': c['row']['audio_sha256'] if c['track'] != 'text_only' else None}) for c in cases})


def readiness(name, cases, args):
    records = read(args.out / name / 'expanded-predictions.json')
    expected = {(c['task'], c['track'], c['id'], c['order']) for c in cases}
    actual = {(r['task'], r['track'], r['id'], r['order']) for r in records}
    if len(records) != len(expected) or actual != expected:
        raise RuntimeError(f'{name}: expanded trial identity/coverage mismatch')
    bad = [r for r in records if r['status'] != 'ok']
    result = {'status': 'passed' if not bad else 'needs_review', 'expected_trials': len(cases),
              'valid_trials': len(records)-len(bad), 'status_counts': dict(collections.Counter(r['status'] for r in records))}
    save(args.out / name / 'readiness.json', result)
    if args.require_complete and bad:
        raise RuntimeError(f'{name}: {len(bad)} missing/failed/invalid trials; inspect receipts before expanding')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['plan','prepare','probe','run','score','check'], default='plan')
    parser.add_argument('--scope', choices=['pilot','full'], default='full')
    parser.add_argument('--audio-source', choices=['stream','cache'], default='stream', help='Stream pinned HF Parquet ranges; cache is a legacy opt-in')
    parser.add_argument('--stream-group-mb', type=int, default=256, help='Maximum decoded audio row-group RAM, MiB')
    parser.add_argument('--stream-clip-mb', type=int, default=32, help='Maximum encoded/converted recording size, MiB')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--tasks', nargs='+', choices=['interpretation','sarcasm'], default=['interpretation','sarcasm'])
    parser.add_argument('--tracks', nargs='+', choices=TRACKS, default=list(TRACKS))
    parser.add_argument('--pilot-pairs-per-category', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-new-calls', type=int, help='Per-model invocation cap; a prefix cap does not substitute for --scope pilot')
    parser.add_argument('--max-runtime-seconds', type=int, help='Stop starting new requests after this execution budget; saved receipts can be resumed')
    parser.add_argument('--progress-every', type=int, default=0, help='Print progress and approximate ETA after this many new requests; 0 disables')
    parser.add_argument('--request-shard-count', type=int, default=1)
    parser.add_argument('--request-shard-index', type=int, default=0)
    parser.add_argument('--download-models', action='store_true')
    parser.add_argument('--data-root', type=Path, help='External reference root; alternatively set AMBIGUITY_DATA_ROOT')
    parser.add_argument('--offline', action='store_true', help='No HF network access; use for scoring/checking, or an explicit legacy audio cache')
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    names = list(MODELS) if args.models in (None, ['all']) else args.models
    if args.models is None and (args.mode == 'run' or args.download_models):
        parser.error('Choose --models explicitly before inference or checkpoint downloads')
    if any(name not in MODELS for name in names):
        parser.error('Unknown model; valid names: '+', '.join(MODELS))
    if len(set(names)) != len(names) or len(set(args.tasks)) != len(args.tasks) or len(set(args.tracks)) != len(args.tracks):
        parser.error('Duplicate models/tasks/tracks')
    if args.pilot_pairs_per_category < 1 or (args.max_new_calls is not None and args.max_new_calls < 1):
        parser.error('Pilot size and call cap must be positive')
    if args.progress_every < 0 or (args.max_runtime_seconds is not None and args.max_runtime_seconds < 1):
        parser.error('Progress interval must be nonnegative; runtime budget must be positive')
    if args.request_shard_count < 1 or not 0 <= args.request_shard_index < args.request_shard_count:
        parser.error('Invalid request shard count/index')
    if args.offline and args.audio_source == 'stream' and args.mode in ('probe','run'):
        parser.error('HF audio streaming requires network access; omit --offline for probe/run')
    if args.stream_group_mb < 1 or args.stream_clip_mb < 1:
        parser.error('Streaming bounds must be positive')
    if args.offline and (args.mode == 'prepare' or args.download_models):
        parser.error('Preparation/downloads require the data-transfer node, without --offline')
    global OFFLINE, DATA_ROOT
    OFFLINE = args.offline
    if args.data_root is not None:
        DATA_ROOT = args.data_root.expanduser().resolve()
    if args.offline:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    print('Reading frozen release metadata; no model imports...', flush=True)
    all_rows, all_legacy = load_data()
    rows, legacy = pilot_sample(all_rows, all_legacy, args.pilot_pairs_per_category) if args.scope == 'pilot' else (all_rows, all_legacy)
    rows = rows if 'interpretation' in args.tasks else []
    legacy = legacy if 'sarcasm' in args.tasks else []
    cases = make_cases(rows, legacy, args.tracks, args.tasks)
    data_digest = digest({'current': rows, 'legacy': legacy})
    selection = {'protocol': PROTOCOL, 'scope': args.scope, 'audio_source': args.audio_source, 'tasks': args.tasks, 'tracks': args.tracks,
                 'data_revision': DATA_REVISION, 'legacy_revision': BUSRA_REVISION,
                 'data_digest': data_digest, 'recordings': [r['recording_id'] for r in rows],
                 'historical_recordings': [r['legacy']['id'] for r in legacy], 'coverage': coverage(rows, legacy)}
    plan = dict(selection, models=names, release_recordings=len(all_rows),
                selected_interpretation_recordings=len(rows), selected_historical_recordings=len(legacy),
                expanded_trials_per_model=len(cases), unique_requests_per_model=request_count(cases),
                excluded=['all Oruk models'], note='Sampling uses fixed seed/IDs and label coverage only, never model outcomes. Historical task is separate.')
    print(json.dumps(plan, indent=2), flush=True)
    if args.mode == 'plan':
        return
    if args.mode == 'probe':
        seen = set()
        try:
            for row in rows+legacy:
                if row['audio_sha256'] in seen:
                    continue
                payload, _ = streamed_audio(row, 'interpretation', args)
                seen.add(row['audio_sha256'])
                print(f'Stream verified {len(seen)} recordings; no audio written to disk', flush=True)
        finally:
            close_stream()
        print('HF streaming probe passed. No model imports or inference.', flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    selection_path = args.out / 'selection.json'
    if selection_path.exists() and read(selection_path) != selection:
        raise ValueError('Selected inputs/tasks/tracks changed; use a new output directory')
    if args.mode in ('score','check') and not selection_path.exists():
        raise ValueError('No saved selection to score/check')
    save(selection_path, selection)
    if args.mode == 'prepare':
        prepared = set()
        for case in cases:
            if case['track'] == 'text_only':
                continue
            key = (case['row']['audio_sha256'], case['task'])
            if key in prepared:
                continue
            if args.audio_source == 'cache':
                prepare_audio(case['row'], case['task'], args.out / 'prepared-audio')
            prepared.add(key)
            print(f'Indexed {len(prepared)} task/audio inputs for {args.audio_source}', flush=True)
        # Audio readiness must survive interrupted/externally killed model downloads.
        save(args.out / 'prepared.json', {'selection_digest': digest(selection), 'prepared_task_audio_inputs': len(prepared), 'audio_source': args.audio_source})
        print('Selection saved. Streaming mode stores no audio files; model downloads are explicit and separate.', flush=True)
        # Release resident Parquet audio tables before a large checkpoint transfer.
        shard_table.cache_clear()
        import gc
        gc.collect()
        if args.download_models:
            from huggingface_hub import snapshot_download
            for name in names:
                spec = MODELS[name]
                if spec['backend'] == 'local':
                    print(f"Downloading/reusing pinned {name}: {spec['revision']}", flush=True)
                    snapshot_download(spec['identity'], revision=spec['revision'], max_workers=1)
                    save(args.out / 'model-downloads' / (name+'.json'), {'repo': spec['identity'], 'revision': spec['revision'], 'completed': True})
        print('Preparation complete. No inference or paid API requests performed.', flush=True)
        return
    if args.mode == 'check':
        args.mode = 'score'
        args.require_complete = True
    checks = {}
    for name in names:
        print(f'{args.mode}: {name}', flush=True)
        execute_model(name, cases, args, data_digest)
        checks[name] = readiness(name, cases, args)
    save(args.out / ('readiness-'+'-'.join(names)+'.json'), checks)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__':
    main()
