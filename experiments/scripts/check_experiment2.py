#!/usr/bin/env python3
"""Check experiment2; optionally add missing packages without replacing installed ones."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

# Defaults for absent packages only. Existing packages are tested, never replaced.
MISSING_DEFAULTS = {
    'transformers': 'transformers==4.57.1',
    'accelerate': 'accelerate==1.10.1',
    'huggingface-hub': 'huggingface-hub==0.35.1',
    'numpy': 'numpy==1.26.4',
    'scipy': 'scipy==1.14.1',
    'soundfile': 'soundfile==0.13.1',
    'librosa': 'librosa==0.11.0',
    'requests': 'requests==2.32.5',
    'mistral-common': 'mistral-common[audio]==1.8.6',
}


def normalize(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def installed_versions():
    versions = {}
    for distribution in md.distributions():
        metadata = distribution.metadata  # Read each METADATA file once.
        if metadata['Name']:
            versions[normalize(metadata['Name'])] = metadata['Version']
    return versions


def required_versions():
    """Look up only this experiment's dependencies; do not import their modules."""
    versions = {}
    def add(name):
        try:
            versions[normalize(name)] = md.version(name)
        except md.PackageNotFoundError:
            pass
    for name in [*MISSING_DEFAULTS, 'torch']:
        add(name)
    if 'mistral-common' in versions:
        from pip._vendor.packaging.requirements import Requirement
        for text in md.requires('mistral-common') or []:
            req = Requirement(text)
            if req.marker is None or req.marker.evaluate({'extra': 'audio'}):
                add(req.name)
    return versions


def install_targets(installed):
    if 'torch' not in installed:
        raise RuntimeError('experiment2 has no Torch installation. No Torch/CUDA replacement will be attempted.')
    requested = [spec for name, spec in MISSING_DEFAULTS.items() if name not in installed]
    # pip check does not check optional extras. Include missing audio-extra dependencies.
    if 'mistral-common' in installed:
        from pip._vendor.packaging.requirements import Requirement
        for text in md.requires('mistral-common') or []:
            req = Requirement(text)
            if req.marker is not None and not req.marker.evaluate({'extra': 'audio'}):
                continue
            name = normalize(req.name)
            if name in installed:
                if req.specifier and not req.specifier.contains(installed[name], prereleases=True):
                    raise RuntimeError(f'Existing {name}=={installed[name]} conflicts with mistral-common audio dependency {req}; no installed packages changed.')
            else:
                req.marker = None
                requested.append(str(req))
    return sorted(set(requested))


def install_missing(installed, requested, snapshot_dir):
    if not requested:
        return
    with tempfile.TemporaryDirectory() as temp:
        constraints = Path(temp) / 'installed.txt'
        constraints.write_text(''.join(f'{name}=={version}\n' for name, version in sorted(installed.items())))
        report = snapshot_dir / 'pip-plan.json'
        base = [sys.executable, '-m', 'pip', 'install', '--constraint', str(constraints)]
        # A resolver conflict stops here, before any environment mutation.
        subprocess.run(base + ['--dry-run', '--report', str(report)] + requested, check=True)
        plan = json.loads(report.read_text())
        replacements = [item['metadata']['name'] for item in plan.get('install', [])
                        if normalize(item['metadata']['name']) in installed]
        if replacements:
            raise RuntimeError('Resolver would replace installed packages: ' + ', '.join(replacements))
        subprocess.run(base + requested, check=True)
    after = installed_versions()
    changed = [name for name, version in installed.items() if after.get(name) != version]
    if changed:
        raise RuntimeError('Installed package versions changed unexpectedly: ' + ', '.join(changed))
    return after


def verify_runtime(require_gpu=False):
    # Only requested in a GPU job or with an explicit --runtime-check flag.
    # Model/processor classes are imported by experiment.py when actually running.
    print('GPU/runtime check: importing Torch...', flush=True)
    import torch
    print('GPU/runtime check: importing NumPy, SciPy and SoundFile...', flush=True)
    import numpy as np
    import scipy.signal
    import soundfile as sf
    # Exercise the NumPy bridge (particularly important with older Torch builds),
    # decoding and resampling without downloading checkpoints or using private audio.
    wave = np.zeros(1600, dtype=np.float32)
    assert torch.from_numpy(wave).numpy().shape == wave.shape
    assert len(scipy.signal.resample_poly(wave, 1, 2)) == 800
    import io
    buffer = io.BytesIO()
    sf.write(buffer, wave, 16000, format='WAV', subtype='PCM_16')
    buffer.seek(0)
    restored, rate = sf.read(buffer)
    assert rate == 16000 and len(restored) == len(wave)
    cuda = torch.cuda.is_available()
    if require_gpu and (not cuda or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('This job requires an available CUDA GPU with BF16 support.')
    return {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
            'cuda_available': cuda, 'gpu': torch.cuda.get_device_name(0) if cuda else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-missing', action='store_true')
    parser.add_argument('--gpu', action='store_true', help='Check Torch/CUDA/BF16 inside the allocated GPU job')
    parser.add_argument('--runtime-check', action='store_true', help='Explicitly run Torch/audio imports; default setup checks metadata only')
    parser.add_argument('--snapshot-dir', type=Path, default=Path('logs/environment'))
    args = parser.parse_args()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'experiment2':
        raise RuntimeError('Activate experiment2 first. This helper will not create or modify another environment.')
    if sys.version_info < (3, 10):
        raise RuntimeError('Python 3.10+ is required; use the existing compatible experiment2 Python.')
    print('Checking experiment2 dependency metadata only (no Torch or model imports)...', flush=True)
    before = required_versions()
    requested = install_targets(before)
    print('Required package versions: ' + ', '.join(f'{name}={version}' for name, version in sorted(before.items())), flush=True)
    if requested and not args.install_missing:
        raise RuntimeError('Missing dependencies: ' + ', '.join(requested) + '. Rerun setup-experiment2.sh --install-missing on a node with package-download access.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.snapshot_dir / stamp
    output.mkdir(parents=True)
    if requested:
        print('Missing: ' + ', '.join(requested), flush=True)
        print('Reading installed versions once to protect existing packages before installation...', flush=True)
        before = installed_versions()
    (output / 'before.json').write_text(json.dumps({'python': platform.python_version(), 'prefix': sys.prefix, 'inventory': 'full' if requested else 'required_only', 'packages': before}, indent=2) + '\n')
    if requested:
        after = install_missing(before, requested, output)
        print('Checking dependency consistency after installation...', flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    else:
        after = before
        print('All required dependencies are already installed; nothing to install.', flush=True)
    (output / 'after.json').write_text(json.dumps({'packages': after}, indent=2) + '\n')
    if args.gpu or args.runtime_check:
        runtime = verify_runtime(args.gpu)
        (output / 'runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')
        print('experiment2 passed GPU/runtime checks.', flush=True)
    print('experiment2 dependency check passed. Existing package versions were preserved.', flush=True)
    print('Environment snapshot:', output, flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        # Do not rescan the environment or perform filesystem cleanup on Ctrl-C.
        print('Environment check cancelled; no further scans will run.', file=sys.stderr, flush=True)
        sys.exit(130)
    except (RuntimeError, ImportError, subprocess.CalledProcessError) as error:
        print(f'Environment check stopped: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
