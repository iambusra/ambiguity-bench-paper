#!/usr/bin/env python3
"""Inspect selected dependencies without importing Torch/model classes."""
import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from unified_bench import MODELS


def normalized(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def requirements(names):
    needed = {'huggingface-hub': 'huggingface-hub', 'fsspec': 'fsspec', 'pyarrow': 'pyarrow>=14',
              'numpy': 'numpy', 'scipy': 'scipy', 'soundfile': 'soundfile', 'requests': 'requests'}
    if any(MODELS[n]['backend'] == 'local' for n in names):
        needed.update(torch='torch', transformers='transformers', accelerate='accelerate', librosa='librosa')
    if 'phi4' in names:
        needed.update({'pillow': 'pillow', 'torchvision': 'torchvision', 'peft': 'peft==0.13.2',
                       'backoff': 'backoff==2.2.1'})
    if any(MODELS[n]['backend'] == 'vertex' for n in names):
        needed['google-auth'] = 'google-auth'
    return needed


def inspect(needed):
    versions, missing = {}, []
    for name, spec in needed.items():
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            missing.append(spec)
    return versions, missing


def install(missing):
    protected = {'torch', 'transformers'}
    if any(normalized(spec.split('=')[0].split('>')[0]) in protected for spec in missing):
        raise RuntimeError('Torch or Transformers is absent. Qualify a compatible version in experiment2 explicitly; no automatic stack replacement.')
    print('Reading installed versions to protect the existing environment before additions...', flush=True)
    frozen = {}
    for distribution in md.distributions():
        meta = distribution.metadata
        if meta['Name']:
            frozen[normalized(meta['Name'])] = meta['Version']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report_dir = Path('logs/dependency-additions') / stamp
    report_dir.mkdir(parents=True)
    (report_dir / 'before.json').write_text(json.dumps(frozen, indent=2)+'\n')
    with tempfile.TemporaryDirectory() as temp:
        constraints = Path(temp) / 'existing.txt'
        constraints.write_text(''.join(f'{k}=={v}\n' for k, v in sorted(frozen.items())))
        report = report_dir / 'plan.json'
        command = [sys.executable, '-m', 'pip', 'install', '--constraint', str(constraints)]
        subprocess.run(command+['--dry-run', '--report', str(report)]+missing, check=True)
        proposed = json.loads(report.read_text())
        if any(normalized(item['metadata']['name']) in frozen for item in proposed.get('install', [])):
            raise RuntimeError('Resolver proposed replacing an installed package; stopped before installation')
        subprocess.run(command+missing, check=True)
    print('Added missing packages; existing distribution versions were constrained.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', required=True, choices=list(MODELS))
    parser.add_argument('--install-missing', action='store_true')
    args = parser.parse_args()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'experiment2':
        parser.error('Activate the existing experiment2 environment first')
    print('Inspecting dependency metadata only; no Torch or model imports.', flush=True)
    versions, missing = inspect(requirements(args.models))
    print(json.dumps({'installed': versions, 'missing': missing}, indent=2), flush=True)
    if missing:
        if not args.install_missing:
            raise RuntimeError('Missing packages listed above; rerun with --install-missing on scdt')
        install(missing)
    print('Dependency presence check passed. Model/API/GPU compatibility is checked by the pilot jobs.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Cancelled; no cleanup metadata scan.', file=sys.stderr)
        sys.exit(130)
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
