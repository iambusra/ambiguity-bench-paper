#!/usr/bin/env python3
"""Assemble the canonical runner, frozen metadata and experiment2 helpers."""
import argparse
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent


def stage(destination, update_code=False, data_root=None):
    destination = destination.resolve()
    if destination == ROOT or ROOT in destination.parents and destination.parts[len(ROOT.parts)] in ['outputs', 'work', 'scripts']:
        raise RuntimeError('Choose a separate execution directory, not an archive/source directory.')
    files = {}
    external = data_root or (Path(os.environ['AMBIGUITY_DATA_ROOT']) if os.environ.get('AMBIGUITY_DATA_ROOT') else None)
    if external is None:
        raise FileNotFoundError('Supply --data-root or AMBIGUITY_DATA_ROOT; historical reference data is external.')
    for name in ['inputs.json','gold.json','pilot.json','core.json']:
        files[Path('data')/name] = Path(external)/'legacy'/name
    provenance = Path(external)/'legacy/provenance.json'
    if provenance.is_file():
        files[Path('data/provenance.json')] = provenance
    for name in ['experiment.py', 'local-v2.sbatch', 'oruk-core.sbatch', 'score-core.sbatch', 'submit-core.sh',
                 'submit-pilot.sh', 'oruk-pilot.sbatch', 'score-pilot.sbatch', 'check-pilot.py']:
        files[Path(name)] = ROOT / 'outputs/core-update' / name
    for name in ['check_experiment2.py', 'setup-experiment2.sh']:
        files[Path(name)] = ROOT / 'scripts' / name
    files[Path('CLUSTER-RUN.md')] = ROOT / 'SARCASM-CLUSTER-RUN.md'
    # Check every conflict before copying anything. Existing audio, ledgers,
    # checkpoint locks and results are never copied over or removed.
    for relative, source in files.items():
        target = destination / relative
        if target.exists() and target.read_bytes() != source.read_bytes():
            if relative.parts[0] == 'data' or not update_code:
                raise RuntimeError(f'Existing file differs: {target}; metadata is never overwritten. Use --update-code only for intentional runner/script updates.')
    for relative, source in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_bytes() != source.read_bytes():
            shutil.copy2(source, target)
    print('Cluster execution directory:', destination)
    print('Next: bash setup-experiment2.sh --install-missing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--update-code', action='store_true')
    parser.add_argument('--data-root', type=Path)
    args = parser.parse_args()
    stage(args.destination, args.update_code, args.data_root)


if __name__ == '__main__':
    main()
