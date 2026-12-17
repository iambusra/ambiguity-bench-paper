#!/usr/bin/env python3
"""Stage a unified execution folder with pinned metadata and qualified source."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'irene-scripts'


def load_runner(path):
    spec = importlib.util.spec_from_file_location('staged_unified', path/'unified_bench.py')
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def stage(destination, metadata_dir=None, update=False, fetch_metadata=False, data_root=None):
    destination = destination.resolve()
    if destination == SOURCE.resolve():
        raise ValueError('Choose an execution directory, not the source directory')
    files = {}
    for pattern in ['*.py', '*.sbatch', '*.sh']:
        for path in SOURCE.glob(pattern):
            files[Path(path.name)] = path
    for source in SOURCE.glob('*.md'):
        files[Path(source.name)] = source
    for source in (SOURCE/'checkpoint-catalogs').glob('*.json'):
        files[Path('checkpoint-catalogs')/source.name] = source
    for source in (SOURCE/'qualified-pilots').glob('*.json'):
        files[Path('qualified-pilots')/source.name] = source
    files[Path('CLUSTER-RUN.md')] = ROOT/'CLUSTER-RUN.md'
    external = data_root or (Path(os.environ['AMBIGUITY_DATA_ROOT']) if os.environ.get('AMBIGUITY_DATA_ROOT') else None)
    if external is None:
        raise FileNotFoundError('Supply --data-root or AMBIGUITY_DATA_ROOT; dataset references are not bundled.')
    external = Path(external).expanduser().resolve()
    for name in ['inputs.json', 'gold.json', 'pilot.json', 'core.json']:
        files[Path('legacy')/name] = external/'legacy'/name
    if metadata_dir is None:
        metadata_dir = external/'release-metadata'
    if metadata_dir.is_dir():
        for view in ['contrast','perception']:
            files[Path('release-metadata')/view/'metadata.jsonl'] = metadata_dir/view/'metadata.jsonl'
    elif fetch_metadata:
        # Only this explicit option fetches pinned metadata; no audio/weights.
        runner = load_runner(SOURCE)
        for view in ('contrast', 'perception'):
            files[Path('release-metadata')/view/'metadata.jsonl'] = runner.hf_file(
                f'metadata/data/{view}/metadata.jsonl', allow_download=True)
    else:
        raise FileNotFoundError('Missing release-metadata directory under --data-root: ' + str(metadata_dir))
    has_metadata = all(Path('release-metadata')/view/'metadata.jsonl' in files
                       for view in ('contrast', 'perception'))
    for relative, source in files.items():
        if not source.is_file():
            raise ValueError(f'Missing staging source: {source}')
        target = destination/relative
        if target.exists() and target.read_bytes() != source.read_bytes() and not update:
            raise ValueError(f'Existing file differs: {target}; use --update for a deliberate source update')
    destination.mkdir(parents=True, exist_ok=True)
    for relative, source in files.items():
        target = destination/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    module = load_runner(destination)
    # This reads pinned JSON only. No model/library imports or inference.
    if has_metadata:
        rows, legacy=module.load_data()
        rows, legacy=module.pilot_sample(rows,legacy)
        cases=module.make_cases(rows,legacy,module.TRACKS)
        plan={'protocol':module.PROTOCOL,'audio_source':'stream',
              'coverage':module.coverage(rows,legacy),'interpretation_recordings':len(rows),
              'historical_recordings':len(legacy),'expanded_trials_per_model':len(cases),
              'unique_requests_per_model':module.request_count(cases),
              'data_revision':module.DATA_REVISION}
        module.save(destination/'PILOT-PLAN.json',plan)
    module.save(destination/'model-roster.json',module.MODELS)
    print('Staged unified runner:',destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--metadata-dir',type=Path)
    parser.add_argument('--data-root',type=Path, help='External directory containing release-metadata/ and legacy/; or AMBIGUITY_DATA_ROOT')
    parser.add_argument('--fetch-metadata',action='store_true',
                        help='Fetch only the two pinned private metadata JSONL files if not bundled; never audio or weights')
    parser.add_argument('--update',action='store_true')
    args=parser.parse_args()
    stage(args.destination,args.metadata_dir,args.update,args.fetch_metadata,args.data_root)
