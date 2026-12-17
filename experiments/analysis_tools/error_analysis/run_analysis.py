"""Reproduce the November error analyses using local saved exports only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BEHAVIOR = [
    'data/build_harmonized.py', 'behavior/analyze_behavior.py', 'compute_f1.py',
]
ACOUSTIC_CORE = ['patterns-existing/cross-model/rising_statements.py']
EXPLORATORY = [
    'analyze_cues.py', 'patterns-existing/question/analyze.py',
    'patterns-existing/question/matched_patterns.py',
    'patterns-existing/cross-model/analyze.py',
    'patterns-existing/cross-model/conditional.py',
    'patterns-existing/attachment-focus/focus_targets.py',
    'patterns-existing/attachment-focus/focus_target_summary.py',
    'patterns-existing/sarcasm/analyze_sarcasm_patterns.py',
    'patterns-existing/sarcasm/analyze_same_meaning_pairs.py',
]


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=HERE.parents[1])
    parser.add_argument('--data-root', type=Path, help='External reference root; or AMBIGUITY_DATA_ROOT')
    parser.add_argument('--archive-root', type=Path,
                        help='Saved export archives; defaults to REPOSITORY/analysis-input')
    parser.add_argument('--workspace', type=Path, required=True,
                        help='New, empty directory for generated data and outputs')
    parser.add_argument('--scope', choices=['behavior', 'blog', 'exploratory'], default='blog')
    parser.add_argument('--partition', choices=['historical', 'perceived'],
                        help='Default: perceived for behavior; historical for acoustic scopes')
    parser.add_argument('--acoustic-features', type=Path,
                        help='Existing cache required for blog/exploratory; no audio is downloaded')
    parser.add_argument('--word-profiles', type=Path,
                        help='Existing word_profiles.json cache, required for exploratory scope')
    args = parser.parse_args()
    repository, workspace = args.repository.resolve(), args.workspace.resolve()
    archives = (args.archive_root or repository / 'analysis-input').resolve()
    partition = args.partition or ('perceived' if args.scope == 'behavior' else 'historical')
    acoustic_scope = args.scope != 'behavior'
    acoustic = args.acoustic_features.resolve() if args.acoustic_features else None
    if acoustic_scope and partition != 'historical':
        parser.error('The blog and exploratory acoustic analyses require --partition historical.')
    if acoustic_scope and (acoustic is None or not acoustic.is_file()):
        parser.error('The supplied acoustic feature cache does not exist.')
    if acoustic is not None and not acoustic.is_file():
        parser.error('The supplied acoustic feature cache does not exist.')
    if args.scope == 'exploratory' and (not args.word_profiles or not args.word_profiles.is_file()):
        parser.error('Exploratory scope requires an existing --word-profiles cache.')
    if workspace.exists() and (not workspace.is_dir() or any(workspace.iterdir())):
        parser.error('Choose a new or empty workspace; existing analysis files are never overwritten.')
    if not (repository / 'results/unified').is_dir():
        parser.error('--repository must point to the experiment checkout with its saved scores.')
    if not archives.is_dir():
        parser.error('--archive-root must contain the saved local export archives.')
    partition_helper = repository / 'irene-scripts/evaluation_partition.py'
    if not partition_helper.is_file():
        parser.error('--repository must include irene-scripts/evaluation_partition.py.')

    workspace.mkdir(parents=True, exist_ok=True)
    modules = BEHAVIOR + (ACOUSTIC_CORE if acoustic_scope else [])
    modules += EXPLORATORY if args.scope == 'exploratory' else []
    for relative in modules:
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HERE / relative, target)
    (workspace / 'reports').mkdir()

    environment = dict(os.environ)
    # Resampling is deterministic; avoid excessive BLAS threads on CPU workers.
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        environment[name] = '1'

    def run(relative, *arguments, source_root=workspace):
        print('Running ' + relative, flush=True)
        subprocess.run([sys.executable, str(source_root / relative), *map(str, arguments)],
                       cwd=workspace, env=environment, check=True)

    external_args = ['--data-root', args.data_root.resolve()] if args.data_root else []
    run('data/build_harmonized.py', '--repository', repository, '--archive-root', archives,
        '--partition', partition, *external_args)
    if acoustic_scope:
        acoustic_dir = workspace / 'acoustic-discovery'
        acoustic_dir.mkdir()
        metadata = {row['recording_id']: row for row in
                    map(json.loads, (workspace / 'data/metadata.jsonl').read_text().splitlines())}
        features = {}
        for line in acoustic.read_text().splitlines():
            row = json.loads(line)
            key = row['recording_id']
            if key in features:
                raise ValueError('Duplicate recording ID in the acoustic cache: ' + key)
            features[key] = row
        if features.keys() != metadata.keys():
            raise ValueError('Acoustic feature IDs do not match the frozen benchmark metadata.')
        for key, row in metadata.items():
            if features[key]['audio_sha256'] != row['audio_sha256']:
                raise ValueError('Acoustic cache audio hash mismatch: ' + key)
        shutil.copy2(acoustic, acoustic_dir / 'acoustic_features.jsonl')
        if args.word_profiles:
            profiles = json.loads(args.word_profiles.read_text())
            if not set(profiles).issubset(metadata):
                raise ValueError('Word profiles contain IDs outside the frozen benchmark.')
            shutil.copy2(args.word_profiles, acoustic_dir / 'word_profiles.json')
        del features

    run('prepare_support.py', '--workspace', workspace, '--partition', partition, source_root=HERE)
    run('behavior/analyze_behavior.py')
    run('compute_f1.py')
    if acoustic_scope:
        run('patterns-existing/cross-model/rising_statements.py')
    if args.scope == 'exploratory':
        for relative in EXPLORATORY:
            if relative != 'analyze_cues.py':
                (workspace / relative).parent.mkdir(parents=True, exist_ok=True)
            run(relative)

    manifest = {
        'scope': args.scope, 'partition': partition, 'python': sys.version,
        'arguments': {'repository': str(repository), 'archive_root': str(archives),
                      'workspace': str(workspace), 'scope': args.scope, 'partition': partition,
                      'data_root': str(args.data_root.resolve()) if args.data_root else os.environ.get('AMBIGUITY_DATA_ROOT'),
                      'acoustic_features': str(acoustic) if acoustic else None,
                      'word_profiles': str(args.word_profiles.resolve()) if args.word_profiles else None},
        'modules': {name: digest(HERE / name) for name in [*modules, 'prepare_support.py', 'run_analysis.py']},
        'partition_helper_sha256': digest(partition_helper),
        'analysis_partition_manifest_sha256': digest(workspace / 'data/analysis-partition.json'),
        'source_provenance': json.loads((HERE / 'source-provenance.json').read_text()),
        'acoustic_features_sha256': digest(acoustic) if acoustic_scope else None,
        'word_profiles_sha256': digest(args.word_profiles) if acoustic_scope and args.word_profiles else None,
        'network_or_model_calls': False,
    }
    (workspace / 'run-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Completed offline analysis in ' + str(workspace), flush=True)


if __name__ == '__main__':
    main()
