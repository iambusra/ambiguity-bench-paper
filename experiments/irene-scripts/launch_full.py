#!/usr/bin/env python3
"""Submit qualified local full runs from a frozen code/metadata snapshot."""
import argparse
from datetime import datetime, timezone
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from answer_parsing import POLICY as PARSING_POLICY

ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = os.environ.get('HF_HUB_CACHE', str(Path.home()/'.cache/huggingface/hub'))
EXPECTED_TRIALS = 27572
FROZEN_FILES = ['unified_bench.py', 'answer_parsing.py', 'hf_audio_stream.py',
                'check_dependencies.py', 'check_prepared.py', 'check_full_results.py',
                'unified-full-local.sbatch', 'unified-full-score.sbatch',
                'run_full_worker.py', 'merge_full_workers.py']


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.tmp')
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def seconds(value):
    value = value.strip().lower()
    if value in ('infinite', 'unlimited'):
        return None
    has_days = '-' in value
    days, clock = value.split('-', 1) if has_days else ('0', value)
    parts = [int(part) for part in clock.split(':')]
    if len(parts) == 1:
        result = parts[0]*(3600 if has_days else 60)
    elif len(parts) == 2:
        result = parts[0]*(3600 if has_days else 60)+parts[1]*(60 if has_days else 1)
    elif len(parts) == 3:
        result = parts[0]*3600+parts[1]*60+parts[2]
    else:
        raise ValueError('Invalid Slurm time')
    return int(days)*86400+result


def walltime(value):
    days, value = divmod(value, 86400)
    hours, value = divmod(value, 3600)
    minutes, value = divmod(value, 60)
    return (f'{days}-' if days else '')+f'{hours:02}:{minutes:02}:{value:02}'


def command(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def choose_time(requested):
    wanted = seconds(requested)
    if wanted is None or wanted < 3600:
        raise ValueError('Choose a finite walltime of at least one hour')
    partition_args = ['-p', os.environ['SBATCH_PARTITION']] if os.environ.get('SBATCH_PARTITION') else []
    result = command(['sinfo', '-h', *partition_args, '-o', '%l'], capture_output=True)
    limits = [seconds(line) for line in result.stdout.splitlines() if line.strip()]
    if not limits:
        raise ValueError('No partition time limit returned by sinfo')
    chosen = min([wanted]+[limit for limit in limits if limit is not None])
    if chosen < 3600:
        raise ValueError('Partition limit is too short for this launcher')
    print(f'Requesting {walltime(chosen)} per GPU worker; stopping new requests 15 minutes before that limit.', flush=True)
    return chosen


def snapshot():
    destination = Path(tempfile.mkdtemp(prefix='full-v4-', dir=ROOT.parent / 'unified-runs'))
    for name in FROZEN_FILES:
        shutil.copy2(ROOT/name, destination/name)
    for folder in ('release-metadata', 'legacy'):
        shutil.copytree(Path(os.environ.get('AMBIGUITY_DATA_ROOT', str(ROOT)))/folder, destination/folder)
    if (ROOT/'qualified-pilots').is_dir():
        shutil.copytree(ROOT/'qualified-pilots', destination/'qualified-pilots')
    hashes = {str(path.relative_to(destination)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in destination.rglob('*') if path.is_file()}
    return destination, hashes


def verify_snapshot(path, hashes):
    for name, expected in hashes.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen run file changed: '+name)


def verify_qualification(root, name):
    if name not in ('qwen2.5-omni', 'phi4'):
        return
    label = 'Phi-4' if name == 'phi4' else 'Omni'
    path = root/'qualified-pilots'/(name+'.json')
    if not path.is_file():
        raise ValueError(f'Verified {label} pilot evidence is missing; use the qualified full-run bundle.')
    result = read(path)
    if not (result.get('model_key') == name and result.get('expected_trials') == 108
            and result.get('valid_trials') == 108 and result.get('unique_requests') == 100
            and result.get('eos_finished_requests') == 100 and result.get('audio_features_verified') is True):
        raise ValueError(f'{label} pilot evidence is incomplete')
    manifest = result['manifest']
    expected = {'unified_bench.py': manifest['script_sha256'],
                'hf_audio_stream.py': manifest['audio_reader_sha256'],
                'answer_parsing.py': manifest['answer_parsing']['source_sha256']}
    if name == 'phi4':
        # Phi-4 completed the identical inference code; its historical option
        # echoes were accepted in a separately recorded offline policy revision.
        rescoring = result.get('rescoring', {})
        receipts = rescoring.get('source_receipt_sha256', {}).get(name, {})
        if (rescoring.get('parsing_policy') != PARSING_POLICY
                or rescoring.get('source_manifests', {}).get(name) != manifest
                or rescoring.get('metric_source_sha256') != manifest['script_sha256']
                or len(receipts) != 100
                or not all(isinstance(v, str) and len(v) == 64 for v in receipts.values())
                or not isinstance(rescoring.get('parser_sha256'), str)):
            raise ValueError('Phi-4 offline rescoring evidence is incomplete or differs from the pilot')
        expected['answer_parsing.py'] = rescoring['parser_sha256']
    for file, checksum in expected.items():
        if hashlib.sha256((root/file).read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Full-run inference code differs from the passed {label} pilot: '+file)


def active_jobs(control):
    ids = {str(item['id']) for item in control.get('jobs', [])}
    if not ids:
        return set()
    result = command(['squeue', '-h', '-u', getpass.getuser(), '-o', '%A %F'], capture_output=True)
    return ids & set(result.stdout.split())


def verify_resumable(output, names, workers=1):
    for name in names:
        roots = [output]+([output/'workers'/f'{index:03d}' for index in range(workers)] if workers > 1 else [])
        for root in roots:
            for path in (root/name/'receipts').glob('*.json'):
                status = read(path).get('status')
                if status not in ('ok', 'invalid_output'):
                    raise ValueError(f'{name}: receipt {path.name} has status {status}; inspect it before resuming. Original receipt is preserved.')


def worker_complete(output, name, index, workers):
    path = output/'workers'/f'{index:03d}'/name/'worker-readiness.json'
    if not path.exists():
        return False
    result = read(path)
    counts = result.get('status_counts', {})
    return (result.get('collection_complete') is True and result.get('worker_index') == index
            and result.get('worker_count') == workers
            and result.get('saved_unique_requests') == result.get('expected_unique_requests')
            and sum(counts.values()) == result.get('expected_unique_requests')
            and set(counts) <= {'ok', 'invalid_output'})


def collection_complete(output, name):
    collection = output/name/'collection.json'
    if collection.exists() and read(collection).get('collection_complete') is not True:
        return False
    path = output/name/'readiness.json'
    if not path.is_file():
        return False
    result = read(path)
    counts = result.get('status_counts', {})
    return bool(counts) and result.get('expected_trials') == EXPECTED_TRIALS and sum(counts.values()) == EXPECTED_TRIALS and set(counts) <= {'ok', 'invalid_output'}


def launch(args):
    if not os.environ.get('HF_TOKEN'):
        raise ValueError('Export HF_TOKEN before submission')
    output = args.out.resolve()
    names = args.models
    requested_workers = getattr(args, 'workers_per_model', None)
    if requested_workers is not None and requested_workers < 1:
        raise ValueError('Workers per model must be positive')
    workers = requested_workers or 1
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model names')
    if not args.resume:
        for name in names:
            verify_qualification(ROOT, name)
    chosen = choose_time(args.time)
    cache = str(Path(os.environ.get('HF_HUB_CACHE', DEFAULT_CACHE)).expanduser().resolve())
    if not Path(cache).is_dir():
        raise ValueError('Existing HF cache directory is missing: '+cache)
    environment = dict(os.environ, HF_HUB_CACHE=cache)
    marker = output/'full-run.json'
    if marker.exists() and not args.resume:
        raise ValueError('Full run already exists; use --resume after its jobs finish')
    if args.resume and not marker.is_file():
        raise ValueError('No frozen full run to resume')
    if not args.resume and output.exists() and any(output.iterdir()):
        raise ValueError('Output already contains files, possibly from the manual launcher. Inspect those jobs; do not resubmit into this directory.')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if marker.exists():
            control = read(marker)
            if control['output'] != str(output):
                raise ValueError('Saved full-run path changed')
            active = active_jobs(control)
            if active:
                raise ValueError('Campaign jobs are still queued/running: '+', '.join(sorted(active)))
            if not set(names) <= set(control['models']):
                raise ValueError('Resume only the models selected for this frozen run')
            workers = control.get('workers_per_model', 1)
            if requested_workers is not None and requested_workers != workers:
                raise ValueError('Worker count is frozen for this campaign; do not change it on resume')
            frozen = Path(control['frozen_directory'])
            verify_snapshot(frozen, control['source_sha256'])
            cache = control['hf_hub_cache']
            environment['HF_HUB_CACHE'] = cache
            verify_resumable(output, names, workers)
            names = [name for name in names if not collection_complete(output, name)]
            if not names:
                print('Selected models already collected all responses. No GPU jobs submitted.', flush=True)
                return
        else:
            (ROOT.parent/'unified-runs').mkdir(exist_ok=True)
            frozen, hashes = snapshot()
            control = {'output': str(output), 'models': names, 'frozen_directory': str(frozen),
                       'source_sha256': hashes, 'hf_hub_cache': cache, 'jobs': [],
                       'workers_per_model': workers,
                       'partition_policy': 'sha256-request-first64-modulo-v1'}
            save(marker, control)
        command([sys.executable, '-u', str(frozen/'check_dependencies.py'), '--models', *names], env=environment)
        with (output/'prepare.log').open('a') as log:
            command([sys.executable, '-u', str(frozen/'unified_bench.py'), '--mode', 'prepare', '--scope', 'full',
                     '--audio-source', 'stream', '--models', *names, '--out', str(output)],
                    env=environment, stdout=log, stderr=subprocess.STDOUT)
        command([sys.executable, '-u', str(frozen/'check_prepared.py'), '--scope', 'full',
                 '--models', *names, '--out', str(output)], env=environment)
        logs = output/'logs'; logs.mkdir(exist_ok=True)
        specs = []
        for name in names:
            array = []
            suffix = '_%j'
            if workers > 1:
                indices = [index for index in range(workers) if not args.resume or not worker_complete(output, name, index, workers)]
                if not indices:
                    continue
                array = ['--array='+','.join(map(str, indices))+'%'+str(workers)]
                suffix = '_%A_%a'
            spec = ['--export=ALL', '--job-name=ab-full-'+name, '--time='+walltime(chosen), '--gres=gpu:1', *array,
                    '--output='+str(logs/(name+suffix+'.log')), '--error='+str(logs/(name+suffix+'.err')),
                    str(frozen/'unified-full-local.sbatch'), str(frozen), name, str(output), str(chosen-900), cache, str(workers)]
            specs.append((name, spec))
        score_base = ['--export=ALL', '--job-name=ab-full-check', '--time=01:00:00',
                      '--output='+str(logs/'check_%j.log'), '--error='+str(logs/'check_%j.err'),
                      str(frozen/'unified-full-score.sbatch'), str(frozen), str(output), *control['models']]
        for spec in [value for _, value in specs]+[score_base]:
            command(['sbatch', '--test-only', *spec], env=environment)
        model_jobs = []
        for name, spec in specs:
            result = command(['sbatch', '--parsable', *spec], env=environment, capture_output=True)
            job = result.stdout.strip().split(';')[0]
            if not job.isdigit():
                raise RuntimeError('Unrecognized sbatch response; inspect squeue before resubmitting')
            model_jobs.append(job)
            control['jobs'].append({'id': job, 'model': name, 'kind': 'inference',
                                    'workers_per_model': workers,
                                    'submitted_utc': datetime.now(timezone.utc).isoformat()})
            save(marker, control)
            print(f'{name} full job: {job}', flush=True)
        score = (['--dependency=afterany:'+':'.join(model_jobs)] if model_jobs else [])+score_base
        result = command(['sbatch', '--parsable', *score], env=environment, capture_output=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError('Unrecognized check-job response; model job IDs are saved in full-run.json')
        control['jobs'].append({'id': job, 'kind': 'check', 'submitted_utc': datetime.now(timezone.utc).isoformat()})
        save(marker, control)
        print(f'Full-results check: {job}\nOutputs: {output}\nFrozen source: {frozen}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--out', type=Path, default=Path(os.environ.get('BENCH_FULL_OUT', '../unified-results/stream-full-v4')))
    parser.add_argument('--time', default=os.environ.get('BENCH_FULL_TIME', '12:00:00'))
    parser.add_argument('--workers-per-model', type=int, help='Independent one-GPU workers per model; default 1 for a new run, original count for resume')
    parser.add_argument('models', nargs='+', choices=['qwen', 'voxtral', 'qwen2.5-omni', 'phi4'])
    args = parser.parse_args()
    try:
        launch(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f'Full submission stopped: {error}', file=sys.stderr)
        print('Preparation details, if needed: '+str(args.out.resolve()/'prepare.log'), file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
