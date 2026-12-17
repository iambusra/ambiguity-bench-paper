#!/usr/bin/env python3
"""Freeze and submit the CPU-only Realtime compatibility check and fixed pilot."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import realtime_pilot as pilot

ROOT = Path(__file__).resolve().parent
FILES = ['unified_bench.py', 'answer_parsing.py', 'hf_audio_stream.py',
         'realtime_adapter.py', 'realtime_pilot.py', 'submit_realtime_pilot.py',
         'realtime-pilot.sbatch']


def command(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def job_id(result):
    value = result.stdout.strip().split(';')[0]
    if not value.isdigit():
        raise ValueError('Uncertain submission result; inspect the control record before retrying')
    return value


def submit(output):
    output = Path(output).resolve()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'experiment2':
        raise ValueError('Activate experiment2 first')
    for name in ('HF_TOKEN', 'OPENAI_API_KEY'):
        if not os.environ.get(name):
            raise ValueError('Export '+name+' in this shell; keep its value out of chat and files')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output already exists; no repeat paid submission allowed')
    pilot.dependencies()  # Selected metadata only; before creating any run files.
    selection, cases = pilot.selected()
    for name in FILES:
        if not (ROOT/name).is_file():
            raise ValueError('Missing source: '+name)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = output/'realtime-pilot-submission.json'
        if marker.exists():
            raise ValueError('Submission already recorded; inspect it before another attempt')
        snapshots = ROOT.parent/'unified-runs'
        snapshots.mkdir(exist_ok=True)
        frozen = Path(tempfile.mkdtemp(prefix='realtime21-pilot-v2-', dir=snapshots))
        for name in FILES:
            shutil.copy2(ROOT/name, frozen/name)
        for folder in ('release-metadata', 'legacy'):
            shutil.copytree(Path(os.environ.get('AMBIGUITY_DATA_ROOT', str(ROOT)))/folder, frozen/folder)
        hashes = {str(p.relative_to(frozen)):pilot.b.digest(p.read_bytes())
                  for p in frozen.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        env = dict(os.environ, BENCH_REALTIME_OUT=str(output), PYTHONDONTWRITEBYTECODE='1')
        with (output/'prepare.log').open('w') as log:
            command([sys.executable, '-u', str(frozen/'realtime_pilot.py'), 'prepare', '--out', str(output)],
                    env=env, stdout=log, stderr=subprocess.STDOUT)
        if pilot.b.read(output/'selection.json') != selection:
            raise ValueError('Prepared selection mismatch')
        logs = output/'logs'; logs.mkdir()
        def spec(mode):
            return ['--export=ALL', '--job-name=ab-realtime-'+mode,
                    '--output='+str(logs/(mode+'_%j.log')),
                    '--error='+str(logs/(mode+'_%j.err')),
                    str(frozen/'realtime-pilot.sbatch'), mode]
        for mode in ('run', 'check'):
            command(['sbatch', '--test-only', *spec(mode)], cwd=frozen, env=env)
        record = {'model':pilot.MODEL, 'scope':'pilot', 'expanded_trials':len(cases),
            'unique_requests':pilot.b.request_count(cases), 'max_provider_responses':100,
            'smoke_requests':2, 'smoke_included_in_pilot':True, 'tracks':pilot.TRACKS,
            'tasks':pilot.TASKS, 'coverage':selection['coverage'],
            'generation':pilot.adapter.generation_config(), 'output':str(output),
            'frozen_directory':str(frozen), 'source_sha256':hashes, 'jobs':[],
            'paid_calls_begin_in':'scheduled CPU job; no full campaign submitted'}
        pilot.b.save(marker, record)
        first = command(['sbatch', '--parsable', *spec('run')], cwd=frozen, env=env, capture_output=True)
        record['jobs'].append({'id':job_id(first), 'kind':'compatibility-and-pilot'})
        pilot.b.save(marker, record)
        print('Realtime compatibility + pilot CPU job:',record['jobs'][0]['id'],flush=True)
        second = command(['sbatch', '--parsable', '--dependency=afterany:'+record['jobs'][0]['id'],
                          *spec('check')], cwd=frozen, env=env, capture_output=True)
        record['jobs'].append({'id':job_id(second), 'kind':'offline-check'})
        pilot.b.save(marker, record)
        print('Offline check:',record['jobs'][1]['id'],flush=True)
        print('Output:',output,'\nFrozen source:',frozen,flush=True)
        print('At most 100 responses total, including the two compatibility requests. Pilot only.',flush=True)
        return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT.parent/'unified-results/gpt-realtime21-pilot-v2')
    args = parser.parse_args()
    try:
        submit(args.out)
    except Exception as error:
        print('Realtime submission stopped:',type(error).__name__,str(error),file=sys.stderr)
        sys.exit(1)
