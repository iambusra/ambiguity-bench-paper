#!/usr/bin/env python3
"""Freeze and submit a qualified two-worker Realtime full campaign."""
import argparse
import fcntl
import getpass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import realtime_full as full
from submit_realtime_pilot import command, job_id

ROOT = Path(__file__).resolve().parent
FILES = ['unified_bench.py','answer_parsing.py','hf_audio_stream.py',
         'realtime_adapter.py','realtime_pilot.py','check_prepared.py',
         'run_full_worker.py','merge_full_workers.py','check_full_results.py',
         'realtime_full.py','submit_realtime_full.py','submit_realtime_pilot.py',
         'realtime-full.sbatch','realtime-full-check.sbatch','qualified-realtime-pilot.json',
         'export_realtime_full.py','run-realtime-full.sh']


def active_jobs(control):
    ids = {str(j['id']) for j in control.get('jobs',[])}
    if not ids:return set()
    result = command(['squeue','-h','-u',getpass.getuser(),'-o','%A %F'],capture_output=True)
    return ids & set(result.stdout.split())


def launch(output, resume=False, workers=None):
    output = Path(output).resolve()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'experiment2':raise ValueError('Activate experiment2 first')
    for name in ('HF_TOKEN','OPENAI_API_KEY'):
        if not os.environ.get(name):raise ValueError('Export '+name+' in the submission shell')
    full.pilot.dependencies()
    proof = full.qualification()
    with full.pilot.runtime():
        if full.b.versions() != proof['manifest']['software']:
            raise ValueError('experiment2 differs from the passed pilot; inspect the package metadata')
    marker = output/'full-run.json'
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError('Output already exists; use --resume only after its jobs finish')
    if resume and not marker.is_file():raise ValueError('No recorded full campaign to resume')
    if workers is not None and not 1 <= workers <= 4:raise ValueError('Choose one to four CPU workers')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if resume:
            record = full.b.read(marker)
            if record.get('submission_state') != 'submitted':
                raise ValueError('Uncertain/partial Slurm submission; reconcile its job IDs before resubmitting')
            if record['output'] != str(output):raise ValueError('Recorded output path changed')
            if active_jobs(record):raise ValueError('Campaign jobs are still queued or running')
            frozen = Path(record['frozen_directory'])
            for name,h in record['source_sha256'].items():
                if full.b.digest((frozen/name).read_bytes()) != h or full.b.digest((ROOT/name).read_bytes()) != h:
                    raise ValueError('Frozen/deployment source changed: '+name)
            selection,cases = full.selected();manifest = full.full_manifest(selection)
            if full.b.read(output/'selection.json') != selection:raise ValueError('Saved selection changed')
            count = record['workers_per_model']
            if workers is not None and workers != count:
                raise ValueError('Worker count is frozen; keep its original value on resume')
            missing = []
            for index in range(count):
                saved,expected = full.verify_receipts(output,index,count,cases,manifest)
                if saved < expected:missing.append(index)
            if not missing:
                print('All requests are already saved; no API jobs submitted. Run the offline check if needed.',flush=True)
                return record
            record['attempt'] += 1
        else:
            workers = workers or 2
            if marker.exists():raise ValueError('Campaign already recorded')
            snapshots = ROOT.parent/'unified-runs';snapshots.mkdir(exist_ok=True)
            frozen = Path(tempfile.mkdtemp(prefix='realtime21-full-v1-',dir=snapshots))
            for name in FILES:shutil.copy2(ROOT/name,frozen/name)
            for folder in ('release-metadata','legacy'):shutil.copytree(Path(os.environ.get('AMBIGUITY_DATA_ROOT', str(ROOT)))/folder,frozen/folder)
            hashes = {str(p.relative_to(frozen)):full.b.digest(p.read_bytes()) for p in frozen.rglob('*')
                      if p.is_file() and '__pycache__' not in p.parts}
            with (output/'prepare.log').open('w') as log:
                command([sys.executable,'-u',str(frozen/'realtime_full.py'),'prepare','--out',str(output),
                         '--workers',str(workers)],stdout=log,stderr=subprocess.STDOUT,
                         env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
            record = {'models':[full.MODEL],'scope':'full','output':str(output),
                'frozen_directory':str(frozen),'source_sha256':hashes,'workers_per_model':workers,
                'worker_request_counts':full.b.read(output/'request-counts.json'),
                'expected_trials':full.EXPECTED_TRIALS,'expected_unique_requests':full.EXPECTED_REQUESTS,
                'runtime_budget_seconds':8*3600-900,'walltime':'08:00:00',
                'partition_policy':full.PARTITION,'attempt':1,'jobs':[],
                'pilot_archive_sha256':proof['pilot_archive_sha256'],
                'pilot_cost_usd_uncached':proof['pilot_cost_usd_uncached'],
                'projected_full_usd_uncached':proof['projected_full_usd_uncached']}
            missing = list(range(workers))
        env = dict(os.environ,BENCH_REALTIME_FULL_OUT=str(output),
                   BENCH_REALTIME_ATTEMPT=str(record['attempt']),PYTHONDONTWRITEBYTECODE='1')
        logs = output/'logs';logs.mkdir(exist_ok=True)
        inference = ['--export=ALL','--job-name=ab-full-realtime',
            '--array='+','.join(map(str,missing)), '--time='+record['walltime'],
            '--output='+str(logs/'full_%A_%a.log'),'--error='+str(logs/'full_%A_%a.err'),
            str(frozen/'realtime-full.sbatch')]
        check = ['--export=ALL','--job-name=ab-full-rt-check',
            '--output='+str(logs/'check_%j.log'),'--error='+str(logs/'check_%j.err'),
            str(frozen/'realtime-full-check.sbatch')]
        for spec in (inference,check):command(['sbatch','--test-only',*spec],cwd=frozen,env=env)
        record['submission_state']='submitting_workers';full.b.save(marker,record)
        first = command(['sbatch','--parsable',*inference],cwd=frozen,env=env,capture_output=True)
        array_id = job_id(first)
        record['jobs'].append({'id':array_id,'kind':'inference-array','attempt':record['attempt'],'workers':missing})
        record['submission_state']='submitting_check';full.b.save(marker,record)
        print('Realtime full array:',array_id,flush=True)
        second = command(['sbatch','--parsable','--dependency=afterany:'+array_id,*check],
                         cwd=frozen,env=env,capture_output=True)
        record['jobs'].append({'id':job_id(second),'kind':'offline-check','attempt':record['attempt']})
        record['submission_state']='submitted';full.b.save(marker,record)
        print('Offline collection check:',record['jobs'][-1]['id'],flush=True)
        print('Output:',output,'\nFrozen source:',frozen,flush=True)
        print('Total campaign: 19,250 distinct requests / 27,572 trials. Existing receipts are retained.',flush=True)
        return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT.parent/'unified-results/gpt-realtime21-full-v1')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int)
    args=parser.parse_args()
    try:launch(args.out,resume=args.resume,workers=args.workers)
    except Exception as error:
        print('Realtime full submission stopped:',type(error).__name__,str(error),file=sys.stderr)
        raise SystemExit(1)
