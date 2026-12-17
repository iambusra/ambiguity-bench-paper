#!/usr/bin/env python3
"""Freeze and submit the 76-request GPT-Audio-1.5 audio pilot on CPUs only.

Submission/preparation makes no OpenAI requests. Paid classification begins in
the scheduled job. Duplicate/uncertain submissions are retained for inspection.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import unified_bench as b

ROOT = Path(__file__).resolve().parent
MODEL = 'gpt-audio-1.5'
TRACKS = ['audio_reference', 'audio_only']
EXPECTED_TRIALS = EXPECTED_REQUESTS = 76
FILES = ['unified_bench.py', 'answer_parsing.py', 'hf_audio_stream.py',
         'check_dependencies.py', 'check_prepared.py', 'openai-pilot.sbatch',
         'submit_openai_pilot.py']


def command(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def pilot_coverage():
    previous = b.OFFLINE
    b.OFFLINE = True
    try:
        rows, legacy = b.pilot_sample(*b.load_data())
        cases = b.make_cases(rows, legacy, TRACKS)
    finally:
        b.OFFLINE = previous
    if (len(cases), b.request_count(cases)) != (EXPECTED_TRIALS, EXPECTED_REQUESTS):
        raise ValueError('Expected the 76-trial / 76-request audio pilot; submission stopped')
    if any(case['track'] == 'text_only' for case in cases):
        raise ValueError('GPT-Audio requires audio input when requesting text output')
    return {'expanded_trials': EXPECTED_TRIALS, 'unique_requests': EXPECTED_REQUESTS,
            'tasks': ['interpretation', 'sarcasm'], 'tracks': TRACKS,
            'coverage': b.coverage(rows, legacy),
            'not_evaluated_conditions': {'text_only': {
                'status': 'unsupported', 'expanded_trials': 32, 'unique_requests': 24,
                'reason': 'Provider requires audio input or output. Text-only input/output is rejected.'}}}


def job_id(result):
    value = result.stdout.strip().split(';')[0]
    if not value.isdigit():
        raise ValueError('Unrecognized Slurm result; inspect the saved submission record before retrying')
    return value


def submit(output):
    output = Path(output).resolve()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'experiment2':
        raise ValueError('Activate experiment2 first')
    for name in ('HF_TOKEN', 'OPENAI_API_KEY'):
        if not os.environ.get(name):
            raise ValueError('Export '+name+' in the submission shell; do not put its value in chat or files')
    marker = output/'openai-pilot-submission.json'
    if output.exists() and any(output.iterdir()):
        raise ValueError('Pilot output already exists; inspect its jobs and receipts before another submission')
    coverage = pilot_coverage()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if marker.exists() or (output/MODEL/'manifest.json').exists():
            raise ValueError('This pilot has already started; no additional jobs submitted')
        snapshots = ROOT.parent/'unified-runs'
        snapshots.mkdir(exist_ok=True)
        frozen = Path(tempfile.mkdtemp(prefix='openai-pilot-audio-v5-', dir=snapshots))
        for name in FILES:
            shutil.copy2(ROOT/name, frozen/name)
        for directory in ('release-metadata', 'legacy'):
            shutil.copytree(Path(os.environ.get('AMBIGUITY_DATA_ROOT', str(ROOT)))/directory, frozen/directory)
        hashes = {str(p.relative_to(frozen)): b.digest(p.read_bytes())
                  for p in frozen.rglob('*') if p.is_file()}
        environment = dict(os.environ, BENCH_UNIFIED_OUT=str(output))
        command([sys.executable, str(frozen/'check_dependencies.py'), '--models', MODEL], env=environment)
        with (output/'prepare.log').open('w') as log:
            command([sys.executable, '-u', str(frozen/'unified_bench.py'), '--mode', 'prepare',
                     '--scope', 'pilot', '--models', MODEL, '--tracks', *TRACKS,
                     '--audio-source', 'stream', '--out', str(output)],
                    env=environment, stdout=log, stderr=subprocess.STDOUT)
        command([sys.executable, str(frozen/'check_prepared.py'), '--models', MODEL,
                 '--tracks', *TRACKS, '--out', str(output)], env=environment)
        logs = output/'logs'; logs.mkdir(exist_ok=True)
        inference = ['--export=ALL', '--job-name=ab-pilot-gpt-audio',
                     '--output='+str(logs/'openai_%j.log'), '--error='+str(logs/'openai_%j.err'),
                     str(frozen/'openai-pilot.sbatch')]
        check = ['--export=ALL', '--job-name=ab-pilot-openai-check',
                 '--output='+str(logs/'check_%j.log'), '--error='+str(logs/'check_%j.err'),
                 str(frozen/'openai-pilot.sbatch'), 'check']
        for spec in (inference, check):
            command(['sbatch', '--test-only', *spec], cwd=frozen, env=environment)
        record = dict(model=MODEL, scope='pilot', max_new_requests=EXPECTED_REQUESTS, **coverage,
                      output=str(output), frozen_directory=str(frozen), source_sha256=hashes,
                      paid_calls_begin_in='scheduled CPU job', jobs=[])
        b.save(marker, record)
        first = command(['sbatch', '--parsable', *inference], cwd=frozen,
                        env=environment, capture_output=True)
        record['jobs'].append({'id': job_id(first), 'kind': 'inference'})
        b.save(marker, record)
        print('OpenAI pilot CPU job:', record['jobs'][0]['id'], flush=True)
        second = command(['sbatch', '--parsable', '--dependency=afterany:'+record['jobs'][0]['id'], *check],
                         cwd=frozen, env=environment, capture_output=True)
        record['jobs'].append({'id': job_id(second), 'kind': 'check'})
        b.save(marker, record)
        print('Pilot check:', record['jobs'][1]['id'], flush=True)
        print('Output:', output, '\nFrozen source:', frozen, flush=True)
        print('Audio pilot only: 76 trials / at most 76 new requests. Text-only unsupported.', flush=True)
        print('New results directory; earlier attempts are retained. No full campaign submitted.', flush=True)
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT.parent/'unified-results/gpt-audio15-pilot-audio-v5')
    args = parser.parse_args()
    try:
        submit(args.out)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print('OpenAI pilot submission stopped:', type(error).__name__, str(error), file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':main()
