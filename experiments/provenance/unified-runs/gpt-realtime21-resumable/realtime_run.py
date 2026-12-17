#!/usr/bin/env python3
"""One interface for bounded testing, resumable collection, progress and export."""
import argparse
from collections import defaultdict, deque
from contextlib import contextmanager
import copy
import fcntl
import getpass
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import realtime_reliability as reliable

MODEL = 'gpt-realtime-2.1'
TEST_CAP = 20
PAUSE_AFTER = 5
FAILED = '1c98eecc7aab3af99e266c44f8d0ffb4ae8491280eeaaa1240d7d1bb7f8e6331'
ROOT = Path(__file__).resolve().parent
read, write = reliable.read, reliable.write


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def lease(path, shared=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('r' if shared else 'a') as stream:
        fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield


@contextmanager
def record_failures(output, phase):
    try:
        yield
    except BaseException as error:
        value = {'status': 'stopped', 'phase': phase, 'error_type': type(error).__name__, 'updated_at': time.time()}
        if isinstance(error, reliable.NeedsReview):
            value['reason'] = str(error)
        try:
            write(Path(output) / 'work-state.json', value)
        except Exception:
            pass  # Never mask the original failure with a diagnostic-write error.
        raise


def command(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def queue():
    return command(['squeue', '-h', '-r', '-u', getpass.getuser(), '-o', '%i'], capture_output=True).stdout.split()


def active(record, listing):
    ids = [str(job['id']) for job in record.get('jobs', [])]
    return any(item == job or item.startswith(job + '_') for item in listing for job in ids)


def keep(source, target, payload=None):
    """Keep original bytes, including on restart of an interrupted import."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != (source.read_bytes() if payload is None else payload):
            raise reliable.NeedsReview('Imported bytes differ: ' + str(target))
        return
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (18, 1, 95):  # Cross-device/unsupported hard links only.
            raise
        reliable._publish(target, source.read_bytes() if payload is None else payload, True)


def require_source_idle(control):
    old = read(Path(control['recovery']['source']) / 'full-run.json')
    if reliable.digest(old) != control['recovery']['source_control_sha256']:
        raise reliable.NeedsReview('Source campaign record changed')
    if active(old, queue()):
        raise reliable.NeedsReview('Source campaign still has active jobs')


def load_full(output):
    control = read(Path(output) / 'full-run.json')
    frozen = Path(control['frozen_directory'])
    sys.path.insert(0, str(frozen))
    full = importlib.import_module('realtime_full')
    if full.ROOT != frozen:
        raise reliable.NeedsReview('Imported a different inference snapshot')
    full.verify_snapshot(Path(output))
    if (control['source_sha256'].get('realtime_run.py') != sha(__file__)
            or control['source_sha256'].get('realtime_reliability.py') != sha(reliable.__file__)):
        raise reliable.NeedsReview('Recovery runner differs from frozen source')
    return full, control


def batch(phase):
    return ('#!/bin/bash\n#SBATCH --partition=jag-hi\n#SBATCH --account=nlp\n'
            '#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=2\n#SBATCH --mem=8G\n'
            '#SBATCH --time=08:00:00\n#SBATCH --no-requeue\nset -euo pipefail\n'
            'cd "${SLURM_SUBMIT_DIR:?}"\n'
            'source "${BENCH_CONDA_SH:-/nlp/scr/busra/miniconda3/etc/profile.d/conda.sh}"\n'
            'conda activate experiment2\nexport PYTHONDONTWRITEBYTECODE=1\n'
            f'python -u realtime_run.py work --phase {phase} --out "${{BENCH_REALTIME_RUN_OUT:?}}"\n')


def prepare(source, output, allow_uncertain, failed_request):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents:
        raise ValueError('Choose a new output outside the source run')
    if output.exists():
        raise ValueError('Output exists; resume it with the same command and --out')
    old = read(source / 'full-run.json')
    if (old.get('submission_state') != 'submitted' or old.get('models') != [MODEL]
            or old.get('workers_per_model') != 2):
        raise reliable.NeedsReview('Unexpected or uncertain source campaign')
    if active(old, queue()):
        raise reliable.NeedsReview('Source jobs are still active')
    if len(failed_request) != 64 or any(c not in '0123456789abcdef' for c in failed_request):
        raise ValueError('Invalid failed request hash')
    failure = source / 'workers/001' / MODEL / 'receipts' / (failed_request + '.json')
    receipt = read(failure)
    if receipt.get('status') != 'api_error' or reliable.failure_kind(receipt) not in ('safe', 'uncertain'):
        raise reliable.NeedsReview('Reviewed source failure is not a recognized transient error')
    print('Freezing source; bulk answer validation will run inside the CPU job.', flush=True)
    frozen = Path(tempfile.mkdtemp(prefix='realtime-resumable-', dir=Path(old['frozen_directory']).parent))
    hashes = {}
    for name, checksum in old['source_sha256'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise reliable.NeedsReview('Unsafe frozen source path')
        original = Path(old['frozen_directory']) / relative
        if sha(original) != checksum:
            raise reliable.NeedsReview('Original inference source changed: ' + name)
        target = frozen / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        hashes[name] = checksum
    for name in ('realtime_run.py', 'realtime_reliability.py'):
        shutil.copy2(ROOT / name, frozen / name)
        hashes[name] = sha(frozen / name)
    for phase in ('test', 'full'):
        name = 'resumable-' + phase + '.sbatch'
        (frozen / name).write_text(batch(phase))
        hashes[name] = sha(frozen / name)
    output.mkdir(parents=True)
    for name in ('selection.json', 'prepared.json', 'request-counts.json', MODEL + '/manifest.json'):
        keep(source / name, output / name)
    control = copy.deepcopy(old)
    control.update(output=str(output), frozen_directory=str(frozen), source_sha256=hashes,
                   jobs=[], submission_state='prepared', phase='test',
                   resumable={'version': 1, 'allow_uncertain': allow_uncertain,
                              'test_cap': TEST_CAP, 'pause_after': PAUSE_AFTER},
                   recovery={'source': str(source), 'source_control_sha256': reliable.digest(old),
                             'reviewed_failure': failed_request, 'reviewed_failure_sha256': sha(failure),
                             'policy': reliable.POLICY})
    write(output / 'full-run.json', control)
    write(output / 'source-control.json', old, exclusive=True)
    return control


def launch(mode, output, source=None, allow_uncertain=False, failed_request=FAILED):
    output = Path(output).resolve()
    if os.environ.get('CONDA_DEFAULT_ENV') != 'experiment2':
        raise ValueError('Activate experiment2 first')
    for key in ('HF_TOKEN', 'OPENAI_API_KEY'):
        if not os.environ.get(key):
            raise ValueError('Export ' + key + ' in this shell')
    if not output.exists():
        if mode != 'test' or source is None:
            raise ValueError('Start with test --source SOURCE --out NEW_OUTPUT')
        control = prepare(source, output, allow_uncertain, failed_request)
    else:
        control = read(output / 'full-run.json')
        if source is not None and str(Path(source).resolve()) != control['recovery']['source']:
            raise reliable.NeedsReview('Source path changed')
    with lease(output / 'submission.lock'):
        control = read(output / 'full-run.json')
        if control['submission_state'] not in ('prepared', 'submitted'):
            raise reliable.NeedsReview('Uncertain Slurm submission; inspect full-run.json before resubmitting')
        if active(control, queue()):
            raise reliable.NeedsReview('This output already has an active job')
        frozen = Path(control['frozen_directory'])
        for name, checksum in control['source_sha256'].items():
            if sha(frozen / name) != checksum:
                raise reliable.NeedsReview('Frozen source changed: ' + name)
        for name in ('realtime_run.py', 'realtime_reliability.py'):
            if sha(ROOT / name) != control['source_sha256'][name]:
                raise reliable.NeedsReview('Uploaded runner changed; use the original package')
        report = output / 'test-report.json'
        if mode == 'resume':
            if not report.is_file() or read(report).get('status') != 'passed':
                raise reliable.NeedsReview('The bounded test must pass before full resume')
            phase = 'full'
        else:
            if (output / 'full-promotion.json').exists():
                raise reliable.NeedsReview('Already promoted; use resume, not test')
            if report.is_file() and read(report).get('status') == 'passed':
                print('Test already passed; no job submitted. Use resume with this output.', flush=True)
                return control
            phase = 'test'
        completed = output / 'campaign-readiness.json'
        if phase == 'full' and completed.is_file() and read(completed).get(MODEL, {}).get('collection_complete'):
            print('Collection already complete; no API job submitted.', flush=True)
            return control
        require_source_idle(control)
        logs = output / 'logs'
        logs.mkdir(exist_ok=True)
        env = dict(os.environ, BENCH_REALTIME_RUN_OUT=str(output), PYTHONDONTWRITEBYTECODE='1')
        spec = ['--export=ALL', '--job-name=ab-rt-' + phase,
                '--output=' + str(logs / (phase + '_%j.log')),
                '--error=' + str(logs / (phase + '_%j.err')),
                str(frozen / ('resumable-' + phase + '.sbatch'))]
        command(['sbatch', '--test-only', *spec], cwd=frozen, env=env)
        control.update(phase=phase, submission_state='submitting')
        write(output / 'full-run.json', control)
        result = command(['sbatch', '--parsable', *spec], cwd=frozen, env=env, capture_output=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise reliable.NeedsReview('Slurm response did not identify a job; submission remains blocked for review')
        control['jobs'].append({'id': job, 'kind': 'resumable-' + phase, 'phase': phase})
        control['submission_state'] = 'submitted'
        write(output / 'full-run.json', control)
        print('Job:', job, '| mode:', phase, '| output:', output, flush=True)
        if phase == 'test':
            print('At most 20 API attempts total, including retries and any restart. No full job queued.', flush=True)
        return control


def owned(full, cases, manifest, index):
    return full.workers.owned_identities(cases, manifest, index, 2)


def audit_answers(directory, identities, initial=None):
    saved = {}
    for number, path in enumerate((directory / 'receipts').glob('*.json'), 1):
        payload = path.read_bytes()
        receipt = json.loads(payload)
        if (path.stem not in identities or receipt.get('request_identity') != identities[path.stem]
                or receipt.get('status') not in ('ok', 'invalid_output')):
            raise reliable.NeedsReview('Nonfinal or changed canonical answer: ' + str(path))
        saved[path.stem] = hashlib.sha256(payload).hexdigest()
        if initial and path.stem in initial and initial[path.stem] != saved[path.stem]:
            raise reliable.NeedsReview('Imported answer changed: ' + path.stem)
        if number % 500 == 0:
            print(f'Validated {number:,} saved answers; no API calls during validation.', flush=True)
    if initial and not set(initial) <= set(saved):
        raise reliable.NeedsReview('An imported answer is missing')
    return saved


def seed_worker(full, output, control, cases, manifest, index):
    root = output / 'workers' / f'{index:03d}'
    directory = root / MODEL
    identities = owned(full, cases, manifest, index)
    seed_file = root / 'seed.json'
    if seed_file.exists():
        seed = read(seed_file)
        if read(directory / 'manifest.json') != manifest:
            raise reliable.NeedsReview('Seeded manifest changed')
        seed['current_answers'] = audit_answers(directory, identities, seed['receipt_sha256'])
        return seed
    source_root = Path(control['recovery']['source']) / 'workers' / f'{index:03d}'
    if (read(source_root / 'selection.json') != read(output / 'selection.json')
            or read(source_root / MODEL / 'manifest.json') != manifest):
        raise reliable.NeedsReview('Source worker manifest or selection changed')
    source_directory = source_root / MODEL
    paths = sorted((source_directory / 'receipts').glob('*.json'))
    report_file = source_directory / 'worker-readiness.json'
    imported = None
    if report_file.exists():
        report = read(report_file)
        if (report['saved_unique_requests'] != len(paths) or report['expected_unique_requests'] != len(identities)
                or report['worker_index'] != index or report['worker_count'] != 2):
            raise reliable.NeedsReview('Source receipt listing differs from its final report')
    else:
        imported = read(source_root / 'seed.json')
        if (imported['saved'] != len(identities) or imported['expected'] != len(identities)
                or imported['prior_failures'] or set(imported['receipt_sha256']) != {p.stem for p in paths}):
            raise reliable.NeedsReview('Missing report on incomplete imported worker')
    directory.mkdir(parents=True, exist_ok=True)
    saved, prior = {}, {}
    def do_import():
        for number, path in enumerate(paths, 1):
            payload = path.read_bytes()
            receipt = json.loads(payload)
            checksum = hashlib.sha256(payload).hexdigest()
            if path.stem not in identities or receipt.get('request_identity') != identities[path.stem]:
                raise reliable.NeedsReview('Source request identity or ownership changed')
            if imported and checksum != imported['receipt_sha256'][path.stem]:
                raise reliable.NeedsReview('Imported source answer changed')
            if index == 1 and path.stem == control['recovery']['reviewed_failure']:
                if checksum != control['recovery']['reviewed_failure_sha256']:
                    raise reliable.NeedsReview('Reviewed source failure changed')
            if receipt.get('status') in ('ok', 'invalid_output'):
                keep(path, directory / 'receipts' / path.name, payload)
                saved[path.stem] = checksum
            else:
                kind = reliable.failure_kind(receipt)
                if receipt.get('status') != 'api_error' or kind not in ('safe', 'uncertain'):
                    raise reliable.NeedsReview('Source failure requires review: ' + path.stem)
                keep(path, output / 'prior-failures' / f'{index:03d}' / path.name, payload)
                prior[path.stem] = {'reason': 'transport_failed_before_response_create' if kind == 'safe'
                                  else 'uncertain_after_response_create', 'sha256': checksum,
                                  'original_path': str(path)}
            if number % 500 == 0:
                print(f'Worker {index}: imported {number:,} saved requests; no API calls.', flush=True)
    source_lock = source_directory / 'worker.lock'
    if source_lock.exists():
        with lease(source_lock, shared=True):
            do_import()
    elif imported:
        do_import()
    else:
        raise reliable.NeedsReview('Source worker lock is absent')
    write(root / 'selection.json', read(output / 'selection.json'))
    write(directory / 'manifest.json', manifest)
    write(directory / 'worker-plan.json', {'model': MODEL, 'index': index, 'count': 2,
                                         'partition_policy': full.PARTITION})
    budget_file = source_directory / 'transport-attempts-summary.json'
    seed = {'saved': len(saved), 'expected': len(identities), 'receipt_sha256': saved,
            'prior_failures': prior, 'carried_extra_attempts': read(budget_file).get('extra_attempts', 0)
            if budget_file.exists() else 0}
    write(seed_file, seed, exclusive=True)
    seed['current_answers'] = dict(saved)
    print(f'Worker {index}: {len(saved):,}/{len(identities):,} saved answers reused.', flush=True)
    return seed


def choose_test(full, cases, manifest, saved, reviewed):
    groups = defaultdict(deque)
    seen = set()
    for case in cases:
        key = full.b.digest(full.b.request_identity(case, manifest))
        if key in saved or key in seen or full.b.request_owner(key, 2) != 1:
            continue
        seen.add(key)
        groups[(case['task'], case['track'])].append(key)
    selected = [reviewed] if reviewed in seen else []
    while len(selected) < TEST_CAP and any(groups.values()):
        for group in sorted(groups):
            while groups[group] and groups[group][0] in selected:
                groups[group].popleft()
            if groups[group] and len(selected) < TEST_CAP:
                selected.append(groups[group].popleft())
    return selected


def promote(output):
    report = read(output / 'test-report.json')
    if report.get('status') != 'passed':
        raise reliable.NeedsReview('Bounded test did not pass')
    path = output / 'workers/001' / MODEL / 'reliability-budget.json'
    budget = read(path)
    marker = output / 'full-promotion.json'
    if not marker.exists():
        if budget['config']['max_calls'] != TEST_CAP:
            raise reliable.NeedsReview('Unexpected test budget')
        write(marker, {'test_report_sha256': sha(output / 'test-report.json'),
                       'test_budget': budget, 'promoted_at': time.time()}, exclusive=True)
    promotion = read(marker)
    if promotion['test_report_sha256'] != sha(output / 'test-report.json'):
        raise reliable.NeedsReview('Passed test evidence changed')
    if budget['config']['max_calls'] == TEST_CAP:
        if budget != promotion['test_budget']:
            raise reliable.NeedsReview('Test budget changed during promotion')
        budget['config']['max_calls'] = None
        write(path, budget)
    elif budget['config']['max_calls'] is not None:
        raise reliable.NeedsReview('Unexpected promoted call cap')


def work(output, phase):
    output = Path(output).resolve()
    full, control = load_full(output)
    if control['phase'] != phase:
        raise reliable.NeedsReview('Worker phase differs from its submission record')
    with lease(output / 'workflow.lock'), record_failures(output, phase), full.pilot.runtime():
        require_source_idle(control)
        write(output / 'work-state.json', {'status': 'validating', 'phase': phase, 'updated_at': time.time()})
        selection, cases = full.selected()
        manifest = full.full_manifest(selection)
        seeds = {i: seed_worker(full, output, control, cases, manifest, i) for i in (0, 1)}
        if seeds[0]['saved'] != seeds[0]['expected']:
            raise reliable.NeedsReview('This source does not have the expected complete worker 0')
        saved = seeds[1]['current_answers']
        initial = len(saved)
        def progress(key=None, receipt=None, budget=None):
            if phase == 'full' and key is not None and (len(saved) - initial) % 25:
                return
            value = {'phase': phase, 'worker_0_final_answers': seeds[0]['expected'],
                     'worker_1_final_answers': len(saved), 'worker_1_expected': seeds[1]['expected'],
                     'final_answers': seeds[0]['expected'] + len(saved),
                     'expected': sum(seed['expected'] for seed in seeds.values()),
                     'updated_at': time.time()}
            if budget:
                value.update(reserved_api_attempts=budget['reserved_calls'], extra_attempts=budget['extra_attempts'])
            write(output / 'progress.json', value)
            if phase == 'test' or (len(saved) - initial) % 25 == 0:
                print(f"Saved answers: {value['final_answers']:,}/{value['expected']:,} "
                      f"({value['final_answers']/value['expected']:.1%})", flush=True)
        progress()
        kwargs = dict(allow_uncertain=control['resumable']['allow_uncertain'],
                      carried_extra=seeds[1]['carried_extra_attempts'], prior=seeds[1]['prior_failures'],
                      validated_saved=saved, on_progress=progress)
        try:
            if phase == 'test':
                plan_path = output / 'test-plan.json'
                if not plan_path.exists():
                    targets = choose_test(full, cases, manifest, saved, control['recovery']['reviewed_failure'])
                    if not targets:
                        raise reliable.NeedsReview('No unfinished requests available for the bounded test')
                    write(plan_path, {'requests': targets, 'initial_saved': len(saved)}, exclusive=True)
                plan = read(plan_path)
                kwargs.update(max_calls=TEST_CAP, case_keys=plan['requests'])
                print('Test part 1: collect up to five attempts, then pause cleanly.', flush=True)
                reliable.run_partition(full, output, 1, pause_after_calls=PAUSE_AFTER, **kwargs)
                paused = {key: saved[key] for key in plan['requests'] if key in saved}
                pause_file = output / 'test-pause.json'
                if not pause_file.exists():
                    write(pause_file, {'answer_sha256': paused, 'paused_at': time.time()}, exclusive=True)
                print('Test part 2: resume the same output; total cap remains twenty attempts.', flush=True)
                reliable.run_partition(full, output, 1, **kwargs)
                paused = read(pause_file)['answer_sha256']
                for key, checksum in paused.items():
                    if sha(output / 'workers/001' / MODEL / 'receipts' / (key + '.json')) != checksum:
                        raise reliable.NeedsReview('A paused answer changed during resume')
                budget = read(output / 'workers/001' / MODEL / 'reliability-budget.json')
                final = {key for key in plan['requests'] if key in saved}
                statuses = defaultdict(int)
                observed_tracks = set()
                for key in final:
                    answer = read(output / 'workers/001' / MODEL / 'receipts' / (key + '.json'))
                    statuses[answer['status']] += 1
                    observed_tracks.add(answer['request_identity']['track'])
                identities = owned(full, cases, manifest, 1)
                planned_tracks = {identities[key]['track'] for key in plan['requests']}
                # Every journaled repeat must follow a failed/uncertain attempt,
                # never an already completed model answer.
                for key in plan['requests']:
                    folder = output / 'workers/001' / MODEL / 'reliability-attempts' / key
                    for response_file in folder.glob('*.response.json'):
                        response = read(response_file)
                        next_number = int(response_file.name.split('.')[0]) + 1
                        if response['status'] in ('ok', 'invalid_output') and (folder / f'{next_number:03d}.started.json').exists():
                            raise reliable.NeedsReview('A completed answer was requested again')
                minimum = min(PAUSE_AFTER, len(plan['requests']))
                passed = (bool(paused) and statuses['ok'] >= minimum and not statuses['invalid_output']
                          and observed_tracks == planned_tracks and budget['reserved_calls'] <= TEST_CAP)
                report = {'status': 'passed' if passed else 'needs_review', 'api_attempt_cap': TEST_CAP,
                          'reserved_api_attempts': budget['reserved_calls'], 'final_test_answers': len(final),
                          'paused_answers_verified_unchanged': len(paused), 'completed_answer_repeats': 0,
                          'status_counts': dict(statuses), 'input_conditions_checked': sorted(observed_tracks),
                          'new_saved_answers': len(saved) - plan['initial_saved'],
                          'full_run_submitted': False, 'updated_at': time.time()}
                write(output / 'test-report.json', report)
                print(json.dumps(report, indent=2), flush=True)
                status = 0 if passed else 75
            else:
                promote(output)
                print('Resuming unfinished requests; all saved answers are reused.', flush=True)
                status = reliable.run_partition(full, output, 1, **kwargs)
                progress()
                if status == 0:
                    status = full.check(output)
                    if status == 0:
                        write(output / 'work-state.json', {'status': 'completed', 'phase': phase,
                                                           'updated_at': time.time()})
                        return 0
            progress()
            write(output / 'work-state.json', {'status': 'test_passed' if phase == 'test' and status == 0
                                              else 'incomplete', 'phase': phase, 'updated_at': time.time()})
            return status
        except BaseException as error:
            # Keep the original error if saving the diagnostic also fails.
            try:
                write(output / 'work-state.json', {'status': 'stopped', 'phase': phase,
                      'error_type': type(error).__name__, 'updated_at': time.time()})
            except Exception:
                pass
            raise


def progress(output):
    output = Path(output)
    control = read(output / 'full-run.json')
    state = read(output / 'work-state.json') if (output / 'work-state.json').exists() else {'status': 'queued'}
    phase = control.get('phase', 'test')
    status = 'queued' if state.get('phase', phase) != phase else state['status']
    print('State:', status, '| phase:', phase)
    if control.get('jobs'):
        print('Latest Slurm job:', control['jobs'][-1]['id'])
    path = output / 'progress.json'
    if path.exists():
        value = read(path)
        print(f"Saved final answers: {value['final_answers']:,}/{value['expected']:,} "
              f"({value['final_answers']/value['expected']:.1%})")
        print(f"Worker 1: {value['worker_1_final_answers']:,}/{value['worker_1_expected']:,}")
        print('Last update:', time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(value['updated_at'])))
    report = output / 'test-report.json'
    if report.exists():
        print('Bounded test:', read(report)['status'])
    if state.get('error_type'):
        print('Saved error type:', state['error_type'], '| inspect the job .err log and attempt journals')
    if state.get('reason'):
        print('Reason:', state['reason'])
    diagnostic = output / 'workers/001' / MODEL / 'last-error.json'
    if status == 'stopped' and diagnostic.exists():
        print('Last request error:', json.dumps(read(diagnostic), sort_keys=True))


def check(output):
    full, _ = load_full(output)
    with lease(Path(output) / 'workflow.lock'), full.pilot.runtime():
        return full.check(Path(output))


def export(output, archive):
    output, archive = Path(output).resolve(), Path(archive).resolve()
    full, control = load_full(output)
    with lease(output / 'workflow.lock'):
        source = Path(control['recovery']['source'])
        # Defer this history traversal until export, never before inference.
        for path in source.rglob('*'):
            relative = path.relative_to(source)
            if path.is_file() and path.suffix in ('.json', '.log', '.err') and 'receipts' not in relative.parts:
                keep(path, output / 'source-run-evidence' / relative)
        exporter = importlib.import_module('export_realtime_full')
        exporter.export(output, archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['test', 'resume', 'progress', 'check', 'export', 'work'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--retry-timeouts-once', action='store_true', help='Allow one bounded repeat after an uncertain attempt')
    parser.add_argument('--failed-request', default=FAILED)
    parser.add_argument('--phase', choices=['test', 'full'])
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    if args.mode in ('test', 'resume'):
        launch(args.mode, args.out, args.source, args.retry_timeouts_once, args.failed_request)
        return 0
    if args.mode == 'progress':
        progress(args.out)
        return 0
    if args.mode == 'work':
        if args.phase is None:
            parser.error('work requires --phase')
        return work(args.out, args.phase)
    if args.mode == 'check':
        return check(args.out)
    if args.archive is None:
        parser.error('export requires --archive')
    export(args.out, args.archive)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Provider exception messages can carry credentials; their classes and
        # sanitized structured diagnostics are saved in attempt receipts.
        print('Realtime run stopped:', type(error).__name__, str(error)
              if isinstance(error, (ValueError, reliable.NeedsReview, reliable.StorageUnavailable))
              else 'Inspect work-state.json and the saved attempt journal.', file=sys.stderr)
        raise SystemExit(1)
