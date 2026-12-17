"""Pilot-only cluster flow: real scripts, temporary files, mocked sbatch."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from test_run_readiness import module, local_result, provider_result

pilot = module('pilot_checker', 'outputs/core-update/check-pilot.py')
staging = module('pilot_staging', 'scripts/stage_cluster.py')
e = pilot.experiment
REPO = Path(__file__).resolve().parent.parent


def make_inputs(root):
    with contextlib.redirect_stdout(io.StringIO()):
        staging.stage(root)
    with patch.object(e, 'ROOT', root):
        rows = e.selected('pilot')
        metadata = []
        for row in rows:
            path = e.audio_path(row)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(('fixture audio '+row['id']).encode())
            metadata.append({'id': row['id'], 'source_sha256': row['sha256'],
                             'prepared_sha256': e.digest(path), 'seconds': 1.})
        e.save(root/'data/audio-metadata.json', metadata)
        e.save(root/'data/model-lock.json', {name: {'repo': repo, 'revision': e.REVISIONS[name]} for name, repo in e.MODELS.items()})
    return rows, {r['id']: r for r in metadata}


def make_results(root, rows, metadata):
    for row in rows:
        rid = row['id']
        for model in ['resonance1', 'resonance2']:
            result = provider_result(rid, model)
            result['audio_sha256'] = metadata[rid]['prepared_sha256']
            e.save(root/'results'/model/f'{rid}.json', result)
        for model in ['qwen', 'voxtral']:
            for order in [0, 1]:
                result = local_result(rid, model, order)
                result['audio_sha256'] = metadata[rid]['prepared_sha256']
                e.save(root/'results/v2'/model/f'{rid}-{order}.json', result)


def shell_environment(temp, root):
    bindir = temp/'bin'; bindir.mkdir()
    python = bindir/'python'
    python.write_text('#!/bin/bash\nexec '+shlex.quote(sys.executable)+' "$@"\n')
    python.chmod(0o755)
    conda = temp/'conda.sh'; conda.write_text('conda() { :; }\n')
    environment = dict(os.environ, PATH=str(bindir)+os.pathsep+os.environ['PATH'],
                       BENCH_CONDA_SH=str(conda), SLURM_SUBMIT_DIR=str(root),
                       HF_TOKEN='test-placeholder', ORUK_API_KEY='test-placeholder')
    environment.pop('BENCH_RESULTS_DIR', None)
    return environment, bindir


class PilotTests(unittest.TestCase):
    def test_inputs_check_and_all_model_response_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'bench'
            rows, metadata = make_inputs(root)
            with patch.object(e, 'ROOT', root), patch.object(e, 'RESULTS_OVERRIDE', None), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pilot.check(True)['status'], 'inputs_ready')
                make_results(root, rows, metadata)
                report = pilot.check()
            self.assertEqual(report['status'], 'passed')
            self.assertEqual({m: v['validated_responses'] for m, v in report['models'].items()},
                             {'resonance1': 16, 'resonance2': 16, 'qwen': 32, 'voxtral': 32})
            self.assertTrue((root/'results/pilot-readiness.json').exists())

    def test_missing_pilot_result_does_not_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'bench'
            rows, metadata = make_inputs(root)
            make_results(root, rows, metadata)
            (root/'results/v2/qwen'/f"{rows[0]['id']}-0.json").unlink()
            with patch.object(e, 'ROOT', root), patch.object(e, 'RESULTS_OVERRIDE', None):
                with self.assertRaisesRegex(RuntimeError, 'Incomplete results'):
                    pilot.check()
            self.assertFalse((root/'results/pilot-readiness.json').exists())

    def test_invalid_generated_answer_requires_review_without_accuracy_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'bench'
            rows, metadata = make_inputs(root)
            make_results(root, rows, metadata)
            path = root/'results/v2/qwen'/f"{rows[0]['id']}-0.json"
            result = e.read(path); result.update(raw_text='A or B', prediction=None); e.save(path, result)
            with patch.object(e, 'ROOT', root), patch.object(e, 'RESULTS_OVERRIDE', None), contextlib.redirect_stdout(io.StringIO()):
                report = pilot.check()
            self.assertEqual(report['status'], 'needs_review')
            self.assertEqual(report['models']['qwen']['invalid_generated_answers'], 1)

    def test_submission_is_pilot_only_with_four_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp); root = temp/'bench'
            make_inputs(root)
            environment, bindir = shell_environment(temp, root)
            calls_path = temp/'calls.json'
            environment['SBATCH_TEST_LOG'] = str(calls_path)
            sbatch = bindir/'sbatch'
            sbatch.write_text("#!/usr/bin/env python3\nimport json,os,pathlib,sys\np=pathlib.Path(os.environ['SBATCH_TEST_LOG'])\nrows=json.loads(p.read_text()) if p.exists() else []\nrows.append(sys.argv[1:]);p.write_text(json.dumps(rows));print(100+len(rows))\n")
            sbatch.chmod(0o755)
            run = subprocess.run(['bash', 'submit-pilot.sh'], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            calls = json.loads(calls_path.read_text())
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0][-3:], ['local-v2.sbatch', 'qwen', 'pilot'])
            self.assertEqual(calls[1][-3:], ['local-v2.sbatch', 'voxtral', 'pilot'])
            self.assertEqual(calls[2][-1], 'oruk-pilot.sbatch')
            self.assertIn('--dependency=afterok:101:102:103', calls[3])
            self.assertEqual(calls[3][-1], 'score-pilot.sbatch')
            self.assertFalse(any(arg in ['core', 'oruk-core.sbatch', 'score-core.sbatch'] for row in calls for arg in row))
            self.assertEqual(len(list((root/'logs').glob('pilot-submission-*'))), 1)

    def test_submission_requires_prepared_inputs_before_any_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp); root = temp/'bench'
            with contextlib.redirect_stdout(io.StringIO()):staging.stage(root)
            environment, bindir = shell_environment(temp, root)
            calls = temp/'called'
            sbatch = bindir/'sbatch'
            sbatch.write_text('#!/bin/bash\ntouch '+shlex.quote(str(calls))+'\necho 1\n')
            sbatch.chmod(0o755)
            run = subprocess.run(['bash', 'submit-pilot.sh'], cwd=root, env=environment, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('Pilot check stopped', run.stderr)
            self.assertFalse(calls.exists())

    def test_final_pilot_job_scores_and_checks_the_full_synthetic_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp); root = temp/'bench'
            rows, metadata = make_inputs(root)
            make_results(root, rows, metadata)
            environment, bindir = shell_environment(temp, root)
            run = subprocess.run(['bash', 'score-pilot.sbatch'], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn('PILOT CHECK: PASSED', run.stdout)
            self.assertTrue((root/'results/summary-v2-pilot.json').exists())
            self.assertTrue((root/'results/pilot-readiness.json').exists())
            self.assertFalse((root/'results/summary-v2-core.json').exists())

    def test_gpu_job_default_arguments_work_with_older_bash(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp); root = temp/'bench'
            with contextlib.redirect_stdout(io.StringIO()):staging.stage(root)
            environment, bindir = shell_environment(temp, root)
            commands = temp/'python-calls.json'
            environment['PYTHON_TEST_LOG'] = str(commands)
            python = bindir/'python'
            python.write_text("#!/usr/bin/env python3\nimport json,os,pathlib,sys\np=pathlib.Path(os.environ['PYTHON_TEST_LOG'])\nrows=json.loads(p.read_text()) if p.exists() else []\nrows.append(sys.argv[1:]);p.write_text(json.dumps(rows))\n")
            run = subprocess.run(['bash', 'local-v2.sbatch', 'qwen', 'pilot'], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            calls = json.loads(commands.read_text())
            self.assertEqual(calls[0], ['check_experiment2.py', '--gpu'])
            self.assertEqual(calls[1][-4:], ['--scope', 'pilot', '--results-dir', 'results'])


if __name__ == '__main__':
    unittest.main()
