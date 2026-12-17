"""Exercise submission, import, bounded test, resume, scoring and export offline."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import zipfile

import realtime_full as full
import submit_realtime_full as original_submit
import realtime_reliability as reliable
import realtime_run as run
import test_realtime_full as fixtures


def address_error():
    return {'answer': '', 'finished': False, 'http_status': 400,
            'http_status_origin': 'synthetic stop signal for WebSocket error',
            'error_type': 'WebSocketAddressException', 'error_phase': 'connect',
            'validation_error': None, 'request_outcome': 'not_started', 'raw': {}}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for name in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo',
                     'subprocess.run', 'subprocess.Popen'):
            self.stack.enter_context(patch(name, side_effect=AssertionError('No external access')))
        self.stack.enter_context(patch.object(reliable.time, 'sleep'))
        self.fixture = fixtures.RealtimeFullTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        _, old_stack = self.fixture.submit_setup()
        self.stack.enter_context(old_stack)
        self.old = original_submit.launch(self.fixture.out)
        with self.fixture.runtime():
            self.assertEqual(full.worker(self.fixture.out, 0, 1), 0)
        normal = self.fixture.provider
        self.old_failures = 0
        calls = [0]
        def fail(*args):
            calls[0] += 1
            if calls[0] == 3:
                self.old_failures += 1
                self.fixture.calls.append(('old_address_error', False, 'interpretation'))
                return address_error()
            return normal(*args)
        self.fixture.provider = fail
        with self.fixture.runtime():
            with self.assertRaises(RuntimeError):
                full.worker(self.fixture.out, 1, 1)
        self.fixture.provider = normal
        self.failure = next(p for p in (self.fixture.out / 'workers/001' / run.MODEL / 'receipts').glob('*.json')
                            if run.read(p)['status'] == 'api_error')
        self.output = self.fixture.root.parent / 'resumable'
        self.scheduler = []
        self.counter = 4000
        self.active = ''
        self.ambiguous = False
        self.stack.enter_context(patch.object(run, 'command', side_effect=self.command))
        self.stack.enter_context(patch.dict(sys.modules, {'websocket': NS(create_connection=Mock(
            side_effect=AssertionError('No real provider socket')))}))

    def command(self, args, **kwargs):
        self.scheduler.append(args)
        if args[0] == 'squeue':
            return NS(stdout=self.active)
        if '--test-only' in args:
            return NS(stdout='')
        self.counter += 1
        return NS(stdout='uncertain' if self.ambiguous else str(self.counter) + ';cluster\n')

    def launch_test(self):
        return run.launch('test', self.output, self.fixture.out, True, self.failure.stem)

    def runtime(self):
        stack = contextlib.ExitStack()
        stack.enter_context(self.fixture.runtime())
        control = run.read(self.output / 'full-run.json')
        stack.enter_context(patch.object(full, 'ROOT', Path(control['frozen_directory'])))
        return stack

    def snapshot(self, root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}

    def test_whole_workflow_reuses_original_data_and_scores_then_exports(self):
        before = self.snapshot(self.fixture.out)
        old_calls = len(self.fixture.calls)
        control = self.launch_test()
        self.assertEqual(len(self.fixture.calls), old_calls)
        self.assertEqual(len([c for c in self.scheduler if c[0] == 'sbatch' and '--test-only' not in c]), 1)
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)
        report = run.read(self.output / 'test-report.json')
        self.assertEqual(report['reserved_api_attempts'], 20)
        self.assertEqual(report['paused_answers_verified_unchanged'], 5)
        self.assertEqual(report['completed_answer_repeats'], 0)
        self.assertEqual(len(self.fixture.calls) - old_calls, 20)
        test_answers = self.snapshot(self.output / 'workers')
        budget = run.read(self.output / 'workers/001' / run.MODEL / 'reliability-budget.json')
        self.assertEqual(budget['extra_attempts'], 1)  # The original failed request is a repeated attempt.
        run.launch('resume', self.output)
        with self.runtime():
            self.assertEqual(run.work(self.output, 'full'), 0)
        self.assertEqual(len(self.fixture.calls), 101)  # 100 final answers and one old failed connection.
        for name, payload in test_answers.items():
            if '/receipts/' in name or '/reliability-attempts/' in name:
                self.assertEqual((self.output / 'workers' / name).read_bytes(), payload)
        self.assertEqual(self.snapshot(self.fixture.out), before)
        final = run.read(self.output / 'campaign-readiness.json')[run.MODEL]
        self.assertTrue(final['collection_complete'])
        self.assertEqual(final['valid_trials'], 108)
        budget_after = run.read(self.output / 'workers/001' / run.MODEL / 'reliability-budget.json')
        self.assertGreater(budget_after['reserved_calls'], budget['reserved_calls'])
        self.assertEqual(budget_after['extra_attempts'], budget['extra_attempts'])
        count = len(self.scheduler)
        run.launch('resume', self.output)
        self.assertFalse(any(c[0] == 'sbatch' for c in self.scheduler[count:]))
        archive = self.output.parent / 'results.zip'
        with self.runtime():
            run.export(self.output, archive)
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            self.assertIn('frozen-source/realtime_run.py', names)
            self.assertIn('frozen-source/realtime_reliability.py', names)
            self.assertIn('prior-failures/001/' + self.failure.name, names)
            self.assertEqual(len([name for name in names if '/receipts/' in name]), 100)
            self.assertTrue(any('/reliability-attempts/' in name for name in names))
        self.assertEqual(self.snapshot(self.fixture.out), before)

    def test_same_test_command_does_not_submit_twice_or_increase_call_cap(self):
        self.launch_test()
        self.active = '4001\n'
        with self.assertRaisesRegex(reliable.NeedsReview, 'active job'):
            self.launch_test()
        self.active = ''
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)
        before = len(self.fixture.calls)
        self.launch_test()
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)
        self.assertEqual(len(self.fixture.calls), before)
        self.assertEqual(run.read(self.output / 'workers/001' / run.MODEL / 'reliability-budget.json')['reserved_calls'], 20)

    def test_source_active_or_uncertain_submission_prevents_duplicate_work(self):
        self.active = '1001_0\n'
        with self.assertRaisesRegex(reliable.NeedsReview, 'active'):
            self.launch_test()
        self.assertFalse(self.output.exists())
        self.active = ''
        self.ambiguous = True
        with self.assertRaisesRegex(reliable.NeedsReview, 'Slurm response'):
            self.launch_test()
        with self.assertRaisesRegex(reliable.NeedsReview, 'Uncertain Slurm'):
            self.launch_test()

    def test_full_resume_is_blocked_until_test_passes(self):
        self.launch_test()
        with self.assertRaisesRegex(reliable.NeedsReview, 'must pass'):
            run.launch('resume', self.output)

    def test_test_interruption_resumes_same_output_without_resetting_attempt_budget(self):
        self.launch_test()
        with self.runtime():
            original = full.b.streamed_audio
            calls = [0]
            def fetch(*args):
                calls[0] += 1
                if calls[0] >= 3:
                    raise TimeoutError('simulated HF read failure')
                return original(*args)
            with patch.object(full.b, 'streamed_audio', side_effect=fetch):
                with self.assertRaises(TimeoutError):
                    run.work(self.output, 'test')
        partial = self.snapshot(self.output / 'workers')
        self.launch_test()
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)
        self.assertEqual(run.read(self.output / 'test-report.json')['reserved_api_attempts'], 20)
        for name, payload in partial.items():
            if '/receipts/' in name or '/reliability-attempts/' in name:
                self.assertEqual((self.output / 'workers' / name).read_bytes(), payload)

    def test_full_interruption_resumes_same_output_without_repeating_saved_requests(self):
        self.launch_test()
        with self.runtime():
            run.work(self.output, 'test')
        run.launch('resume', self.output)
        with self.runtime():
            original = full.b.streamed_audio
            calls = [0]
            def fetch(*args):
                calls[0] += 1
                if calls[0] > 2:
                    raise TimeoutError('simulated HF read failure')
                return original(*args)
            with patch.object(full.b, 'streamed_audio', side_effect=fetch):
                with self.assertRaises(TimeoutError):
                    run.work(self.output, 'full')
        partial = self.snapshot(self.output / 'workers')
        run.launch('resume', self.output)
        with self.runtime():
            self.assertEqual(run.work(self.output, 'full'), 0)
        self.assertEqual(len(self.fixture.calls), 101)
        for name, payload in partial.items():
            if '/receipts/' in name or '/reliability-attempts/' in name:
                self.assertEqual((self.output / 'workers' / name).read_bytes(), payload)

    def test_legacy_v3_imported_worker_zero_requires_no_report_or_lock(self):
        root = self.fixture.out / 'workers/000'
        receipts = list((root / run.MODEL / 'receipts').glob('*.json'))
        run.write(root / 'seed.json', {'saved': len(receipts), 'expected': len(receipts),
            'prior_failures': {}, 'receipt_sha256': {p.stem: run.sha(p) for p in receipts}})
        (root / run.MODEL / 'worker-readiness.json').unlink()
        (root / run.MODEL / 'worker.lock').unlink()
        self.launch_test()
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)

    def test_partial_import_is_idempotent_after_a_storage_interruption(self):
        self.launch_test()
        original = run.keep
        calls = [0]
        def interrupted(source, target, payload=None):
            if 'receipts' in Path(target).parts:
                calls[0] += 1
                if calls[0] == 4:
                    raise OSError('simulated import interruption')
            return original(source, target, payload)
        before = len(self.fixture.calls)
        with self.runtime(), patch.object(run, 'keep', side_effect=interrupted):
            with self.assertRaises(OSError):
                run.work(self.output, 'test')
        self.assertEqual(len(self.fixture.calls), before)
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)

    def test_progress_reads_only_small_status_files(self):
        self.launch_test()
        with self.runtime():
            run.work(self.output, 'test')
        before = self.snapshot(self.output)
        real_read = run.read
        def small_only(path):
            self.assertNotIn('receipts', Path(path).parts)
            return real_read(path)
        with patch.object(run, 'read', side_effect=small_only):
            run.progress(self.output)
        self.assertEqual(self.snapshot(self.output), before)

    def test_promotion_is_idempotent_and_keeps_retry_and_call_counters(self):
        self.launch_test()
        with self.runtime():
            run.work(self.output, 'test')
        budget_path = self.output / 'workers/001' / run.MODEL / 'reliability-budget.json'
        before = run.read(budget_path)
        run.promote(self.output)
        run.promote(self.output)
        after = run.read(budget_path)
        self.assertIsNone(after['config']['max_calls'])
        self.assertEqual(before['reserved_calls'], after['reserved_calls'])
        self.assertEqual(before['extra_attempts'], after['extra_attempts'])

    def test_transient_api_timeout_is_retained_and_test_cap_includes_its_repeat(self):
        self.launch_test()
        original = self.fixture.provider
        calls = [0]
        def transient_timeout(*args):
            calls[0] += 1
            if calls[0] == 6:
                self.fixture.calls.append(('uncertain_timeout', True, 'interpretation'))
                return dict(address_error(), error_type='TimeoutError', error_phase='response',
                            request_outcome='uncertain')
            return original(*args)
        self.fixture.provider = transient_timeout
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 0)
        self.fixture.provider = original
        report = run.read(self.output / 'test-report.json')
        self.assertEqual(report['reserved_api_attempts'], 20)
        self.assertEqual(report['final_test_answers'], 19)
        run.launch('resume', self.output)
        with self.runtime():
            self.assertEqual(run.work(self.output, 'full'), 0)
        self.assertEqual(len(self.fixture.calls), 102)

    def test_invalid_test_answer_is_final_and_blocks_full_expansion(self):
        self.launch_test()
        normal = self.fixture.provider
        calls = [0]
        def invalid(*args):
            result = normal(*args)
            calls[0] += 1
            if calls[0] == 1:
                result['answer'] = 'unparseable output'
            return result
        self.fixture.provider = invalid
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 75)
        self.fixture.provider = normal
        report = run.read(self.output / 'test-report.json')
        self.assertEqual(report['status'], 'needs_review')
        self.assertEqual(report['status_counts']['invalid_output'], 1)
        with self.assertRaisesRegex(reliable.NeedsReview, 'must pass'):
            run.launch('resume', self.output)
        before = len(self.fixture.calls)
        self.launch_test()
        with self.runtime():
            self.assertEqual(run.work(self.output, 'test'), 75)
        self.assertEqual(len(self.fixture.calls), before)


if __name__ == '__main__':
    unittest.main()
