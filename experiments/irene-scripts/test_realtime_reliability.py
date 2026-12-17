"""Fault injection through the qualified adapter and candidate resumable worker.

All network and scheduler access is prohibited. Socket traffic is scripted;
this is offline evidence, not a claim about live cluster availability.
"""
import contextlib
import copy
import errno
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import realtime_adapter as adapter
import realtime_reliability as r
from test_realtime_pilot import Socket, events
import test_realtime_full as full_fixtures
import realtime_full as full


def good(answer='A', finished=True):
    return {'answer': answer, 'finished': finished, 'http_status': 200,
            'model_version': adapter.MODEL, 'raw': {}}


def transient(uncertain=False):
    return {'answer': '', 'finished': False, 'http_status': 400,
            'http_status_origin': 'synthetic stop signal for WebSocket error',
            'error_type': 'TimeoutError', 'validation_error': None,
            'error_phase': 'response' if uncertain else 'connect',
            'request_outcome': 'uncertain' if uncertain else 'not_started', 'raw': {}}


class OfflineCase(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        for target in ('socket.socket', 'socket.create_connection', 'socket.getaddrinfo',
                       'subprocess.run', 'subprocess.Popen'):
            stack.enter_context(patch(target, side_effect=AssertionError('External access prohibited')))
        stack.enter_context(patch.object(r.time, 'sleep'))
        stack.enter_context(patch.dict(os.environ, {'OPENAI_API_KEY': 'offline-test-key'}))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / 'worker'
        self.identity = {'manifest': 'fixture', 'prompt': 'Exact prompt', 'task': 'interpretation'}

    def engine(self, **kwargs):
        return r.RequestRunner(self.directory, **kwargs)

    def run_request(self, engine, provider, **kwargs):
        return engine.run(self.identity, lambda: None, provider,
                          lambda receipt: receipt['answer'] in ('A', 'B'), **kwargs)


class AdapterFaultTests(OfflineCase):
    def test_transport_fault_matrix_recovers_through_actual_adapter(self):
        class WebSocketAddressException(Exception):
            pass
        class Handshake503(Exception):
            status_code = 503
        class EmptySocket(Socket):
            def recv(self):
                return super().recv() if self.events else ''
        scenarios = {
            'address_setup': WebSocketAddressException('resolver failure'),
            'http_503': Handshake503('service unavailable'),
            'network_unreachable': OSError(errno.ENETUNREACH, 'network unreachable'),
            'empty_connect_close': EmptySocket([]),
            'empty_configure_close': EmptySocket(events()[:1]),
            'empty_response_close': EmptySocket(events()[:2]),
            'response_timeout': Socket(events()[:2]),
            'server_error_event': Socket(events()[:2] + [{'type': 'error', 'error': {
                'type': 'server_error', 'code': 'server_error', 'message': 'temporary failure'}}]),
        }
        for name, first in scenarios.items():
            with self.subTest(fault=name), tempfile.TemporaryDirectory() as folder:
                healthy = Socket(events())
                factory = Mock(side_effect=[first, healthy] if isinstance(first, Exception)
                               else [first, healthy])
                # Mock's iterable side_effect raises exception instances.
                fake = NS(create_connection=factory)
                with patch.dict(sys.modules, {'websocket': fake}):
                    engine = r.RequestRunner(Path(folder), allow_uncertain=True)
                    provider = r.ObservedRealtime(adapter.Realtime())
                    receipt = engine.run(self.identity, lambda: None,
                        lambda _: provider('Exact prompt', None, None, 'interpretation'),
                        lambda result: result['answer'] == 'A')
                self.assertEqual(receipt['status'], 'ok')
                self.assertEqual(factory.call_count, 2)
                self.assertEqual(len(list((Path(folder) / 'reliability-attempts').glob('*/*.response.json'))), 2)
                self.assertEqual(sum(event['type'] == 'response.create' for event in healthy.sent), 1)

    def test_real_handshake_code_is_retained_and_authentication_is_fatal(self):
        for status in (400, 401, 403, 404):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder:
                error = type('Handshake', (Exception,), {'status_code': status})('private headers')
                factory = Mock(side_effect=error)
                with patch.dict(sys.modules, {'websocket': NS(create_connection=factory)}):
                    provider = r.ObservedRealtime(adapter.Realtime())
                    engine = r.RequestRunner(Path(folder), allow_uncertain=True)
                    with self.assertRaises(r.NeedsReview):
                        engine.run(self.identity, lambda: None,
                            lambda _: provider('Exact prompt', None, None, 'interpretation'), lambda _: True)
                self.assertEqual(factory.call_count, 1)
                result = r.read(next((Path(folder) / 'reliability-attempts').glob('*/*.response.json')))
                self.assertEqual(result['transport_observation']['http_status'], status)
                self.assertNotIn('private headers', json.dumps(result))

    def test_provider_quota_configuration_and_model_version_errors_remain_fatal(self):
        values = [dict(transient(), raw={'error': {'type': 'invalid_request_error', 'code': 'bad_config'}}),
                  dict(transient(), raw={'error': {'type': 'rate_limit_error', 'code': 'insufficient_quota'}}),
                  dict(good(), model_version='unexpected-model')]
        for i, result in enumerate(values):
            with self.subTest(result=result):
                identity = dict(self.identity, prompt=str(i))
                provider = Mock(return_value=result)
                with self.assertRaises(r.NeedsReview):
                    self.engine().run(identity, lambda: None, provider, lambda _: True)
                self.assertEqual(provider.call_count, 1)

    def test_observation_never_changes_config_or_request_events(self):
        plain, observed = Socket(events()), Socket(events())
        factory = Mock(side_effect=[plain, observed])
        with patch.dict(sys.modules, {'websocket': NS(create_connection=factory)}):
            original = adapter.Realtime()('Exact prompt', None, None, 'interpretation')
            candidate = r.ObservedRealtime(adapter.Realtime())('Exact prompt', None, None, 'interpretation')
        self.assertEqual(candidate, original)
        self.assertEqual(observed.sent, plain.sent)

    def test_native_audio_events_and_conversion_are_identical_to_qualified_adapter(self):
        from hf_audio_stream import AudioBytes
        plain, observed = Socket(events(audio=True)), Socket(events(audio=True))
        factory = Mock(side_effect=[plain, observed])
        with (patch.dict(sys.modules, {'websocket': NS(create_connection=factory)}),
              patch.object(adapter, 'pcm_audio', return_value=(b'\x00\x01', {'sha256': 'fixture-pcm'}))):
            args = ('Exact prompt', AudioBytes(b'fixture-audio'), 'audio/wav', 'interpretation')
            original = adapter.Realtime()(*args)
            candidate = r.ObservedRealtime(adapter.Realtime())(*args)
        self.assertEqual(candidate, original)
        self.assertEqual(observed.sent, plain.sent)


class PersistenceTests(OfflineCase):
    def test_failed_final_commit_retries_storage_without_repeating_provider(self):
        original = r._publish
        failures = []
        def fail_once(path, payload, exclusive):
            if Path(path).parent.name == 'receipts' and not failures:
                failures.append(True)
                raise OSError(errno.EIO, 'simulated NFS failure')
            return original(path, payload, exclusive)
        provider = Mock(return_value=good())
        with patch.object(r, '_publish', side_effect=fail_once):
            self.assertEqual(self.run_request(self.engine(), provider)['status'], 'ok')
        self.assertEqual(provider.call_count, 1)

    def test_persistent_commit_failure_recovers_saved_answer_on_restart_without_api_call(self):
        original = r._publish
        def unavailable(path, payload, exclusive):
            if Path(path).parent.name == 'receipts':
                raise OSError(errno.EIO, 'simulated NFS outage')
            return original(path, payload, exclusive)
        provider = Mock(return_value=good())
        engine = self.engine()
        with patch.object(r, '_publish', side_effect=unavailable):
            with self.assertRaises(r.StorageUnavailable):
                self.run_request(engine, provider)
        self.assertEqual(provider.call_count, 1)
        no_call = Mock(side_effect=AssertionError('No duplicate inference'))
        self.assertEqual(self.run_request(self.engine(), no_call)['status'], 'ok')
        self.assertEqual(no_call.call_count, 0)

    def test_interruption_after_response_journal_recovers_without_api_call(self):
        original = r._publish
        def interrupt(path, payload, exclusive):
            if Path(path).parent.name == 'receipts':
                raise KeyboardInterrupt()
            return original(path, payload, exclusive)
        with patch.object(r, '_publish', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_request(self.engine(), Mock(return_value=good()))
        no_call = Mock(side_effect=AssertionError('No duplicate inference'))
        self.assertEqual(self.run_request(self.engine(), no_call)['status'], 'ok')
        no_call.assert_not_called()

    def test_failed_start_commit_prevents_any_provider_call(self):
        original = r._publish
        def unavailable(path, payload, exclusive):
            if str(path).endswith('.started.json'):
                raise OSError(errno.EIO, 'simulated NFS outage')
            return original(path, payload, exclusive)
        provider = Mock(return_value=good())
        with patch.object(r, '_publish', side_effect=unavailable):
            with self.assertRaises(r.StorageUnavailable):
                self.run_request(self.engine(), provider)
        provider.assert_not_called()
        self.assertEqual(self.run_request(self.engine(), provider)['status'], 'ok')
        self.assertEqual(provider.call_count, 1)

    def test_attempt_and_canonical_records_cannot_be_overwritten(self):
        self.run_request(self.engine(), Mock(return_value=good()))
        before = {str(p): p.read_bytes() for p in self.directory.rglob('*.json')}
        no_call = Mock(side_effect=AssertionError('Saved answer must be reused'))
        self.run_request(self.engine(), no_call)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.directory.rglob('*.json')})
        path = next((self.directory / 'receipts').glob('*.json'))
        with self.assertRaises(r.NeedsReview):
            r.write(path, {'changed': True}, exclusive=True)
        self.assertEqual(path.read_bytes(), before[str(path)])

    def test_exception_diagnostics_are_retained_without_credentials(self):
        provider = Mock(side_effect=ValueError('secret-token-in-error'))
        with self.assertRaises(r.NeedsReview):
            self.run_request(self.engine(), provider)
        result = r.read(next((self.directory / 'reliability-attempts').glob('*/*.response.json')))
        self.assertEqual(result['error_type'], 'ValueError')
        self.assertNotIn('secret-token-in-error', json.dumps(result))

    def test_orphaned_response_journal_blocks_transmission(self):
        folder = self.directory / 'reliability-attempts' / r.digest(self.identity)
        r.write(folder / '001.response.json', {'request_identity': self.identity, 'status': 'ok'}, exclusive=True)
        provider = Mock(return_value=good())
        with self.assertRaises(r.NeedsReview):
            self.run_request(self.engine(), provider)
        provider.assert_not_called()


class RetryAndResumeTests(OfflineCase):
    def test_input_read_retries_before_creating_a_provider_attempt(self):
        fetch = Mock(side_effect=[TimeoutError(), TimeoutError(), None])
        provider = Mock(return_value=good())
        self.engine().run(self.identity, fetch, provider, lambda _: True)
        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(len(list(self.directory.glob('reliability-attempts/*/*.started.json'))), 1)

    def test_exhausted_input_read_resumes_in_same_directory_without_review_or_paid_retry(self):
        provider = Mock(return_value=good())
        with self.assertRaises(TimeoutError):
            self.engine().run(self.identity, Mock(side_effect=TimeoutError()), provider, lambda _: True)
        provider.assert_not_called()
        self.assertEqual(self.run_request(self.engine(), provider)['status'], 'ok')
        self.assertEqual(provider.call_count, 1)

    def test_input_authentication_and_hash_errors_are_not_retried(self):
        class HFUnauthorized(Exception):
            response = NS(status_code=401)
        for error in (HFUnauthorized(), ValueError('hash mismatch')):
            fetch = Mock(side_effect=error)
            provider = Mock(return_value=good())
            with self.assertRaises(type(error)):
                self.engine().run(self.identity, fetch, provider, lambda _: True)
            fetch.assert_called_once()
            provider.assert_not_called()

    def test_http_503_input_failure_retries_without_spending_provider_budget(self):
        class HFUnavailable(Exception):
            response = NS(status_code=503)
        fetch = Mock(side_effect=[HFUnavailable(), None])
        provider = Mock(return_value=good())
        engine = self.engine()
        engine.run(self.identity, fetch, provider, lambda _: True)
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(engine.budget['reserved_calls'], 1)

    def test_uncertain_crash_requires_review_unless_explicitly_allowed(self):
        provider = Mock(side_effect=KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.run_request(self.engine(), provider)
        next_provider = Mock(return_value=good())
        with self.assertRaises(r.NeedsReview):
            self.run_request(self.engine(), next_provider)
        next_provider.assert_not_called()

    def test_approved_uncertain_crash_retry_has_durable_bounded_attempts(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_request(self.engine(allow_uncertain=True), Mock(side_effect=KeyboardInterrupt()))
        provider = Mock(return_value=good())
        receipt = self.run_request(self.engine(allow_uncertain=True), provider)
        self.assertEqual(receipt['status'], 'ok')
        self.assertEqual(provider.call_count, 1)
        budget = r.read(self.directory / 'reliability-budget.json')
        self.assertEqual(budget['reserved_calls'], 2)
        self.assertEqual(budget['extra_attempts'], 1)
        starts = list(self.directory.glob('reliability-attempts/*/*.started.json'))
        self.assertEqual(len(starts), 2)

    def test_uncertain_repeat_exhaustion_preserves_both_attempts_and_advances(self):
        engine = self.engine(allow_uncertain=True)
        provider = Mock(return_value=transient(uncertain=True))
        self.assertEqual(self.run_request(engine, provider)['status'], 'unresolved')
        self.assertEqual(provider.call_count, 2)
        result = engine.run(dict(self.identity, prompt='Next request'), lambda: None,
                            Mock(return_value=good()), lambda _: True)
        self.assertEqual(result['status'], 'ok')

    def test_wrong_invalid_and_incomplete_answers_are_final_without_retry(self):
        engine = self.engine(allow_uncertain=True)
        for i, response in enumerate((good('B'), good('unparseable'), good('', finished=False))):
            provider = Mock(return_value=response)
            identity = dict(self.identity, prompt=str(i))
            result = engine.run(identity, lambda: None, provider, lambda x: x['answer'] in ('A', 'B'))
            self.assertEqual(result['status'], 'ok' if i == 0 else 'invalid_output')
            engine.run(identity, lambda: None, provider, lambda _: True)
            self.assertEqual(provider.call_count, 1)

    def test_durable_call_cap_includes_retries_and_survives_restart(self):
        engine = self.engine(allow_uncertain=True, max_calls=2)
        self.run_request(engine, Mock(side_effect=[transient(), good()]))
        next_provider = Mock(return_value=good())
        restarted = self.engine(allow_uncertain=True, max_calls=2)
        with self.assertRaises(r.CallLimit):
            restarted.run(dict(self.identity, prompt='Next request'), lambda: None, next_provider, lambda _: True)
        next_provider.assert_not_called()
        with self.assertRaises(r.NeedsReview):
            self.engine(allow_uncertain=True, max_calls=3)

    def test_extra_budget_is_carried_and_stays_bounded_across_restarts(self):
        engine = self.engine(carried_extra=19)
        provider = Mock(return_value=transient())
        self.assertEqual(self.run_request(engine, provider)['status'], 'unresolved')
        self.assertEqual(provider.call_count, 2)
        restarted = self.engine()
        self.assertEqual(restarted.budget['extra_attempts'], 20)
        no_call = Mock(return_value=good())
        self.assertEqual(self.run_request(restarted, no_call)['status'], 'unresolved')
        no_call.assert_not_called()

    def test_consecutive_failure_circuit_survives_restart(self):
        engine = self.engine()
        for i in range(3):
            engine.run(dict(self.identity, prompt=str(i)), lambda: None,
                       Mock(return_value=transient()), lambda _: True)
        no_call = Mock(return_value=good())
        with self.assertRaises(r.CircuitOpen):
            self.engine().run(dict(self.identity, prompt='fourth'), lambda: None, no_call, lambda _: True)
        no_call.assert_not_called()

    def test_imported_failure_requires_reviewed_class_and_counts_as_an_existing_attempt(self):
        provider = Mock(return_value=good())
        with self.assertRaises(r.NeedsReview):
            self.run_request(self.engine(), provider, prior={'reason': 'unreviewed'})
        provider.assert_not_called()
        self.assertEqual(self.run_request(self.engine(), provider, prior={
            'reason': 'transport_failed_before_response_create'})['status'], 'ok')
        self.assertEqual(self.engine().budget['extra_attempts'], 1)


class PartitionTests(OfflineCase):
    def setUp(self):
        super().setUp()
        self.fixture = full_fixtures.RealtimeFullTests(methodName='runTest')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        control = self.fixture.prepare()
        candidate = Path(r.__file__)
        shutil.copy2(candidate, self.fixture.root / candidate.name)
        control['source_sha256'][candidate.name] = full.b.digest(candidate.read_bytes())
        full.b.save(self.fixture.out / 'full-run.json', control)
        self.fake_ws = NS(create_connection=Mock(side_effect=AssertionError('No network')))

    def test_complete_partition_resume_and_original_scoring_preserve_all_answers(self):
        with self.fixture.runtime(), patch.dict(sys.modules, {'websocket': self.fake_ws}):
            self.assertEqual(r.run_partition(full, self.fixture.out, 0), 0)
            self.assertEqual(r.run_partition(full, self.fixture.out, 1), 0)
            before = self.fixture.receipts()
            calls = copy.deepcopy(self.fixture.calls)
            self.assertEqual(r.run_partition(full, self.fixture.out, 1), 0)
            self.assertEqual(self.fixture.calls, calls)
            self.assertEqual(full.check(self.fixture.out), 0)
        self.assertEqual(len(self.fixture.calls), 100)
        self.assertEqual(before, self.fixture.receipts())
        self.assertEqual(full.b.read(self.fixture.out / full.MODEL / 'readiness.json')['valid_trials'], 108)

    def test_partition_input_failure_resumes_same_output_and_preserves_saved_answers(self):
        original = full.b.streamed_audio
        with self.fixture.runtime(), patch.dict(sys.modules, {'websocket': self.fake_ws}):
            real_stream = full.b.streamed_audio
            calls = [0]
            def fetch(*args):
                calls[0] += 1
                if calls[0] >= 3:
                    raise TimeoutError('simulated HF interruption')
                return real_stream(*args)
            with patch.object(full.b, 'streamed_audio', side_effect=fetch):
                with self.assertRaises(TimeoutError):
                    r.run_partition(full, self.fixture.out, 1)
            before = self.fixture.receipts()
            self.assertTrue(before)
            self.assertEqual(r.run_partition(full, self.fixture.out, 1), 0)
            self.assertEqual(r.run_partition(full, self.fixture.out, 0), 0)
        self.assertEqual(len(self.fixture.calls), 100)
        for name, data in before.items():
            self.assertEqual((self.fixture.out / name).read_bytes(), data)

    def test_partition_call_cap_cannot_be_bypassed_by_restarting(self):
        with self.fixture.runtime(), patch.dict(sys.modules, {'websocket': self.fake_ws}):
            self.assertEqual(r.run_partition(full, self.fixture.out, 1, max_calls=2), 75)
            self.assertEqual(r.run_partition(full, self.fixture.out, 1, max_calls=2), 75)
        self.assertEqual(len(self.fixture.calls), 2)

    def test_graceful_pause_then_resume_uses_only_missing_requests(self):
        with self.fixture.runtime(), patch.dict(sys.modules, {'websocket': self.fake_ws}):
            self.assertEqual(r.run_partition(full, self.fixture.out, 1, pause_after_calls=3), 75)
            self.assertEqual(len(self.fixture.calls), 3)
            before = self.fixture.receipts()
            self.assertEqual(r.run_partition(full, self.fixture.out, 1), 0)
            self.assertEqual(r.run_partition(full, self.fixture.out, 0), 0)
        self.assertEqual(len(self.fixture.calls), 100)
        for name, data in before.items():
            self.assertEqual((self.fixture.out / name).read_bytes(), data)

    def test_unrecorded_candidate_source_blocks_before_any_provider_call(self):
        control = full.b.read(self.fixture.out / 'full-run.json')
        control['source_sha256'].pop('realtime_reliability.py')
        full.b.save(self.fixture.out / 'full-run.json', control)
        with self.fixture.runtime():
            with self.assertRaisesRegex(r.NeedsReview, 'not recorded'):
                r.run_partition(full, self.fixture.out, 1)
        self.assertFalse(self.fixture.calls)

    def test_concurrent_worker_lock_blocks_before_any_provider_call(self):
        import fcntl
        path = self.fixture.out / 'workers/001' / full.MODEL / 'worker.lock'
        with path.open('a') as lock, self.fixture.runtime():
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                r.run_partition(full, self.fixture.out, 1)
        self.assertFalse(self.fixture.calls)


if __name__ == '__main__':
    unittest.main()
