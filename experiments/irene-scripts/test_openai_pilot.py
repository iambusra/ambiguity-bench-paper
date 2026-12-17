"""Frozen, CPU-only OpenAI pilot submission and mocked provider behavior."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import submit_openai_pilot as pilot
import check_prepared
from test_unified_bench import b
from test_answer_parsing import fixture_data
from hf_audio_stream import AudioBytes


class OpenAISubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'openai-pilot'; self.root.mkdir()
        for name in pilot.FILES:
            (self.root/name).write_text('fixture source '+name)
        for folder in ('release-metadata', 'legacy'):
            (self.root/folder).mkdir(); (self.root/folder/'fixture.json').write_text('{}')
        self.output = self.root.parent/'results'; self.calls = []; self.counter = 100
        def command(argv, **kwargs):
            self.calls.append(argv)
            stdout = ''
            if argv[0] == 'sbatch' and '--test-only' not in argv:
                self.counter += 1; stdout = str(self.counter)+';cluster\n'
            return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr='')
        for patcher in [patch.object(pilot, 'ROOT', self.root), patch.object(pilot, 'command', side_effect=command),
                        patch.object(pilot, 'pilot_coverage', return_value={'expanded_trials':76,'unique_requests':76}),
                        patch.dict(os.environ, {'CONDA_DEFAULT_ENV':'experiment2','HF_TOKEN':'fixture-hf',
                                                'OPENAI_API_KEY':'fixture-openai'})]:
            patcher.start(); self.addCleanup(patcher.stop)

    def submit(self):
        with contextlib.redirect_stdout(io.StringIO()):return pilot.submit(self.output)

    def test_cpu_pilot_and_afterany_check_use_frozen_source_without_key_in_record(self):
        result = self.submit()
        jobs = [c for c in self.calls if c[0]=='sbatch' and '--test-only' not in c]
        self.assertEqual(len(jobs), 2)
        self.assertIn('--dependency=afterany:101', jobs[1])
        self.assertTrue(all('--gres' not in part for job in jobs for part in job))
        self.assertEqual(result['max_new_requests'], 76)
        self.assertEqual(jobs[1][-1], 'check')
        self.assertTrue(jobs[1][-2].endswith('openai-pilot.sbatch'))
        preparation = next(c for c in self.calls if '--mode' in c)
        self.assertEqual(preparation[preparation.index('--tracks')+1:preparation.index('--audio-source')],
                         ['audio_reference', 'audio_only'])
        self.assertNotEqual(Path(result['frozen_directory']), self.root)
        marker = (self.output/'openai-pilot-submission.json').read_text()
        self.assertNotIn('fixture-openai', marker); self.assertNotIn('fixture-hf', marker)
        self.assertEqual(sum('--test-only' in c for c in self.calls), 2)
        self.assertFalse(any('--download-models' in c or '--install-missing' in c for c in self.calls))

    def test_duplicate_or_uncertain_submission_cannot_submit_more_paid_work(self):
        self.submit(); previous = len(self.calls)
        with self.assertRaisesRegex(ValueError, 'already exists'):self.submit()
        self.assertEqual(len(self.calls), previous)

    def test_missing_api_key_stops_before_preparation_or_submission(self):
        with patch.dict(os.environ, {'OPENAI_API_KEY':''}):
            with self.assertRaisesRegex(ValueError, 'OPENAI_API_KEY'):self.submit()
        self.assertFalse(self.output.exists()); self.assertFalse(self.calls)


class OpenAIRequestTests(unittest.TestCase):
    def cases(self):
        rows, legacy = b.pilot_sample(*fixture_data())
        return b.make_cases(rows, legacy, pilot.TRACKS)

    def args(self, output):
        return NS(out=output, tracks=pilot.TRACKS, tasks=['interpretation','sarcasm'], mode='run',
                  scope='pilot', audio_source='stream', max_new_calls=76, progress_every=0)

    def test_audio_pilot_never_sends_text_only_requests_and_reproduces_offline(self):
        cases = self.cases()
        self.assertEqual((len(cases), b.request_count(cases)), (76, 76))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (patch.object(b, 'streamed_audio', return_value=(AudioBytes(b'fixture'), 'audio/wav')),
                 patch.object(b, 'Hosted') as provider,
                 patch.object(b, 'Local', side_effect=AssertionError('API pilot must not load local models')),
                 contextlib.redirect_stdout(io.StringIO())):
                def response(prompt, audio, mime, task):
                    self.assertIsNotNone(audio, 'Provider rejects text-only input/output')
                    return {'answer':'A','finished':True,'http_status':200,
                        'model_version':'gpt-audio-1.5','p_a':None,'raw':{'usage':{'total_tokens':3}}}
                provider.return_value.side_effect = response
                b.execute_model(pilot.MODEL, cases, self.args(output), 'fixture')
            self.assertEqual(provider.return_value.call_count, 76)
            predictions = b.read(output/pilot.MODEL/'expanded-predictions.json')
            self.assertEqual(len(predictions), 76)
            args = self.args(output); args.mode = 'score'; args.require_complete = True
            with (patch.object(b, 'Hosted', side_effect=AssertionError('Offline check must not call API')),
                  patch.object(b, 'streamed_audio', side_effect=AssertionError('Offline check must not read audio'))):
                b.execute_model(pilot.MODEL, cases, args, 'fixture')
                self.assertEqual(b.readiness(pilot.MODEL, cases, args)['valid_trials'], 76)
            self.assertEqual(b.read(output/pilot.MODEL/'expanded-predictions.json'), predictions)

    def test_pilot_coverage_keeps_all_categories_views_and_both_orders(self):
        with (patch.object(pilot, 'b', b), patch.object(b, 'load_data', return_value=fixture_data())):
            result = pilot.pilot_coverage()
        self.assertEqual((result['expanded_trials'], result['unique_requests']), (76, 76))
        self.assertEqual(result['not_evaluated_conditions']['text_only']['status'], 'unsupported')
        cases = self.cases()
        for view in b.VIEWS:
            for category in b.CATEGORIES:
                for track in pilot.TRACKS:
                    subset = [c for c in cases if c['task']=='interpretation' and
                              c['row']['view']==view and c['row']['category']==category and c['track']==track]
                    self.assertEqual(len(subset), 4)
                    self.assertEqual({c['order'] for c in subset}, {0, 1})
                    self.assertEqual({c['label'] for c in subset}, {'r1', 'r2'})
        self.assertEqual(sum(c['task']=='sarcasm' for c in cases), 12)

    def test_real_preparation_and_input_checker_accept_exact_audio_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            argv = ['unified_bench.py', '--mode', 'prepare', '--scope', 'pilot',
                    '--models', pilot.MODEL, '--tracks', *pilot.TRACKS,
                    '--audio-source', 'stream', '--out', str(output)]
            with (patch.object(b, 'load_data', return_value=fixture_data()),
                  patch.object(check_prepared, 'b', b),
                  patch.object(sys, 'argv', argv),
                  patch.dict(os.environ, {'OPENAI_API_KEY':'fixture-key'}),
                  contextlib.redirect_stdout(io.StringIO())):
                b.main()
                check_prepared.check([pilot.MODEL], output, checkpoints=False, tracks=pilot.TRACKS)
            with self.assertRaisesRegex(ValueError, 'requires audio input'):
                check_prepared.check([pilot.MODEL], output, checkpoints=False)

    def test_batch_run_and_check_use_identical_tracks_and_check_is_offline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            conda = root/'conda.sh'; conda.write_text('conda() { :; }\n')
            python = root/'python'
            python.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CAPTURE"\n')
            python.chmod(0o755)
            capture = root/'arguments'
            environment = dict(os.environ, PATH=str(root)+os.pathsep+os.environ['PATH'],
                               SLURM_SUBMIT_DIR=str(root), BENCH_CONDA_SH=str(conda),
                               BENCH_UNIFIED_OUT=str(root/'results'), CAPTURE=str(capture))
            script = Path(__file__).with_name('openai-pilot.sbatch')
            for mode in ('run', 'check'):
                with self.subTest(mode=mode):
                    subprocess.run(['bash', str(script), mode], check=True, env=environment)
                    args = capture.read_text().splitlines()
                    self.assertEqual(args[args.index('--mode')+1], mode)
                    self.assertEqual(args[args.index('--tracks')+1:args.index('--out')], pilot.TRACKS)
                    self.assertIn('--require-complete', args)
                    if mode == 'check':
                        self.assertIn('--offline', args)
                        self.assertNotIn('--max-new-calls', args)
                    else:
                        self.assertEqual(args[args.index('--max-new-calls')+1], '76')

    def test_auth_failure_stops_after_one_request_and_retains_error_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (patch.object(b, 'streamed_audio', return_value=(AudioBytes(b'fixture'), 'audio/wav')),
                 patch.object(b, 'Hosted') as provider,
                 contextlib.redirect_stdout(io.StringIO())):
                provider.return_value.return_value = {'answer':'','finished':False,'http_status':401,
                                                       'model_version':None,'raw':{'error':{'code':'invalid_api_key'}}}
                with self.assertRaisesRegex(RuntimeError, 'stopped without retry'):
                    b.execute_model(pilot.MODEL, self.cases(), self.args(output), 'fixture')
            self.assertEqual(provider.return_value.call_count, 1)
            paths = list((output/pilot.MODEL/'receipts').glob('*.json'))
            self.assertEqual(len(paths), 1); self.assertEqual(b.read(paths[0])['status'], 'api_error')

    def test_http_payload_has_audio_input_text_output_and_preserves_usage(self):
        body = {'model':'gpt-audio-1.5','choices':[{'finish_reason':'stop','message':{'content':'A'}}],
                'usage':{'prompt_tokens':10,'completion_tokens':1,'total_tokens':11}}
        post = Mock(return_value=NS(json=lambda:body, status_code=200))
        with (patch.dict(os.environ, {'OPENAI_API_KEY':'fixture-key'}),
             patch.dict(sys.modules, {'requests':NS(post=post)})):
            result = b.Hosted(pilot.MODEL)('Choose A or B.', AudioBytes(b'fixture'), 'audio/wav', 'interpretation')
        payload = post.call_args.kwargs['json']
        self.assertEqual(payload['model'], 'gpt-audio-1.5')
        self.assertEqual(payload['modalities'], ['text']); self.assertFalse(payload['store'])
        self.assertEqual(payload['max_tokens'], 32)
        self.assertEqual(payload['messages'][0]['content'][1]['type'], 'input_audio')
        self.assertIsNone(result['p_a']); self.assertEqual(result['raw']['usage'], body['usage'])


if __name__ == '__main__':unittest.main()
