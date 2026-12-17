"""Realtime protocol, billing isolation and fixed-pilot tests without live calls."""
import base64
import contextlib
import copy
import importlib.util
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

import realtime_adapter as a
import realtime_pilot as p
import submit_realtime_pilot as submit
import export_realtime_pilot as exporter
from hf_audio_stream import AudioBytes
from test_answer_parsing import fixture_data


def response(audio=False, answer='A', status='completed'):
    return {'status':status, 'output':[{'type':'message','role':'assistant',
            'content':[{'type':'output_text','text':answer}]}],
            'usage':{'input_tokens':100+(20 if audio else 0), 'output_tokens':128,
                'input_token_details':{'text_tokens':100,'audio_tokens':20 if audio else 0,'cached_tokens':0},
                'output_token_details':{'text_tokens':1,'reasoning_tokens':127,'audio_tokens':0}}}


class Socket:
    def __init__(self, events):
        self.events = list(events); self.sent = []; self.closed = False
    def send(self, payload):self.sent.append(json.loads(payload))
    def recv(self):
        if not self.events:raise TimeoutError('fixture timeout with fixture-key')
        return json.dumps(self.events.pop(0))
    def settimeout(self, value):pass
    def close(self):self.closed = True


def events(audio=False, **kwargs):
    session = dict(a.session_config(), model=a.MODEL, id='fixture-session')
    return [{'type':'session.created','session':{'model':a.MODEL,'client_secret':'fixture-secret'}},
            {'type':'session.updated','session':session},
            {'type':'response.done','response':response(audio=audio, **kwargs)}]


class RealtimeProtocolTests(unittest.TestCase):
    def call(self, audio=False, stream=None):
        socket = Socket(events(audio) if stream is None else stream)
        factory = Mock(return_value=socket)
        with (patch.dict(os.environ, {'OPENAI_API_KEY':'fixture-key'}),
              patch.dict(sys.modules, {'websocket':NS(create_connection=factory)}),
              patch.object(a, 'pcm_audio', return_value=(b'\x00\x01', {'sha256':'pcm-digest'}))):
            result = a.Realtime()('Exact benchmark prompt', AudioBytes(b'encoded') if audio else None,
                                  'audio/wav' if audio else None, 'interpretation')
        return result, socket, factory

    def test_text_and_native_audio_inputs_keep_identical_text_output_configuration(self):
        for audio in (False, True):
            with self.subTest(audio=audio):
                result, socket, factory = self.call(audio)
                self.assertTrue(result['finished']); self.assertEqual(result['answer'],'A')
                self.assertEqual(result['http_status'],200); self.assertTrue(socket.closed)
                self.assertEqual(factory.call_count,1)
                self.assertEqual([e['type'] for e in socket.sent],['session.update','response.create'])
                config = socket.sent[0]['session']
                self.assertEqual(config['output_modalities'],['text'])
                for setting in ('turn_detection','transcription','noise_reduction'):
                    self.assertIsNone(config['audio']['input'][setting])
                request = socket.sent[1]['response']
                self.assertEqual(request['conversation'],'none')
                self.assertEqual(request['max_output_tokens'],256)
                parts = request['input'][0]['content']
                self.assertEqual(parts[0],{'type':'input_text','text':'Exact benchmark prompt'})
                self.assertEqual(len(parts),2 if audio else 1)
                if audio:self.assertEqual(base64.b64decode(parts[1]['audio']),b'\x00\x01')
                saved = json.dumps(result)
                self.assertNotIn('fixture-key',saved); self.assertNotIn('fixture-secret',saved)
                self.assertNotIn(base64.b64encode(b'\x00\x01').decode(),saved)
                self.assertEqual(result['raw']['response_done']['response']['usage']['output_tokens'],128)

    def test_reasoning_tokens_are_included_in_cost(self):
        self.assertAlmostEqual(a.usage_cost(response()['usage']),(100*4+128*24)/1e6)

    def test_server_error_stops_before_any_response_and_retains_sanitized_diagnostics(self):
        stream = events()[:1]+[{'type':'error','error':{'code':'bad_config','message':'rejected fixture-key'}}]
        result,socket,factory = self.call(stream=stream)
        self.assertEqual(result['http_status'],400)
        self.assertEqual(result['request_outcome'],'not_started')
        self.assertEqual(result['raw']['error']['code'],'bad_config')
        self.assertNotIn('fixture-key',json.dumps(result))
        self.assertEqual(len(socket.sent),1); self.assertEqual(factory.call_count,1)

    def test_timeout_after_transmission_is_uncertain_and_never_retried(self):
        result,socket,factory = self.call(stream=events()[:2])
        self.assertEqual(result['request_outcome'],'uncertain')
        self.assertEqual(result['error_type'],'TimeoutError')
        self.assertEqual(result['http_status'],400); self.assertEqual(factory.call_count,1)
        self.assertEqual(len(socket.sent),2)
        self.assertNotIn('fixture-key',json.dumps(result))

    def test_wrong_session_settings_prevent_a_billable_response(self):
        stream = events(); stream[1]['session']['output_modalities'] = ['audio']
        result,socket,_ = self.call(stream=stream)
        self.assertEqual(result['http_status'],400)
        self.assertEqual(len(socket.sent),1)

    def test_empty_instructions_retained_by_live_server_are_replaced_explicitly(self):
        # Reproduce the captured server behavior: an empty update preserves its
        # voice defaults, whereas an explicit nonempty instruction replaces them.
        class DefaultPreservingSocket(Socket):
            def send(self, payload):
                super().send(payload)
                event = self.sent[-1]
                if event['type'] == 'session.update':
                    session = copy.deepcopy(event['session'])
                    session['model'] = a.MODEL
                    if not session.get('instructions'):
                        session['instructions'] = 'Provider default voice instructions'
                    self.events.insert(0, {'type':'session.updated','session':session})
        def request():
            socket = DefaultPreservingSocket([events()[0],events()[-1]])
            with (patch.dict(os.environ, {'OPENAI_API_KEY':'fixture-key'}),
                  patch.dict(sys.modules, {'websocket':NS(create_connection=Mock(return_value=socket))})):
                return a.Realtime()('Return A or B.',None,None,'interpretation'),socket
        old_config = a.session_config()
        old_config['instructions'] = ''
        with patch.object(a,'session_config',return_value=old_config):
            failed,socket = request()
        self.assertEqual(failed['error_phase'],'configure')
        self.assertEqual(failed['validation_error'],'Server did not apply session setting: instructions')
        self.assertEqual(failed['request_outcome'],'not_started')
        self.assertFalse(any(e['type']=='response.create' for e in socket.sent))
        successful,socket = request()
        self.assertEqual(successful['http_status'],200)
        self.assertEqual(successful['answer'],'A')
        self.assertTrue(socket.sent[0]['session']['instructions'])
        self.assertEqual(sum(e['type']=='response.create' for e in socket.sent),1)

    def test_truncated_answer_remains_unfinished(self):
        result,_,_ = self.call(stream=events(status='incomplete'))
        self.assertEqual(result['http_status'],200)
        self.assertFalse(result['finished'])
        self.assertIsNotNone(result['raw']['response_done']['response']['usage'])

    def test_unexpected_generated_audio_is_not_saved_or_accepted(self):
        stream = events()[:2]+[{'type':'response.output_audio.delta','delta':'forbidden-audio-data'}]
        result,_,_ = self.call(stream=stream)
        self.assertEqual(result['http_status'],400)
        self.assertNotIn('forbidden-audio-data',json.dumps(result))

    def test_handshake_auth_failure_never_exposes_key_or_retries(self):
        class HandshakeError(Exception):
            status_code = 401
        factory = Mock(side_effect=HandshakeError('fixture-key in exception headers'))
        with (patch.dict(os.environ, {'OPENAI_API_KEY':'fixture-key'}),
              patch.dict(sys.modules, {'websocket':NS(create_connection=factory)})):
            result = a.Realtime()('prompt',None,None,'interpretation')
        self.assertEqual(result['http_status'],401)
        self.assertEqual(result['request_outcome'],'not_started')
        self.assertEqual(factory.call_count,1)
        self.assertNotIn('fixture-key',json.dumps(result))


class RealtimePilotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)/'results'
        loader = patch.object(p.b,'load_data',return_value=fixture_data()); loader.start(); self.addCleanup(loader.stop)
        with contextlib.redirect_stdout(io.StringIO()):p.prepare(self.output)
        p.b.save(self.output/'realtime-pilot-submission.json',{'source_sha256':{
            n:p.b.digest((p.ROOT/n).read_bytes()) for n in ('realtime_pilot.py','realtime_adapter.py')}})
        self.calls = []

    def fake(self, prompt, audio, mime, task):
        self.calls.append((prompt,audio is not None,task))
        raw = response(audio=audio is not None)
        return {'answer':'A','finished':True,'model_version':a.MODEL,'http_status':200,'p_a':None,
                'raw':{'response_done':{'type':'response.done','response':raw}}}

    def patches(self, outcome=None):
        stack = contextlib.ExitStack()
        stack.enter_context(p.runtime())
        stack.enter_context(patch.object(a,'Realtime',return_value=outcome or self.fake))
        stack.enter_context(patch.object(p.b,'streamed_audio',return_value=(AudioBytes(b'fixture'),'audio/wav')))
        stack.enter_context(patch.object(p.b,'Local',side_effect=AssertionError('No local model')))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return stack

    def test_smoke_is_reused_and_total_is_100_calls_for_108_balanced_trials(self):
        with self.patches():result = p.run(self.output)
        self.assertEqual(result['valid_trials'],108)
        self.assertEqual(len(self.calls),100)
        self.assertEqual([has_audio for _,has_audio,_ in self.calls[:2]],[False,True])
        self.assertEqual(sum(has_audio for _,has_audio,_ in self.calls),76)
        self.assertTrue(p.b.read(self.output/'smoke.json')['passed'])
        summary = p.b.read(self.output/'usage-summary.json')
        self.assertEqual(sum(g['requests'] for g in summary['by_request_type'].values()),100)
        self.assertEqual(len(list((self.output/a.MODEL/'receipts').glob('*.json'))),100)
        before = {x.name:x.read_bytes() for x in (self.output/a.MODEL/'receipts').glob('*.json')}
        with self.patches(outcome=Mock(side_effect=AssertionError('Check must not call provider'))):
            self.assertEqual(p.run(self.output,checking=True)['valid_trials'],108)
        self.assertEqual(before,{x.name:x.read_bytes() for x in (self.output/a.MODEL/'receipts').glob('*.json')})
        with self.patches():
            with self.assertRaisesRegex(ValueError,'already exist'):p.run(self.output)
        self.assertEqual(len(self.calls),100)
        selection,cases = p.selected()
        for view in p.b.VIEWS:
            for category in p.b.CATEGORIES:
                for track in p.TRACKS:
                    subset = [c for c in cases if c['task']=='interpretation' and c['row']['view']==view
                              and c['row']['category']==category and c['track']==track]
                    self.assertEqual(len(subset),4)
                    self.assertEqual({c['label'] for c in subset},{'r1','r2'})
                    self.assertEqual({c['order'] for c in subset},{0,1})

    def test_auth_failure_stops_at_first_smoke_call_with_receipt_retained(self):
        failure = Mock(return_value={'answer':'','finished':False,'model_version':None,
                       'http_status':401,'p_a':None,'raw':{'error':{'code':'unauthorized'}}})
        with self.patches(outcome=failure):
            with self.assertRaisesRegex(RuntimeError,'stopped without retry'):p.run(self.output)
        self.assertEqual(failure.call_count,1)
        self.assertFalse(p.b.read(self.output/'smoke.json')['passed'])
        receipts = list((self.output/a.MODEL/'receipts').glob('*.json'))
        self.assertEqual(len(receipts),1)
        self.assertEqual(p.b.read(receipts[0])['status'],'api_error')

    def test_invalid_smoke_output_does_not_start_rest_of_pilot(self):
        invalid = Mock(return_value={'answer':'not an option','finished':True,'model_version':a.MODEL,
                       'http_status':200,'p_a':None,'raw':{'response_done':{'response':response()}}})
        with self.patches(outcome=invalid):
            with self.assertRaisesRegex(RuntimeError,'compatibility check failed'):p.run(self.output)
        self.assertEqual(invalid.call_count,2)
        self.assertFalse(p.b.read(self.output/'smoke.json')['passed'])


class RealtimeSubmissionTests(unittest.TestCase):
    def test_frozen_cpu_submission_is_bounded_and_duplicate_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'source';root.mkdir();out=root.parent/'out'
            for name in submit.FILES:(root/name).write_text('fixture source')
            for folder in ('release-metadata','legacy'):
                (root/folder).mkdir();(root/folder/'fixture.json').write_text('{}')
            calls=[]
            with patch.object(p.b,'load_data',return_value=fixture_data()):selection,cases=p.selected()
            def command(argv,**kwargs):
                calls.append(argv)
                if argv[0] != 'sbatch':p.b.save(out/'selection.json',selection)
                return NS(stdout='101;cluster\n')
            with (patch.object(submit,'ROOT',root),patch.object(p,'dependencies'),
                  patch.object(p,'selected',return_value=(selection,cases)),
                  patch.object(submit,'command',side_effect=command),
                  patch.dict(os.environ,{'CONDA_DEFAULT_ENV':'experiment2','HF_TOKEN':'fixture-hf',
                                         'OPENAI_API_KEY':'fixture-key'}),
                  contextlib.redirect_stdout(io.StringIO())):
                record=submit.submit(out)
                previous=len(calls)
                with self.assertRaisesRegex(ValueError,'already exists'):submit.submit(out)
                self.assertEqual(len(calls),previous)
            self.assertEqual(record['max_provider_responses'],100)
            self.assertTrue(record['smoke_included_in_pilot'])
            self.assertNotIn('fixture-key',json.dumps(record));self.assertNotIn('fixture-hf',json.dumps(record))
            jobs=[c for c in calls if c[0]=='sbatch' and '--test-only' not in c]
            self.assertEqual(len(jobs),2);self.assertIn('--dependency=afterany:101',jobs[1])
            self.assertFalse(any('--gres' in part for job in jobs for part in job))
            self.assertNotEqual(record['frozen_directory'],str(root))

    def test_both_batch_modes_use_experiment2_and_correct_frozen_runner(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            conda = root/'conda.sh';conda.write_text('conda() { :; }\n')
            python = root/'python'
            python.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$CAPTURE"\n');python.chmod(0o755)
            capture = root/'arguments'
            env = dict(os.environ,PATH=str(root)+os.pathsep+os.environ['PATH'],
                       SLURM_SUBMIT_DIR=str(root),BENCH_CONDA_SH=str(conda),
                       BENCH_REALTIME_OUT=str(root/'out'),CAPTURE=str(capture))
            for mode in ('run','check'):
                subprocess.run(['bash',str(p.ROOT/'realtime-pilot.sbatch'),mode],check=True,env=env)
                self.assertEqual(capture.read_text().splitlines(),
                                 ['-u','realtime_pilot.py',mode,'--out',str(root/'out')])

    def test_export_keeps_partial_receipts_source_and_previous_results_unchanged(self):
        import zipfile
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'realtime-pilot';root.mkdir()
            output=root.parent/'unified-results/gpt-realtime21-pilot-v2';output.mkdir(parents=True)
            frozen=root.parent/'frozen';frozen.mkdir();(frozen/'runner.py').write_bytes(b'exact code')
            p.b.save(output/'realtime-pilot-submission.json',{'frozen_directory':str(frozen),
                     'source_sha256':{'runner.py':p.b.digest(b'exact code')}})
            receipt=output/a.MODEL/'receipts/one.json';p.b.save(receipt,{'status':'api_error'})
            original=receipt.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):archive=exporter.export(root)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(z.read(a.MODEL+'/receipts/one.json'),original)
                self.assertEqual(z.read('frozen-source/runner.py'),b'exact code')
            before=archive.read_bytes()
            with self.assertRaisesRegex(ValueError,'already exists'):exporter.export(root)
            self.assertEqual(archive.read_bytes(),before);self.assertEqual(receipt.read_bytes(),original)


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ('numpy','scipy','soundfile')),
                     'Optional local audio libraries unavailable; live smoke verifies cluster conversion')
class PCMConversionTests(unittest.TestCase):
    def test_resampling_preserves_duration_frequency_and_records_little_endian_transport(self):
        import numpy as np
        import soundfile as sf
        for rate in (16000,22050,44100):
            wave=.25*np.sin(2*np.pi*400*np.arange(rate)/rate)
            buffer=io.BytesIO();sf.write(buffer,wave,rate,format='WAV',subtype='PCM_16')
            pcm,info=a.pcm_audio(buffer.getvalue())
            decoded=np.frombuffer(pcm,dtype='<i2')
            self.assertLessEqual(abs(len(decoded)-24000),1)
            crossings=np.count_nonzero((decoded[:-1]<=0)&(decoded[1:]>0))
            self.assertLessEqual(abs(crossings-400),1)
            self.assertEqual(info['sample_rate'],24000)
            self.assertAlmostEqual(info['seconds'],1,places=3)


if __name__ == '__main__':unittest.main()
