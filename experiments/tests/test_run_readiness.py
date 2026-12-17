"""Behavioral regression checks; no GPU, audio libraries, or network required."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import shlex
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

e = module('readiness_runner', 'outputs/core-update/experiment.py')
env = module('environment_helper', 'scripts/check_experiment2.py')
staging = module('cluster_staging', 'scripts/stage_cluster.py')
HASH = 'a' * 64


def local_result(rid, model='qwen', order=0):
    score = .8 if rid == 'b' else .2
    a = score if order == 0 else 1-score
    return {'id': rid, 'model': model, 'order': order, 'protocol': e.PROTOCOL,
            'checkpoint_revision': e.REVISIONS[model], 'audio_sha256': HASH,
            'answer_probabilities': {'A': a, 'B': 1-a}, 'sarcasm_score': score,
            'answer_token_mass': .95, 'raw_text': 'A' if a > .5 else 'B',
            'prediction': 'sarcastic' if score > .5 else 'genuine',
            'audio_input_shapes': {'input_features': [1, 128, 3000], 'feature_attention_mask': [1, 3000]}}


def provider_result(rid, model='resonance1', cost=.001, revision='version-A'):
    score = .8 if rid == 'b' else .2
    raw = {'usage': {'billable_seconds': 1, 'estimated_cost_usd': cost},
           'styles': ['sarcastic'] if score > .5 else [],
           'segments': [{'scores': {'sarcastic': score}}],
           'labels': ['sarcastic'] if score > .5 else [], 'scores': {'sarcastic': score},
           'model_revision': revision, 'calibration_revision': 'calibration-A'}
    return {'id': rid, 'model': model, 'request_id': rid+'-'+model, 'http_status': 200,
            'audio_sha256': HASH, 'raw': raw}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        p = patch.object(e, 'ROOT', self.root); p.start(); self.addCleanup(p.stop)
        p = patch.object(e, 'RESULTS_OVERRIDE', None); p.start(); self.addCleanup(p.stop)
        self.rows = [{'id': rid, 'sha256': 'b'*64} for rid in ['a', 'b']]
        e.save(self.root/'data/inputs.json', self.rows)
        e.save(self.root/'data/core.json', ['a', 'b'])
        e.save(self.root/'data/pilot.json', [])
        e.save(self.root/'data/gold.json', [{'id': rid, 'pair': 'pair', 'label': label,
                'split': 'primary', 'sentence': 'sentence', 'speaker_group': 'speaker'}
                for rid, label in [('a', 'genuine'), ('b', 'sarcastic')]])
        self.meta = {rid: {'prepared_sha256': HASH, 'seconds': .2} for rid in ['a', 'b']}
        for rid in ['a', 'b']:
            (self.root/'audio').mkdir(exist_ok=True)
            (self.root/'audio'/f'{rid}.wav').write_bytes(b'mocked audio')

    def fill_results(self):
        for row in self.rows:
            rid = row['id']
            for model in ['resonance1', 'resonance2']:
                e.save(self.root/'results'/model/f'{rid}.json', provider_result(rid, model))
            for model in ['qwen', 'voxtral']:
                for order in [0, 1]:
                    e.save(self.root/'results/v2'/model/f'{rid}-{order}.json', local_result(rid, model, order))

    def score(self, complete=True):
        with contextlib.redirect_stdout(io.StringIO()):
            e.score(NS(scope='core', require_complete=complete))

    def test_strict_score_refuses_missing_results_without_writing_summary(self):
        with self.assertRaisesRegex(RuntimeError, 'Incomplete results'):
            self.score()
        self.assertFalse((self.root/'results/summary-v2-core.json').exists())

    def test_partial_diagnostic_remains_available(self):
        self.score(False)
        summary = e.read(self.root/'results/summary-v2-core.json')
        self.assertEqual(summary['qwen/primary_all/main_order_averaged_score']['score_coverage'], 0)

    def test_strict_score_accepts_complete_valid_comparison(self):
        self.fill_results(); self.score()
        summary = e.read(self.root/'results/summary-v2-core.json')
        self.assertEqual(summary['qwen/primary_all/main_order_averaged_score']['auroc'], 1)
        self.assertEqual(summary['resonance1/primary_all/order-None']['score_coverage'], 2)

    def test_tampered_results_rejected(self):
        changes = {'id': 'wrong', 'model': 'voxtral', 'order': 1,
                   'checkpoint_revision': 'wrong', 'audio_sha256': 'wrong',
                   'sarcasm_score': float('nan'), 'answer_probabilities': {'A': .3, 'B': .3},
                   'answer_token_mass': 2, 'prediction': 'sarcastic', 'audio_input_shapes': {}}
        for field, value in changes.items():
            with self.subTest(field=field):
                result = local_result('a'); result[field] = value
                with self.assertRaises(RuntimeError):
                    e.validate_result(result, 'a', 'qwen', 0, self.meta, e.REVISIONS['qwen'])

    def test_wrong_audio_hash_rejected_even_when_well_formed(self):
        result = local_result('a'); result['audio_sha256'] = 'c'*64
        with self.assertRaisesRegex(RuntimeError, 'Audio hash mismatch'):
            e.validate_result(result, 'a', 'qwen', 0, self.meta)

    def test_mixed_checkpoints_rejected_during_scoring(self):
        self.fill_results()
        path = self.root/'results/v2/qwen/a-0.json'
        result = e.read(path); result['checkpoint_revision'] = 'f'*40; e.save(path, result)
        with self.assertRaisesRegex(RuntimeError, 'Mixed checkpoint'):
            self.score()

    def test_mixed_runtime_results_rejected(self):
        self.fill_results()
        path = self.root/'results/v2/qwen/a-0.json'
        result = e.read(path); result['runtime'] = {'python': 'other'}; e.save(path, result)
        with self.assertRaisesRegex(RuntimeError, 'Mixed checkpoint or runtime'):
            self.score()

    def test_cross_model_audio_mismatch_rejected(self):
        self.fill_results()
        for order in [0, 1]:
            path = self.root/'results/v2/qwen'/f'a-{order}.json'
            result = e.read(path); result['audio_sha256'] = 'c'*64; e.save(path, result)
        with self.assertRaisesRegex(RuntimeError, 'different prepared audio'):
            self.score()

    def test_scoring_refuses_mixed_provider_revisions(self):
        self.fill_results()
        path = self.root/'results/resonance2/b.json'
        result = e.read(path); result['raw']['model_revision'] = 'version-B'; e.save(path, result)
        with self.assertRaisesRegex(RuntimeError, 'revision mismatch'):
            self.score()

    def test_strict_scoring_rejects_provider_abstention(self):
        self.fill_results()
        path = self.root/'results/resonance2/a.json'
        result = e.read(path); result['raw']['abstained'] = True; e.save(path, result)
        with self.assertRaisesRegex(RuntimeError, 'abstained/no score'):
            self.score()

    def test_missing_gold_record_rejected(self):
        e.save(self.root/'data/gold.json', e.read(self.root/'data/gold.json')[:1])
        with self.assertRaisesRegex(RuntimeError, 'reference IDs differ'):
            self.score()

    def test_nan_is_not_a_comparable_pair_score(self):
        gold = e.read(self.root/'data/gold.json')
        result = e.metrics(list(zip(gold, [{'sarcasm_score': float('nan')}, {'sarcasm_score': .8}])))
        self.assertEqual(result['ranking_pairs'], 0)

    def test_local_runtime_mismatch_stops_before_loading_checkpoints(self):
        spec = {'repo': e.MODELS['qwen'], 'revision': e.REVISIONS['qwen']}
        e.save(self.root/'data/model-lock.json', {name: {'repo': repo, 'revision': e.REVISIONS[name]} for name, repo in e.MODELS.items()})
        e.save(self.root/'results/v2/qwen/run-config.json', {'protocol': e.PROTOCOL, 'model': spec, 'runtime': {'old': 'runtime'}})
        class NoLoad:
            @staticmethod
            def from_pretrained(*a, **kw): raise AssertionError('No checkpoint should be loaded')
        fake = {'torch': NS(manual_seed=lambda seed: None), 'soundfile': NS(),
                'transformers': NS(AutoProcessor=NoLoad, Qwen2AudioForConditionalGeneration=NoLoad, VoxtralForConditionalGeneration=NoLoad)}
        with patch.dict(sys.modules, fake), patch.object(e, 'validate_audio', return_value=self.meta), patch.object(e, 'local_runtime', return_value={'new': 'runtime'}):
            with self.assertRaisesRegex(RuntimeError, 'Runtime/checkpoint changed'):
                e.local(NS(scope='core', model='qwen'))

    def test_incomplete_legacy_local_cache_cannot_be_extended(self):
        e.save(self.root/'data/model-lock.json', {name: {'repo': repo, 'revision': e.REVISIONS[name]} for name, repo in e.MODELS.items()})
        e.save(self.root/'results/v2/qwen/a-0.json', local_result('a'))
        class NoLoad:
            @staticmethod
            def from_pretrained(*a, **kw): raise AssertionError('No checkpoint should be loaded')
        fake = {'torch': NS(manual_seed=lambda seed: None), 'soundfile': NS(),
                'transformers': NS(AutoProcessor=NoLoad, Qwen2AudioForConditionalGeneration=NoLoad, VoxtralForConditionalGeneration=NoLoad)}
        with patch.dict(sys.modules, fake), patch.object(e, 'validate_audio', return_value=self.meta), patch.object(e, 'local_runtime', return_value={'new': 'runtime'}):
            with self.assertRaisesRegex(RuntimeError, 'Cannot extend legacy'):
                e.local(NS(scope='core', model='qwen'))

    @contextlib.contextmanager
    def api(self, cost=.05, missing_usage=False):
        calls = []
        class Response:
            ok = True; status_code = 200
            def __init__(self, body): self.body = body
            def json(self): return self.body
            def raise_for_status(self): pass
        class Session:
            def __init__(self): self.headers = {}
            def get(self, url, **kw):
                calls.append(('get', url))
                return Response({'approved': True} if url.endswith('/access') else {'rates': [{'model': 'oruk-resonance', 'task': 'style', 'usd_per_audio_minute': .1}]})
            def post(self, url, **kw):
                calls.append(('post', url))
                body = provider_result('a', cost=cost)['raw']
                if missing_usage: body.pop('usage')
                return Response(body)
        fake_requests = NS(Session=Session, RequestException=OSError)
        with patch.dict(sys.modules, {'requests': fake_requests}), patch.object(e, 'validate_audio', return_value=self.meta), patch.dict('os.environ', {'ORUK_API_KEY': 'test-placeholder'}), contextlib.redirect_stdout(io.StringIO()):
            yield calls

    def oruk(self, model='resonance1'):
        e.oruk(NS(scope='core', model=model))

    def test_successful_api_run_resumes_without_further_requests(self):
        with self.api(cost=.001) as calls:
            self.oruk()
            first = list(calls)
            self.oruk()
            self.assertEqual(calls, first)
        self.assertEqual(sum(k == 'post' for k, _ in calls), 2)
        self.assertTrue(all(r['status'] == 'completed' for r in e.read(self.root/'results/oruk-ledger-v2.json')['requests']))

    def test_unaccounted_other_model_cache_blocks_new_spending(self):
        e.save(self.root/'results/resonance2/a.json', provider_result('a', 'resonance2'))
        with self.api() as calls:
            with self.assertRaisesRegex(RuntimeError, 'missing from spending ledger'):
                self.oruk()
        self.assertEqual(calls, [])

    def test_overcost_blocks_resume_and_preserves_charge(self):
        with self.api() as calls:
            with self.assertRaisesRegex(RuntimeError, 'cost exceeds'):
                self.oruk()
            with self.assertRaisesRegex(RuntimeError, 'billing review'):
                self.oruk()
        self.assertEqual(sum(k == 'post' for k, _ in calls), 1)
        ledger = e.read(self.root/'results/oruk-ledger-v2.json')
        self.assertEqual(ledger['requests'][0]['reserved_usd'], .05)
        self.assertEqual(ledger['requests'][0]['status'], 'billing_review')

    def test_malformed_usage_blocks_resume(self):
        with self.api(missing_usage=True) as calls:
            with self.assertRaisesRegex(RuntimeError, 'invalid provider usage'):
                self.oruk()
            with self.assertRaisesRegex(RuntimeError, 'billing review'):
                self.oruk()
        self.assertEqual(sum(k == 'post' for k, _ in calls), 1)

    def test_old_completed_undercharge_reconciled_before_network(self):
        response = provider_result('a', cost=.05)
        e.save(self.root/'results/resonance1/a.json', response)
        e.save(self.root/'results/oruk-ledger-v2.json', {'cap_usd': 50., 'requests': [
            {'id': 'a', 'model': 'resonance1', 'request_id': response['request_id'], 'status': 'completed', 'reserved_usd': .01}]})
        with self.api() as calls:
            with self.assertRaisesRegex(RuntimeError, 'billing review'):
                self.oruk()
        self.assertEqual(calls, [])
        self.assertEqual(e.read(self.root/'results/oruk-ledger-v2.json')['requests'][0]['reserved_usd'], .05)

    def test_cached_provider_drift_stops_before_any_network_call(self):
        for rid, version in [('a', 'version-A'), ('b', 'version-B')]:
            e.save(self.root/'results/resonance2'/f'{rid}.json', provider_result(rid, 'resonance2', revision=version))
        with self.api() as calls:
            with self.assertRaisesRegex(RuntimeError, 'revision mismatch'):
                self.oruk('resonance2')
        self.assertEqual(calls, [])

    def test_pending_request_blocks_before_network(self):
        e.save(self.root/'results/oruk-ledger-v2.json', {'cap_usd': 50., 'requests': [
            {'status': 'pending', 'reserved_usd': .02}]})
        with self.api() as calls:
            with self.assertRaisesRegex(RuntimeError, 'Uncertain request'):
                self.oruk()
        self.assertEqual(calls, [])

    def test_new_output_directory_still_uses_shared_spending_guard(self):
        e.save(self.root/'results/oruk-ledger-v2.json', {'cap_usd': 50., 'requests': [
            {'status': 'billing_review', 'reserved_usd': .05}]})
        with patch.object(e, 'RESULTS_OVERRIDE', self.root/'different-results'), self.api() as calls:
            with self.assertRaisesRegex(RuntimeError, 'billing review'):
                self.oruk()
        self.assertEqual(calls, [])
        self.assertFalse((self.root/'different-results/oruk-ledger-v2.json').exists())


class PrepareTests(unittest.TestCase):
    def test_interruption_recovers_and_reuses_only_verified_clips(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'data').mkdir(); (root/'audio').mkdir()
            raw_ids = ['original-a', 'original-b']
            ids = [hashlib.sha256(r.encode()).hexdigest()[:20] for r in raw_ids]
            sources = []
            for i in range(2):
                path = root/f'source{i}.wav'; path.write_bytes(f'source-{i}'.encode()); sources.append(path)
            manifest = root/'manifest.json'
            e.save(manifest, {'data_revision': 'audio-revision', 'recordings': [
                {'id': raw_ids[i], 'audio_sha256': e.digest(sources[i]), 'hf_path': f'source{i}'} for i in range(2)]})
            e.save(root/'data/provenance.json', {'dataset': 'mock', 'manifest_path': 'manifest', 'manifest_revision': 'manifest-revision', 'manifest_sha256': e.digest(manifest), 'audio_revision': 'audio-revision'})
            rows = [{'id': ids[i], 'sha256': e.digest(sources[i])} for i in range(2)]
            downloads = []; fail = [True]
            def download(repo, path, **kw):
                if path == 'manifest': return str(manifest)
                downloads.append(path)
                if path == 'source1' and fail[0]:
                    fail[0] = False; raise OSError('simulated interruption')
                return str(sources[int(path[-1])])
            class Wave:
                def mean(self, axis): return self
                def __len__(self): return 1600
            def write(path, wave, rate, **kw): Path(path).write_bytes(b'valid prepared mock WAV')
            sf = NS(read=lambda *a, **kw: (Wave(), 16000), write=write,
                    info=lambda p: NS(samplerate=16000, channels=1, frames=1600, subtype='PCM_16'))
            modules = {'huggingface_hub': NS(hf_hub_download=download), 'soundfile': sf,
                       'numpy': NS(isfinite=lambda wave: NS(all=lambda: True)),
                       'scipy': NS(), 'scipy.signal': NS(resample_poly=lambda *a: None)}
            # A leftover partial WAV without trusted metadata must be regenerated.
            (root/'audio'/f'{ids[0]}.wav').write_bytes(b'partial')
            with patch.object(e, 'ROOT', root), patch.object(e, 'selected', return_value=rows), patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(OSError, 'simulated interruption'):
                    e.prepare(NS(scope='core', download_models=False))
                metadata = e.read(root/'data/audio-metadata.json')
                self.assertEqual([r['id'] for r in metadata], ids[:1])
                self.assertEqual((root/'audio'/f'{ids[0]}.wav').read_bytes(), b'valid prepared mock WAV')
                e.prepare(NS(scope='core', download_models=False))
                self.assertEqual(len(e.validate_audio(rows)), 2)
                self.assertEqual(downloads.count('source0'), 1)
                # A changed WAV is regenerated even when metadata still exists.
                (root/'audio'/f'{ids[0]}.wav').write_bytes(b'corrupt')
                e.prepare(NS(scope='core', download_models=False))
                self.assertEqual(downloads.count('source0'), 2)
                self.assertEqual(e.read(root/'data/model-lock.json')['qwen']['revision'], e.REVISIONS['qwen'])


class EnvironmentTests(unittest.TestCase):
    def test_default_setup_does_not_import_runtime_or_scan_whole_environment(self):
        present = {'torch': '2.2.0', **{name: 'existing' for name in env.MISSING_DEFAULTS}}
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            with patch.dict('os.environ', {'CONDA_DEFAULT_ENV': 'experiment2'}), patch.object(sys, 'argv', ['check_experiment2.py', '--install-missing', '--snapshot-dir', temp]), patch.object(env, 'required_versions', return_value=present), patch.object(env.md, 'requires', return_value=[]), patch.object(env, 'installed_versions') as full_scan, patch.object(env, 'verify_runtime') as runtime, patch.object(env, 'install_missing') as install, patch.object(env.subprocess, 'run') as command:
                env.main()
                full_scan.assert_not_called()
                runtime.assert_not_called()
                install.assert_not_called()
                command.assert_not_called()

    def test_interrupt_does_not_trigger_a_cleanup_metadata_scan(self):
        present = {'torch': '2.2.0', **{name: 'existing' for name in env.MISSING_DEFAULTS}}
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            with patch.dict('os.environ', {'CONDA_DEFAULT_ENV': 'experiment2'}), patch.object(sys, 'argv', ['check_experiment2.py', '--gpu', '--snapshot-dir', temp]), patch.object(env, 'required_versions', return_value=present), patch.object(env.md, 'requires', return_value=[]), patch.object(env, 'verify_runtime', side_effect=KeyboardInterrupt), patch.object(env, 'installed_versions') as full_scan:
                with self.assertRaises(KeyboardInterrupt):
                    env.main()
                full_scan.assert_not_called()

    def test_missing_torch_is_never_installed_automatically(self):
        with self.assertRaisesRegex(RuntimeError, 'No Torch/CUDA replacement'):
            env.install_targets({})

    def test_only_absent_direct_packages_are_requested(self):
        present = {'torch': '2.2.0', **{name: 'existing' for name in env.MISSING_DEFAULTS}}
        present.pop('soundfile')
        with patch.object(env.md, 'requires', return_value=[]):
            self.assertEqual(env.install_targets(present), ['soundfile==0.13.1'])

    def test_resolver_replacement_stops_before_installation(self):
        with tempfile.TemporaryDirectory() as temp:
            def run(command, **kw):
                if '--report' in command:
                    report = Path(command[command.index('--report')+1])
                    report.write_text(json.dumps({'install': [{'metadata': {'name': 'torch'}}]}))
            with patch.object(env.subprocess, 'run', side_effect=run) as runner:
                with self.assertRaisesRegex(RuntimeError, 'replace installed packages'):
                    env.install_missing({'torch': '2.2.0'}, ['soundfile==0.13.1'], Path(temp))
                self.assertEqual(runner.call_count, 1)

    def test_installed_versions_are_constrained_for_dry_run_and_install(self):
        with tempfile.TemporaryDirectory() as temp:
            seen = []
            def run(command, **kw):
                constraints = Path(command[command.index('--constraint')+1]).read_text()
                seen.append(constraints)
                if '--report' in command:
                    Path(command[command.index('--report')+1]).write_text(json.dumps({'install': [{'metadata': {'name': 'soundfile'}}]}))
            with patch.object(env.subprocess, 'run', side_effect=run), patch.object(env, 'installed_versions', return_value={'torch': '2.2.0', 'soundfile': '0.13.1'}):
                env.install_missing({'torch': '2.2.0'}, ['soundfile==0.13.1'], Path(temp))
            self.assertEqual(seen, ['torch==2.2.0\n', 'torch==2.2.0\n'])


class StagingTests(unittest.TestCase):
    def test_stage_preserves_runtime_files_and_rejects_changed_metadata(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)/'bench'; staging.stage(root)
            self.assertTrue((root/'check_experiment2.py').exists())
            self.assertTrue((root/'data/core.json').exists())
            e.save(root/'results/oruk-ledger-v2.json', {'do': 'not touch'})
            e.save(root/'data/model-lock.json', {'existing': 'lock'})
            staging.stage(root)
            self.assertEqual(e.read(root/'data/model-lock.json'), {'existing': 'lock'})
            self.assertEqual(e.read(root/'results/oruk-ledger-v2.json'), {'do': 'not touch'})
            (root/'experiment.py').write_text('old runner')
            (root/'data/core.json').write_text('[]')
            with self.assertRaisesRegex(RuntimeError, 'data/core.json'):
                staging.stage(root, True)
            self.assertEqual((root/'experiment.py').read_text(), 'old runner')


class ClusterCommandTests(unittest.TestCase):
    def test_submission_preserves_dependency_chain(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)/'bench'; staging.stage(root)
            bindir = Path(temp)/'bin'; bindir.mkdir()
            sbatch = bindir/'sbatch'
            sbatch.write_text("#!/usr/bin/env python3\nimport json,os,pathlib,sys\np=pathlib.Path(os.environ['SBATCH_TEST_LOG'])\nrows=json.loads(p.read_text()) if p.exists() else []\nrows.append(sys.argv[1:]);p.write_text(json.dumps(rows));print(100+len(rows))\n")
            sbatch.chmod(0o755)
            log = Path(temp)/'calls.json'
            environment = dict(os.environ, PATH=str(bindir)+os.pathsep+os.environ['PATH'], ORUK_API_KEY='test-placeholder', SBATCH_TEST_LOG=str(log))
            run = subprocess.run(['bash', 'submit-core.sh'], cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            calls = json.loads(log.read_text())
            self.assertEqual(len(calls), 6)
            self.assertIn('--dependency=afterok:101', calls[2])
            self.assertIn('--dependency=afterok:102', calls[3])
            self.assertIn('--dependency=afterok:103:104:105', calls[5])
            self.assertEqual(len(list((root/'logs').glob('core-submission-*'))), 1)

    def test_staged_final_job_fails_for_missing_outputs(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)/'bench'; staging.stage(root)
            conda = Path(temp)/'conda.sh'; conda.write_text('conda() { :; }\n')
            bindir = Path(temp)/'bin'; bindir.mkdir()
            python = bindir/'python'; python.write_text('#!/bin/bash\nexec '+shlex.quote(sys.executable)+' "$@"\n'); python.chmod(0o755)
            environment = dict(os.environ, PATH=str(bindir)+os.pathsep+os.environ['PATH'], BENCH_CONDA_SH=str(conda), SLURM_SUBMIT_DIR=str(root), BENCH_RESULTS_DIR='results/new-run')
            run = subprocess.run(['bash', 'score-core.sbatch'], cwd=root, env=environment, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn('Incomplete results', run.stderr)
            self.assertFalse((root/'results/new-run/summary-v2-core.json').exists())


if __name__ == '__main__':
    unittest.main()
