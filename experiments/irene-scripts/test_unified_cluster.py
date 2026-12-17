"""Exercise the new prepare/run/check and submission paths with mocked inference."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from test_unified_bench import b
from test_balanced_pilot import sample_data


class LifecycleTests(unittest.TestCase):
    def test_balanced_prepare_offline_run_resume_and_check(self):
        rows, legacy=sample_data()
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'results'
            base=['unified_bench.py','--scope','pilot','--audio-source','cache','--models','gpt-audio-1.5','--out',str(out)]
            sf=NS(write=lambda buffer,*a,**kw:buffer.write(b'converted-audio'))
            with patch.object(b,'load_data',return_value=(rows,legacy)),patch.object(b,'original_audio',return_value=b'original'),patch.object(b,'decode_wave',return_value=[0.]*1600),patch.dict(sys.modules,{'soundfile':sf}),patch.dict(os.environ,{}),patch.object(b,'OFFLINE',False),contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys,'argv',base+['--mode','prepare']):b.main()
                self.assertTrue((out/'prepared.json').exists())
                with patch.object(b,'Hosted') as factory,patch.object(b,'original_audio',side_effect=AssertionError('No source download in offline inference')):
                    factory.return_value.return_value={'answer':'A','finished':True,'http_status':200,'model_version':'fixed-test-version'}
                    with patch.object(sys,'argv',base+['--mode','run','--offline','--require-complete']):b.main()
                    calls=factory.return_value.call_count
                    self.assertGreater(calls,0)
                    self.assertEqual(calls,b.request_count(b.make_cases(*b.pilot_sample(rows,legacy),b.TRACKS)))
                    with patch.object(sys,'argv',base+['--mode','run','--offline','--require-complete']):b.main()
                    self.assertEqual(factory.return_value.call_count,calls)
                with patch.object(b,'Hosted',side_effect=AssertionError('Scoring must not load adapters')):
                    with patch.object(sys,'argv',base+['--mode','check','--offline']):b.main()
            result=b.read(out/'gpt-audio-1.5/readiness.json')
            self.assertEqual(result['valid_trials'],108)
            scores=b.read(out/'gpt-audio-1.5/scores.json')['results']
            for view in b.VIEWS:
                for track in b.TRACKS:
                    report=scores[f'interpretation/{track}/{view}']
                    self.assertEqual(set(report['category_accuracy']),set(b.CATEGORIES))
                    self.assertEqual(report['expected_order_trials'],16)

    def test_audio_marker_survives_interrupted_model_download(self):
        rows,legacy=sample_data()
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            out=Path(temp)/'results'
            argv=['unified_bench.py','--mode','prepare','--scope','pilot','--audio-source','cache','--models','qwen2.5-omni','--out',str(out),'--download-models']
            def prepared(row,task,directory):
                directory.mkdir(parents=True,exist_ok=True)
                return directory/'fixture.wav','audio/wav'
            def killed(*args,**kwargs):
                self.assertTrue((out/'prepared.json').exists())
                self.assertEqual(b.read(out/'prepared.json')['selection_digest'],b.digest(b.read(out/'selection.json')))
                raise KeyboardInterrupt('simulated external interruption')
            with patch.object(sys,'argv',argv),patch.object(b,'load_data',return_value=(rows,legacy)),patch.object(b,'prepare_audio',side_effect=prepared),patch.object(b.shard_table,'cache_clear') as release,patch.dict(sys.modules,{'huggingface_hub':NS(snapshot_download=killed)}):
                with self.assertRaises(KeyboardInterrupt):b.main()
                release.assert_called_once()
            self.assertTrue((out/'prepared.json').exists())
            self.assertFalse((out/'model-downloads/qwen2.5-omni.json').exists())

    def test_inference_requires_explicit_model_selection(self):
        with patch.object(sys,'argv',['unified_bench.py','--mode','run','--out','unused']),contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):b.main()

    def test_planning_never_initializes_model_adapters(self):
        with patch.object(sys,'argv',['unified_bench.py','--mode','plan','--scope','pilot','--out','unused']),patch.object(b,'load_data',return_value=sample_data()),patch.object(b,'Hosted',side_effect=AssertionError('No hosted adapter in plan')),patch.object(b,'Local',side_effect=AssertionError('No Torch/model imports in plan')),contextlib.redirect_stdout(io.StringIO()):
            b.main()


class DependencyTests(unittest.TestCase):
    def helper(self):
        spec=importlib.util.spec_from_file_location('dependency_helper',Path(__file__).with_name('check_dependencies.py'))
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        return helper

    def test_presence_check_uses_metadata_only(self):
        helper=self.helper()
        with patch.object(helper.md,'version',return_value='installed'),patch.object(b,'Local',side_effect=AssertionError('No model imports')):
            versions,missing=helper.inspect(helper.requirements(['qwen2.5-omni','phi4']))
        self.assertFalse(missing);self.assertIn('pyarrow',versions);self.assertIn('peft',versions)

    def test_dependency_install_rejects_replacing_torch_before_install(self):
        helper=self.helper()
        with tempfile.TemporaryDirectory() as temp,contextlib.chdir(temp),contextlib.redirect_stdout(io.StringIO()):
            def command(argv,**kw):
                if '--report' in argv:
                    Path(argv[argv.index('--report')+1]).write_text(json.dumps({'install':[{'metadata':{'name':'torch'}}]}))
            dist=NS(metadata={'Name':'torch','Version':'2.2.0'})
            with patch.object(helper.md,'distributions',return_value=[dist]),patch.object(helper.subprocess,'run',side_effect=command) as run:
                with self.assertRaisesRegex(RuntimeError,'replacing an installed package'):
                    helper.install(['pyarrow>=14'])
                self.assertEqual(run.call_count,1)


class SubmissionTests(unittest.TestCase):
    def test_models_are_explicit_and_qwen3_gets_two_gpus(self):
        source=Path(__file__).parent
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);bindir=root/'bin';bindir.mkdir()
            for path in source.glob('*.sbatch'):shutil.copy2(path,root/path.name)
            shutil.copy2(source/'submit-unified-pilot.sh',root/'submit-unified-pilot.sh')
            for name in ['check_dependencies.py','check_prepared.py']:(root/name).write_text('# prechecks tested independently\n')
            python=bindir/'python';python.write_text('#!/bin/sh\nexit 0\n');python.chmod(0o755)
            sbatch=bindir/'sbatch';sbatch.write_text("#!/usr/bin/env python3\nimport json,os,pathlib,sys\np=pathlib.Path(os.environ['SBATCH_TEST_LOG']);x=json.loads(p.read_text()) if p.exists() else [];x.append(sys.argv[1:]);p.write_text(json.dumps(x));print(100+len(x))\n");sbatch.chmod(0o755)
            environment=dict(os.environ,HF_TOKEN='fixture-token',PATH=str(bindir)+os.pathsep+os.environ['PATH'],SBATCH_TEST_LOG=str(root/'calls.json'))
            run=subprocess.run(['bash','submit-unified-pilot.sh'],cwd=root,env=environment,text=True,capture_output=True)
            self.assertNotEqual(run.returncode,0);self.assertFalse((root/'calls.json').exists())
            run=subprocess.run(['bash','submit-unified-pilot.sh','qwen2.5-omni','phi4','qwen3-omni','gpt-audio-1.5'],cwd=root,env=environment,text=True,capture_output=True)
            self.assertEqual(run.returncode,0,run.stderr)
            calls=json.loads((root/'calls.json').read_text())
            self.assertEqual(len(calls),5)
            self.assertIn('--gres=gpu:2',calls[2]);self.assertIn('--mem=128G',calls[2])
            self.assertEqual(calls[3][-2], 'unified-hosted.sbatch')
            self.assertIn('--dependency=afterany:101:102:103:104',calls[-1])
            self.assertEqual(calls[-1][-5:],['unified-score.sbatch','qwen2.5-omni','phi4','qwen3-omni','gpt-audio-1.5'])


if __name__=='__main__':unittest.main()
