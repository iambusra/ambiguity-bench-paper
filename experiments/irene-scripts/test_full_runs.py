"""Full-run scheduling and budget/resume checks without GPUs or network calls."""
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
from unittest.mock import patch

from test_unified_bench import b, rows
from test_balanced_pilot import sample_data
import launch_full as launch
import check_full_results as fullcheck
import check_prepared
from hf_audio_stream import AudioBytes


class BudgetTests(unittest.TestCase):
    def test_full_prepare_inference_and_offline_collection_check(self):
        data=sample_data()
        with tempfile.TemporaryDirectory() as temp, patch.object(b,'load_data',return_value=data), patch.object(fullcheck,'b',b), patch.object(check_prepared,'b',b), patch.object(b,'OFFLINE',False), contextlib.redirect_stdout(io.StringIO()):
            out=Path(temp)/'full'
            argv=['unified_bench.py','--scope','full','--models','qwen','voxtral','--out',str(out)]
            with patch.object(sys,'argv',argv+['--mode','prepare']): b.main()
            with patch.object(b,'Local') as factory, patch.object(b,'streamed_audio',return_value=(AudioBytes(b'audio-fixture'),'audio/wav')):
                # Invalid answers are collected model behavior, not missing inference.
                factory.return_value.return_value={'answer':'Unrecognized response','finished':True,'http_status':200,'model_version':'fixture'}
                with patch.object(sys,'argv',argv+['--mode','run']): b.main()
                calls=factory.return_value.call_count
            with patch.object(b,'Local',side_effect=AssertionError('Scoring must not load models')):
                result=fullcheck.check(out,['qwen','voxtral'])
            expected=len(b.make_cases(*data,b.TRACKS))
            self.assertEqual(calls,2*b.request_count(b.make_cases(*data,b.TRACKS)))
            for row in result.values():
                self.assertTrue(row['collection_complete'])
                self.assertEqual(row['expected_trials'],expected)
                self.assertEqual(row['valid_trials'],0)
                self.assertEqual(row['status_counts']['invalid_output'],expected)
            self.assertFalse((out/'prepared-audio').exists())

    def test_budget_saves_partial_coverage_and_resume_reuses_responses(self):
        clock = [0.]
        with tempfile.TemporaryDirectory() as temp:
            args = NS(out=Path(temp), tracks=['text_only'], mode='run', max_new_calls=None,
                      max_runtime_seconds=2, progress_every=1)
            cases = b.make_cases(rows(), [], args.tracks)
            def response(*a):
                clock[0] += 3
                return {'answer':'A','finished':True,'http_status':200,'model_version':'fixture'}
            with patch.object(b.time,'monotonic',side_effect=lambda:clock[0]), patch.object(b,'Hosted') as factory, contextlib.redirect_stdout(io.StringIO()) as output:
                factory.return_value.side_effect = response
                b.execute_model('gpt-audio-1.5', cases, args, 'fixture')
                self.assertEqual(factory.return_value.call_count, 1)
                saved = b.read(Path(temp)/'gpt-audio-1.5/expanded-predictions.json')
                self.assertEqual(sum(r['status']=='ok' for r in saved), 2)
                self.assertEqual(sum(r['status']=='missing' for r in saved), 2)
                self.assertIn('estimated remaining', output.getvalue())
                args.max_runtime_seconds = None
                b.execute_model('gpt-audio-1.5', cases, args, 'fixture')
                self.assertEqual(factory.return_value.call_count, 2)
                saved = b.read(Path(temp)/'gpt-audio-1.5/expanded-predictions.json')
                self.assertTrue(all(r['status']=='ok' for r in saved))

    def test_full_scope_enumerates_the_entire_pinned_release(self):
        if not (b.ROOT/'release-metadata/contrast/metadata.jsonl').is_file():
            self.skipTest('Private frozen metadata not bundled')
        selected, legacy = b.load_data()
        cases = b.make_cases(selected, legacy, b.TRACKS)
        self.assertEqual(len(selected),4466)
        self.assertEqual(len(legacy),388)
        self.assertEqual(len(cases),27572)
        self.assertEqual(b.request_count(cases),19250)

    def test_prepared_checker_accepts_full_scope_without_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(check_prepared,'b',b), patch.object(b,'load_data',return_value=sample_data()), contextlib.redirect_stdout(io.StringIO()):
            out=Path(temp)/'full'
            argv=['unified_bench.py','--mode','prepare','--scope','full','--models','qwen','voxtral','--out',str(out)]
            with patch.object(sys,'argv',argv): b.main()
            check_prepared.check(['qwen','voxtral'],out,checkpoints=False,scope='full')
            with self.assertRaisesRegex(ValueError,'requested scope'):
                check_prepared.check(['qwen','voxtral'],out,checkpoints=False,scope='pilot')


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'full-runner'; self.source.mkdir()
        self.cache = self.root/'cache'; self.cache.mkdir()
        self.output = self.root/'results'
        for name in launch.FROZEN_FILES:
            (self.source/name).write_text('frozen source '+name)
        for name in ['release-metadata','legacy']:
            (self.source/name).mkdir(); (self.source/name/'fixture.json').write_text('{}')
        self.calls=[]; self.active=''; self.counter=100
        def command(argv,**kwargs):
            self.calls.append(argv)
            stdout=''
            if argv[0]=='sinfo': stdout='08:00:00\n'
            elif argv[0]=='squeue': stdout=self.active
            elif argv[0]=='sbatch' and '--test-only' not in argv:
                self.counter+=1; stdout=str(self.counter)+';cluster\n'
            return subprocess.CompletedProcess(argv,0,stdout=stdout,stderr='')
        for patcher in [patch.object(launch,'ROOT',self.source), patch.object(launch,'command',side_effect=command),
                        patch.dict(os.environ,{'HF_TOKEN':'fixture-token','HF_HUB_CACHE':str(self.cache)})]:
            patcher.start(); self.addCleanup(patcher.stop)
        self.args=NS(out=self.output,models=['qwen','voxtral'],resume=False,time='12:00:00')

    def run_launch(self):
        with contextlib.redirect_stdout(io.StringIO()): launch.launch(self.args)

    def submissions(self):
        return [call for call in self.calls if call[0]=='sbatch' and '--test-only' not in call]

    def test_two_parallel_full_jobs_and_afterany_check_with_frozen_source(self):
        self.run_launch()
        calls=self.submissions()
        self.assertEqual(len(calls),3)
        self.assertTrue(all('--time=08:00:00' in call for call in calls[:2]))
        self.assertIn('--dependency=afterany:101:102',calls[2])
        first_actual=min(i for i,call in enumerate(self.calls) if call in calls)
        self.assertEqual(sum('--test-only' in call for call in self.calls[:first_actual]),3)
        control=launch.read(self.output/'full-run.json')
        frozen=Path(control['frozen_directory'])
        self.assertNotEqual(frozen,self.source)
        launch.verify_snapshot(frozen,control['source_sha256'])
        for call in self.calls:
            self.assertNotIn('--download-models',call)
            self.assertNotIn('--install-missing',call)
        full_prepare=next(call for call in self.calls if '--mode' in call)
        self.assertEqual(full_prepare[full_prepare.index('--scope')+1],'full')

    def test_duplicate_or_active_campaign_is_not_submitted(self):
        self.run_launch(); before=len(self.submissions())
        with self.assertRaisesRegex(ValueError,'already exists'): self.run_launch()
        self.args.resume=True; self.active='101\n'
        with self.assertRaisesRegex(ValueError,'queued/running'): self.run_launch()
        self.assertEqual(len(self.submissions()),before)

    def test_resume_uses_frozen_source_and_skips_completed_model(self):
        self.run_launch(); self.args.resume=True
        (self.source/'unified_bench.py').write_text('future edits outside frozen run')
        launch.save(self.output/'qwen/readiness.json',{'expected_trials':27572,'status_counts':{'ok':27570,'invalid_output':2}})
        before=len(self.submissions()); self.run_launch()
        resumed=self.submissions()[before:]
        self.assertEqual(len(resumed),2)
        self.assertIn('--job-name=ab-full-voxtral',resumed[0])
        self.assertIn('--dependency=afterany:104',resumed[1])
        self.assertEqual(resumed[1][-2:],['qwen','voxtral'])

    def test_uncertain_receipt_and_modified_snapshot_are_preserved_and_rejected(self):
        self.run_launch(); self.args.resume=True
        receipt=self.output/'qwen/receipts/uncertain.json'
        launch.save(receipt,{'status':'started'})
        before=receipt.read_bytes()
        with self.assertRaisesRegex(ValueError,'status started'): self.run_launch()
        self.assertEqual(before,receipt.read_bytes())
        receipt.unlink()
        frozen=Path(launch.read(self.output/'full-run.json')['frozen_directory'])
        (frozen/'unified_bench.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'Frozen run file changed'): self.run_launch()

    def test_existing_manual_full_outputs_are_not_overwritten(self):
        self.output.mkdir(); (self.output/'submission.txt').write_text('original submitted job')
        with self.assertRaisesRegex(ValueError,'manual launcher'): self.run_launch()
        self.assertEqual((self.output/'submission.txt').read_text(),'original submitted job')
        self.assertFalse(self.submissions())

    def test_scheduler_preflight_failure_submits_nothing(self):
        original=launch.command
        def reject(argv,**kwargs):
            if argv[0]=='sbatch': raise subprocess.CalledProcessError(1,argv)
            return original(argv,**kwargs)
        with patch.object(launch,'command',side_effect=reject):
            with self.assertRaises(subprocess.CalledProcessError): self.run_launch()
        self.assertFalse(self.submissions())

    def test_slurm_time_formats(self):
        for text,expected in [('12:00:00',43200),('1-02:03:04',93784),('1-02:03',93780),
                              ('1-02',93600),('90',5400),('10:30',630),('infinite',None)]:
            self.assertEqual(launch.seconds(text),expected)
        self.assertEqual(launch.walltime(93784),'1-02:03:04')


class CollectionReportTests(unittest.TestCase):
    def test_failed_model_does_not_hide_other_model_or_relabel_invalid_answers(self):
        def execute(name,*args):
            if name=='qwen': raise RuntimeError('fixture failure')
        validity={'status':'needs_review','expected_trials':108,'valid_trials':107,
                  'status_counts':{'ok':107,'invalid_output':1}}
        with tempfile.TemporaryDirectory() as temp, patch.object(fullcheck,'b',b), patch.object(fullcheck.check_prepared,'check'), patch.object(b,'load_data',return_value=sample_data()), patch.object(b,'execute_model',side_effect=execute), patch.object(b,'readiness',return_value=validity), patch.object(b,'OFFLINE',False):
            result=fullcheck.check(Path(temp),['qwen','voxtral'])
            self.assertEqual(result['qwen']['status'],'error')
            self.assertTrue(result['voxtral']['collection_complete'])
            self.assertEqual(result['voxtral']['response_validity'],'needs_review')
            self.assertEqual(result['voxtral']['status_counts']['invalid_output'],1)


if __name__=='__main__': unittest.main()
