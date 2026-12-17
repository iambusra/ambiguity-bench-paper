"""Disjoint inference replicas and exact global-score reconstruction, without GPUs."""
import contextlib
import io
import multiprocessing
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from test_unified_bench import b
from test_balanced_pilot import sample_data
import test_full_runs as fulltests
from hf_audio_stream import AudioBytes
import run_full_worker as worker
import merge_full_workers as merging
import check_full_results as fullcheck
import launch_full as launch


def fake_worker_process(output, index):
    with patch.object(worker,'b',b), patch.object(worker.check_prepared,'b',b), patch.object(b,'load_data',return_value=sample_data()), patch.object(b,'streamed_audio',return_value=(AudioBytes(b'fixture'),'audio/wav')), patch.object(b,'Local') as factory, contextlib.redirect_stdout(io.StringIO()):
        factory.return_value.return_value={'answer':'A','finished':True,'http_status':200,'model_version':'fixture'}
        code=worker.run(NS(out=Path(output),model='qwen',index=index,count=2,budget=3600))
        if code: raise RuntimeError('Incomplete fake worker')


class ParallelReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.data=sample_data()
        self.cases=b.make_cases(*self.data,list(b.TRACKS))
        self.digest=b.digest({'current':self.data[0],'legacy':self.data[1]})
        for patcher in [patch.object(worker,'b',b),patch.object(merging,'b',b),
                        patch.object(worker.check_prepared,'b',b),
                        patch.object(b,'load_data',return_value=self.data),
                        patch.object(b,'streamed_audio',return_value=(AudioBytes(b'fixture'),'audio/wav'))]:
            patcher.start();self.addCleanup(patcher.stop)

    def args(self,out,index=0,count=1,mode='run'):
        return NS(out=out,tracks=list(b.TRACKS),tasks=['interpretation','sarcasm'],scope='full',
                  audio_source='stream',mode=mode,max_new_calls=None,request_shard_index=index,
                  request_shard_count=count)

    def execute(self,out,index=0,count=1):
        with patch.object(b,'Local') as factory:
            factory.return_value.return_value={'answer':'A','finished':True,'p_a':.8,'http_status':200,'model_version':'fixture'}
            b.execute_model('qwen',self.cases,self.args(out,index,count),self.digest)
            return factory.return_value.call_count

    def make_workers(self,output,count):
        calls=0
        for index in range(count):
            calls+=self.execute(worker.worker_root(output,index),index,count)
        return calls

    def test_two_and_four_workers_match_single_worker_scores_and_receipt_ids(self):
        mono=self.root/'single'
        self.execute(mono)
        expected=b.read(mono/'qwen/expanded-predictions.json')
        for count in (2,4):
            output=self.root/f'parallel-{count}'
            calls=self.make_workers(output,count)
            self.assertEqual(calls,b.request_count(self.cases))
            merged=merging.merge(output,'qwen',count,self.cases)
            self.assertEqual(merged['saved_unique_requests'],b.request_count(self.cases))
            with patch.object(b,'Local',side_effect=AssertionError('Merge/scoring must not infer')):
                b.execute_model('qwen',self.cases,self.args(output,mode='score'),self.digest)
            self.assertEqual(b.read(output/'qwen/expanded-predictions.json'),expected)
            self.assertEqual(b.read(output/'qwen/scores.json'),b.read(mono/'qwen/scores.json'))
            self.assertEqual({p.name for p in (output/'qwen/receipts').glob('*.json')},
                             {p.name for p in (mono/'qwen/receipts').glob('*.json')})

    def test_worker_reuses_its_completed_requests_and_reports_owned_counts(self):
        output=self.root/'parallel'
        calls=self.make_workers(output,2)
        summaries=[worker.summarize(output,'qwen',index,2) for index in range(2)]
        self.assertTrue(all(row['collection_complete'] for row in summaries))
        self.assertEqual(sum(row['expected_unique_requests'] for row in summaries),calls)
        with patch.object(b,'Local',side_effect=AssertionError('Must reuse saved responses')):
            b.execute_model('qwen',self.cases,self.args(worker.worker_root(output,0),0,2),self.digest)

    def test_wrong_worker_duplicate_is_rejected_before_merged_manifest(self):
        output=self.root/'parallel';self.make_workers(output,2)
        source=next((worker.worker_root(output,0)/'qwen/receipts').glob('*.json'))
        shutil.copy2(source,worker.worker_root(output,1)/'qwen/receipts'/source.name)
        with self.assertRaisesRegex(ValueError,'ownership mismatch'):
            merging.merge(output,'qwen',2,self.cases)
        self.assertFalse((output/'qwen/manifest.json').exists())

    def test_changed_worker_software_or_generation_is_rejected(self):
        output=self.root/'parallel';self.make_workers(output,2)
        path=worker.worker_root(output,1)/'qwen/manifest.json'
        manifest=b.read(path);manifest['software']['changed']='fixture';b.save(path,manifest)
        with self.assertRaisesRegex(ValueError,'manifests differ'):
            merging.merge(output,'qwen',2,self.cases)

    def test_missing_worker_remains_missing_in_global_denominators(self):
        output=self.root/'parallel'
        self.execute(worker.worker_root(output,0),0,2)
        merging.merge(output,'qwen',2,self.cases)
        with patch.object(b,'Local',side_effect=AssertionError('Scoring only')):
            b.execute_model('qwen',self.cases,self.args(output,mode='score'),self.digest)
        records=b.read(output/'qwen/expanded-predictions.json')
        self.assertEqual(len(records),len(self.cases))
        self.assertTrue(any(record['status']=='missing' for record in records))

    def test_worker_entrypoint_and_global_report(self):
        output=self.root/'campaign'
        # Global preparation is metadata-only and precedes the independent workers.
        import sys
        argv=['unified_bench.py','--mode','prepare','--scope','full','--models','qwen','--out',str(output)]
        with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):b.main()
        b.save(output/'full-run.json',{'workers_per_model':2})
        for index in range(2):
            args=NS(out=output,model='qwen',index=index,count=2,budget=3600)
            with patch.object(b,'Local') as factory,contextlib.redirect_stdout(io.StringIO()):
                factory.return_value.return_value={'answer':'A','finished':True,'http_status':200,'model_version':'fixture'}
                self.assertEqual(worker.run(args),0)
        with patch.object(fullcheck,'b',b),patch.object(fullcheck.check_prepared,'b',b),patch.object(b,'Local',side_effect=AssertionError('No inference during global report')),contextlib.redirect_stdout(io.StringIO()):
            result=fullcheck.check(output,['qwen'])
        self.assertTrue(result['qwen']['collection_complete'])
        self.assertEqual(result['qwen']['valid_trials'],len(self.cases))

    def test_phi4_two_workers_accept_exact_echoes_in_both_task_formats(self):
        output=self.root/'phi4-campaign'
        import sys
        argv=['unified_bench.py','--mode','prepare','--scope','full','--models','phi4','--out',str(output)]
        with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):b.main()
        b.save(output/'full-run.json',{'workers_per_model':2})
        def echo(prompt, audio, mime, task):
            prefix='A.' if task=='sarcasm' else 'A:'
            answer=next(line for line in prompt.splitlines() if line.startswith(prefix))
            return {'answer':answer,'finished':True,'http_status':200,'model_version':'fixture'}
        for index in range(2):
            args=NS(out=output,model='phi4',index=index,count=2,budget=3600)
            with patch.object(b,'Local') as factory,contextlib.redirect_stdout(io.StringIO()):
                factory.return_value.side_effect=echo
                self.assertEqual(worker.run(args),0)
        with patch.object(fullcheck,'b',b),patch.object(fullcheck.check_prepared,'b',b),patch.object(b,'Local',side_effect=AssertionError('Scoring must not infer')),contextlib.redirect_stdout(io.StringIO()):
            result=fullcheck.check(output,['phi4'])
        self.assertTrue(result['phi4']['collection_complete'])
        self.assertEqual(result['phi4']['valid_trials'],len(self.cases))
        self.assertEqual(result['phi4']['expected_unique_requests'],b.request_count(self.cases))

    def test_two_separate_processes_collect_disjoint_requests(self):
        output=self.root/'concurrent'
        import sys
        argv=['unified_bench.py','--mode','prepare','--scope','full','--models','qwen','--out',str(output)]
        with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):b.main()
        context=multiprocessing.get_context('spawn')
        processes=[context.Process(target=fake_worker_process,args=(str(output),index)) for index in range(2)]
        try:
            for process in processes:process.start()
            for process in processes:
                process.join(20)
                self.assertFalse(process.is_alive(),'Fake worker did not finish')
                self.assertEqual(process.exitcode,0)
            merged=merging.merge(output,'qwen',2,self.cases)
            self.assertEqual(merged['saved_unique_requests'],b.request_count(self.cases))
        finally:
            for process in processes:
                if process.is_alive():process.terminate();process.join(5)


class ArrayLauncherTests(unittest.TestCase):
    def setUp(self):
        fulltests.LauncherTests.setUp(self)

    def run_launch(self):
        fulltests.LauncherTests.run_launch(self)

    def submissions(self):
        return fulltests.LauncherTests.submissions(self)

    def test_arrays_request_two_workers_per_model_and_afterany_parents(self):
        self.args.workers_per_model=2
        self.run_launch()
        calls=self.submissions()
        self.assertEqual(len(calls),3)
        self.assertTrue(all('--array=0,1%2' in call for call in calls[:2]))
        self.assertTrue(all('--gres=gpu:1' in call for call in calls[:2]))
        self.assertIn('--dependency=afterany:101:102',calls[2])
        self.assertTrue(all('_%A_%a.log' in ' '.join(call) for call in calls[:2]))
        self.assertEqual(launch.read(self.output/'full-run.json')['workers_per_model'],2)

    def test_resume_only_incomplete_array_tasks_and_freezes_worker_count(self):
        self.args.workers_per_model=2;self.run_launch();self.args.resume=True
        self.args.models=['qwen']
        launch.save(self.output/'workers/000/qwen/worker-readiness.json',
                    {'collection_complete':True,'worker_index':0,'worker_count':2,
                     'expected_unique_requests':10,'saved_unique_requests':10,'status_counts':{'ok':10}})
        before=len(self.submissions());self.run_launch()
        calls=self.submissions()[before:]
        self.assertEqual(len(calls),2)
        self.assertIn('--array=1%2',calls[0])
        self.args.workers_per_model=4
        with self.assertRaisesRegex(ValueError,'Worker count is frozen'):self.run_launch()

    def test_active_array_child_blocks_resume(self):
        self.args.workers_per_model=2;self.run_launch();self.args.resume=True
        self.active='10001 101\n'
        with self.assertRaisesRegex(ValueError,'queued/running'):self.run_launch()
