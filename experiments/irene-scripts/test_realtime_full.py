"""Disjoint API workers, missing-only resume, provenance and offline collection."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import realtime_full as f
import submit_realtime_full as submit
import export_realtime_full as exporter
from test_realtime_pilot import response
from test_answer_parsing import fixture_data
from hf_audio_stream import AudioBytes


class RealtimeFullTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'deployment';self.root.mkdir()
        self.out=self.root.parent/'results';self.calls=[]
        original=Path(f.__file__).resolve().parent
        for name in submit.FILES:shutil.copy2(original/name,self.root/name)
        for folder in ('legacy','release-metadata'):
            (self.root/folder).mkdir();(self.root/folder/'fixture.json').write_text('{}')
        with f.pilot.runtime():software=f.b.versions()
        proof=f.b.read(self.root/'qualified-realtime-pilot.json')
        proof['manifest']['software']=software
        # Synthetic tests qualify the copied fixture sources, not a live pilot.
        proof['manifest']['script_sha256']=f.b.digest((self.root/'unified_bench.py').read_bytes())
        proof['manifest']['audio_reader_sha256']=f.b.digest((self.root/'hf_audio_stream.py').read_bytes())
        proof['manifest']['answer_parsing']['source_sha256']=f.b.digest((self.root/'answer_parsing.py').read_bytes())
        f.b.save(self.root/'qualified-realtime-pilot.json',proof)
        rows,legacy=f.b.pilot_sample(*fixture_data())
        cases=f.b.make_cases(rows,legacy,f.pilot.TRACKS,f.pilot.TASKS)
        for patcher in (patch.object(f,'ROOT',self.root),patch.object(submit,'ROOT',self.root),
                        patch.object(f.b,'load_data',return_value=(rows,legacy)),
                        patch.object(f,'EXPECTED_TRIALS',len(cases)),
                        patch.object(f,'EXPECTED_REQUESTS',f.b.request_count(cases))):
            patcher.start();self.addCleanup(patcher.stop)

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):counts=f.prepare(self.out,2)
        record={'models':[f.MODEL],'workers_per_model':2,'worker_request_counts':counts,
            'runtime_budget_seconds':1000,'attempt':1,'source_sha256':{
                'realtime_full.py':f.b.digest((self.root/'realtime_full.py').read_bytes())}}
        f.b.save(self.out/'full-run.json',record)
        return record

    def provider(self,prompt,audio,mime,task):
        self.calls.append((prompt,audio is not None,task))
        return {'answer':'A','finished':True,'model_version':f.MODEL,'http_status':200,'p_a':None,
                'raw':{'response_done':{'response':response(audio=audio is not None)}}}

    def runtime(self):
        stack=contextlib.ExitStack()
        stack.enter_context(f.pilot.runtime())
        stack.enter_context(patch.object(f.pilot.adapter,'Realtime',return_value=self.provider))
        stack.enter_context(patch.object(f.b,'streamed_audio',return_value=(AudioBytes(b'fixture'),'audio/wav')))
        stack.enter_context(patch.object(f.b,'Local',side_effect=AssertionError('No GPU model')))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return stack

    def receipts(self):
        return {str(p.relative_to(self.out)):p.read_bytes() for p in (self.out/'workers').rglob('receipts/*.json')}

    def test_workers_make_exactly_100_calls_and_merge_108_trials_offline(self):
        self.prepare()
        with self.runtime():
            self.assertEqual(f.worker(self.out,0,1),0)
            self.assertEqual(f.worker(self.out,1,1),0)
            before=self.receipts()
            with patch.object(f.pilot.adapter,'Realtime',side_effect=AssertionError('No paid scoring')):
                self.assertEqual(f.check(self.out),0)
        self.assertEqual(len(self.calls),100)
        self.assertEqual(len(before),100);self.assertEqual(self.receipts(),before)
        merged=f.b.read(self.out/f.MODEL/'worker-merge.json')
        self.assertEqual(merged['saved_unique_requests'],100)
        self.assertTrue(f.b.read(self.out/f.MODEL/'collection.json')['collection_complete'])
        self.assertEqual(f.b.read(self.out/f.MODEL/'readiness.json')['valid_trials'],108)
        owners=[set(p.name for p in (f.workers.worker_root(self.out,i)/f.MODEL/'receipts').glob('*.json')) for i in range(2)]
        self.assertFalse(owners[0]&owners[1])

    def test_clean_resume_preserves_responses_and_only_runs_missing_requests(self):
        control=self.prepare();original=f.b.execute_model
        def short(name,cases,args,digest):
            args.max_new_calls=2
            return original(name,cases,args,digest)
        with self.runtime(),patch.object(f.b,'execute_model',side_effect=short):
            self.assertEqual(f.worker(self.out,0,1),75)
        self.assertEqual(len(self.calls),2);saved=self.receipts()
        control['attempt']=2;f.b.save(self.out/'full-run.json',control)
        with self.runtime():
            self.assertEqual(f.worker(self.out,0,2),0)
            self.assertEqual(f.worker(self.out,1,2),0)
        self.assertEqual(len(self.calls),100)
        for name,payload in saved.items():self.assertEqual((self.out/name).read_bytes(),payload)

    def test_uncertain_receipt_and_duplicate_worker_attempt_cannot_bill_again(self):
        self.prepare()
        with self.runtime():self.assertEqual(f.worker(self.out,0,1),0)
        prior=len(self.calls)
        with self.runtime():
            with self.assertRaises(FileExistsError):f.worker(self.out,0,1)
        self.assertEqual(len(self.calls),prior)
        path=next((f.workers.worker_root(self.out,1)/f.MODEL).glob('manifest.json'))
        selection,cases=f.selected();manifest=f.b.read(path)
        key,identity=next(iter(f.workers.owned_identities(cases,manifest,1,2).items()))
        receipt=path.parent/'receipts'/(key+'.json')
        f.b.save(receipt,{'status':'started','request_identity':identity})
        before=receipt.read_bytes()
        with self.runtime():
            with self.assertRaisesRegex(ValueError,'requires review'):f.worker(self.out,1,1)
        self.assertEqual(receipt.read_bytes(),before);self.assertEqual(len(self.calls),prior)

    def test_progress_only_reads_files(self):
        self.prepare()
        before={str(p):p.read_bytes() for p in self.out.rglob('*') if p.is_file()}
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):f.progress(self.out)
        self.assertIn('Overall: 0.0%',stream.getvalue())
        self.assertEqual(before,{str(p):p.read_bytes() for p in self.out.rglob('*') if p.is_file()})

    def test_changed_qualified_adapter_is_rejected_before_preparing_results(self):
        path=self.root/'realtime_adapter.py';path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError,'Qualified inference source changed'):
            f.prepare(self.out,2)
        self.assertFalse(self.out.exists())

    def test_export_keeps_originals_and_deduplicates_merged_receipt_copies(self):
        import zipfile
        self.prepare()
        with self.runtime():
            f.worker(self.out,0,1);f.worker(self.out,1,1);f.check(self.out)
        control=f.b.read(self.out/'full-run.json');control['frozen_directory']=str(self.root)
        f.b.save(self.out/'full-run.json',control)
        before=self.receipts();archive=self.root.parent/'results.zip'
        with contextlib.redirect_stdout(io.StringIO()):exporter.export(self.out,archive)
        with zipfile.ZipFile(archive) as z:
            receipts=[n for n in z.namelist() if '/receipts/' in n]
            self.assertEqual(len(receipts),100)
            for n in receipts:self.assertEqual(z.read(n),(self.out/n).read_bytes())
        self.assertEqual(before,self.receipts())
        with self.assertRaisesRegex(ValueError,'Archive exists'):exporter.export(self.out,archive)

    def submit_setup(self,ambiguous=False):
        calls=[];counter=[1000]
        def command(argv,**kwargs):
            calls.append(argv)
            if argv[0]=='squeue':return NS(stdout='')
            if argv[0]=='sbatch':
                if '--test-only' in argv:return NS(stdout='')
                counter[0]+=1
                return NS(stdout='uncertain' if ambiguous else str(counter[0])+';cluster\n')
            with contextlib.redirect_stdout(io.StringIO()):f.prepare(self.out,2)
            return NS(stdout='')
        stack=contextlib.ExitStack()
        stack.enter_context(patch.object(f.pilot,'dependencies'))
        stack.enter_context(patch.object(submit,'command',side_effect=command))
        stack.enter_context(patch.dict(os.environ,{'CONDA_DEFAULT_ENV':'experiment2',
            'HF_TOKEN':'fixture-hf','OPENAI_API_KEY':'fixture-key'}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return calls,stack

    def test_submission_freezes_cpu_array_with_afterany_and_blocks_duplicates(self):
        calls,stack=self.submit_setup()
        with stack:
            control=submit.launch(self.out)
            with self.assertRaisesRegex(ValueError,'already exists'):submit.launch(self.out)
        jobs=[c for c in calls if c[0]=='sbatch' and '--test-only' not in c]
        self.assertEqual(len(jobs),2);self.assertIn('--array=0,1',jobs[0])
        self.assertIn('--dependency=afterany:1001',jobs[1])
        self.assertEqual(control['expected_unique_requests'],100)
        self.assertEqual(control['submission_state'],'submitted')
        self.assertNotIn('fixture-key',json.dumps(control));self.assertNotIn('fixture-hf',json.dumps(control))
        self.assertNotEqual(control['frozen_directory'],str(self.root))
        self.assertFalse(any('--gres' in arg for job in jobs for arg in job))

    def test_uncertain_slurm_submission_blocks_resume(self):
        calls,stack=self.submit_setup(ambiguous=True)
        with stack:
            with self.assertRaisesRegex(ValueError,'Uncertain submission'):submit.launch(self.out)
            before=len(calls)
            with self.assertRaisesRegex(ValueError,'Uncertain/partial'):submit.launch(self.out,resume=True)
            self.assertEqual(len(calls),before)

    def test_launcher_resume_submits_only_incomplete_worker(self):
        calls,stack=self.submit_setup()
        with stack:
            submit.launch(self.out)
            with self.runtime():f.worker(self.out,1,1)
            before=self.receipts()
            record=submit.launch(self.out,resume=True)
            with self.assertRaisesRegex(ValueError,'Worker count is frozen'):
                submit.launch(self.out,resume=True,workers=3)
        jobs=[c for c in calls if c[0]=='sbatch' and '--test-only' not in c]
        self.assertIn('--array=0',jobs[-2]);self.assertEqual(record['attempt'],2)
        self.assertEqual(before,self.receipts())

    def test_active_array_blocks_another_submission(self):
        calls,stack=self.submit_setup()
        with stack:
            submit.launch(self.out)
            original=submit.command.side_effect
            def active(argv,**kwargs):
                if argv[0]=='squeue':return NS(stdout='1001_0 1001\n')
                return original(argv,**kwargs)
            with patch.object(submit,'command',side_effect=active):
                with self.assertRaisesRegex(ValueError,'still queued or running'):
                    submit.launch(self.out,resume=True)
        self.assertEqual(len([c for c in calls if c[0]=='sbatch' and '--test-only' not in c]),2)


if __name__=='__main__':unittest.main()
