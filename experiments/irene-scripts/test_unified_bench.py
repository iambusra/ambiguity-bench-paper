"""Offline regression tests: no model calls, audio downloads, or paid APIs."""
import copy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('unified_bench', Path(__file__).with_name('unified_bench.py'))
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def rows():
    return [dict(recording_id=f'clip{i}', audio_sha256=f'audio{i}', text='same words',
                 interpretation_1='meaning one', interpretation_2='meaning two',
                 label=f'r{i+1}', speaker_pair_id='pair', speaker_id='speaker',
                 pair_id='item', category='sarcasm', view='contrast') for i in range(2)]


def expanded(predictions):
    result=[]
    for i, row in enumerate(rows()):
        for order in (0,1):
            pred=predictions[i][order]
            result.append(dict(id=row['recording_id'], pair='pair', item='item', speaker='speaker',
                category='sarcasm', task='interpretation', track='audio_reference', view='contrast',
                order=order, label=row['label'], prediction=pred, correct=pred==row['label'],
                p_r1=None, status='ok' if pred else 'missing', cohorts=[]))
    return result


class MetricsTests(unittest.TestCase):
    def test_union_excludes_oruk(self):
        self.assertEqual(len(b.MODELS),13)
        self.assertFalse(any('oruk' in s['identity'].lower() for s in b.MODELS.values()))
        self.assertIn('voxtral',b.MODELS)
        self.assertIn('gpt-audio-1.5',b.MODELS)

    def test_order_maps_meaning(self):
        self.assertEqual(b.canonical('A',0),'r1')
        self.assertEqual(b.canonical('B',1),'r1')
        self.assertIsNone(b.canonical('invalid',0))

    def test_parser_keeps_protocol_distinction(self):
        self.assertEqual(b.parse_answer(' A. ', 'sarcasm'),'A')
        self.assertIsNone(b.parse_answer(' A. ', 'interpretation'))
        self.assertIsNone(b.parse_answer('A because...', 'sarcasm'))

    def test_always_one_meaning_is_not_pair_success(self):
        m=b.metrics(expanded([['r1','r1'],['r1','r1']]),True)
        self.assertEqual(m['micro_recording_accuracy'],0.5)
        self.assertEqual(m['P1'],1)
        self.assertEqual(m['P2'],0)
        self.assertEqual(m['strict_both_orders_pair_accuracy'],0)

    def test_order_instability_differs_from_pair_accuracy(self):
        m=b.metrics(expanded([['r1','r2'],['r2','r1']]),True)
        self.assertEqual(m['P2'],0.5)
        self.assertEqual(m['P0'],0.5)
        self.assertEqual(m['strict_both_orders_pair_accuracy'],0)
        self.assertEqual(m['semantic_order_agreement_valid_only'],0)

    def test_missing_stays_in_denominator(self):
        m=b.metrics(expanded([['r1',None],['r2','r2']]),True)
        self.assertEqual(m['micro_recording_accuracy'],0.75)
        self.assertEqual(m['expected_order_trials'],4)
        self.assertFalse(m['complete'])

    def test_duplicate_trial_rejected(self):
        r=expanded([['r1','r1'],['r2','r2']])
        with self.assertRaises(ValueError):b.metrics(r+[r[0]],True)

    def test_continuous_ranking_not_categorical_success(self):
        r=expanded([['r2','r2'],['r2','r2']])
        for x in r:
            x['task']='sarcasm'
            x['p_r1']=0.2 if x['label']=='r1' else 0.1
        m=b.metrics(r,True)
        self.assertEqual(m['continuous_pair_ranking'],1)
        self.assertEqual(m['auroc'],1)
        self.assertEqual(m['strict_both_orders_pair_accuracy'],0)

    def test_views_and_categories_stay_separate(self):
        contrast=expanded([['r1','r1'],['r2','r2']])
        perception=copy.deepcopy(contrast)
        for x in perception:
            x.update(view='perception',id='p'+x['id'],prediction='r2',correct=x['label']=='r2')
        report=b.make_report(contrast+perception)
        self.assertEqual(report['interpretation/audio_reference/contrast']['micro_recording_accuracy'],1)
        self.assertEqual(report['interpretation/audio_reference/perception']['micro_recording_accuracy'],0.5)
        self.assertNotIn('P2',report['interpretation/audio_reference/perception'])

    def test_category_pair_diagnostics(self):
        a=expanded([['r1','r1'],['r2','r2']])
        c=expanded([['r1','r1'],['r1','r1']])
        for x in c:
            x.update(category='contrastive_focus',id='focus'+x['id'],pair='focuspair')
        m=b.metrics(a+c,True)
        self.assertEqual(m['by_category']['sarcasm']['strict_both_orders_pair_accuracy'],1)
        self.assertEqual(m['by_category']['contrastive_focus']['strict_both_orders_pair_accuracy'],0)

    def test_corrupt_prepared_audio_rejected(self):
        with TemporaryDirectory() as td:
            folder=Path(td)
            row={'mime_type':'audio/wav','audio_sha256':b.digest(b'verified-audio')}
            with patch.object(b,'original_audio',return_value=b'verified-audio'):
                path,_=b.prepare_audio(row,'interpretation',folder)
                path.write_bytes(b'changed-audio')
                with self.assertRaisesRegex(ValueError,'Cached prepared audio'):
                    b.prepare_audio(row,'interpretation',folder)

    def test_prompt_excludes_answers_and_identity(self):
        r=rows()[0]
        r.update(secret='NEVER_SEND',intended_label='NEVER_SEND',speaker_id='NEVER_SEND')
        p=b.prompt_for(r,'interpretation','audio_only',0)
        self.assertNotIn('NEVER_SEND',p)
        self.assertNotIn('Transcript:',p)
        self.assertNotIn('same words',p)

    def test_tied_ranking_half_credit(self):
        r=expanded([['r1','r1'],['r2','r2']])
        for x in r:x['p_r1']=0.5
        self.assertEqual(b.metrics(r,True)['continuous_pair_ranking'],0.5)
        self.assertEqual(b.auc([0,1],[0.5,0.5]),0.5)

    def test_corrections_and_regressions(self):
        audio=expanded([['r1','r1'],['r1','r1']])
        text=expanded([['r2','r2'],['r2','r2']])
        for x in text:x['track']='text_only'
        changes=b.make_report(audio+text)['audio_text_changes/contrast/sarcasm']
        self.assertEqual(changes['corrections'],2)
        self.assertEqual(changes['regressions'],2)


class RunnerTests(unittest.TestCase):
    def test_fresh_runner_accepts_an_exact_echo_of_the_named_option(self):
        with TemporaryDirectory() as td:
            args=SimpleNamespace(out=Path(td),tracks=['text_only'],mode='run',max_new_calls=None)
            cases=b.make_cases(rows(),[],args.tracks)
            def respond(prompt,*args):
                option=prompt.rsplit('A: ',1)[1].split('\nB: ',1)[0]
                return {'answer':'A: '+option,'finished':True,'http_status':200,'model_version':'fixture'}
            with patch.object(b,'Hosted') as factory:
                factory.return_value.side_effect=respond
                b.execute_model('gpt-audio-1.5',cases,args,'fixture-data')
            records=b.read(Path(td)/'gpt-audio-1.5/expanded-predictions.json')
            self.assertTrue(all(record['status']=='ok' for record in records))
            self.assertEqual(sum(record['correct'] for record in records),2)

    def test_exact_text_cache_resume_and_rescore(self):
        with TemporaryDirectory() as td:
            args=SimpleNamespace(out=Path(td),tracks=['text_only'],mode='run',max_new_calls=None)
            cases=b.make_cases(rows(),[],args.tracks)
            with patch.object(b,'Hosted') as factory:
                adapter=factory.return_value
                adapter.return_value={'answer':'A','finished':True,'model_version':'test-version','http_status':200}
                b.execute_model('gpt-audio-1.5',cases,args,'test-data')
                self.assertEqual(adapter.call_count,2) # four trials, two unique text inputs
            with patch.object(b,'Hosted',side_effect=AssertionError('must reuse receipts')):
                b.execute_model('gpt-audio-1.5',cases,args,'test-data')
                args.mode='score'
                b.execute_model('gpt-audio-1.5',cases,args,'test-data')
            m=b.read(Path(td)/'gpt-audio-1.5/scores.json')['results']['interpretation/text_only/contrast']
            self.assertEqual(m['micro_recording_accuracy'],0.5)
            self.assertTrue(m['complete'])

    def test_uncertain_receipt_cannot_replay(self):
        with TemporaryDirectory() as td:
            args=SimpleNamespace(out=Path(td),tracks=['text_only'],mode='run',max_new_calls=1)
            cases=b.make_cases(rows(),[],args.tracks)
            with patch.object(b,'Hosted') as factory:
                factory.return_value.return_value={'answer':'A','finished':True,'model_version':'test-version','http_status':200}
                b.execute_model('gpt-audio-1.5',cases,args,'test-data')
            path=next((Path(td)/'gpt-audio-1.5/receipts').glob('*.json'))
            receipt=b.read(path);receipt['status']='started';b.save(path,receipt)
            with patch.object(b,'Hosted',side_effect=AssertionError('must not replay')):
                with self.assertRaisesRegex(RuntimeError,'Uncertain previous call'):
                    b.execute_model('gpt-audio-1.5',cases,args,'test-data')

    def test_changed_data_cannot_reuse_results(self):
        with TemporaryDirectory() as td:
            args=SimpleNamespace(out=Path(td),tracks=['text_only'],mode='run',max_new_calls=1)
            cases=b.make_cases(rows(),[],args.tracks)
            with patch.object(b,'Hosted') as factory:
                factory.return_value.return_value={'answer':'A','finished':True,'http_status':200}
                b.execute_model('gpt-audio-1.5',cases,args,'test-data')
            with self.assertRaisesRegex(ValueError,'Run manifest changed'):
                b.execute_model('gpt-audio-1.5',cases,args,'different-data')


if __name__=='__main__':unittest.main()
