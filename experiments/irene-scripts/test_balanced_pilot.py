"""Coverage and new-adapter regression tests; no model weights or paid calls."""
import collections
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from test_unified_bench import b


def sample_data():
    rows, legacy = [], []
    for view in b.VIEWS:
        for category in b.CATEGORIES:
            for pair in range(2):
                for label in ['r1','r2']:
                    rid=f'{view}-{category}-{pair}-{label}'
                    rows.append(dict(recording_id=rid, audio_sha256=b.digest(rid.encode()),
                        text='shared words', interpretation_1='meaning one', interpretation_2='meaning two',
                        label=label, speaker_pair_id=f'{view}-{category}-{pair}', speaker_id=f'speaker{pair}',
                        pair_id=f'{category}-{pair}', category=category, view=view, mime_type='audio/wav'))
    for cohort in ['inspected','uninspected','secondary']:
        for pair in range(2):
            for label in ['genuine','sarcastic']:
                row=copy.deepcopy(rows[0]);row['recording_id']=f'legacy-{cohort}-{pair}-{label}'
                row.update(core=cohort!='secondary', pilot=cohort=='inspected', legacy={
                    'id':row['recording_id'], 'label':label, 'pair':f'{cohort}-{pair}',
                    'split':'secondary' if cohort=='secondary' else 'primary',
                    'speaker_group':'speaker', 'sentence':f'legacy-item-{pair}'})
                legacy.append(row)
    return rows, legacy


class SamplingTests(unittest.TestCase):
    def test_all_categories_views_labels_tracks_and_orders(self):
        rows, legacy = b.pilot_sample(*sample_data())
        self.assertEqual(len(rows),16);self.assertEqual(len(legacy),6)
        for view in b.VIEWS:
            for category in b.CATEGORIES:
                cell=[r for r in rows if r['view']==view and r['category']==category]
                self.assertEqual(collections.Counter(r['label'] for r in cell),{'r1':1,'r2':1})
                if view=='contrast':self.assertEqual(len({r['speaker_pair_id'] for r in cell}),1)
        cases=b.make_cases(rows,legacy,list(b.TRACKS))
        self.assertEqual(len(cases),108)
        for row in rows:
            cell=[c for c in cases if c['task']=='interpretation' and c['id']==row['recording_id']]
            self.assertEqual({(c['track'],c['order']) for c in cell},{(t,o) for t in b.TRACKS for o in [0,1]})
        self.assertEqual(b.coverage(rows,legacy)['historical_sarcasm'],
            {'recordings':6,'primary_inspected':2,'primary_uninspected':2,'secondary':2})

    def test_sampling_is_independent_of_source_order(self):
        rows, legacy=sample_data();expected=b.pilot_sample(rows,legacy)
        random.Random(83).shuffle(rows);random.Random(14).shuffle(legacy)
        self.assertEqual(b.pilot_sample(rows,legacy),expected)

    def test_sampling_preserves_complete_pairs_at_larger_sizes(self):
        rows, legacy=b.pilot_sample(*sample_data(),pairs_per_category=2)
        self.assertEqual(len(rows),32);self.assertEqual(len(legacy),12)
        counts=collections.Counter(r['speaker_pair_id'] for r in rows if r['view']=='contrast')
        self.assertTrue(all(n==2 for n in counts.values()))

    def test_missing_label_or_category_is_an_error(self):
        rows, legacy=sample_data()
        bad=[r for r in rows if not(r['view']=='perception' and r['category']=='syntactic_attachment' and r['label']=='r2')]
        with self.assertRaisesRegex(ValueError,'Insufficient Perception'):
            b.pilot_sample(bad,legacy)
        bad=[r for r in rows if not(r['view']=='contrast' and r['category']=='sarcasm')]
        with self.assertRaisesRegex(ValueError,'Insufficient complete Contrast'):
            b.pilot_sample(bad,legacy)

    def test_optional_tasks_are_explicit_and_separate(self):
        rows, legacy=b.pilot_sample(*sample_data())
        cases=b.make_cases(rows,legacy,list(b.TRACKS),tasks=['interpretation'])
        self.assertEqual(len(cases),96)
        self.assertEqual({c['task'] for c in cases},{'interpretation'})

    def test_frozen_actual_release_plan_when_bundled(self):
        if not (b.ROOT/'release-metadata/contrast/metadata.jsonl').exists():
            self.skipTest('Private pinned metadata not bundled in this source checkout')
        rows, legacy=b.load_data();self.assertEqual(len(rows),4466)
        selected, historical=b.pilot_sample(rows,legacy)
        self.assertEqual(len(selected),16);self.assertEqual(len(historical),6)
        self.assertEqual(b.request_count(b.make_cases(selected,historical,b.TRACKS)),100)


class CacheTests(unittest.TestCase):
    def test_prepared_input_reuses_verified_audio_without_fetching_shard(self):
        row={'audio_sha256':b.digest(b'original audio'),'mime_type':'audio/wav'}
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            with patch.object(b,'original_audio',return_value=b'original audio'):
                expected=b.prepare_audio(row,'interpretation',folder)
            with patch.object(b,'OFFLINE',True),patch.object(b,'original_audio',side_effect=AssertionError('Must not fetch')):
                self.assertEqual(b.prepare_audio(row,'interpretation',folder),expected)
                expected[0].write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError,'Cached prepared audio'):
                    b.prepare_audio(row,'interpretation',folder)

    def test_offline_mode_rejects_unprepared_inputs(self):
        row={'audio_sha256':b.digest(b'a'),'mime_type':'audio/wav'}
        with tempfile.TemporaryDirectory() as temp,patch.object(b,'OFFLINE',True):
            with self.assertRaisesRegex(RuntimeError,'Missing prepared input'):
                b.prepare_audio(row,'interpretation',Path(temp))

    def test_readiness_requires_exact_all_trial_identities_and_valid_outputs(self):
        rows, legacy=b.pilot_sample(*sample_data());cases=b.make_cases(rows,legacy,b.TRACKS)
        records=[{'task':c['task'],'track':c['track'],'id':c['id'],'order':c['order'],'status':'ok'} for c in cases]
        with tempfile.TemporaryDirectory() as temp:
            args=NS(out=Path(temp),require_complete=True)
            path=Path(temp)/'qwen/expanded-predictions.json';b.save(path,records)
            self.assertEqual(b.readiness('qwen',cases,args)['valid_trials'],108)
            b.save(path,records[:-1])
            with self.assertRaisesRegex(RuntimeError,'identity/coverage mismatch'):b.readiness('qwen',cases,args)
            records[-1]['status']='invalid_output';b.save(path,records)
            with self.assertRaisesRegex(RuntimeError,'missing/failed/invalid'):b.readiness('qwen',cases,args)


class Tensor:
    dtype='int64'
    def __init__(self,shape,floating=False):self.shape=shape;self.floating=floating
    def numel(self):
        n=1
        for v in self.shape:n*=v
        return n
    def is_floating_point(self):return self.floating
    def to(self,**kw):return self
    def float(self):return self
    def tolist(self):return [1]*self.shape[0]
    def __getitem__(self,index):
        if isinstance(index,tuple):return Tensor((1,1))
        if isinstance(index,list):return Tensor((len(index),),True)
        if len(self.shape)>1:return Tensor(self.shape[1:],self.floating)
        return .8 if index==0 else .2


class AdapterTests(unittest.TestCase):
    def adapter(self,name,has_audio=True,missing_features=False):
        calls=[]
        class Processor:
            tokenizer=NS(decode=lambda *a,**kw:'A')
            def apply_chat_template(self,*args,**kwargs):
                calls.append(('template',args,kwargs));return 'formatted chat'
            def __call__(self,**kwargs):
                calls.append(('processor',kwargs))
                batch={'input_ids':Tensor((1,3)),'attention_mask':Tensor((1,3))}
                if has_audio and not missing_features:
                    batch['input_audio_embeds' if name=='phi4' else 'input_features']=Tensor((1,80,20),True)
                return batch
        torch=NS(isfinite=lambda x:NS(all=lambda:True),bfloat16='bfloat16',
                 inference_mode=contextlib.nullcontext,softmax=lambda *a,**kw:Tensor((2,),True),
                 logsumexp=lambda *a,**kw:0.,exp=lambda v:1.)
        obj=b.Local.__new__(b.Local);obj.name=name;obj.spec=b.MODELS[name];obj.torch=torch
        obj.processor=Processor();obj.device='cuda';obj.answer_ids=[1,2]
        def generate(**kw):
            calls.append(('generate',kw))
            return NS(sequences=Tensor((1,4)),scores=[Tensor((1,10),True)])
        obj.model=NS(generate=generate)
        return obj,calls

    def test_new_models_registered_once_with_immutable_revisions(self):
        self.assertEqual(len(b.MODELS),13)
        for name in ['qwen2.5-omni','qwen3-omni','phi4']:
            self.assertRegex(b.MODELS[name]['revision'],r'^[0-9a-f]{40}$')
        self.assertEqual(sum(s['identity']=='gpt-audio-1.5' for s in b.MODELS.values()),1)
        self.assertIn('Thinker',b.MODELS['qwen2.5-omni']['class'])
        self.assertIn('Thinker',b.MODELS['qwen3-omni']['class'])

    def test_new_adapters_pass_audio_to_the_processor_and_return_scores(self):
        wave=[0.]*1600
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'clip.wav';path.write_bytes(b'fixture')
            for name in ['qwen2.5-omni','qwen3-omni','phi4']:
                with self.subTest(name=name),patch.object(b,'decode_wave',return_value=wave):
                    adapter,calls=self.adapter(name)
                    response=adapter('Choose meaning A or B',path,'audio/wav','interpretation')
                    kwargs=next(c[1] for c in calls if c[0]=='processor')
                    if name=='phi4':
                        self.assertEqual(kwargs['audios'],[(wave,16000)])
                        self.assertIn('<|audio_1|>',kwargs['text'])
                    else:self.assertEqual(kwargs['audio'],[wave])
                    self.assertEqual(response['answer'],'A');self.assertEqual(response['p_a'],.8)
                    self.assertEqual(response['model_version'],b.MODELS[name]['revision'])

    def test_text_only_track_does_not_attach_audio(self):
        for name in ['qwen2.5-omni','qwen3-omni','phi4']:
            with self.subTest(name=name):
                adapter,calls=self.adapter(name,has_audio=False)
                adapter('Transcript: shared words',None,None,'interpretation')
                kwargs=next(c[1] for c in calls if c[0]=='processor')
                self.assertNotIn('audio',kwargs);self.assertNotIn('audios',kwargs)
                self.assertNotIn('<|audio_1|>',kwargs['text'])

    def test_phi_generation_gets_explicit_legacy_logits_argument(self):
        adapter,calls=self.adapter('phi4',has_audio=False)
        adapter('Select A or B',None,None,'interpretation')
        kwargs=next(c[1] for c in calls if c[0]=='generate')
        self.assertEqual(kwargs['num_logits_to_keep'],1)
        self.assertFalse(kwargs['use_cache'])
        self.assertTrue(kwargs['output_scores'])

    def test_missing_audio_features_stop_new_adapters(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'clip.wav';path.write_bytes(b'fixture')
            for name in ['qwen2.5-omni','qwen3-omni','phi4']:
                with self.subTest(name=name),patch.object(b,'decode_wave',return_value=[0.]*1600):
                    adapter,_=self.adapter(name,missing_features=True)
                    with self.assertRaisesRegex(ValueError,'Missing/nonfinite audio features'):
                        adapter('Choose',path,'audio/wav','interpretation')


if __name__=='__main__':unittest.main()
