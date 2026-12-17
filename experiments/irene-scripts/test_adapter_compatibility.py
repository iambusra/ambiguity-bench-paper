import contextlib
import io
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import Mock, patch
import unified_bench as b


class AdapterCompatibilityTests(unittest.TestCase):
    def test_omni_uses_pinned_eos_without_changing_answer_budget(self):
        for task,limit in [('interpretation',32),('sarcasm',8)]:
            g=b.generation('qwen2.5-omni',task)
            self.assertEqual(g['eos_token_id'],151645)
            self.assertEqual(g['pad_token_id'],151643)
            self.assertEqual(g['max_new_tokens'],limit)
            self.assertFalse(g['do_sample'])
        for model in ['qwen','voxtral','phi4']:
            self.assertNotIn('eos_token_id',b.generation(model,'interpretation'))

    def test_eos_at_length_limit_is_still_a_finished_response(self):
        self.assertEqual(b.generation_stop([32]*31+[151645],32,151645),(True,'eos'))
        self.assertEqual(b.generation_stop([32]*32,32,151645),(False,'length_limit'))
        self.assertEqual(b.generation_stop([32,151645],32,151645),(True,'eos'))
        self.assertEqual(b.generation_stop([32],32,None),(True,'other'))
        self.assertEqual(b.generation_stop([32,151645],2,[151645,151643]),(True,'eos'))

    def fixture(self,existing=False):
        class Base: pass
        class Unrelated: pass
        class Mixin:
            def prepare_inputs_for_generation(self,*a,**kw):return dict(input_ids=kw.get('input_ids'))
        if existing:Base.prepare_inputs_for_generation=lambda self,*a,**kw:'native'
        outer=type('Phi4MMForCausalLM',(),{'__module__':'phi4_runtime_fixture'})
        config=Mock(return_value=NS(auto_map={'AutoModelForCausalLM':'modeling_phi4mm.Phi4MMForCausalLM'}))
        loader=Mock(return_value=outer)
        fake=NS(AutoConfig=NS(from_pretrained=config),PreTrainedModel=Unrelated)
        modules={'phi4_runtime_fixture':NS(Phi4MMModel=Base),
                 'transformers.dynamic_module_utils':NS(get_class_from_dynamic_module=loader),
                 'transformers.generation':NS(GenerationMixin=Mixin)}
        return Base,Unrelated,Mixin,config,loader,fake,modules

    def test_phi4_restores_method_only_on_pinned_base_class(self):
        Base,Other,Mixin,config,loader,fake,modules=self.fixture()
        self.assertFalse(hasattr(Base(),'prepare_inputs_for_generation'))
        with patch.dict(sys.modules,modules),contextlib.redirect_stdout(io.StringIO()):
            b.prepare_phi4_compatibility(fake,b.MODELS['phi4'])
        # This is the attribute PEFT 0.13.2 captures during LoRA construction.
        captured=Base().prepare_inputs_for_generation
        self.assertEqual(captured(input_ids='tokens'),{'input_ids':'tokens'})
        self.assertIs(Base.prepare_inputs_for_generation,Mixin.prepare_inputs_for_generation)
        self.assertFalse(hasattr(Other,'prepare_inputs_for_generation'))
        self.assertTrue(config.call_args.kwargs['local_files_only'])
        self.assertTrue(loader.call_args.kwargs['local_files_only'])
        self.assertEqual(loader.call_args.kwargs['revision'],b.MODELS['phi4']['revision'])

    def test_phi4_preserves_native_method_when_already_available(self):
        Base,Other,Mixin,config,loader,fake,modules=self.fixture(existing=True)
        original=Base.prepare_inputs_for_generation
        with patch.dict(sys.modules,modules),contextlib.redirect_stdout(io.StringIO()):
            b.prepare_phi4_compatibility(fake,b.MODELS['phi4'])
        self.assertIs(Base.prepare_inputs_for_generation,original)


if __name__=='__main__':unittest.main()
