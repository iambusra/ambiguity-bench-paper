import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import checkpoint_cache as c


class CheckpointCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.cache=self.root/'hub'
        self.spec=dict(repo='fixture/model',revision='a'*40,files=[
            dict(name='config.json',size=3,blob='b'*40),
            dict(name='model.safetensors',size=8,blob='c'*64)])
        self.patcher=patch.object(c,'catalog',return_value=self.spec)
        self.patcher.start();self.addCleanup(self.patcher.stop)

    def snapshot(self):return self.cache/'models--fixture--model'/'snapshots'/self.spec['revision']

    def test_plan_never_imports_models_or_network_and_never_creates_cache(self):
        with patch.dict(sys.modules,torch=None,transformers=None,huggingface_hub=None),patch.object(c.shutil,'disk_usage',return_value=NS(free=100)):
            result=c.plan('phi4',self.cache,10)
        self.assertEqual(result['additional_bytes'],11)
        self.assertTrue(result['enough_space']);self.assertFalse(result['ready_for_inference'])
        self.assertFalse(self.cache.exists())

    def test_low_disk_blocks_before_hub_import(self):
        with patch.dict(sys.modules,huggingface_hub=None),patch.object(c.shutil,'disk_usage',return_value=NS(free=20)):
            with self.assertRaisesRegex(ValueError,'No download started'):c.download('phi4',self.cache,10)
        self.assertFalse(self.cache.exists())

    def test_complete_snapshot_needs_no_download_even_on_full_disk(self):
        self.snapshot().mkdir(parents=True)
        for f in self.spec['files']:(self.snapshot()/f['name']).write_bytes(b'x'*f['size'])
        with patch.dict(sys.modules,huggingface_hub=None),patch.object(c.shutil,'disk_usage',return_value=NS(free=0)),contextlib.redirect_stdout(io.StringIO()):
            result=c.download('phi4',self.cache,10)
        self.assertTrue(result['ready_for_inference'])

    def test_blob_without_snapshot_link_does_not_reserve_duplicate_weight_space(self):
        blobs=self.cache/'models--fixture--model'/'blobs';blobs.mkdir(parents=True)
        for f in self.spec['files']:(blobs/f['blob']).write_bytes(b'x'*f['size'])
        with patch.object(c.shutil,'disk_usage',return_value=NS(free=100)):
            result=c.plan('phi4',self.cache,10)
        self.assertEqual(result['additional_bytes'],0)
        self.assertFalse(result['ready_for_inference'])

    def test_explicit_download_uses_exact_catalog_and_reuses_completed_files(self):
        calls=[]
        def hub(repo,filename,revision,cache_dir):
            calls.append((repo,filename,revision,cache_dir))
            f=next(f for f in self.spec['files'] if f['name']==filename)
            p=self.snapshot()/filename;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'x'*f['size']);return str(p)
        self.snapshot().mkdir(parents=True);(self.snapshot()/'config.json').write_bytes(b'abc')
        with patch.dict(sys.modules,huggingface_hub=NS(hf_hub_download=hub)),patch.dict(c.os.environ,{},clear=False),patch.object(c.shutil,'disk_usage',return_value=NS(free=100)),contextlib.redirect_stdout(io.StringIO()):
            result=c.download('phi4',self.cache,10)
        self.assertTrue(result['ready_for_inference']);self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][1],'model.safetensors')
        self.assertEqual(calls[0][2],self.spec['revision'])

    def test_home_cache_rejected(self):
        with self.assertRaisesRegex(ValueError,'outside your home'):c.scratch_cache(Path.home()/'.cache'/'huggingface'/'hub')

    def test_phi_cache_workaround_is_explicit_and_baseline_models_unchanged(self):
        from unified_bench import generation
        self.assertFalse(generation('phi4','interpretation')['use_cache'])
        self.assertFalse(generation('phi4','sarcasm')['use_cache'])
        for name in ['qwen','voxtral','qwen2.5-omni']:
            self.assertTrue(generation(name,'interpretation')['use_cache'])


if __name__=='__main__':unittest.main()
