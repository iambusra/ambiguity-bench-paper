"""External input boundaries, using synthetic records and no provider access."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import unified_bench as b
from test_answer_parsing import fixture_data

SPEC = importlib.util.spec_from_file_location(
    'external_staging', Path(__file__).resolve().parents[1]/'scripts/stage_unified.py')
staging = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(staging)


class ExternalDataTests(unittest.TestCase):
    def test_missing_metadata_fails_without_a_hub_or_private_github_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(b, 'ROOT', Path(temporary)), patch.object(b, 'DATA_ROOT', None), \
                    patch.object(b.subprocess, 'check_output', side_effect=AssertionError('No GitHub access')):
                with self.assertRaisesRegex(FileNotFoundError, 'AMBIGUITY_DATA_ROOT'):
                    b.hf_file('metadata/data/contrast/metadata.jsonl')
                with self.assertRaisesRegex(FileNotFoundError, 'AMBIGUITY_DATA_ROOT'):
                    b.github_json('outputs/sarcasm-cluster/data/gold.json')

    def test_external_metadata_still_requires_the_frozen_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/'release-metadata/contrast/metadata.jsonl'
            path.parent.mkdir(parents=True)
            path.write_text('{"synthetic":true}\n')
            with patch.object(b, 'DATA_ROOT', root), \
                    patch.dict(b.METADATA_HASHES, contrast=b.digest(path.read_bytes())):
                self.assertEqual(b.hf_file('metadata/data/contrast/metadata.jsonl'), path.resolve())
                path.write_text('{"synthetic":false}\n')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    b.hf_file('metadata/data/contrast/metadata.jsonl')

    def test_external_historical_json_has_no_private_repository_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/'legacy/gold.json'
            path.parent.mkdir()
            path.write_text('[{"synthetic":true}]\n')
            with patch.object(b, 'DATA_ROOT', root), \
                    patch.dict(b.LEGACY_HASHES, {'gold.json': b.digest(path.read_bytes())}), \
                    patch.object(b.subprocess, 'check_output', side_effect=AssertionError('No GitHub access')):
                self.assertEqual(b.github_json('ignored/gold.json'), [{'synthetic': True}])
                with self.assertRaisesRegex(FileNotFoundError, 'Missing external historical reference'):
                    b.github_json('ignored/inputs.json')

    def test_staging_requires_external_data_before_creating_a_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)/'execution'
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(FileNotFoundError, '--data-root'):
                    staging.stage(target)
            self.assertFalse(target.exists())

    def test_staging_copies_only_the_explicit_reference_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            references = root/'external'
            for view in ('contrast', 'perception'):
                p = references/'release-metadata'/view/'metadata.jsonl'
                p.parent.mkdir(parents=True)
                p.write_text('{"synthetic":true}\n')
            (references/'legacy').mkdir()
            for name in ('inputs.json', 'gold.json', 'pilot.json', 'core.json'):
                (references/'legacy'/name).write_text('[]\n')
            target = root/'execution'
            with patch.object(staging, 'load_runner', return_value=b), \
                    patch.object(b, 'load_data', return_value=fixture_data()), \
                    contextlib.redirect_stdout(io.StringIO()):
                staging.stage(target, data_root=references)
            self.assertEqual((target/'legacy/core.json').read_text(), '[]\n')
            self.assertTrue((target/'unified_bench.py').is_file())
            self.assertTrue((target/'PILOT-PLAN.json').is_file())
            self.assertFalse((target/'audio').exists())


if __name__ == '__main__':
    unittest.main()
