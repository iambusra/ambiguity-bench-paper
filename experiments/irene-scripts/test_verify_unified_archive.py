"""Reject malformed archives and changed frozen code before executing a snapshot."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import warnings
import zipfile
import verify_unified_archive as verifier
import realtime_adapter
from test_realtime_pilot import response


class ArchiveVerificationTests(unittest.TestCase):
    def hosted_receipt(self):
        return {'raw': {'session_updated': {'session': dict(realtime_adapter.session_config(), model=realtime_adapter.MODEL)},
                        'response_done': {'response': response()}},
                'transport_audio': None, 'prepared_audio_sha256': None}

    def test_hosted_text_session_and_usage_are_verified_offline(self):
        receipt = self.hosted_receipt()
        self.assertGreater(verifier.verify_hosted_receipt(realtime_adapter, receipt, 'text_only'), 0)
        receipt['raw']['session_updated']['session']['instructions'] = 'Changed model instruction'
        with self.assertRaises(realtime_adapter.ContractError):
            verifier.verify_hosted_receipt(realtime_adapter, receipt, 'text_only')

    def test_hosted_native_audio_routing_requires_matching_transport_hash(self):
        receipt = self.hosted_receipt()
        receipt['raw']['response_done']['response'] = response(audio=True)
        receipt['prepared_audio_sha256'] = 'encoded-source'
        receipt['transport_audio'] = {'format': 'pcm_s16le', 'sample_rate': 24000, 'channels': 1,
                                      'seconds': 3.0, 'encoded_sha256': 'encoded-source'}
        verifier.verify_hosted_receipt(realtime_adapter, receipt, 'audio_reference')
        receipt['transport_audio']['encoded_sha256'] = 'different-clip'
        with self.assertRaisesRegex(ValueError, 'transport metadata'):
            verifier.verify_hosted_receipt(realtime_adapter, receipt, 'audio_reference')

    def test_duplicate_members_are_rejected_before_source_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); archive = root/'duplicate.zip'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                with zipfile.ZipFile(archive, 'w') as z:
                    z.writestr('full-run.json', '{}'); z.writestr('full-run.json', '{}')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                verifier.verify(archive, root/'source', 'qwen2.5-omni', root/'output')
            self.assertFalse((root/'output').exists())

    def test_parent_paths_are_rejected_without_extracting_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); archive = root/'unsafe.zip'
            with zipfile.ZipFile(archive, 'w') as z:z.writestr('../outside.json', '{}')
            with self.assertRaisesRegex(ValueError, 'Unsafe archive'):
                verifier.verify(archive, root/'source', 'qwen2.5-omni', root/'output')
            self.assertFalse((root/'outside.json').exists())

    def test_changed_frozen_code_is_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'unified_bench.py').write_text("raise AssertionError('must not execute')")
            with self.assertRaisesRegex(ValueError, 'changed'):
                verifier.frozen_runner(root, {'unified_bench.py': hashlib.sha256(b'original').hexdigest()})


if __name__ == '__main__':unittest.main()
