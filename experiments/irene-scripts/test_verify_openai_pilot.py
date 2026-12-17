"""Reproduce the retained failed pilot without inference or changing originals."""
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import verify_openai_pilot as verifier

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT/'results/unified/gpt-audio15-pilot-v4/original'
SOURCE = ROOT/'provenance/unified-runs/gpt-audio15-pilot-v4'


class OpenAIPilotArchiveTests(unittest.TestCase):
    def archive(self, root, tamper=False):
        path = root/'pilot.zip'
        with zipfile.ZipFile(path, 'w') as z:
            for p in sorted(ORIGINAL.rglob('*')):
                if p.is_file():
                    payload = p.read_bytes()
                    if tamper and '/receipts/' in str(p):
                        record = json.loads(payload)
                        if record['status'] == 'ok':
                            record['answer'] = 'modified'
                            payload = json.dumps(record).encode()
                    z.writestr(str(p.relative_to(ORIGINAL)), payload)
        return path

    @unittest.skipUnless((ORIGINAL/'openai-pilot-submission.json').is_file(), 'External historical raw-receipt fixture is not bundled')
    def test_failed_pilot_reproduces_with_original_bytes_and_usage_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = verifier.verify(self.archive(root), SOURCE, root/'audit')
            self.assertEqual(report['saved_unique_requests'], 3)
            self.assertEqual(report['request_status_counts'], {'ok':2, 'api_error':1})
            self.assertEqual(report['readiness']['valid_trials'], 2)
            self.assertEqual(report['listed_price_cost_usd_successful_requests_only'], '0.002603')
            self.assertTrue(report['original_predictions_scores_readiness_reproduced'])
            for p in ORIGINAL.rglob('*'):
                if p.is_file():
                    self.assertEqual(p.read_bytes(), (root/'audit/original'/p.relative_to(ORIGINAL)).read_bytes())

    @unittest.skipUnless((ORIGINAL/'openai-pilot-submission.json').is_file(), 'External historical raw-receipt fixture is not bundled')
    def test_changed_answer_is_rejected_before_writing_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, 'differs from provider'):
                verifier.verify(self.archive(root, tamper=True), SOURCE, root/'audit')
            self.assertFalse((root/'audit').exists())

    def test_existing_reports_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root/'audit'; output.mkdir()
            sentinel = output/'existing.json'; sentinel.write_bytes(b'original result')
            with self.assertRaisesRegex(ValueError, 'new output directory'):
                verifier.verify(root/'nonexistent.zip', SOURCE, output)
            self.assertEqual(sentinel.read_bytes(), b'original result')


if __name__ == '__main__':unittest.main()
