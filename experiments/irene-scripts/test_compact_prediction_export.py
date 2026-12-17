"""Publication export keeps only model decisions, never corpus annotations."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    'compact_predictions', Path(__file__).resolve().parents[1]/'scripts/export_compact_predictions.py')
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)


def fixture():
    return [dict(task='interpretation', recording_id=rid, track=condition, order=order,
                 prediction='r1', status='ok', text='PRIVATE TEXT', label='r2',
                 interpretation_1='PRIVATE OPTION', speaker_id='PRIVATE RECRUITMENT ID')
            for rid in ('synthetic-a', 'synthetic-b')
            for condition in sorted(exporter.CONDITIONS) for order in (0, 1)]


class CompactExportTests(unittest.TestCase):
    def test_only_allowlisted_prediction_fields_leave_the_archive(self):
        result = exporter.normalize(fixture(), 'fixture-model', expected_recordings=2)
        self.assertEqual(len(result), 12)
        self.assertTrue(all(set(row) == set(exporter.FIELDS) for row in result))
        self.assertNotIn('PRIVATE', str(result))
        self.assertTrue(all(row['prediction'] == 'r1' for row in result))

    def test_missing_or_duplicate_slots_cannot_be_published_as_complete(self):
        rows = fixture()
        for invalid in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                exporter.normalize(invalid, 'fixture-model', expected_recordings=2)

    def test_invalid_outputs_remain_invalid_and_historical_task_is_excluded(self):
        rows = fixture()
        rows[0].update(prediction=None, status='invalid_output')
        rows.append(dict(task='sarcasm', raw_text='PRIVATE HISTORICAL OUTPUT'))
        result = exporter.normalize(rows, 'fixture-model', expected_recordings=2)
        self.assertEqual(len(result), 12)
        invalid = [row for row in result if row['status'] == 'invalid_output']
        self.assertEqual(len(invalid), 1)
        self.assertIsNone(invalid[0]['prediction'])


if __name__ == '__main__':
    unittest.main()
