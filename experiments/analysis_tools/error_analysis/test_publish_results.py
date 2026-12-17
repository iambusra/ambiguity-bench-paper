"""Checks for portable result-table exports without loading figure libraries."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('publish_results', Path(__file__).with_name('publish_results.py'))
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PublicationTables(unittest.TestCase):
    def test_csv_round_trip_with_lf_and_quoted_fields(self):
        rows = [{'model': 'model, one', 'accuracy': 0.125, 'pair_accuracy': None}]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'summary.csv'
            MODULE.write_csv(target, rows)
            self.assertNotIn(b'\r', target.read_bytes())
            with target.open(newline='') as stream:
                result = list(csv.DictReader(stream))
            self.assertEqual(result, [{'model': 'model, one', 'accuracy': '0.125', 'pair_accuracy': ''}])


if __name__ == '__main__':
    unittest.main()
