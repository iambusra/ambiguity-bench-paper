import csv
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from publish_noise_annotations import patch_csv, patch_records, PREFIX


class NoisePublishTests(unittest.TestCase):
    def test_csv_adds_only_noise_column_and_distinguishes_false_from_unknown(self):
        data = b'file_name,text\na.wav,one\nb.wav,two\nc.wav,three\n'
        labels = {'data/native/a.wav': {'noisy_but_understandable': True},
                  'data/native/b.wav': {'noisy_but_understandable': False}}
        output, found = patch_csv(data, 'native', labels)
        rows = list(csv.DictReader(io.StringIO(output.decode())))
        self.assertEqual(found, set(labels))
        self.assertEqual([r['noisy_but_understandable'] for r in rows], ['true', 'false', ''])
        self.assertEqual([{k:v for k,v in r.items() if k != 'noisy_but_understandable'} for r in rows],
                         list(csv.DictReader(io.StringIO(data.decode()))))

    def test_existing_labels_survive_if_not_in_new_upload(self):
        data = b'file_name,noisy_but_understandable\na.wav,true\nb.wav,false\n'
        output, found = patch_csv(data, 'native', {})
        self.assertEqual(found, set())
        self.assertEqual([r['noisy_but_understandable'] for r in csv.DictReader(io.StringIO(output.decode()))], ['true', 'false'])

    def test_railway_preserves_rows_and_other_fields(self):
        original = [{'destination':'audio/a.wav','sha256':'abc','existing':'preserved'},
                    {'destination':'audio/b.wav','sha256':'def','noisy_but_understandable':True},
                    {'destination':'audio/c.wav','sha256':'ghi'}]
        labels = {PREFIX+'/audio/a.wav': {'sha256':'abc','noisy_but_understandable':False}}
        output, found = patch_records(json.dumps(original).encode(), labels)
        rows = json.loads(output)
        self.assertEqual(found, set(labels))
        self.assertIs(rows[0]['noisy_but_understandable'], False)
        self.assertIs(rows[1]['noisy_but_understandable'], True)
        self.assertIsNone(rows[2]['noisy_but_understandable'])
        self.assertEqual(rows[0]['existing'], 'preserved')
        labels[PREFIX+'/audio/a.wav']['sha256']='changed'
        with self.assertRaises(ValueError): patch_records(json.dumps(original).encode(), labels)


if __name__ == '__main__': unittest.main()
