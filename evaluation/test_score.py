"""Synthetic tests for the new compact scorer, without corpus fixtures."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from score import Columns, ValidationError, jsonl_rows, main, reference_rows, score


def references():
    return [
        {'id': 'toy-1', 'pair_id': 'toy-pair-1', 'category': 'toy-question', 'answer': 'A'},
        {'id': 'toy-2', 'pair_id': 'toy-pair-1', 'category': 'toy-question', 'answer': 'B'},
        {'id': 'toy-3', 'pair_id': 'toy-pair-2', 'category': 'toy-focus', 'answer': 'A'},
        {'id': 'toy-4', 'pair_id': 'toy-pair-2', 'category': 'toy-focus', 'answer': 'B'},
    ]


def predictions():
    return [{'id': row['id'], 'prediction': row['answer']} for row in references()]


class ScoringTests(unittest.TestCase):
    def test_recording_and_pair_denominators(self):
        selected = predictions()
        selected[-1]['prediction'] = 'A'
        result = score(references(), selected)
        self.assertEqual(result['recording_count'], 4)
        self.assertEqual(result['pair_count'], 2)
        self.assertEqual(result['correct_recordings'], 3)
        self.assertEqual(result['correct_pairs'], 1)
        self.assertEqual(result['recording_accuracy'], 75)
        self.assertEqual(result['pair_accuracy'], 50)
        self.assertEqual(result['category_accuracy']['toy-question']['recording_accuracy'], 100)
        self.assertEqual(result['category_accuracy']['toy-focus']['recording_accuracy'], 50)

    def test_one_correct_member_in_each_pair_gives_zero_pair_accuracy(self):
        selected = predictions()
        selected[1]['prediction'] = 'A'
        selected[3]['prediction'] = 'A'
        result = score(references(), selected)
        self.assertEqual(result['recording_accuracy'], 50)
        self.assertEqual(result['pair_accuracy'], 0)

    def test_empty_reference_rejected(self):
        with self.assertRaisesRegex(ValidationError, 'no recordings'):
            score([], [])

    def test_missing_predictions_rejected(self):
        with self.assertRaisesRegex(ValidationError, 'Missing predictions for 1'):
            score(references(), predictions()[:-1])

    def test_duplicate_prediction_rejected(self):
        selected = predictions()
        with self.assertRaisesRegex(ValidationError, 'duplicate prediction'):
            score(references(), selected + [selected[0]])

    def test_unknown_prediction_rejected(self):
        selected = predictions()
        selected[0]['id'] = 'unrecognized-toy'
        with self.assertRaisesRegex(ValidationError, 'unknown prediction'):
            score(references(), selected)

    def test_invalid_prediction_rejected(self):
        for answer in ['a', 'A because', '', None, 1, {'prediction': 'A'}]:
            with self.subTest(answer=answer):
                selected = predictions()
                selected[0]['prediction'] = answer
                with self.assertRaisesRegex(ValidationError, 'uppercase A or B'):
                    score(references(), selected)

    def test_reference_ids_must_be_unique_nonempty_strings(self):
        for value in ['toy-2', '', ' ', None, 17]:
            with self.subTest(value=value):
                rows = references()
                rows[0]['id'] = value
                with self.assertRaises(ValidationError):
                    score(rows, predictions())

    def test_incomplete_or_overfull_pair_rejected(self):
        for change in ('remove', 'add'):
            rows = references()
            if change == 'remove':
                rows.pop()
            else:
                rows.append({**rows[-1], 'id': 'toy-5'})
            with self.subTest(change=change), self.assertRaisesRegex(ValidationError, 'exactly two'):
                score(rows, predictions())

    def test_inconsistent_pair_category_rejected(self):
        rows = references()
        rows[0]['category'] = 'different-category'
        with self.assertRaisesRegex(ValidationError, 'same category'):
            score(rows, predictions())

    def test_collapsed_reference_pair_rejected(self):
        rows = references()
        rows[1]['answer'] = 'A'
        with self.assertRaisesRegex(ValidationError, 'one A and one B'):
            score(rows, predictions())

    def test_invalid_reference_answer_rejected(self):
        rows = references()
        rows[0]['answer'] = 'question'
        with self.assertRaisesRegex(ValidationError, 'uppercase A or B'):
            score(rows, predictions())

    def test_column_mapping(self):
        mapped = [dict(rid=x['id'], pair=x['pair_id'], kind=x['category'], gold=x['answer']) for x in references()]
        result = score(mapped, predictions(), Columns('rid', 'pair', 'kind', 'gold'))
        self.assertEqual(result['recording_accuracy'], 100)
        self.assertEqual(result['pair_accuracy'], 100)

    def test_column_names_must_be_distinct(self):
        with self.assertRaisesRegex(ValidationError, 'distinct'):
            score(references(), predictions(), Columns('id', 'id', 'category', 'answer'))

    def test_no_input_mutation(self):
        refs, selected = references(), predictions()
        before = copy.deepcopy((refs, selected))
        score(refs, selected)
        self.assertEqual((refs, selected), before)

    def test_output_has_no_recording_ids_or_answers(self):
        rendered = json.dumps(score(references(), predictions()))
        self.assertNotIn('toy-1', rendered)
        self.assertNotIn('toy-pair-1', rendered)
        self.assertNotIn('"answer"', rendered)


class FileAndCliTests(unittest.TestCase):
    def test_jsonl_rows_validates_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.jsonl'
            path.write_text('{"id":"toy-1"}\n\n[]\n', encoding='utf-8')
            with self.assertRaisesRegex(ValidationError, 'expected an object'):
                jsonl_rows(path)

    def test_malformed_json_error_has_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.jsonl'
            path.write_text('{}\nnot-json\n', encoding='utf-8')
            with self.assertRaisesRegex(ValidationError, 'fixture.jsonl:2: invalid JSON'):
                jsonl_rows(path)

    def test_wrong_reference_extension_rejected(self):
        with self.assertRaisesRegex(ValidationError, 'must be JSONL'):
            reference_rows(Path('fixture.csv'))

    def test_parquet_missing_dependency_has_clear_error(self):
        with mock.patch.dict(sys.modules, {'pyarrow': None, 'pyarrow.parquet': None}):
            with self.assertRaisesRegex(ValidationError, 'requires pyarrow'):
                reference_rows(Path('fixture.parquet'))

    def test_help_works_without_data_or_pyarrow(self):
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('score.py')), '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--data', result.stdout)

    def test_cli_writes_aggregate_report_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference, selected, output = root / 'reference.jsonl', root / 'predictions.jsonl', root / 'report.json'
            reference.write_text(''.join(json.dumps(x) + '\n' for x in references()), encoding='utf-8')
            selected.write_text(''.join(json.dumps(x) + '\n' for x in predictions()), encoding='utf-8')
            initial = reference.read_bytes(), selected.read_bytes()
            with mock.patch('sys.stdout'):
                status = main([str(selected), '--data', str(reference), '--output', str(output)])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(output.read_text())['pair_accuracy'], 100)
            self.assertEqual((reference.read_bytes(), selected.read_bytes()), initial)

    def test_cli_refuses_overwriting_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference, selected = root / 'reference.jsonl', root / 'predictions.jsonl'
            reference.write_text(''.join(json.dumps(x) + '\n' for x in references()), encoding='utf-8')
            selected.write_text(''.join(json.dumps(x) + '\n' for x in predictions()), encoding='utf-8')
            initial = reference.read_bytes(), selected.read_bytes()
            with mock.patch('sys.stderr'), self.assertRaises(SystemExit) as error:
                main([str(selected), '--data', str(reference), '--output', str(reference)])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual((reference.read_bytes(), selected.read_bytes()), initial)


if __name__ == '__main__':
    unittest.main()
