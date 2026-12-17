"""Focused tests for semantic labels, fixed-label order comparisons and invalids."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_support import (MODELS, TRACKS, build_semantic_labels, category_summary,
                             semantic_map, validate_full_dataset)


def trial(recording, label, order, prediction, view='contrast'):
    return {
        'model': 'qwen', 'view': view, 'track': 'audio_reference',
        'category': 'question_vs_statement', 'recording_id': recording,
        'pair': 'one-pair', 'label': label, 'order': order,
        'prediction': prediction, 'correct': prediction == label,
        'status': 'ok' if prediction is not None else 'invalid_output',
    }


class PrepareSupportTests(unittest.TestCase):
    def test_question_and_sarcasm_map_meanings_not_interpretation_positions(self):
        question = {'category': 'question_vs_statement', 'interpretation_1': 'The speaker asks whether there is a problem.'}
        statement = dict(question, interpretation_1='The speaker states that there is a problem.')
        sarcastic = {'category': 'sarcasm', 'interpretation_1': 'The speaker is sarcastic.'}
        genuine = dict(sarcastic, interpretation_1='The speaker is genuine.')
        self.assertEqual(semantic_map(question), {'r1': 'question', 'r2': 'statement'})
        self.assertEqual(semantic_map(statement), {'r2': 'question', 'r1': 'statement'})
        self.assertEqual(semantic_map(sarcastic), {'r1': 'sarcastic', 'r2': 'genuine'})
        self.assertEqual(semantic_map(genuine), {'r2': 'sarcastic', 'r1': 'genuine'})

    def test_semantic_export_excludes_categories_without_common_meaning_classes(self):
        metadata = {
            'q': {'category': 'question_vs_statement', 'interpretation_1': 'Question intonation', 'pair_id': 'q1', 'label': 'r2'},
            'f': {'category': 'contrastive_focus', 'interpretation_1': 'Focus on the subject', 'pair_id': 'f1', 'label': 'r1'},
        }
        self.assertEqual(build_semantic_labels(metadata), {'q': {
            'recording_id': 'q', 'category': 'question_vs_statement', 'item': 'q1',
            'mapping': {'r1': 'question', 'r2': 'statement'}, 'semantic_label': 'statement', 'label': 'r2',
        }})

    def test_option_swap_compares_meanings_and_pair_statistics(self):
        # Keeping r1 across orders changes the displayed letter, not the meaning.
        rows = [trial('a', 'r1', 0, 'r1'), trial('a', 'r1', 1, 'r1'),
                trial('b', 'r2', 0, 'r1'), trial('b', 'r2', 1, 'r2')]
        result = category_summary(rows)
        self.assertEqual(result['valid_both_orders'], 2)
        self.assertEqual(result['semantic_order_agreement_valid_only'], .5)
        self.assertEqual(result['micro_recording_accuracy'], .75)
        self.assertEqual(result['per_label_recall'], {'r1': 1, 'r2': .5})
        self.assertEqual([result['P0'], result['P1'], result['P2']], [0, .5, .5])
        self.assertEqual(result['strict_both_orders_pair_accuracy'], 0)

    def test_invalid_responses_stay_wrong_but_are_excluded_from_order_consistency(self):
        rows = [trial('a', 'r1', 0, 'r1'), trial('a', 'r1', 1, 'r1'),
                trial('b', 'r2', 0, None), trial('b', 'r2', 1, None)]
        result = category_summary(rows)
        self.assertEqual(result['expected_order_trials'], 4)
        self.assertEqual(result['status_counts'], {'ok': 2, 'invalid_output': 2})
        self.assertEqual(result['micro_recording_accuracy'], .5)
        self.assertEqual(result['per_label_recall']['r2'], 0)
        self.assertEqual(result['valid_both_orders'], 1)
        self.assertEqual(result['semantic_order_agreement_valid_only'], 1)
        self.assertEqual([result['P0'], result['P1'], result['P2']], [0, 1, 0])

    def test_perception_has_no_pair_metrics_and_missing_class_recall_is_undefined(self):
        rows = [trial('a', 'r1', 0, 'r1', 'perception'), trial('a', 'r1', 1, 'r1', 'perception')]
        result = category_summary(rows)
        self.assertEqual(result['per_label_recall'], {'r1': 1, 'r2': None})
        self.assertIsNone(result['strict_both_orders_pair_accuracy'])
        self.assertTrue(all(result[key] is None for key in ('P0', 'P1', 'P2')))

    def test_missing_duplicate_and_inconsistent_order_slots_fail(self):
        rows = [trial('a', 'r1', 0, 'r1', 'perception'), trial('a', 'r1', 1, 'r1', 'perception')]
        with self.assertRaisesRegex(ValueError, 'both answer orders'):
            category_summary(rows[:1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            category_summary(rows + [rows[0]])
        changed = deepcopy(rows)
        changed[1]['label'] = 'r2'
        changed[1]['correct'] = False
        with self.assertRaisesRegex(ValueError, 'Gold interpretation changed'):
            category_summary(changed)
        changed = deepcopy(rows)
        changed[0]['correct'] = False
        with self.assertRaisesRegex(ValueError, 'correctness'):
            category_summary(changed)

    def test_full_dataset_guard_rejects_partial_or_fixture_input(self):
        with self.assertRaisesRegex(ValueError, '4,466'):
            validate_full_dataset({}, [])

    def test_partition_counts_and_trial_membership_are_validated_together(self):
        metadata = {str(index): {
            'view': 'contrast' if index < 1458 else 'perception',
            'label': 'r1' if index % 2 == 0 else 'r2',
            'category': 'question_vs_statement',
        } for index in range(4466)}
        trials = [{
            'model': model, 'track': track, 'recording_id': recording_id,
            'order': order, 'task': 'interpretation', **meta,
        } for model in MODELS for track in TRACKS
            for recording_id, meta in metadata.items() for order in (0, 1)]
        validate_full_dataset(metadata, trials, 'perceived')
        with self.assertRaisesRegex(ValueError, 'recording counts'):
            validate_full_dataset(metadata, trials, 'historical')
        trials[0]['view'] = 'perception'
        with self.assertRaisesRegex(ValueError, 'disagrees with metadata: view'):
            validate_full_dataset(metadata, trials, 'perceived')

    def test_unknown_partition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown analysis partition'):
            validate_full_dataset({}, [], 'unknown')


if __name__ == '__main__':
    unittest.main()
