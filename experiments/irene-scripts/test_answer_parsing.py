"""Format-policy and offline legacy-receipt recovery tests; no inference."""
import builtins
import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_unified_bench import b
from test_balanced_pilot import sample_data
from answer_parsing import parse_choice, strict_answer
import rescore_saved as rescoring


USER_EXAMPLES = [
    'B: The students are in the library while discussing an article about the election.',
    'A: The copying happened while the speaker was in the studio, but the drive was located somewhere else.',
    'B: The speaker genuinely thanks someone for sustained assistance.',
    'B: The speaker genuinely praises a tactful and discreet announcement.',
    'A: The speaker genuinely thanks someone for sustained assistance.',
    'A: The students are in the library while discussing an article about the election.',
    'B: The speaker states that the situation will determine whether some people succeed or fail.',
    'B: The speaker sarcastically complains that the printer failed at the worst possible moment.',
    'A: The dummy was inside the fireplace when the listener saw it.',
    'B: You can put handcuffs on the young woman rather than use another restraint.',
]


class ParserTests(unittest.TestCase):
    def test_original_task_specific_strict_policy_is_preserved(self):
        self.assertEqual(strict_answer(' A. ', 'sarcasm'), 'A')
        self.assertIsNone(strict_answer(' A. ', 'interpretation'))
        self.assertEqual(parse_choice('B', 'interpretation'), ('B', 'strict_letter'))

    def test_exact_echo_is_grounded_in_the_displayed_option_order(self):
        options = ['meaning one.', 'meaning two.']
        self.assertEqual(parse_choice('A: meaning one.', 'interpretation', options), ('A', 'exact_option_echo'))
        self.assertEqual(parse_choice('B: meaning one.', 'interpretation', options[::-1]), ('B', 'exact_option_echo'))
        self.assertEqual(parse_choice('A: meaning two.', 'interpretation', options), (None, 'rejected'))

    def test_explanations_contradictions_and_ambiguous_outputs_are_rejected(self):
        options = ['meaning one.', 'meaning two.']
        for answer in ('A because...', 'A: meaning one. because...', 'A or B',
                       'A: meaning one.\nB: meaning two.', 'I choose A', 'a: meaning one.'):
            with self.subTest(answer=answer):
                self.assertEqual(parse_choice(answer, 'interpretation', options), (None, 'rejected'))
        self.assertEqual(parse_choice('A: same', 'interpretation', ['same', 'same']), (None, 'rejected'))
        self.assertEqual(parse_choice('A: meaning one.', 'interpretation'), (None, 'rejected'))

    def test_only_whitespace_and_unicode_composition_are_normalized(self):
        self.assertEqual(parse_choice('A:\n cafe\u0301   here.', 'interpretation', ['café here.', 'other']),
                         ('A', 'exact_option_echo'))
        self.assertEqual(parse_choice('A: Café here.', 'interpretation', ['café here.', 'other']), (None, 'rejected'))
        self.assertEqual(parse_choice('A: café here!', 'interpretation', ['café here.', 'other']), (None, 'rejected'))

    def test_historical_echo_matches_displayed_punctuation_and_answer_order(self):
        for choices in (['Sarcastic', 'Genuine'], ['Genuine', 'Sarcastic']):
            for index, letter in enumerate('AB'):
                for separator in ('.', ':'):
                    with self.subTest(choices=choices, letter=letter, separator=separator):
                        answer = f'{letter}{separator} {choices[index]}'
                        self.assertEqual(parse_choice(answer, 'sarcasm', choices),
                                         (letter, 'exact_option_echo'))

    def test_historical_echo_rejects_conflicts_explanations_and_wrong_task(self):
        choices = ['Sarcastic', 'Genuine']
        for answer in ('A. Genuine', 'B. Sarcastic', 'B. genuine',
                       'B. Genuine because...', 'A. Sarcastic\nB. Genuine'):
            with self.subTest(answer=answer):
                self.assertEqual(parse_choice(answer, 'sarcasm', choices), (None, 'rejected'))
        self.assertEqual(parse_choice('B. Genuine', 'interpretation', choices), (None, 'rejected'))
        self.assertEqual(parse_choice('B. Genuine', 'sarcasm'), (None, 'rejected'))

    def test_user_examples_match_real_frozen_choices_when_bundled(self):
        if not (b.ROOT / 'release-metadata/contrast/metadata.jsonl').is_file():
            self.skipTest('Private metadata is not bundled')
        rows, _ = b.load_data()
        for answer in USER_EXAMPLES:
            matches = [(row, order) for row in rows for order in (0, 1)
                       if b.options_for(row, 'interpretation', order)['AB'.index(answer[0])] == answer[3:]]
            self.assertTrue(matches, answer)
            for row, order in matches:
                self.assertEqual(b.parse_answer(answer, 'interpretation', b.options_for(row, 'interpretation', order)), answer[0])


def fixture_data():
    rows, legacy = sample_data()
    for row in rows:
        row['text'] = (row['speaker_pair_id'] if row['view'] == 'contrast' else row['recording_id'])
    for row in legacy:
        row['audio_sha256'] = b.digest(row['recording_id'].encode())
    return rows, legacy


def write_legacy_run(source, name='qwen'):
    rows, legacy = b.pilot_sample(*fixture_data())
    cases = b.make_cases(rows, legacy, list(b.TRACKS))
    selection = {'protocol': 'ambiguity-unified-stream-v3', 'scope': 'pilot', 'audio_source': 'stream',
                 'tasks': ['interpretation', 'sarcasm'], 'tracks': list(b.TRACKS),
                 'data_revision': b.DATA_REVISION, 'legacy_revision': b.BUSRA_REVISION,
                 'data_digest': b.digest({'current': rows, 'legacy': legacy}),
                 'recordings': [row['recording_id'] for row in rows],
                 'historical_recordings': [row['legacy']['id'] for row in legacy],
                 'coverage': b.coverage(rows, legacy)}
    manifest = {key: selection[key] for key in ('protocol', 'scope', 'audio_source', 'tracks', 'tasks', 'data_revision', 'legacy_revision', 'data_digest')}
    manifest.update(model=b.MODELS[name], data_repo=b.DATA_REPO,
                    generation={task: b.generation(name, task) for task in ('interpretation', 'sarcasm')},
                    software={'torch': 'fixture-original-runtime'}, script_sha256='original-v3-fixture')
    b.save(source / 'selection.json', selection)
    b.save(source / name / 'manifest.json', manifest)
    (source / name / 'worker.lock').touch()
    receipts, records = {}, []
    for case in cases:
        identity = rescoring.identity_for(case, manifest)
        request_id = b.digest(identity)
        if request_id not in receipts:
            number = len(receipts)
            letter = 'AB'[number % 2]
            option = b.options_for(case['row'], case['task'], case['order'])['AB'.index(letter)]
            answer = letter if number % 3 == 0 else f'{letter}: {option}'
            receipt = {'request_identity': identity, 'status': 'ok' if strict_answer(answer, case['task']) else 'invalid_output',
                       'answer': answer, 'finished': True, 'http_status': 200, 'p_a': .8,
                       'model_version': b.MODELS[name]['revision']}
            receipts[request_id] = receipt
            b.save(source / name / 'receipts' / (request_id + '.json'), receipt)
        receipt = receipts[request_id]
        prediction = b.canonical(strict_answer(receipt['answer'], case['task']), case['order'])
        cohorts = []
        if case['task'] == 'sarcasm':
            if case['row']['core']:
                cohorts = ['primary'] + ([] if case['row']['pilot'] else ['primary_uninspected'])
            else:
                cohorts = ['secondary']
        record = {key: case[key] for key in ('task', 'track', 'id', 'order', 'label', 'pair', 'item', 'speaker')}
        record.update(recording_id=case['row']['recording_id'], view=case['row']['view'], category=case['row']['category'],
                      job_id=request_id, status=receipt['status'], prediction=prediction,
                      correct=prediction == case['label'], p_r1=1-.8 if case['order'] else .8, cohorts=cohorts)
        records.append(record)
    b.save(source / name / 'expanded-predictions.json', records)
    return cases, records


class RescoringTests(unittest.TestCase):
    def setUp(self):
        # The original suite loads its benchmark module via an importlib spec.
        patcher = patch.object(rescoring, 'b', b)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_legacy_108_trial_recovery_has_no_inference_imports_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'original'; output = Path(temp) / 'rescored'
            write_legacy_run(source); write_legacy_run(source, 'voxtral')
            before = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
            original_import = builtins.__import__
            def no_inference_import(name, *args, **kwargs):
                if name.split('.')[0] in {'torch', 'transformers', 'huggingface_hub', 'pyarrow', 'requests', 'soundfile'}:
                    raise AssertionError('Offline rescoring must not import inference/network/audio libraries')
                return original_import(name, *args, **kwargs)
            with patch.object(b, 'load_data', return_value=fixture_data()), patch('builtins.__import__', side_effect=no_inference_import):
                checks = rescoring.rescore(source, output, ['qwen', 'voxtral'])
                self.assertEqual(checks, rescoring.rescore(source, output, ['qwen', 'voxtral']))
            for model in checks:
                self.assertEqual(checks[model]['valid_trials'], 108)
                self.assertEqual(checks[model]['unique_saved_requests'], 100)
                self.assertEqual(checks[model]['status'], 'passed')
                self.assertGreater(checks[model]['recovered_option_echo_trials'], 0)
                self.assertLess(checks[model]['strict_valid_trials'], 108)
                self.assertTrue((output / model / 'scores-strict.json').is_file())
            after = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
            self.assertEqual(before, after)

    def test_conflicting_echo_or_unfinished_response_is_not_recovered(self):
        for variant in ('conflict', 'unfinished'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp:
                source = Path(temp) / 'original'; output = Path(temp) / 'rescored'
                cases, records = write_legacy_run(source)
                record = next(row for row in records if row['status'] == 'invalid_output')
                case = next(case for case in cases if case['id'] == record['id'] and case['order'] == record['order'] and case['track'] == record['track'])
                path = source / 'qwen/receipts' / (record['job_id'] + '.json')
                receipt = b.read(path)
                if variant == 'conflict':
                    receipt['answer'] = 'A: ' + b.options_for(case['row'], case['task'], case['order'])[1]
                else:
                    receipt['finished'] = False
                b.save(path, receipt)
                with patch.object(b, 'load_data', return_value=fixture_data()):
                    check = rescoring.rescore(source, output, ['qwen'])['qwen']
                self.assertEqual(check['status'], 'needs_review')
                self.assertLess(check['valid_trials'], 108)

    def test_exported_snapshot_without_lock_rescores_without_creating_source_files(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'exported'; output = Path(temp)/'rescored'
            write_legacy_run(source)
            (source/'qwen/worker.lock').unlink()
            before = {str(p.relative_to(source)): p.read_bytes()
                      for p in source.rglob('*') if p.is_file()}
            with patch.object(b, 'load_data', return_value=fixture_data()):
                check = rescoring.rescore(source, output, ['qwen'])['qwen']
            self.assertEqual(check['status'], 'passed')
            self.assertEqual(check['valid_trials'], 108)
            self.assertEqual(before, {str(p.relative_to(source)): p.read_bytes()
                                     for p in source.rglob('*') if p.is_file()})

    def test_active_run_lock_still_blocks_rescoring(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'active'; output = Path(temp)/'rescored'
            write_legacy_run(source)
            with (source/'qwen/worker.lock').open('r') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(b, 'load_data', return_value=fixture_data()):
                    with self.assertRaises(BlockingIOError):
                        rescoring.rescore(source, output, ['qwen'])
            self.assertFalse(output.exists())

    def test_mismatched_request_identity_is_rejected_without_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'original'; output = Path(temp) / 'rescored'
            write_legacy_run(source)
            path = next((source / 'qwen/receipts').glob('*.json'))
            receipt = b.read(path); receipt['request_identity']['prompt'] = 'different input'; b.save(path, receipt)
            with patch.object(b, 'load_data', return_value=fixture_data()):
                with self.assertRaisesRegex(ValueError, 'request identity mismatch'):
                    rescoring.rescore(source, output, ['qwen'])
            self.assertFalse(output.exists())

    def test_original_output_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'original'
            for output in (source, source / 'rescored', source.parent):
                with self.assertRaisesRegex(ValueError, 'separate output directory'):
                    rescoring.rescore(source, output, ['qwen'])

    def test_wrong_saved_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'original'; output = Path(temp) / 'rescored'
            _, records = write_legacy_run(source)
            records[0]['label'] = 'wrong-label'; b.save(source / 'qwen/expanded-predictions.json', records)
            with patch.object(b, 'load_data', return_value=fixture_data()):
                with self.assertRaisesRegex(ValueError, 'trial differs'):
                    rescoring.rescore(source, output, ['qwen'])


if __name__ == '__main__':
    unittest.main()
