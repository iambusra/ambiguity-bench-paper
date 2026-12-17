#!/usr/bin/env python3
"""Validate pilot inputs or completed results without importing model dependencies."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pilot_experiment', ROOT / 'experiment.py')
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def check(inputs_only=False):
    rows = experiment.selected('pilot')
    if len(rows) != 16:
        raise RuntimeError(f'Expected the frozen 16-recording pilot; found {len(rows)}')
    experiment.validate_audio(rows)
    experiment.model_lock()
    if inputs_only:
        print('Pilot inputs ready: all 16 WAVs, source/prepared hashes, and checkpoint lock verified.')
        return {'status': 'inputs_ready', 'recordings': len(rows)}
    results = experiment.checked_results(rows, require_complete=True)
    report = {'status': 'passed', 'scope': 'pilot', 'recordings': len(rows), 'models': {}}
    for model in ['resonance1', 'resonance2', 'qwen', 'voxtral']:
        items = [r for (name, rid, order), r in results.items() if name == model]
        info = {'expected_responses': len(rows) * (1 if model.startswith('resonance') else 2),
                'validated_responses': len(items)}
        if model.startswith('resonance'):
            info['scored_recordings'] = len(items)
            if model == 'resonance2':
                info['model_revision'] = items[0]['raw']['model_revision']
                info['calibration_revision'] = items[0]['raw']['calibration_revision']
        else:
            invalid = sum(r['prediction'] is None for r in items)
            masses = [r['answer_token_mass'] for r in items]
            info.update(invalid_generated_answers=invalid, minimum_AB_token_mass=min(masses),
                        mean_AB_token_mass=sum(masses) / len(masses),
                        checkpoint_revision=items[0]['checkpoint_revision'])
            if invalid:
                report['status'] = 'needs_review'
        report['models'][model] = info
    experiment.save(experiment.results_root() / 'pilot-readiness.json', report)
    print('PILOT CHECK:', report['status'].upper())
    for model, info in report['models'].items():
        print(f"  {model}: {info['validated_responses']}/{info['expected_responses']} responses validated")
        if 'invalid_generated_answers' in info:
            print(f"    invalid A/B generations: {info['invalid_generated_answers']}; minimum A+B mass: {info['minimum_AB_token_mass']:.4f}")
    print('Saved:', experiment.results_root() / 'pilot-readiness.json')
    print('This checks execution and response formatting. Pilot accuracy is not a prompt/model selection criterion.')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs-only', action='store_true')
    parser.add_argument('--results-dir', type=Path)
    args = parser.parse_args()
    experiment.RESULTS_OVERRIDE = args.results_dir.resolve() if args.results_dir else None
    report = check(args.inputs_only)
    return 0 if report['status'] != 'needs_review' else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, FileNotFoundError, KeyError, ValueError) as error:
        print(f'Pilot check stopped: {error}', file=sys.stderr)
        sys.exit(1)
