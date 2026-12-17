#!/usr/bin/env python3
"""Score a compact two-recording Contrast sample in one supplied option order.

This new companion scorer is not the unrecovered historical HF score.py.
Reference data and predictions are read-only inputs. No network access is used.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


class ValidationError(ValueError):
    """An input violates the compact scorer's documented schema."""


@dataclass(frozen=True)
class Columns:
    id: str = 'id'
    pair: str = 'pair_id'
    category: str = 'category'
    answer: str = 'answer'


def jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(f'{path.name}:{line_number}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValidationError(f'{path.name}:{line_number}: expected an object')
            rows.append(row)
    return rows


def reference_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() in {'.jsonl', '.ndjson'}:
        return jsonl_rows(path)
    if path.suffix.lower() == '.parquet':
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise ValidationError('Parquet input requires pyarrow; JSONL uses only the standard library') from exc
        return parquet.read_table(path).to_pylist()
    raise ValidationError('Reference file must be JSONL, NDJSON or Parquet')


def nonempty_string(row: dict[str, Any], key: str, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f'{where}: {key!r} must be a nonempty string')
    return value


def validate_reference(
    rows: Iterable[dict[str, Any]], columns: Columns = Columns(),
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    column_names = [columns.id, columns.pair, columns.category, columns.answer]
    if any(not name for name in column_names) or len(set(column_names)) != 4:
        raise ValidationError('Reference column names must be nonempty and distinct')
    records: dict[str, dict[str, str]] = {}
    pairs: dict[str, list[str]] = defaultdict(list)
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValidationError(f'reference row {index}: expected an object')
        where = f'reference row {index}'
        recording_id = nonempty_string(row, columns.id, where)
        if recording_id in records:
            raise ValidationError(f'{where}: duplicate reference id')
        pair_id = nonempty_string(row, columns.pair, where)
        category = nonempty_string(row, columns.category, where)
        answer = row.get(columns.answer)
        if answer not in ('A', 'B'):
            raise ValidationError(f'{where}: answer must be uppercase A or B')
        records[recording_id] = {'pair_id': pair_id, 'category': category, 'answer': answer}
        pairs[pair_id].append(recording_id)
    if not records:
        raise ValidationError('Reference contains no recordings')
    for pair_ids in pairs.values():
        if len(pair_ids) != 2:
            raise ValidationError('Each reference pair must contain exactly two distinct recordings')
        members = [records[recording_id] for recording_id in pair_ids]
        if len({member['category'] for member in members}) != 1:
            raise ValidationError('Both recordings in a pair must have the same category')
        if {member['answer'] for member in members} != {'A', 'B'}:
            raise ValidationError('Each Contrast pair must have one A and one B reference answer in its supplied order')
    return records, dict(pairs)


def validate_predictions(
    rows: Iterable[dict[str, Any]], records: dict[str, dict[str, str]],
) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValidationError(f'prediction row {index}: expected an object')
        recording_id = nonempty_string(row, 'id', f'prediction row {index}')
        if recording_id in predictions:
            raise ValidationError(f'prediction row {index}: duplicate prediction id')
        if recording_id not in records:
            raise ValidationError(f'prediction row {index}: unknown prediction id')
        answer = row.get('prediction')
        if answer not in ('A', 'B'):
            raise ValidationError(f'prediction row {index}: prediction must be uppercase A or B')
        predictions[recording_id] = answer
    missing = len(records.keys() - predictions.keys())
    if missing:
        raise ValidationError(f'Missing predictions for {missing} reference recordings')
    return predictions


def score(
    references: Iterable[dict[str, Any]], predictions: Iterable[dict[str, Any]],
    columns: Columns = Columns(),
) -> dict[str, Any]:
    records, pairs = validate_reference(references, columns)
    selected = validate_predictions(predictions, records)
    correct = {recording_id: selected[recording_id] == row['answer'] for recording_id, row in records.items()}
    categories: dict[str, list[str]] = defaultdict(list)
    for recording_id, row in records.items():
        categories[row['category']].append(recording_id)
    correct_recordings = sum(correct.values())
    correct_pairs = sum(all(correct[recording_id] for recording_id in members) for members in pairs.values())
    return {
        'scope': 'compact_contrast_supplied_order',
        'scale': 'percent',
        'recording_count': len(records),
        'pair_count': len(pairs),
        'correct_recordings': correct_recordings,
        'correct_pairs': correct_pairs,
        'recording_accuracy': 100.0 * correct_recordings / len(records),
        'pair_accuracy': 100.0 * correct_pairs / len(pairs),
        'category_accuracy': {
            category: {
                'recording_count': len(members),
                'correct_recordings': sum(correct[recording_id] for recording_id in members),
                'recording_accuracy': 100.0 * sum(correct[recording_id] for recording_id in members) / len(members),
            }
            for category, members in sorted(categories.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path, help='JSONL objects with id and uppercase A/B prediction')
    parser.add_argument('--data', type=Path, required=True, help='External JSONL or Parquet reference')
    parser.add_argument('--id-column', default='id')
    parser.add_argument('--pair-column', default='pair_id')
    parser.add_argument('--category-column', default='category')
    parser.add_argument('--answer-column', default='answer')
    parser.add_argument('--output', type=Path, help='Optional aggregate JSON report; cannot overwrite either input')
    args = parser.parse_args(argv)
    try:
        if args.output and args.output.resolve() in {args.data.resolve(), args.predictions.resolve()}:
            raise ValidationError('Output must not overwrite reference or prediction inputs')
        result = score(
            reference_rows(args.data), jsonl_rows(args.predictions),
            Columns(args.id_column, args.pair_column, args.category_column, args.answer_column),
        )
        report = json.dumps(result, indent=2, sort_keys=True) + '\n'
        if args.output:
            args.output.write_text(report, encoding='utf-8')
        sys.stdout.write(report)
    except (ValidationError, OSError) as exc:
        parser.exit(2, f'error: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
