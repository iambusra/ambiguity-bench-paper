#!/usr/bin/env python3
"""Build Hugging Face AudioFolder data from Ambiguity-Bench recordings.

Run this script from the ``amb-bench-recordings`` directory. By default it
expects the following sibling layout::

    oruk/
    ├── amb-bench-recordings/
    │   ├── actors.csv
    │   ├── trial-data.xlsx
    │   ├── build_hf_dataset.py
    │   └── <pair_id>_<r1|r2>_<actor_id>.<audio extension>
    └── oruk-ambiguity-bench-v1/
        └── README.md

Only actors listed in actors.csv are included. This makes it possible to hold
an actor back without moving or deleting their recordings.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from openpyxl import load_workbook
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: openpyxl. Install it with "
        "`python3 -m pip install openpyxl`."
    ) from exc


REQUIRED_ITEM_COLUMNS = (
    "pair_id",
    "source",
    "ambiguity_type",
    "text",
    "interpretation_1",
    "interpretation_2",
    "linguistic_phenomenon",
)

REQUIRED_ACTOR_COLUMNS = (
    "actor_id",
    "speaker_group",
    "gender",
    "age_range",
    "accent",
)

OUTPUT_COLUMNS = (
    "file_name",
    "clip_id",
    "pair_id",
    "speaker_group",
    "reading",
    "ambiguity_type",
    "text",
    "interpretation_1",
    "interpretation_2",
    "correct_answer",
    "intended_interpretation",
    "actor_id",
    "actor_gender",
    "actor_age_range",
    "actor_accent",
    "linguistic_phenomenon",
    "source",
)

ALLOWED_AMBIGUITY_TYPES = {
    "question_vs_statement",
    "contrastive_focus",
    "syntactic_attachment",
    "sarcasm",
}

ALLOWED_SPEAKER_GROUPS = {"native", "non_native"}
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# The pair identifier may contain letters, numbers, underscores, and hyphens.
# The final two underscore-delimited fields must be the reading and actor.
FILENAME_PATTERN = re.compile(
    r"^(?P<pair_id>[A-Za-z0-9_-]+)_(?P<reading>r[12])_"
    r"(?P<actor_id>[A-Za-z0-9-]+)$"
)


def clean(value: object) -> str:
    """Convert a spreadsheet or CSV value into normalized metadata text."""
    if value is None:
        return ""
    return str(value).strip()


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Validate recordings and populate an AudioFolder dataset repo."
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=here,
        help="Directory containing audio, actors.csv, and trial-data.xlsx.",
    )
    parser.add_argument(
        "--workbook",
        default="trial-data.xlsx",
        help="Workbook filename inside --recordings-dir.",
    )
    parser.add_argument(
        "--actors",
        default="actors.csv",
        help="Actor CSV filename inside --recordings-dir.",
    )
    parser.add_argument(
        "--hf-repo",
        type=Path,
        default=here.parent / "oruk-ambiguity-bench-v1",
        help="Local Hugging Face dataset repository.",
    )
    return parser.parse_args()


def read_actors(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Actor metadata file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(REQUIRED_ACTOR_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path.name} is missing columns: {', '.join(sorted(missing))}"
            )

        actors: dict[str, dict[str, str]] = {}
        for line_number, raw in enumerate(reader, start=2):
            row = {key: clean(value) for key, value in raw.items()}
            actor_id = row["actor_id"].lower()
            if not actor_id:
                raise ValueError(f"Blank actor_id in {path.name}, line {line_number}")
            if actor_id in actors:
                raise ValueError(f"Duplicate actor_id in {path.name}: {actor_id}")
            if row["speaker_group"] not in ALLOWED_SPEAKER_GROUPS:
                raise ValueError(
                    f"Invalid speaker_group for {actor_id}: "
                    f"{row['speaker_group']!r}; expected native or non_native"
                )
            row["actor_id"] = actor_id
            actors[actor_id] = row

    if not actors:
        raise ValueError(f"No actors found in {path}")
    return actors


def read_items(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    if not path.is_file():
        raise ValueError(f"Workbook not found: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)
    items: dict[str, dict[str, str]] = {}
    warnings: list[str] = []

    for sheet in workbook.worksheets:
        rows = sheet.iter_rows(values_only=True)
        try:
            header_values = next(rows)
        except StopIteration:
            continue

        headers = [clean(value) for value in header_values]
        if not any(headers):
            continue
        missing = set(REQUIRED_ITEM_COLUMNS) - set(headers)
        if missing:
            warnings.append(
                f"Skipping sheet {sheet.title!r}; missing columns: "
                + ", ".join(sorted(missing))
            )
            continue

        for excel_row, values in enumerate(rows, start=2):
            raw = dict(zip(headers, values))
            row = {column: clean(raw.get(column)) for column in REQUIRED_ITEM_COLUMNS}
            pair_id = row["pair_id"].lower()
            if not pair_id:
                continue
            row["pair_id"] = pair_id
            row["_location"] = f"{sheet.title}!{excel_row}"

            existing = items.get(pair_id)
            if existing:
                comparable = [column for column in REQUIRED_ITEM_COLUMNS]
                if all(existing[column] == row[column] for column in comparable):
                    warnings.append(
                        f"Ignoring identical duplicate {pair_id} at {row['_location']}"
                    )
                    continue
                raise ValueError(
                    f"Conflicting duplicate pair_id {pair_id}: "
                    f"{existing['_location']} and {row['_location']}"
                )
            items[pair_id] = row

    if not items:
        raise ValueError(f"No item rows found in {path}")
    return items, warnings


def find_recordings(
    directory: Path, actors: dict[str, dict[str, str]]
) -> tuple[list[dict[str, object]], Counter[str], list[str]]:
    recordings: list[dict[str, object]] = []
    skipped_actors: Counter[str] = Counter()
    warnings: list[str] = []

    for path in sorted(directory.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue

        match = FILENAME_PATTERN.fullmatch(path.stem)
        if not match:
            warnings.append(f"Ignoring unrecognized audio filename: {path.name}")
            continue

        parsed = {key: value.lower() for key, value in match.groupdict().items()}
        actor_id = parsed["actor_id"]
        if actor_id not in actors:
            skipped_actors[actor_id] += 1
            continue

        recordings.append(
            {
                "path": path,
                "pair_id": parsed["pair_id"],
                "reading": parsed["reading"],
                "actor_id": actor_id,
            }
        )

    return recordings, skipped_actors, warnings


def validate_and_build_rows(
    recordings: list[dict[str, object]],
    actors: dict[str, dict[str, str]],
    items: dict[str, dict[str, str]],
) -> tuple[dict[str, list[dict[str, object]]], list[str]]:
    errors: list[str] = []
    rows_by_split: dict[str, list[dict[str, object]]] = {
        "native": [],
        "non_native": [],
    }
    seen_clips: set[str] = set()
    readings_by_actor_pair: dict[tuple[str, str], set[str]] = defaultdict(set)

    for recording in recordings:
        pair_id = str(recording["pair_id"])
        reading = str(recording["reading"])
        actor_id = str(recording["actor_id"])
        audio_path = Path(recording["path"])
        item = items.get(pair_id)

        if item is None:
            errors.append(f"No workbook row for recording {audio_path.name}")
            continue
        if item["ambiguity_type"] not in ALLOWED_AMBIGUITY_TYPES:
            errors.append(
                f"{pair_id} has invalid v1 ambiguity_type "
                f"{item['ambiguity_type']!r} at {item['_location']}"
            )
            continue
        for required_text in ("text", "interpretation_1", "interpretation_2"):
            if not item[required_text]:
                errors.append(
                    f"{pair_id} has a blank {required_text} at {item['_location']}"
                )

        actor = actors[actor_id]
        speaker_group = actor["speaker_group"]
        clip_id = f"{pair_id}_{reading}_{actor_id}"
        if clip_id in seen_clips:
            errors.append(f"Duplicate recording identity: {clip_id}")
            continue
        seen_clips.add(clip_id)
        readings_by_actor_pair[(actor_id, pair_id)].add(reading)

        correct_answer = 1 if reading == "r1" else 2
        intended = item[f"interpretation_{correct_answer}"]
        destination_name = audio_path.name

        rows_by_split[speaker_group].append(
            {
                "_source_path": audio_path,
                "file_name": f"audio/{destination_name}",
                "clip_id": clip_id,
                "pair_id": pair_id,
                "speaker_group": speaker_group,
                "reading": reading,
                "ambiguity_type": item["ambiguity_type"],
                "text": item["text"],
                "interpretation_1": item["interpretation_1"],
                "interpretation_2": item["interpretation_2"],
                "correct_answer": correct_answer,
                "intended_interpretation": intended,
                "actor_id": actor_id,
                "actor_gender": actor["gender"],
                "actor_age_range": actor["age_range"],
                "actor_accent": actor["accent"],
                "linguistic_phenomenon": item["linguistic_phenomenon"],
                "source": item["source"],
            }
        )

    for (actor_id, pair_id), readings in sorted(readings_by_actor_pair.items()):
        if readings != {"r1", "r2"}:
            errors.append(
                f"Incomplete pair for {actor_id}/{pair_id}: "
                f"found {', '.join(sorted(readings))}; expected r1 and r2"
            )

    if errors:
        raise ValueError("\n".join(errors))

    for rows in rows_by_split.values():
        rows.sort(
            key=lambda row: (
                str(row["pair_id"]),
                str(row["actor_id"]),
                str(row["reading"]),
            )
        )
    return rows_by_split, errors


def write_split(repo: Path, split: str, rows: list[dict[str, object]]) -> None:
    split_dir = repo / "data" / split
    audio_dir = split_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = split_dir / "metadata.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in OUTPUT_COLUMNS})
            shutil.copy2(Path(row["_source_path"]), audio_dir / Path(row["_source_path"]).name)


def main() -> int:
    args = parse_args()
    recordings_dir = args.recordings_dir.resolve()
    repo = args.hf_repo.resolve()

    if not recordings_dir.is_dir():
        raise ValueError(f"Recordings directory not found: {recordings_dir}")
    if not repo.is_dir():
        raise ValueError(f"Hugging Face repository not found: {repo}")

    actors = read_actors(recordings_dir / args.actors)
    items, workbook_warnings = read_items(recordings_dir / args.workbook)
    recordings, skipped_actors, filename_warnings = find_recordings(
        recordings_dir, actors
    )

    if not recordings:
        raise ValueError("No recordings matched actors.csv")

    rows_by_split, _ = validate_and_build_rows(recordings, actors, items)
    for split, rows in rows_by_split.items():
        write_split(repo, split, rows)

    for warning in workbook_warnings + filename_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for actor_id, count in sorted(skipped_actors.items()):
        print(
            f"SKIPPED: {count} recording(s) for unregistered actor {actor_id}",
            file=sys.stderr,
        )

    print(f"Loaded {len(items)} unique workbook items")
    print(f"Included {len(recordings)} recordings from {len(actors)} registered actors")
    for split in ("native", "non_native"):
        rows = rows_by_split[split]
        unique_pairs = len({str(row["pair_id"]) for row in rows})
        print(f"{split}: {len(rows)} recordings across {unique_pairs} pairs")
    print(f"Dataset files written to {repo / 'data'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
