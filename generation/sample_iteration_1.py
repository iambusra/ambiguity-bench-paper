#!/usr/bin/env python3
"""Create the iteration-one stratified random sample.

Place this script in the repository root, alongside the corpora/ directory:

    ambiguity-bench/
    ├── corpora/
    ├── outputs/
    └── sample_iteration_1.py

The script reads four root corpus files and eight COCA sample files. It
explicitly ignores corpora/now-text/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


RANDOM_SEED = 42

LENGTH_GROUPS = {
    "short": (5, 7, 5),
    "medium": (8, 11, 10),
    "long": (12, 15, 5),
}

ROOT_SOURCES = (
    "movies_text.txt",
    "soap-text.txt",
    "text.txt",
    "tv_text.txt",
)

COCA_SOURCES = (
    "text_acad.txt",
    "text_blog.txt",
    "text_fic.txt",
    "text_mag.txt",
    "text_news.txt",
    "text_spok.txt",
    "text_tvm.txt",
    "text_web.txt",
)

DOCUMENT_ID_RE = re.compile(r"^@@(?P<document_id>\d+)\s+(?P<text>.*)$")
BOUNDARY_MARKER_RE = re.compile(r"(?:@\s+){3,}@?")
SPEAKER_LABEL_RE = re.compile(r"@![^:\s][^:]{0,80}:")
HTML_TAG_RE = re.compile(r"<[^>]*>")
STAGE_DIRECTION_RE = re.compile(r"\[[^\]\r\n]{1,120}\]")
WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_END_TOKEN_RE = re.compile(r".*[.!?](?:[\"'”’)]*)$")
CLITIC_TOKEN_RE = re.compile(
    r"^(?:n['’]t|['’](?:s|re|ve|ll|d|m))$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    source: str
    text: str
    word_count: int
    length_group: str


def source_paths(corpora_dir: Path) -> list[Path]:
    paths = [corpora_dir / name for name in ROOT_SOURCES]
    paths.extend(corpora_dir / "coca-samples-text" / name for name in COCA_SOURCES)

    missing = [path for path in paths if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing expected corpus file(s):\n{formatted}")

    return paths


def source_name(path: Path, corpora_dir: Path) -> str:
    return path.relative_to(corpora_dir).as_posix()


def prepare_document(text: str) -> str:
    """Remove corpus annotations while leaving sentence wording unchanged."""
    text = BOUNDARY_MARKER_RE.sub(" . ", text)
    text = SPEAKER_LABEL_RE.sub(" ", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = STAGE_DIRECTION_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def split_sentences(document: str) -> list[str]:
    """Split whitespace-tokenized corpus documents at sentence punctuation."""
    sentences: list[str] = []
    current: list[str] = []

    for token in document.split():
        current.append(token)
        if SENTENCE_END_TOKEN_RE.fullmatch(token):
            sentence = " ".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []

    return sentences


def word_count(sentence: str) -> int:
    count = 0
    for raw_token in sentence.split():
        token = raw_token.strip('.,!?;:"“”()[]{}-')
        if not token or CLITIC_TOKEN_RE.fullmatch(token):
            continue
        if re.search(r"[A-Za-z0-9]", token):
            count += 1
    return count


def is_clean_sentence(sentence: str) -> bool:
    """Reject obvious corpus markup and malformed fragments."""
    if any(character in sentence for character in ("@", "<", ">", "[", "]", "{", "}")):
        return False
    if any(marker in sentence for marker in ("http://", "https://", "www.", "**", "==")):
        return False
    if sentence.count("#") > 0:
        return False
    if not re.search(r"[A-Za-z]", sentence):
        return False
    first_letter = re.search(r"[A-Za-z]", sentence)
    if first_letter is None or not first_letter.group().isupper():
        return False
    if len(sentence) > 300:
        return False
    return True


def classify_length(count: int) -> str | None:
    for group, (minimum, maximum, _) in LENGTH_GROUPS.items():
        if minimum <= count <= maximum:
            return group
    return None


def collect_candidates(path: Path, corpora_dir: Path) -> dict[str, list[Candidate]]:
    source = source_name(path, corpora_dir)
    candidates = {group: [] for group in LENGTH_GROUPS}

    with path.open("r", encoding="utf-8-sig", errors="replace", newline=None) as handle:
        for line in handle:
            line = line.strip()
            match = DOCUMENT_ID_RE.match(line)
            if not match:
                continue

            document = prepare_document(match.group("text"))
            for sentence in split_sentences(document):
                if not is_clean_sentence(sentence):
                    continue

                count = word_count(sentence)
                group = classify_length(count)
                if group is None:
                    continue

                candidates[group].append(
                    Candidate(
                        source=source,
                        text=sentence,
                        word_count=count,
                        length_group=group,
                    )
                )

    return candidates


def stable_rng(source: str, group: str) -> random.Random:
    material = f"{RANDOM_SEED}:{source}:{group}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(derived_seed)


def sample_source(
    candidates: dict[str, list[Candidate]],
    source: str,
) -> list[Candidate]:
    selected: list[Candidate] = []

    for group, (_, _, requested) in LENGTH_GROUPS.items():
        available = candidates[group]
        count = min(requested, len(available))
        selected.extend(stable_rng(source, group).sample(available, count))

        if count < requested:
            print(
                f"Warning: {source} supplied only {count} of "
                f"{requested} requested {group} sentences."
            )

    return selected


def write_jsonl(records: list[Candidate], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    {"source": record.source, "text": record.text},
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_csv(records: list[Candidate], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source", "text"))
        writer.writeheader()
        for record in records:
            writer.writerow({"source": record.source, "text": record.text})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root containing corpora/ (default: script directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: <repo-root>/outputs)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    corpora_dir = repo_root / "corpora"
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else repo_root / "outputs"
    )

    if not corpora_dir.is_dir():
        raise FileNotFoundError(f"Corpora directory not found: {corpora_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[Candidate] = []

    for path in source_paths(corpora_dir):
        source = source_name(path, corpora_dir)
        print(f"Processing {source}...")
        candidates = collect_candidates(path, corpora_dir)
        selected = sample_source(candidates, source)
        all_records.extend(selected)
        print(f"  Selected {len(selected)} sentences")

    jsonl_path = output_dir / "iteration_1_random_samples.jsonl"
    csv_path = output_dir / "iteration_1_random_samples.csv"
    write_jsonl(all_records, jsonl_path)
    write_csv(all_records, csv_path)

    print(f"Wrote {len(all_records)} sentences:")
    print(f"  {jsonl_path}")
    print(f"  {csv_path}")
    print("corpora/now-text/ was not read.")


if __name__ == "__main__":
    main()
