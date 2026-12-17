#!/usr/bin/env python3
"""Sample syntactic-attachment candidates from WLP-annotated corpora.

Place this script in the repository root, alongside the corpora/ directory.
It streams four annotated files and writes CSV and JSONL review files.

The rules retrieve structural candidates. They do not prove that a sentence is
ambiguous or that prosody can disambiguate it. Human review is required.
"""

from __future__ import annotations

import argparse

import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


RANDOM_SEED = 42
MIN_WORDS = 6
MAX_WORDS = 22

SOURCES = (
    "movies_wlp.txt",
    "soap_wlp.txt",
    "text_wlp.txt",
    "tv_wlp.txt",
)

TARGET_COUNTS = {
    "prepositional_phrase": 40,
    "relative_clause": 20,
    "temporal_adverbial": 20,
    "coordination": 20,
}

PREPOSITION_LEMMAS = {
    "with",
    "in",
    "on",
    "by",
    "near",
    "under",
    "beside",
    "behind",
}

RELATIVE_LEMMAS = {"who", "whom", "whose", "which"}

REPORTING_OR_COGNITION_LEMMAS = {
    "say",
    "tell",
    "report",
    "hear",
    "learn",
    "discover",
    "announce",
    "claim",
    "remember",
    "explain",
    "mention",
}

AUXILIARY_OR_COPULAR_LEMMAS = {
    "be",
    "can",
    "could",
    "do",
    "have",
    "may",
    "might",
    "must",
    "shall",
    "should",
    "will",
    "would",
}

TIME_LEMMAS = {
    "yesterday",
    "today",
    "tonight",
    "tomorrow",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
}

SENTENCE_ENDINGS = {".", "?", "!"}
BOUNDARY_WORD_RE = re.compile(r"@@(?P<document_id>\d+)")
ALPHANUMERIC_RE = re.compile(r"[A-Za-z0-9]")
CLITIC_RE = re.compile(
    r"^(?:n['’]t|['’](?:s|re|ve|ll|d|m))$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Token:
    word: str
    lemma: str
    pos: str


@dataclass(frozen=True)
class Candidate:
    source: str
    text: str
    attachment_subtype: str


def is_verb(token: Token) -> bool:
    return token.pos.startswith("v")


def is_noun(token: Token) -> bool:
    return token.pos.startswith("n")


def noun_number(token: Token) -> str | None:
    if not is_noun(token):
        return None
    if "nn1" in token.pos or "np1" in token.pos:
        return "singular"
    if "nn2" in token.pos or "np2" in token.pos:
        return "plural"
    return None


def is_adjective(token: Token) -> bool:
    return token.pos.startswith("j")


def is_conjunction(token: Token) -> bool:
    return token.lemma in {"and", "or"} or token.pos.startswith("cc")


def is_preposition(token: Token) -> bool:
    return token.lemma in PREPOSITION_LEMMAS and token.pos.startswith("i")


def count_words(tokens: list[Token]) -> int:
    count = 0
    for token in tokens:
        word = token.word.strip('.,!?;:"“”()[]{}-')
        if not word or CLITIC_RE.fullmatch(word):
            continue
        if ALPHANUMERIC_RE.search(word):
            count += 1
    return count


def sentence_text(tokens: list[Token]) -> str:
    return " ".join(token.word for token in tokens).strip()


def is_clean_sentence(tokens: list[Token]) -> bool:
    text = sentence_text(tokens)
    if not text or len(text) > 400:
        return False
    if any(marker in text for marker in ("@", "<", ">", "[", "]", "*", "http://", "https://", "www.")):
        return False
    if any(token.word in {"#", "="} for token in tokens):
        return False

    first_letter = re.search(r"[A-Za-z]", text)
    if first_letter is None or not first_letter.group().isupper():
        return False

    length = count_words(tokens)
    return MIN_WORDS <= length <= MAX_WORDS


def has_prepositional_attachment_pattern(tokens: list[Token]) -> bool:
    """Find VERB ... NOUN PREPOSITION ... NOUN."""
    for prep_index, token in enumerate(tokens):
        if not is_preposition(token):
            continue

        noun_before = next(
            (
                index
                for index in range(prep_index - 1, max(-1, prep_index - 6), -1)
                if is_noun(tokens[index])
            ),
            None,
        )
        if noun_before is None:
            continue

        verb_before = next(
            (
                index
                for index in range(noun_before - 1, max(-1, noun_before - 9), -1)
                if is_verb(tokens[index])
            ),
            None,
        )
        if verb_before is None:
            continue
        if tokens[verb_before].lemma in AUXILIARY_OR_COPULAR_LEMMAS:
            continue
        if prep_index - noun_before > 3:
            continue

        noun_after = any(
            is_noun(tokens[index])
            for index in range(prep_index + 1, min(len(tokens), prep_index + 6))
        )
        if noun_after:
            return True

    return False


def has_relative_clause_pattern(tokens: list[Token]) -> bool:
    """Find NOUN of NOUN who/which/that ... VERB."""
    for relative_index, token in enumerate(tokens):
        if token.lemma not in RELATIVE_LEMMAS:
            continue

        of_index = next(
            (
                index
                for index in range(
                    relative_index - 1,
                    max(-1, relative_index - 5),
                    -1,
                )
                if tokens[index].lemma == "of"
            ),
            None,
        )
        if of_index is None:
            continue

        noun_before_of = next(
            (
                tokens[index]
                for index in range(of_index - 1, max(-1, of_index - 5), -1)
                if is_noun(tokens[index])
            ),
            None,
        )
        noun_after_of = next(
            (
                tokens[index]
                for index in range(relative_index - 1, of_index, -1)
                if is_noun(tokens[index])
            ),
            None,
        )
        if noun_before_of is None or noun_after_of is None:
            continue

        high_number = noun_number(noun_before_of)
        low_number = noun_number(noun_after_of)
        if high_number is not None and low_number is not None and high_number != low_number:
            continue

        if any(
            is_verb(tokens[index])
            for index in range(relative_index + 1, min(len(tokens), relative_index + 7))
        ):
            return True

    return False


def has_temporal_adverbial_pattern(tokens: list[Token]) -> bool:
    """Find a two-event sentence with a late temporal expression."""
    verb_indices = [index for index, token in enumerate(tokens) if is_verb(token)]
    if len(verb_indices) < 2:
        return False

    matrix_indices = [
        index
        for index in verb_indices[:-1]
        if tokens[index].lemma in REPORTING_OR_COGNITION_LEMMAS
        and any(later > index for later in verb_indices)
    ]
    if not matrix_indices:
        return False

    lexical_tokens = [
        token
        for token in tokens
        if ALPHANUMERIC_RE.search(token.word)
    ]
    if not lexical_tokens:
        return False

    final = lexical_tokens[-1]
    if final.lemma in TIME_LEMMAS:
        return True

    if final.lemma in {"morning", "afternoon", "evening", "night"}:
        if len(lexical_tokens) < 2:
            return False
        previous = lexical_tokens[-2]
        return previous.lemma in {
            "this",
            "that",
            "last",
            "yesterday",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        }

    return False


def has_coordination_pattern(tokens: list[Token]) -> bool:
    """Find coordinated nouns with a preceding or following modifier."""
    for conjunction_index, token in enumerate(tokens):
        if not is_conjunction(token):
            continue

        noun_before = next(
            (
                index
                for index in range(
                    conjunction_index - 1,
                    max(-1, conjunction_index - 3),
                    -1,
                )
                if is_noun(tokens[index])
            ),
            None,
        )
        noun_after = next(
            (
                index
                for index in range(
                    conjunction_index + 1,
                    min(len(tokens), conjunction_index + 3),
                )
                if is_noun(tokens[index])
            ),
            None,
        )
        if noun_before is None or noun_after is None:
            continue

        coordinated_close = (
            conjunction_index - noun_before <= 2
            and noun_after - conjunction_index <= 2
        )
        if not coordinated_close:
            continue

        adjective_before = noun_before > 0 and is_adjective(tokens[noun_before - 1])
        preposition_after = (
            noun_after + 1 < len(tokens)
            and is_preposition(tokens[noun_after + 1])
        )
        if adjective_before or preposition_after:
            return True

    return False


MATCHERS = {
    "prepositional_phrase": has_prepositional_attachment_pattern,
    "relative_clause": has_relative_clause_pattern,
    "temporal_adverbial": has_temporal_adverbial_pattern,
    "coordination": has_coordination_pattern,
}


def parse_annotated_line(
    line: str,
    source: str,
) -> tuple[Token | None, bool]:
    """Return (token, is_boundary)."""
    fields = [field.strip() for field in line.rstrip("\r\n").split("\t")]
    if not fields or fields[0] in {"", "textID", "-----"}:
        return None, False

    if source == "soap_wlp.txt":
        if len(fields) < 3:
            return None, False
        word, lemma, pos = fields[0], fields[1], fields[2]
    else:
        if len(fields) < 5:
            return None, False
        word, lemma, pos = fields[2], fields[3], fields[4]

    word = word.strip()
    lemma = lemma.strip().casefold()
    pos = pos.strip().casefold()

    if BOUNDARY_WORD_RE.search(word):
        return None, True
    if word.startswith("@!") or word == "@":
        return None, True
    if word.lower() in {"<p>", "</p>", "<br>", "</br>"}:
        return None, True

    return Token(word=word, lemma=lemma, pos=pos), False


def iter_sentences(path: Path) -> list[Token]:
    source = path.name
    current: list[Token] = []
    inside_stage_direction = False

    with path.open("r", encoding="utf-8-sig", errors="replace", newline=None) as handle:
        for line in handle:
            token, is_boundary = parse_annotated_line(line, source)

            if is_boundary:
                current = []
                inside_stage_direction = False
                continue
            if token is None:
                continue

            if "[" in token.word:
                current = []
                inside_stage_direction = True
            if inside_stage_direction:
                if "]" in token.word:
                    inside_stage_direction = False
                continue

            current.append(token)
            if token.word in SENTENCE_ENDINGS:
                yield current
                current = []


def collect_candidates(
    path: Path,
) -> dict[str, list[Candidate]]:
    by_subtype: dict[str, list[Candidate]] = {
        subtype: [] for subtype in TARGET_COUNTS
    }
    seen: dict[str, set[str]] = {
        subtype: set() for subtype in TARGET_COUNTS
    }

    for tokens in iter_sentences(path):
        if not is_clean_sentence(tokens):
            continue

        text = sentence_text(tokens)
        for subtype, matcher in MATCHERS.items():
            if matcher(tokens) and text not in seen[subtype]:
                seen[subtype].add(text)
                by_subtype[subtype].append(
                    Candidate(
                        source=path.name,
                        text=text,
                        attachment_subtype=subtype,
                    )
                )

    return by_subtype


def stable_rng(subtype: str, source: str) -> random.Random:
    material = f"{RANDOM_SEED}:{subtype}:{source}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(seed)


def balanced_sample(
    candidates: dict[str, dict[str, list[Candidate]]],
    subtype: str,
    target: int,
) -> list[Candidate]:
    source_names = sorted(candidates)
    base_quota, remainder = divmod(target, len(source_names))
    selected: list[Candidate] = []
    selected_keys: set[tuple[str, str]] = set()

    for position, source in enumerate(source_names):
        requested = base_quota + (1 if position < remainder else 0)
        available = candidates[source][subtype]
        count = min(requested, len(available))
        choices = stable_rng(subtype, source).sample(available, count)
        selected.extend(choices)
        selected_keys.update((item.source, item.text) for item in choices)

    shortfall = target - len(selected)
    if shortfall:
        remaining = [
            item
            for source in source_names
            for item in candidates[source][subtype]
            if (item.source, item.text) not in selected_keys
        ]
        rng = stable_rng(subtype, "pooled")
        selected.extend(rng.sample(remaining, min(shortfall, len(remaining))))

    return selected


def write_jsonl(records: list[Candidate], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    {
                        "source": record.source,
                        "text": record.text,
                        "attachment_subtype": record.attachment_subtype,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_csv(records: list[Candidate], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("source", "text", "attachment_subtype"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "source": record.source,
                    "text": record.text,
                    "attachment_subtype": record.attachment_subtype,
                }
            )


def main() -> None:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", type=Path, required=True, help="External licensed annotated corpus directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="External candidate output directory")
    args = parser.parse_args()
    corpora_dir = args.corpora
    output_dir = args.output_dir

    if not corpora_dir.is_dir():
        raise FileNotFoundError(
            "Expected a corpora/ directory next to this script."
        )

    paths = [corpora_dir / source for source in SOURCES]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing annotated corpus file(s):\n{formatted}")

    all_candidates: dict[str, dict[str, list[Candidate]]] = defaultdict(dict)
    for path in paths:
        print(f"Scanning {path.name}...")
        by_subtype = collect_candidates(path)
        all_candidates[path.name] = by_subtype
        for subtype in TARGET_COUNTS:
            print(f"  {subtype}: {len(by_subtype[subtype]):,} candidates")

    selected: list[Candidate] = []
    for subtype, target in TARGET_COUNTS.items():
        sampled = balanced_sample(all_candidates, subtype, target)
        selected.extend(sampled)
        print(f"Selected {len(sampled):,} of {target:,} requested {subtype} candidates")

    selected.sort(key=lambda item: (item.attachment_subtype, item.source, item.text))
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "syntactic_attachment_candidates.jsonl"
    csv_path = output_dir / "syntactic_attachment_candidates.csv"
    write_jsonl(selected, jsonl_path)
    write_csv(selected, csv_path)

    print(f"Wrote {len(selected):,} candidates:")
    print(f"  {jsonl_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
