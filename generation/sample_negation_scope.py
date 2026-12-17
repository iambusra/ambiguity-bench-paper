#!/usr/bin/env python3
"""Sample negation-scope candidates from WLP-annotated corpora.

Place this script in the repository root, alongside the corpora/ directory.
It streams four annotated files and writes CSV and JSONL review files.

The rules retrieve structural candidates. They do not prove that a sentence has
two natural scope readings or that prosody can disambiguate those readings.
Human review is required.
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
MIN_WORDS = 5
MAX_WORDS = 22

SOURCES = (
    "movies_wlp.txt",
    "soap_wlp.txt",
    "text_wlp.txt",
    "tv_wlp.txt",
)

TARGET_COUNTS = {
    "quantifier_negation": 40,
    "negated_causal": 25,
    "modal_negation": 20,
    "negated_coordination": 15,
}

UNIVERSAL_QUANTIFIERS = {
    "all",
    "both",
    "each",
    "every",
    "everyone",
    "everybody",
    "everything",
}

MODALS = {
    "may",
    "might",
}

CAUSAL_CONNECTIVES = {"because"}
COORDINATORS = {"and", "or"}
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
    negation_subtype: str


def is_verb(token: Token) -> bool:
    return token.pos.startswith("v")


def is_noun_or_pronoun(token: Token) -> bool:
    return token.pos.startswith(("n", "p"))


def is_negation(token: Token) -> bool:
    return (
        token.lemma in {"not", "n't"}
        or token.word.casefold() in {"not", "n't"}
    )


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
    if any(
        marker in text
        for marker in (
            "@",
            "<",
            ">",
            "[",
            "]",
            "*",
            "http://",
            "https://",
            "www.",
        )
    ):
        return False
    if any(token.word in {"#", "="} for token in tokens):
        return False

    first_letter = re.search(r"[A-Za-z]", text)
    if first_letter is None or not first_letter.group().isupper():
        return False

    length = count_words(tokens)
    return MIN_WORDS <= length <= MAX_WORDS


def negation_indices(tokens: list[Token]) -> list[int]:
    return [index for index, token in enumerate(tokens) if is_negation(token)]


def has_quantifier_negation(tokens: list[Token]) -> bool:
    quantifier_indices = [
        index
        for index, token in enumerate(tokens)
        if token.lemma in UNIVERSAL_QUANTIFIERS
    ]
    if not quantifier_indices:
        return False

    if not any(is_verb(token) for token in tokens):
        return False

    for negation_index in negation_indices(tokens):
        for quantifier_index in quantifier_indices:
            distance = abs(negation_index - quantifier_index)
            if distance > 10:
                continue

            between = tokens[
                min(negation_index, quantifier_index) + 1 :
                max(negation_index, quantifier_index)
            ]
            if any(
                token.word in {",", ";", ":"}
                or token.lemma in {"and", "or", "but"}
                for token in between
            ):
                continue

            # Exclude common fixed expressions and duration phrases.
            local_start = max(0, quantifier_index - 2)
            local_end = min(len(tokens), quantifier_index + 3)
            local_lemmas = [token.lemma for token in tokens[local_start:local_end]]
            if "all" in local_lemmas and any(
                phrase in " ".join(local_lemmas)
                for phrase in (
                    "at all",
                    "after all",
                    "all right",
                    "not only",
                    "all day",
                    "all night",
                )
            ):
                continue
            if tokens[quantifier_index].lemma == "each":
                if (
                    quantifier_index + 1 < len(tokens)
                    and tokens[quantifier_index + 1].lemma == "other"
                ):
                    continue

            if quantifier_index < negation_index:
                # Universal subject followed by a negated predicate.
                verbs_between = [
                    token for token in between if is_verb(token)
                ]
                if len(verbs_between) <= 1:
                    return True
            else:
                # Negated predicate followed by a quantified object.
                if quantifier_index == negation_index + 1:
                    continue
                if any(
                    is_verb(tokens[index])
                    for index in range(negation_index + 1, quantifier_index)
                ):
                    return True

    return False


def has_negated_causal(tokens: list[Token]) -> bool:
    for negation_index in negation_indices(tokens):
        for connective_index in range(negation_index + 2, len(tokens)):
            if tokens[connective_index].lemma not in CAUSAL_CONNECTIVES:
                continue

            if connective_index - negation_index > 14:
                break

            if any(
                is_verb(tokens[index])
                for index in range(negation_index + 1, connective_index)
            ) and any(
                is_verb(tokens[index])
                for index in range(connective_index + 1, len(tokens))
            ):
                return True

    return False


def has_modal_negation(tokens: list[Token]) -> bool:
    for index, token in enumerate(tokens):
        if token.lemma not in MODALS:
            continue

        nearby = range(index + 1, min(len(tokens), index + 3))
        if any(is_negation(tokens[position]) for position in nearby):
            if any(
                is_verb(tokens[position])
                for position in range(index + 1, min(len(tokens), index + 7))
                if not is_negation(tokens[position])
            ):
                return True

    return False


def has_negated_coordination(tokens: list[Token]) -> bool:
    for negation_index in negation_indices(tokens):
        following_verb = next(
            (
                index
                for index in range(negation_index + 1, min(len(tokens), negation_index + 7))
                if is_verb(tokens[index])
            ),
            None,
        )
        if following_verb is None:
            continue

        for coordinator_index in range(
            following_verb + 2,
            min(len(tokens), following_verb + 12),
        ):
            if tokens[coordinator_index].lemma not in COORDINATORS:
                continue
            if any(
                tokens[index].word in {",", ";", ":", ".", "?", "!"}
                for index in range(following_verb + 1, coordinator_index)
            ):
                break
            if any(
                tokens[index].lemma == "between"
                for index in range(max(following_verb, coordinator_index - 5), coordinator_index)
            ):
                continue

            left_tokens = tokens[
                max(following_verb + 1, coordinator_index - 3) :
                coordinator_index
            ]
            right_tokens = tokens[
                coordinator_index + 1 :
                min(len(tokens), coordinator_index + 4)
            ]
            noun_coordination = (
                any(is_noun_or_pronoun(token) for token in left_tokens)
                and any(is_noun_or_pronoun(token) for token in right_tokens)
            )
            verb_coordination = (
                any(is_verb(token) for token in left_tokens)
                and any(is_verb(token) for token in right_tokens)
            )
            if noun_coordination or verb_coordination:
                return True

    return False


MATCHERS = {
    "quantifier_negation": has_quantifier_negation,
    "negated_causal": has_negated_causal,
    "modal_negation": has_modal_negation,
    "negated_coordination": has_negated_coordination,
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


def iter_sentences(path: Path):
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


def collect_candidates(path: Path) -> dict[str, list[Candidate]]:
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
                        negation_subtype=subtype,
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
                        "negation_subtype": record.negation_subtype,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_csv(records: list[Candidate], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("source", "text", "negation_subtype"),
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "source": record.source,
                    "text": record.text,
                    "negation_subtype": record.negation_subtype,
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

    selected.sort(key=lambda item: (item.negation_subtype, item.source, item.text))
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "negation_scope_candidates.jsonl"
    csv_path = output_dir / "negation_scope_candidates.csv"
    write_jsonl(selected, jsonl_path)
    write_csv(selected, csv_path)

    print(f"Wrote {len(selected):,} candidates:")
    print(f"  {jsonl_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
