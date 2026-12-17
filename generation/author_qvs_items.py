#!/usr/bin/env python3
"""Author complete question-vs-statement items from mined candidates.

Reads outputs/v1_spoken_candidates.csv and emits full trial-data rows.

Why only this subtask is automated here. The two readings of a question-vs-
statement item differ in illocutionary force alone, so the paraphrase is a
mechanical transform of the transcript:

    the speaker asserts that P     vs     the speaker asks whether P

"asserts that" and "asks whether" are both two words, so option length is
matched by construction rather than by luck, and both options stay concrete
enough for a naive listener to apply.

Contrastive focus and syntactic attachment are deliberately not automated. The
only templatable options for those are metalinguistic -- "the correction
concerns the object, not the subject", "the phrase modifies the noun that
precedes it" -- and a Prolific participant with no linguistics training cannot
reliably map that onto what they just heard. Items like that fail the 80%
agreement gate because the option wording is hard, not because prosody failed,
which quietly converts a prosody benchmark into a reading-comprehension test.
Those two subtasks need per-item authored paraphrases in the style of cf_001
and sa_001, where each option describes a situation rather than a structure.

Candidates whose pronouns cannot be mapped cleanly are skipped rather than
mangled, so yield is well below the 180 available. That is the intended
trade.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

COLUMNS = (
    "pair_id",
    "source",
    "ambiguity_type",
    "text",
    "interpretation_1",
    "context_before_1",
    "context_after_1",
    "interpretation_2",
    "context_before_2",
    "context_after_2",
    "linguistic_phenomenon",
)

# Possessive determiners are safe to rewrite: "your daughter is upstairs" has a
# third-person subject already, so "the listener's daughter is upstairs" needs no
# other change.
POSSESSIVE = {
    "my": "the speaker's",
    "mine": "the speaker's",
    "your": "the listener's",
    "yours": "the listener's",
}

# Every other first- and second-person form shifts grammatical person, which
# means the verb has to be re-inflected: "i don't know" becomes "the speaker
# does not know", "you know" becomes "the listener knows". Doing that correctly
# needs real morphology, and a wrong inflection lands in the option text the
# listener reads, which is the worst place in the pipeline to be wrong. So these
# candidates are dropped instead. There are far more candidates than the 60 the
# subtask needs, so precision is the cheaper thing to buy.
PERSON_SHIFTING = {
    "i", "me", "myself", "i'm", "i've", "i'll", "i'd",
    "you", "yourself", "you're", "you've", "you'll", "you'd",
    "we", "us", "our", "ours", "ourselves", "we're", "we've", "we'll", "we'd",
    "let's", "am",
}

# Sub-shapes, so the pool does not look like 180 copies of one structure and so
# the bootstrap can cluster on something meaningful.
SHAPES = (
    ("negated", re.compile(r"n't\b|\bnot\b|\bnever\b|\bno\b")),
    ("modal", re.compile(r"\b(?:can|could|will|would|should|must|might|may)\b|'ll\b|'d\b")),
    ("perfect", re.compile(r"\b(?:have|has|had)\b|'ve\b")),
    ("copular", re.compile(r"\b(?:is|are|was|were|am)\b|'s\b|'re\b|'m\b")),
    ("lexical verb", re.compile(r".")),
)

# Scenario pairs for the actor. Rotated by a stable hash so a session of these
# does not read as the same note 60 times. Written as instructions to the
# performer, never as descriptions of the item.
ASSERT_CONTEXTS = (
    (
        "You have just checked this yourself, so you know it for a fact. They do not know yet.",
        "They take your word for it and move on.",
    ),
    (
        "You are correcting someone who got this wrong a moment ago. You are certain.",
        "They accept the correction without arguing.",
    ),
    (
        "Someone asked you to find this out. You are now reporting back what you found.",
        "They write it down and thank you.",
    ),
    (
        "You are telling them something they have been waiting to hear. There is no doubt in it.",
        "They relax once they hear it.",
    ),
)

ASK_CONTEXTS = (
    (
        "You think this is probably true but you are not certain, and you want them to confirm it.",
        "They tell you yes, and you finally know.",
    ),
    (
        "You half heard this from someone else and you are checking whether it is right.",
        "They confirm it, and you drop the subject.",
    ),
    (
        "You have just worked this out and you want them to tell you whether you are correct.",
        "They nod, and you carry on.",
    ),
    (
        "Something does not add up, and this is the part you want them to verify.",
        "They confirm it, and the rest makes sense.",
    ),
)


def shape_of(text: str) -> str:
    for name, pattern in SHAPES:
        if pattern.search(text):
            return name
    return "lexical verb"


def to_reported(text: str) -> str | None:
    """Rewrite as a that-clause, or return None if it cannot be done cleanly."""
    tokens = re.findall(r"[A-Za-z']+|[^A-Za-z\s]", text)
    if any(token.lower() in PERSON_SHIFTING for token in tokens):
        return None

    out = [POSSESSIVE.get(token.lower(), token) for token in tokens]
    clause = " ".join(out)
    clause = re.sub(r"\s+([.,!?;:'])", r"\1", clause)
    clause = re.sub(r"\s{2,}", " ", clause).strip(" .")

    # Subject-first declaratives only. "there it is again" and other inverted or
    # fragmentary shapes do not survive embedding under "that".
    if re.match(r"^there\s+(?:it|he|she|they|we)\b", clause, re.I):
        return None
    if len(clause.split()) < 3:
        return None
    return clause


def rotate(options: tuple, key: str) -> tuple:
    digest = hashlib.sha256(key.encode()).digest()
    return options[digest[0] % len(options)]


def build(candidates: list[dict], start: int) -> tuple[list[dict], int]:
    rows: list[dict] = []
    skipped = 0
    index = start

    for candidate in candidates:
        text = candidate["text"]
        clause = to_reported(text)
        if clause is None:
            skipped += 1
            continue

        assert_before, assert_after = rotate(ASSERT_CONTEXTS, text + "a")
        ask_before, ask_after = rotate(ASK_CONTEXTS, text + "b")

        rows.append(
            {
                "pair_id": f"qvs_{index:03d}",
                "source": candidate["source"].replace("coca/text_", "").replace("_text.txt", "").replace("-text.txt", ""),
                "ambiguity_type": "question_vs_statement",
                "text": text,
                "interpretation_1": f"The speaker asserts that {clause}.",
                "context_before_1": assert_before,
                "context_after_1": assert_after,
                "interpretation_2": f"The speaker asks whether {clause}.",
                "context_before_2": ask_before,
                "context_after_2": ask_after,
                "linguistic_phenomenon": (
                    "illocutionary force: declarative statement vs confirmation "
                    f"question, {shape_of(text)}"
                ),
            }
        )
        index += 1

    return rows, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=Path("outputs/v1_spoken_candidates.csv"), type=Path)
    ap.add_argument("--outputs", default=Path("outputs"), type=Path)
    ap.add_argument("--start-index", default=11, type=int,
                    help="existing pool already uses qvs_001 through qvs_010")
    args = ap.parse_args()

    with args.candidates.open(encoding="utf-8") as handle:
        candidates = [
            row for row in csv.DictReader(handle)
            if row["ambiguity_type"] == "question_vs_statement"
        ]
    candidates.sort(key=lambda row: (row["source"], row["text"]))
    print(f"{len(candidates)} question-vs-statement candidates")

    rows, skipped = build(candidates, args.start_index)

    # Parity is the whole point of the frame, so assert it rather than trust it.
    for row in rows:
        one = len(re.findall(r"[A-Za-z']+", row["interpretation_1"]))
        two = len(re.findall(r"[A-Za-z']+", row["interpretation_2"]))
        if one != two:
            raise SystemExit(f"{row['pair_id']}: option lengths {one} and {two}")

    args.outputs.mkdir(parents=True, exist_ok=True)
    path = args.outputs / "qvs_authored.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    shapes: dict[str, int] = {}
    for row in rows:
        shape = row["linguistic_phenomenon"].rsplit(", ", 1)[1]
        shapes[shape] = shapes.get(shape, 0) + 1

    print(f"{len(rows)} authored, {skipped} skipped as unmappable")
    for shape in sorted(shapes):
        print(f"  {shape:14} {shapes[shape]}")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
