#!/usr/bin/env python3
"""Mine v1 ambiguity candidates from spoken-register corpora only.

Place in the repository root alongside corpora/, or pass --corpora.

Why this exists rather than extending the existing samplers: the current pool
draws 15 of 40 items from COCA academic/web and the WLP files, which yields
sentences like "lamellar structure is defined as a thin plate or membrane of
skin lipids". A listener spends their whole attention parsing that instead of
hearing the prosody, so the item fails the 80% agreement gate for reasons that
have nothing to do with whether prosody works. The movies/soap/tv items in the
same pool are uniformly usable. This miner reads only spoken sources.

It also runs on the plain *_text.txt files rather than the WLP ones, because
text_wlp / tv_wlp / movies_wlp are in .gitignore and therefore absent from a
fresh clone. Patterns here are lexical rather than POS-based, so precision is
lower than the WLP samplers; that is a deliberate trade for reproducibility.

As with the existing samplers: matching a pattern identifies a structure. It
does not prove the sentence is ambiguous or that prosody can disambiguate it.
Every candidate still needs review, the transcript-only control, and the
authored interpretations and contexts.

Sarcasm is absent here on purpose. It is not findable by pattern; it is
authored. See sarcasm_pool.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

RANDOM_SEED = 42

# Clip spec is 1-6 s; ~3 words/second conversational.
MIN_WORDS = 4
MAX_WORDS = 13

# Spoken register only. COCA fiction is excluded: it is written narrative with
# embedded dialogue, and the narration dominates ("his elbows sank deep in the
# plush of the cushions"), which is the register problem this miner exists to
# avoid.
SOURCES = (
    "movies_text.txt",
    "soap-text.txt",
    "tv_text.txt",
    "coca-samples-text/text_spok.txt",
    "coca-samples-text/text_tvm.txt",
)

# Over-recruit: you need ~60 surviving per type to validate ~50, and the
# transcript-only control plus linguist review will cut most of these.
#
# Coordination scope and relative-clause attachment are deliberately absent.
# Both need real POS tags to hit acceptable precision -- lexically they match
# things like "it's white and barren" and "he took care of me that way", which
# are not ambiguous at all. sample_syntactic_attachment.py already does those
# two properly, and soap_wlp.txt is the one WLP file not in .gitignore, so run
# that script against it for those subtypes instead of guessing here.
TARGET_COUNTS = {
    # Deliberately large. Only about 28% of these survive author_qvs_items.py,
    # which drops any candidate whose pronouns would need the verb re-inflected,
    # so the quota is sized backwards from wanting 60+ finished items.
    "qvs:confirmation_question": 420,
    "cf:argument_vs_temporal": 80,
    "cf:argument_vs_locative": 80,
    "cf:subject_vs_object": 80,
    "sa:temporal_adverbial": 100,
    "sa:pp_attachment": 100,
}

TYPE_OF_SUBTYPE = {
    "qvs": "question_vs_statement",
    "cf": "contrastive_focus",
    "sa": "syntactic_attachment",
}

# ---------------------------------------------------------------- detokenising

# The corpora split clitics ("you 're", "do n't", "gon na").
CLITIC_JOIN = re.compile(r"\s+(n['\u2019]t|['\u2019](?:s|re|ve|ll|d|m))\b", re.I)
GONNA_JOIN = re.compile(r"\bgon\s+na\b", re.I)
WANNA_JOIN = re.compile(r"\bwan\s+na\b", re.I)
SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:])")
DOC_BOUNDARY = re.compile(r"@@\d+")
SPEAKER_TAG = re.compile(r"@!\s*[^:]{1,40}:")
MARKER = re.compile(r"@\([^)]*\)|<[^>]{1,12}>|@!|@@|#")

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# "@" catches COCA's "@ @ @" redaction padding; ":" catches bare speaker tags
# like "raylan:" that survive the @!Name: strip.
NOISE = ("http", "www.", "[", "]", "*", "=", "|", "\\", "~", "_", "@", ":", ";")

# A sentence ending on one of these was truncated by the corpus or by sentence
# splitting, so it is a fragment however well it matches a pattern.
DANGLING_TAIL = {
    "in", "on", "at", "to", "of", "for", "with", "from", "by", "about",
    "the", "a", "an", "and", "or", "but", "that", "my", "your", "his",
    "her", "their", "our", "its", "this", "these", "those", "is", "was",
    "be", "been", "as", "if", "so", "than", "then", "into", "over",
}
# These openers are almost always mid-utterance fragments in these corpora.
FRAGMENT_OPEN = ("and", "but", "or", "so", "because", "which", "plus")
PROPER_NOUN = re.compile(r"\b[A-Z][a-z]{2,}\b")
ALLCAPS = re.compile(r"\b[A-Z]{3,}\b")
DIGIT = re.compile(r"\d")

# ---------------------------------------------------------------- lexical sets

DET = r"(?:the|a|an|his|her|my|your|their|our|its|this|that|these|those)"
PREP = r"(?:with|in|on|near|by|under|behind|beside|from)"
# Locative only. "in a while" and "in the morning" are temporal and belong to
# the temporal subtype, not the locative one.
LOC_PREP = r"(?:in|on|at|under|behind|near|beside|inside|outside)"
# Concrete transitive verbs whose object can plausibly host a PP modifier, which
# is what makes instrument-vs-modifier attachment genuinely ambiguous.
TRANSITIVE = (
    "saw", "watched", "hit", "fed", "gave", "took", "put", "found", "met",
    "left", "moved", "caught", "showed", "brought", "sent", "held", "touched",
    "painted", "washed", "cleaned", "opened", "carried", "pushed", "pulled",
    "tapped", "drew", "cut", "wrapped", "see", "watch", "feed", "give", "put",
    "find", "meet", "move", "catch", "show", "bring", "send", "hold", "touch",
    "paint", "wash", "clean", "carry", "push", "pull", "tap", "cut", "wrap",
)
# Present-tense markers. Confirmation questions are addressed to someone about
# a current state; narrative past ("her tail was raised straight up") cannot
# carry that reading.
PRESENT_MARKER = (
    "'s", "'re", "'ll", "'ve", "'m", "is", "are", "am", "can", "will",
    "have", "has", "does", "do", "isn't", "aren't", "don't", "doesn't",
    "can't", "won't", "need", "want", "know", "think", "means",
)
# Subordinators. Excluded to keep confirmation-question and subject-vs-object
# items to a single short clause.
SUBORDINATOR = (
    "that", "which", "who", "because", "when", "if", "while", "although",
    "unless", "whether", "since", "before", "after", "until", "though",
)
SUBJ_PRON = ("i", "you", "he", "she", "it", "we", "they", "that", "this", "there")
COPULA_AUX = (
    "'s", "'re", "'ve", "'ll", "'d", "is", "are", "was", "were", "am",
    "has", "have", "had", "can", "could", "will", "would", "should",
    "must", "might", "may", "do", "does", "did", "ai n't", "isn't",
    "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't", "can't",
    "won't", "wouldn't", "shouldn't", "haven't", "hasn't",
)
REPORT_VERB = (
    "said", "told", "heard", "thought", "remembered", "explained",
    "mentioned", "announced", "claimed", "learned", "learnt", "discovered",
    "promised", "decided", "found out", "figured", "realized", "realised",
    "wrote", "asked",
)
TIME_EXPR = (
    "yesterday", "today", "tonight", "tomorrow", "last night", "this morning",
    "this afternoon", "this evening", "last week", "last month", "next week",
    "on monday", "on tuesday", "on wednesday", "on thursday", "on friday",
    "on saturday", "on sunday", "in the morning", "in the afternoon",
    "at noon", "at midnight", "this week",
)
WH_INITIAL = ("what", "who", "where", "when", "why", "how", "which", "whose")
# Bare-verb openers that signal an imperative rather than a declarative.
IMPERATIVE_OPEN = (
    "get", "go", "come", "look", "listen", "stop", "wait", "put", "take",
    "give", "tell", "let", "don't", "do n't", "keep", "leave", "call", "shut",
    "make", "help", "try", "hold", "move", "sit", "stand", "open", "close",
    "please", "just",
)

# Movie, soap and TV subtitles carry a lot of explicit material. These items go
# to named freelance actors who have to read them aloud and to Prolific
# participants, so anything an actor could reasonably decline or that trips a
# platform content policy has to be gone before the sheet is sent, not after.
BLOCKED = frozenset("""
ass asshole arse bastard bitch bollocks boner cock cocks crap cunt dick dickhead
dyke fag faggot fuck fucked fucker fuckin fucking fucks goddamn hell horny jerk
jizz kike nigger nigga piss pissed prick pussy queer rape raped raping retard
retarded screw screwed shit shite shits shitty slut spic tits titties twat wank
whore wop
""".split())

RE_DET_NOUN = re.compile(rf"\b{DET}\s+(?:\w+\s+){{0,2}}\w+")
RE_TIME = re.compile("|".join(rf"\b{re.escape(t)}\b" for t in TIME_EXPR))
RE_REPORT = re.compile("|".join(rf"\b{re.escape(v)}\b" for v in REPORT_VERB))
RE_SUBORD = re.compile("|".join(rf"\b{w}\b" for w in SUBORDINATOR))
RE_LOC_PP = re.compile(rf"\b{LOC_PREP}\s+{DET}\s+\w+")
# verb + NP + PP + NP, reasonably contiguous, which is the shape that supports
# an instrument-versus-modifier reading.
RE_VERB_NP_PP = re.compile(
    rf"\b({'|'.join(TRANSITIVE)})\s+{DET}\s+(?:\w+\s+){{0,1}}\w+\s+({PREP})\s+{DET}\s+\w+"
)
RE_PRESENT = re.compile(
    "|".join(rf"(?:^|\s|\w){re.escape(m)}(?:\s|$)" for m in PRESENT_MARKER)
)


@dataclass(frozen=True)
class Candidate:
    source: str
    ambiguity_type: str
    subtype: str
    text: str
    word_count: int
    matched_on: str


def detokenise(chunk: str) -> str:
    chunk = MARKER.sub(" ", chunk)
    chunk = CLITIC_JOIN.sub(r"\1", chunk)
    chunk = GONNA_JOIN.sub("gonna", chunk)
    chunk = WANNA_JOIN.sub("wanna", chunk)
    chunk = SPACE_BEFORE_PUNCT.sub(r"\1", chunk)
    chunk = chunk.replace(" -- ", ", ").replace("--", " ")
    return re.sub(r"\s{2,}", " ", chunk).strip()


def iter_sentences(path: Path):
    """Stream sentences. Corpora are 9-12 MB each, so never read whole files."""
    carry = ""
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for raw in handle:
            line = DOC_BOUNDARY.sub(" \x00 ", raw)
            line = SPEAKER_TAG.sub(" \x00 ", line)
            for segment in line.split("\x00"):
                text = detokenise(carry + " " + segment)
                parts = SENTENCE_SPLIT.split(text)
                carry = parts.pop() if parts and not parts[-1].endswith((".", "!", "?")) else ""
                for part in parts:
                    yield part.strip()
            carry = ""


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z']+", text))


def is_clean(text: str) -> bool:
    if not text or len(text) > 200:
        return False
    if any(marker in text for marker in NOISE):
        return False
    if DIGIT.search(text) or ALLCAPS.search(text):
        return False
    # Proper nouns force the listener to hold an unfamiliar referent in memory,
    # which competes with the prosodic cue. Allow one at most, and only in
    # sentence-initial position where it reads as an ordinary subject.
    if PROPER_NOUN.search(text[1:]):
        return False
    if not MIN_WORDS <= word_count(text) <= MAX_WORDS:
        return False
    if text.count(",") > 1 or '"' in text or "'" == text[0]:
        return False
    if not re.match(r"^[A-Za-z]", text):
        return False
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return False
    if words[0] in FRAGMENT_OPEN or words[-1] in DANGLING_TAIL:
        return False
    if BLOCKED.intersection(words):
        return False
    return True


def first_word(low: str) -> str:
    match = re.match(r"[a-z']+", low)
    return match.group() if match else ""


def match_qvs(text: str, low: str) -> str | None:
    """Short present-tense declarative that can carry confirmation intonation."""
    if not text.endswith("."):
        return None
    if not MIN_WORDS <= word_count(text) <= 9:
        return None
    head = first_word(low)
    if head in WH_INITIAL or head in IMPERATIVE_OPEN:
        return None
    if head not in SUBJ_PRON and not re.match(rf"^{DET}\b", low):
        return None
    if RE_SUBORD.search(low) or "," in low:
        return None
    present = RE_PRESENT.search(low)
    if not present:
        return None
    # Has to be about the addressee or the shared here-and-now, or there is
    # nothing for the listener to confirm.
    if not re.search(r"\byou\b|\byour\b|\bwe\b|\bthat\b|\bthis\b|\bit\b|\bhe\b|\bshe\b|\bthey\b", low):
        return None
    return f"present-tense declarative + '{present.group().strip()}'"


def match_cf(text: str, low: str) -> tuple[str, str] | None:
    """At least two independently contrastable constituents, of different kinds."""
    if text.endswith("?") or first_word(low) in IMPERATIVE_OPEN:
        return None
    if word_count(text) > 11:
        return None
    objects = RE_DET_NOUN.findall(low)
    time_hit = RE_TIME.search(low)

    if time_hit and objects:
        return "cf:argument_vs_temporal", f"object + time '{time_hit.group()}'"

    # Locative match must not be the temporal expression in disguise.
    loc_hit = RE_LOC_PP.search(low)
    if loc_hit and not time_hit and objects:
        return "cf:argument_vs_locative", f"object + locative '{loc_hit.group()}'"

    if first_word(low) in SUBJ_PRON and objects and not RE_SUBORD.search(low):
        if word_count(text) <= 9 and not re.search(r"\band\b", low):
            return "cf:subject_vs_object", f"subject '{first_word(low)}' + object"
    return None


def match_sa(text: str, low: str) -> tuple[str, str] | None:
    if text.endswith("?"):
        return None
    report = RE_REPORT.search(low)
    if report:
        tail = RE_TIME.search(low)
        # The temporal expression has to be sentence-final, or it cannot be
        # ambiguous between the reporting event and the embedded event.
        if tail and tail.end() >= len(low.rstrip(" .!?")) - 1:
            # Needs a second verb, otherwise there is only one event to attach to.
            after = low[report.end(): tail.start()]
            if re.search(r"\b\w+(?:ed|s)\b|\b(?:be|is|was|would|will|had|have|come|go|get)\b", after):
                return "sa:temporal_adverbial", f"'{report.group()}' + final '{tail.group()}'"
    pp = RE_VERB_NP_PP.search(low)
    if pp:
        return "sa:pp_attachment", f"'{pp.group()}'"
    return None


def classify(text: str):
    low = text.lower()
    out = []
    hit = match_qvs(text, low)
    if hit:
        out.append(("qvs:confirmation_question", hit))
    cf = match_cf(text, low)
    if cf:
        out.append(cf)
    sa = match_sa(text, low)
    if sa:
        out.append(sa)
    return out


def collect(path: Path, label: str, exclude: set[str]):
    found = {key: [] for key in TARGET_COUNTS}
    seen = set()
    for sentence in iter_sentences(path):
        if not is_clean(sentence):
            continue
        target = sentence.lower().rstrip(" .!?")
        if target in exclude or target in seen:
            continue
        matches = classify(sentence)
        if not matches:
            continue
        seen.add(target)
        for subtype, matched_on in matches:
            if subtype not in found:
                continue
            found[subtype].append(
                Candidate(
                    source=label,
                    ambiguity_type=TYPE_OF_SUBTYPE[subtype.split(":")[0]],
                    subtype=subtype.split(":", 1)[1],
                    text=target,
                    word_count=word_count(target),
                    matched_on=matched_on,
                )
            )
    return found


def stable_rng(subtype: str, source: str) -> random.Random:
    material = f"{RANDOM_SEED}:{subtype}:{source}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(material).digest()[:8], "big"))


def balanced_sample(by_source, subtype, target):
    names = sorted(by_source)
    base, remainder = divmod(target, len(names))
    picked, keys = [], set()
    for position, source in enumerate(names):
        want = base + (1 if position < remainder else 0)
        available = by_source[source][subtype]
        chosen = stable_rng(subtype, source).sample(available, min(want, len(available)))
        picked.extend(chosen)
        keys.update((c.source, c.text) for c in chosen)
    shortfall = target - len(picked)
    if shortfall > 0:
        rest = [
            c
            for source in names
            for c in by_source[source][subtype]
            if (c.source, c.text) not in keys
        ]
        picked.extend(stable_rng(subtype, "pooled").sample(rest, min(shortfall, len(rest))))
    return picked


def load_existing(path: Path) -> set[str]:
    """Never re-surface a sentence already in the pool."""
    if not path.is_file():
        return set()
    try:
        from openpyxl import load_workbook
    except ImportError:
        return set()
    wb = load_workbook(path)
    ws = wb[wb.sheetnames[0]]
    header = [c.value for c in ws[1]]
    if "text" not in header:
        return set()
    column = header.index("text")
    return {
        str(row[column].value).lower().rstrip(" .!?")
        for row in ws.iter_rows(min_row=2)
        if row[column].value
    }


FIELDS = ("source", "ambiguity_type", "subtype", "text", "word_count", "matched_on")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="corpora", type=Path)
    ap.add_argument("--outputs", default="outputs", type=Path)
    ap.add_argument("--existing", default="trial-data.xlsx", type=Path,
                    help="pool to deduplicate against")
    args = ap.parse_args()

    paths = [(args.corpora / s) for s in SOURCES]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing spoken corpus file(s):\n"
            + "\n".join(f"  - {p}" for p in missing)
        )

    exclude = load_existing(args.existing)
    print(f"Excluding {len(exclude):,} sentences already in {args.existing}")

    by_source = {}
    for path in paths:
        label = path.name if path.parent.name != "coca-samples-text" else f"coca/{path.stem}"
        print(f"Scanning {label} ...", flush=True)
        by_source[label] = collect(path, label, exclude)
        line = "  " + "  ".join(
            f"{k.split(':')[1]}={len(v):,}" for k, v in by_source[label].items()
        )
        print(line)

    selected = []
    print()
    for subtype, target in TARGET_COUNTS.items():
        got = balanced_sample(by_source, subtype, target)
        selected.extend(got)
        status = "" if len(got) >= target else "  <-- short"
        print(f"  {subtype:34} {len(got):4} / {target}{status}")

    selected.sort(key=lambda c: (c.ambiguity_type, c.subtype, c.source, c.text))
    args.outputs.mkdir(parents=True, exist_ok=True)
    stem = args.outputs / "v1_spoken_candidates"

    with (stem.with_suffix(".jsonl")).open("w", encoding="utf-8", newline="\n") as fh:
        for c in selected:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    with (stem.with_suffix(".csv")).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for c in selected:
            writer.writerow(asdict(c))

    print()
    print(f"Wrote {len(selected):,} candidates to {stem}.jsonl / .csv")
    print("Next: author interpretations and contexts, then gate with the")
    print("transcript-only control before anything reaches an actor.")


if __name__ == "__main__":
    main()
