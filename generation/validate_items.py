#!/usr/bin/env python3
"""Enforce the ambiguity-bench review rules mechanically.

The repo README already lists the right criteria ("Remains lexically identical
across both readings", "Can be represented using two clear interpretation
choices", "Sounds natural when spoken"). Nothing checks them, so the recording
sheet drifted from them. This does.

Usage:
    python3 validate_items.py trial-data.xlsx
    python3 validate_items.py actor-pilot-recording-sheet.xlsx --sheet-mode
"""

import argparse
import re
import sys
import unicodedata
from collections import Counter, defaultdict

from openpyxl import load_workbook

# Frozen v1 scope per design-spec.md. Negation scope is v1.1.
V1_TYPES = {
    "sarcasm",
    "question_vs_statement",
    "contrastive_focus",
    "syntactic_attachment",
}
V1_1_TYPES = {"negation_scope", "certainty_doubt", "politeness", "lexical_stress"}

# Sources whose register is written rather than spoken. Prosody items drawn from
# academic and web prose read as stilted and overload the listener's parser.
WRITTEN_SOURCES = ("acad", "web", "news", "blog", "mag", "text_wlp", "text", "fic")
# "authored" counts as spoken: hand-written conversational lines are the target
# register, and sarcasm has to be authored because sincerity is not marked in a
# transcript and therefore cannot be mined.
SPOKEN_SOURCES = ("movies", "soap", "tv", "spok", "tvm", "authored")

PROSODY_WORDS = re.compile(
    r"\b(stress(?:ed|es|ing)?|emphasi[sz]e?[sd]?|emphasis|prominence|rising|"
    r"falling|rise|fall|intonation|pitch|contour|accent(?:ed)?|drawl|"
    r"tone of voice)\b",
    re.I,
)
ALLCAPS_RUN = re.compile(r"\b[A-Z]{2,}\b")
# Genuine acronyms, so the caps check does not fire on them.
ACRONYMS = {"BMX", "TV", "US", "UK", "AI", "DMV", "OK", "CEO", "ID", "PM", "AM"}


def shouted(s):
    return [w for w in ALLCAPS_RUN.findall(s) if w not in ACRONYMS]

# ~3 words/second conversational, and the clip spec caps at 6 s.
MAX_WORDS = 14
MIN_WORDS = 3
MAX_INTERP_RATIO = 1.4


def norm_quotes(s):
    """Fold curly quotes/apostrophes so comparison is about words, not glyphs."""
    if s is None:
        return None
    return (
        unicodedata.normalize("NFC", s)
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )


def strip_terminal(s):
    return s.rstrip(" ?.!,;:")


class Report:
    def __init__(self):
        self.rows = []

    def add(self, level, pair, code, detail):
        self.rows.append((level, pair, code, detail))

    def dump(self):
        order = {"CRITICAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3}
        self.rows.sort(key=lambda r: (order.get(r[0], 9), r[1] or "", r[2]))
        counts = Counter(r[0] for r in self.rows)
        width = max((len(r[2]) for r in self.rows), default=10)
        current = None
        for level, pair, code, detail in self.rows:
            if level != current:
                print()
                print(f"### {level}")
                current = level
            print(f"  {pair or '-':11} {code:<{width}}  {detail}")
        print()
        print("=" * 96)
        print(
            "  ".join(
                f"{k}: {counts.get(k, 0)}"
                for k in ("CRITICAL", "ERROR", "WARN", "INFO")
            )
        )
        return counts


def load_pairs_trialdata(path):
    """trial-data.xlsx: one row per pair, two readings side by side."""
    ws = load_workbook(path)[load_workbook(path).sheetnames[0]]
    hdr = [c.value for c in ws[1]]
    out = []
    for r in ws.iter_rows(min_row=2):
        rec = dict(zip(hdr, [c.value for c in r]))
        if not rec.get("pair_id"):
            continue
        out.append(
            {
                "pair_id": rec["pair_id"],
                "type": rec.get("ambiguity_type"),
                "source": rec.get("source") or "",
                "phenomenon": rec.get("linguistic_phenomenon") or "",
                "text_1": rec.get("text"),
                "text_2": rec.get("text"),
                "interp_1": rec.get("interpretation_1"),
                "interp_2": rec.get("interpretation_2"),
                "ctx_before_1": rec.get("context_before_1"),
                "ctx_before_2": rec.get("context_before_2"),
                "ctx_after_1": rec.get("context_after_1"),
                "ctx_after_2": rec.get("context_after_2"),
                "note_1": None,
                "note_2": None,
                "filename_1": None,
                "filename_2": None,
            }
        )
    return out


def load_pairs_sheet(path):
    """Recording sheet: one row per take, two rows per pair."""
    wb = load_workbook(path)
    name = next((n for n in wb.sheetnames if "record" in n.lower()), wb.sheetnames[-1])
    ws = wb[name]
    hdr = [c.value for c in ws[1]]
    grouped = defaultdict(list)
    for r in ws.iter_rows(min_row=2):
        rec = dict(zip(hdr, [c.value for c in r]))
        if not rec.get("pair_id"):
            continue
        grouped[rec["pair_id"]].append(rec)
    out = []
    for pid, takes in grouped.items():
        if len(takes) != 2:
            out.append({"pair_id": pid, "_take_count": len(takes)})
            continue
        a, b = takes
        out.append(
            {
                "pair_id": pid,
                "type": None,
                "source": "",
                "phenomenon": "",
                "text_1": a.get("target_text"),
                "text_2": b.get("target_text"),
                "interp_1": a.get("intended_interpretation"),
                "interp_2": b.get("intended_interpretation"),
                "ctx_before_1": a.get("context_before"),
                "ctx_before_2": b.get("context_before"),
                "ctx_after_1": a.get("context_after"),
                "ctx_after_2": b.get("context_after"),
                "note_1": a.get("delivery_note"),
                "note_2": b.get("delivery_note"),
                "filename_1": a.get("suggested_filename"),
                "filename_2": b.get("suggested_filename"),
            }
        )
    return out


def check(pairs, rep, sheet_mode):
    for p in pairs:
        pid = p["pair_id"]
        if p.get("_take_count") is not None:
            rep.add("ERROR", pid, "TAKE_COUNT",
                    f"{p['_take_count']} take(s); every pair needs exactly 2")
            continue

        t1, t2 = p["text_1"], p["text_2"]
        if not t1 or not t2:
            rep.add("CRITICAL", pid, "NO_TEXT", "missing target text")
            continue

        # --- the core minimal-pair invariant -------------------------------
        if t1 != t2:
            n1, n2 = norm_quotes(t1), norm_quotes(t2)
            if strip_terminal(n1).lower() == strip_terminal(n2).lower():
                bits = []
                if strip_terminal(n1) != n1 or strip_terminal(n2) != n2:
                    bits.append("terminal punctuation")
                if n1.lower() == n2.lower() and n1 != n2:
                    bits.append("letter case")
                rep.add("CRITICAL", pid, "NOT_MINIMAL_PAIR",
                        f"readings differ only by {' and '.join(bits) or 'glyphs'} - "
                        f"same words required. r1={t1!r} r2={t2!r}")
            else:
                rep.add("CRITICAL", pid, "NOT_MINIMAL_PAIR",
                        f"readings are different word strings. r1={t1!r} r2={t2!r}")

        for tag, t in (("r1", t1), ("r2", t2)):
            caps = shouted(t)
            if caps:
                rep.add("CRITICAL", pid, "CAPS_IN_TARGET",
                        f"{tag} marks prominence with capitals ({', '.join(caps)}); "
                        "move to an internal prominence column")
            if t.rstrip().endswith("?"):
                rep.add("CRITICAL", pid, "QMARK_IN_TARGET",
                        f"{tag} ends in '?' - a text-only model scores 100% on this pair")
            if t != norm_quotes(t):
                rep.add("WARN", pid, "CURLY_GLYPH",
                        f"{tag} uses curly apostrophe/quote; normalise for exact-match scoring")

        wc = len(t1.split())
        if wc > MAX_WORDS:
            rep.add("ERROR", pid, "TOO_LONG",
                    f"{wc} words, over ~6 s at conversational rate (cap {MAX_WORDS})")
        elif wc < MIN_WORDS and not (p["type"] == "sarcasm" and wc >= 2):
            # Two-word sarcasm ("nice work", "poor you") is the strongest shape
            # in the set, not the weakest: almost no lexical content, so the
            # reading rests entirely on delivery. Duration is the real
            # constraint and that gets checked on the audio, not the transcript.
            rep.add("WARN", pid, "TOO_SHORT", f"only {wc} words")

        # --- answer options ------------------------------------------------
        i1, i2 = p["interp_1"], p["interp_2"]
        if not i1 or not i2:
            rep.add("ERROR", pid, "NO_INTERP", "missing an interpretation")
        else:
            w1, w2 = len(i1.split()), len(i2.split())
            ratio = max(w1, w2) / max(1, min(w1, w2))
            if ratio > MAX_INTERP_RATIO:
                rep.add("ERROR", pid, "OPTION_ASYMMETRY",
                        f"options are {w1}w vs {w2}w (ratio {ratio:.2f}); "
                        "unmatched options leak to the transcript-only control")
            for tag, i in (("r1", i1), ("r2", i2)):
                if PROSODY_WORDS.search(i):
                    rep.add("ERROR", pid, "PROSODY_IN_OPTION",
                            f"{tag} option names prosody: "
                            f"{', '.join(set(PROSODY_WORDS.findall(i)))}")
                if shouted(i):
                    rep.add("WARN", pid, "CAPS_IN_OPTION",
                            f"{tag} option shouts {', '.join(shouted(i))}")

        # --- context -------------------------------------------------------
        for tag, key in (("r1", "ctx_before_1"), ("r2", "ctx_before_2")):
            if not (p.get(key) or "").strip():
                rep.add("ERROR", pid, "NO_CONTEXT",
                        f"{tag} has no context_before; context is what induces the reading")
        for tag, key in (("r1", "ctx_after_1"), ("r2", "ctx_after_2")):
            if not (p.get(key) or "").strip():
                rep.add("WARN", pid, "NO_CONTEXT_AFTER",
                        f"{tag} context_after empty while other items populate it")

        # --- actor-facing delivery notes -----------------------------------
        if sheet_mode:
            for tag, key in (("r1", "note_1"), ("r2", "note_2")):
                note = p.get(key)
                if note and PROSODY_WORDS.search(note):
                    rep.add("WARN", pid, "PROSODY_IN_NOTE",
                            f"{tag} note instructs the acoustics "
                            f"({', '.join(set(PROSODY_WORDS.findall(note)))}); "
                            "keep it internal and let context do the work")
            for tag, key in (("r1", "filename_1"), ("r2", "filename_2")):
                fn = p.get(key) or ""
                if fn and not re.search(r"actor|spk|va\d", fn, re.I):
                    rep.add("ERROR", pid, "FILENAME_COLLISION",
                            f"{tag} filename {fn!r} has no actor field; "
                            "2-3 actors per pair will overwrite each other")

        # --- scope ---------------------------------------------------------
        if p.get("type"):
            if p["type"] in V1_1_TYPES:
                rep.add("ERROR", pid, "OUT_OF_V1_SCOPE",
                        f"type '{p['type']}' is deferred to v1.1 in the frozen design spec")
            elif p["type"] not in V1_TYPES:
                rep.add("WARN", pid, "UNKNOWN_TYPE", f"type '{p['type']}' not in v1 list")

        src = (p.get("source") or "").lower()
        if src and not any(s in src for s in SPOKEN_SOURCES) and any(
            s in src for s in WRITTEN_SOURCES
        ):
            rep.add("WARN", pid, "WRITTEN_REGISTER",
                    f"source '{p['source']}' is written prose; expect a stilted read "
                    "and a listener who is parsing rather than hearing")


def summarise(pairs, rep):
    typed = [p for p in pairs if p.get("type")]
    if typed:
        print()
        print("### scope coverage")
        counts = Counter(p["type"] for p in typed)
        for t in sorted(V1_TYPES):
            n = counts.get(t, 0)
            mark = "  " if n else "<-- MISSING FROM v1"
            print(f"  {t:24} {n:3}  {mark}")
        for t, n in counts.items():
            if t in V1_1_TYPES:
                print(f"  {t:24} {n:3}  <-- v1.1 type, currently in the pool")

    phen = [p["phenomenon"] for p in pairs if p.get("phenomenon")]
    if phen:
        print()
        print("### template concentration")
        c = Counter(phen)
        print(f"  {len(pairs)} items over {len(c)} distinct structures")
        for t, n in c.most_common(6):
            if n > 1:
                print(f"  {n:3}x  {t}")
        print("  Bootstrap clustered by structure, not by item, or the CIs are too tight.")

    srcs = [p.get("source", "") for p in pairs if p.get("source")]
    if srcs:
        spoken = sum(1 for s in srcs if any(k in s.lower() for k in SPOKEN_SOURCES))
        print()
        print("### register mix")
        print(f"  spoken-register sources: {spoken}/{len(srcs)}")
        print(f"  written-register sources: {len(srcs) - spoken}/{len(srcs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--sheet-mode", action="store_true",
                    help="input is the actor recording sheet (2 rows per pair)")
    args = ap.parse_args()

    pairs = (load_pairs_sheet if args.sheet_mode else load_pairs_trialdata)(args.path)
    print("=" * 96)
    print(f"ambiguity-bench item validation - {args.path}  ({len(pairs)} pairs)")
    print("=" * 96)

    rep = Report()
    check(pairs, rep, args.sheet_mode)
    counts = rep.dump()
    summarise(pairs, rep)
    return 1 if counts.get("CRITICAL") or counts.get("ERROR") else 0


if __name__ == "__main__":
    sys.exit(main())
