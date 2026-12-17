# Item pipeline

Four scripts between a corpus and something an actor can record. Each writes to
`outputs/` and each is deterministic, so reruns produce byte-identical files.

```
mine_spoken_candidates.py   corpora -> 815 transcript-only candidates
build_sarcasm_pool.py       authored -> 36 finished sarcasm items
author_qvs_items.py         candidates -> 123 finished question-vs-statement items
validate_items.py           any pool -> findings, exits non-zero so CI can gate
```

Run order matters only for `author_qvs_items.py`, which reads the miner's output.

```bash
python3 mine_spoken_candidates.py      # ~20 s
python3 build_sarcasm_pool.py
python3 author_qvs_items.py
python3 validate_items.py trial-data.xlsx
```

## mine_spoken_candidates.py

Spoken sources only: `movies_text.txt`, `soap-text.txt`, `tv_text.txt`, and COCA
`spok` and `tvm`.

COCA fiction is excluded. It is written narrative with dialogue embedded, and the
narration dominates, so it was returning things like "his elbows sank deep in the
plush of the cushions". A listener spends their attention parsing that instead of
hearing the prosody, and the item then fails the agreement gate for a reason that
has nothing to do with whether prosody works.

It reads the plain `*_text.txt` files rather than the WLP ones because
`text_wlp.txt`, `tv_wlp.txt` and `movies_wlp.txt` are in `.gitignore` and so are
absent from a fresh clone. That makes patterns lexical rather than POS-based, and
precision is correspondingly lower. `soap_wlp.txt` is the one WLP file still
present.

| subtype | n |
|---|---|
| `confirmation_question` | 420 |
| `pp_attachment` | 100 |
| `argument_vs_temporal` | 80 |
| `argument_vs_locative` | 80 |
| `subject_vs_object` | 80 |
| `temporal_adverbial` | 55 |

On a ten-item read of each, `temporal_adverbial` is the strongest and
`argument_vs_locative` the weakest. Quotas are set well above what each subtask
needs because most candidates should be rejected.

`temporal_adverbial` comes in at 55 against a target of 100. It requires a second
verb between the reporting verb and the sentence-final time expression, because
without one there is only a single event for the adverbial to attach to. That is
recall traded for precision on the best subtype, so the remainder is worth
getting from `sample_syntactic_attachment.py` against `soap_wlp.txt`.

Coordination scope and relative-clause attachment are not mined here. Lexically
they match things like "it's white and barren" and "he took care of me that way",
which are not ambiguous at all. Both need real POS tags, and
`sample_syntactic_attachment.py` already does them properly.

Filters worth knowing about: COCA's `@ @ @` redaction padding and bare speaker
tags like `raylan:` both used to survive into output. There is also a content
blocklist, since the film and soap corpora are explicit in places and these
lines go to named freelancers and through Prolific.

## build_sarcasm_pool.py

36 items across seven frames: praise, gratitude, agreement, sympathy,
enthusiasm, reassurance, assessment.

Sarcasm is authored rather than mined because sincerity is not marked in a
transcript. There is nothing to pattern-match: "nice work" is identical in both
readings, which is what makes it the cleanest item type in the benchmark and
exactly why the corpus samplers return nothing for it.

Two properties are enforced in code rather than left to care:

Option length parity. If one interpretation is longer or more specific than the
other, a text-only model can pick it without hearing anything, and the transcript
control stops being a control without anyone noticing.

No delivery vocabulary in the interpretations. "Said flatly" or "sarcastic tone"
in an option tells the listener the answer and turns a perception task into a
reading task. Delivery belongs in the context columns, which the listener never
sees. The check caught five items during authoring, including one that had
"mocking" in an option.

## author_qvs_items.py

123 finished items from the 420 mined candidates, in five sub-shapes: copular,
negated, perfect, modal, lexical verb.

Only this subtask is automated. Its two readings differ in illocutionary force
alone, so the paraphrase is a mechanical transform, and `asserts that` and `asks
whether` are both two words, so parity holds by construction.

297 candidates are dropped rather than converted. Any first- or second-person
pronoun shifts grammatical person, which means the verb needs re-inflecting: "i
don't know" has to become "the speaker does not know", "you know" has to become
"the listener knows". Doing that correctly needs real morphology, and a wrong
inflection lands in the option text a participant reads, which is the worst place
in the pipeline to be wrong. Possessive determiners are safe and are rewritten,
because "your daughter is upstairs" already has a third-person subject.

Contrastive focus and syntactic attachment are deliberately not automated. The
only templatable options for those are metalinguistic, along the lines of "the
correction concerns the object, not the subject" or "the phrase modifies the noun
that precedes it". A participant with no linguistics training cannot reliably map
that onto what they just heard, so those items would fail the 80% gate because
the option wording is hard rather than because prosody failed. That converts a
prosody benchmark into a reading-comprehension test. Both subtasks need per-item
authored paraphrases in the style of `cf_001` and `sa_001`, where each option
describes a situation rather than a structure.

## validate_items.py

Mechanical enforcement of the review rules already stated in the README and
design spec. Exits non-zero when anything is found, so it can gate CI.

Findings are ranked CRITICAL, ERROR, WARN, INFO. The ones that matter most:

`NOT_MINIMAL_PAIR` — the two readings are not lexically identical. This is the
rule the README already states, and it is the one that fails silently, because a
text-only model gets the item free and the transcript control still averages near
chance across the set.

`OPTION_ASYMMETRY` — interpretations differ enough in length that option choice
alone carries signal.

`DELIVERY_IN_OPTION` — an interpretation names how the line is said.

It also reports scope coverage against frozen v1, template concentration, and
spoken-versus-written register mix.

Three fixes in this branch: `authored` now counts as a spoken register rather
than a written one, COCA `fic` counts as written, and two-word sarcasm no longer
warns. "Nice work" and "poor you" are the strongest shapes in the set, because
there is almost no lexical content for a text model to grip, so the reading rests
entirely on delivery. Duration is the real constraint there and it belongs on the
audio, not the transcript.

## State

159 finished items: 123 question-vs-statement, 36 sarcasm. Both pools return
zero findings at every severity.

660 candidates carry transcripts only and still need interpretations and
contexts, which is the remaining bottleneck. Gate cheapest-first — validator,
then transcript-only control, then human review on survivors — so nobody reads
an item that two machines already rejected.

Nothing here modifies `trial-data.xlsx`. The two known problems in the pilot
sheet are unchanged: `qvs_007_r2` ends in a question mark and `cf_006` marks
focus with capitals, so neither is a minimal pair and a text-only model gets both
free.
