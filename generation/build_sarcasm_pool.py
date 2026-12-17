#!/usr/bin/env python3
"""Author the sarcasm pool for v1 and validate it before it leaves this file.

Sarcasm is the one v1 subtask that cannot be mined. Sincerity is not marked in
a transcript, so there is nothing to pattern-match: "nice work" is identical in
both readings, which is exactly what makes it the cleanest item type in the
benchmark and exactly why the corpus samplers return nothing for it. It has to
be written.

It is also the type worth protecting. A journalist or reviewer can verify a
sarcasm item with their own ears in about three seconds, where verifying a
prepositional-phrase attachment item takes a syntax tree and some patience.

Two properties are enforced rather than hoped for:

  Word-count parity between interpretation_1 and interpretation_2. If one
  option is longer or more specific, a text-only model can pick it without
  hearing anything, and the transcript control silently stops being a control.

  No delivery vocabulary in the interpretations. Writing "said flatly" or
  "sarcastic tone" in an option tells the listener the answer and turns a
  perception task into a reading task. Delivery belongs in the actor's context
  columns, which the listener never sees.

Template diversity is deliberate: 36 items across seven sarcasm frames rather
than 36 of one shape. The existing pool has five of ten negation items on a
single "not X because Y" template, which inflates apparent coverage and
correlates their errors, so confidence intervals come out narrower than the
data supports.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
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

PHENOMENON = {
    "praise": "sarcasm: sincere praise vs mock praise",
    "gratitude": "sarcasm: sincere gratitude vs mock gratitude",
    "agreement": "sarcasm: sincere agreement vs mock agreement",
    "sympathy": "sarcasm: sincere sympathy vs mock sympathy",
    "enthusiasm": "sarcasm: sincere enthusiasm vs mock enthusiasm",
    "reassurance": "sarcasm: sincere reassurance vs mock reassurance",
    "assessment": "sarcasm: sincere assessment vs ironic assessment",
}

# Anything describing how a line is delivered rather than what it means.
DELIVERY_WORDS = {
    "sarcastic", "sarcastically", "sarcasm", "ironic", "ironically", "irony",
    "tone", "voice", "flat", "flatly", "deadpan", "drawl", "drawled", "warm",
    "warmly", "intonation", "stress", "stressed", "emphasis", "emphasise",
    "emphasize", "rising", "falling", "pitch", "prosody", "inflection",
    "mocking", "mockingly", "sneering", "bitterly", "sincerely", "loudly",
    "softly", "pause", "clipped", "sing-song",
}


@dataclass(frozen=True)
class Item:
    frame: str
    text: str
    interpretation_1: str
    interpretation_2: str
    context_before_1: str
    context_after_1: str
    context_before_2: str
    context_after_2: str


ITEMS: tuple[Item, ...] = (
    Item(
        "praise", "nice work",
        "The speaker thinks the work is genuinely good.",
        "The speaker thinks the work is genuinely bad.",
        "The report came back without a single correction. You finished it early too.",
        "Keep this standard up and you will do well here.",
        "The report came back covered in corrections. You missed the deadline too.",
        "Fix it before anyone else has to read it.",
    ),
    Item(
        "praise", "you're a genius",
        "The speaker credits the listener with real insight.",
        "The speaker credits the listener with obvious foolishness.",
        "Nobody else noticed those two invoices were duplicates. You caught it immediately.",
        "That save just paid for your salary this quarter.",
        "You locked the only set of keys inside the car. We are stuck here.",
        "Now go and find somebody with a spare set.",
    ),
    Item(
        "praise", "that's very impressive",
        "The speaker is genuinely admiring what the listener did.",
        "The speaker is quietly ridiculing what the listener did.",
        "She learned the whole part in two days and performed it perfectly.",
        "I would not have managed that in a month.",
        "He spent the entire afternoon and produced one slide.",
        "I could have done that before lunch.",
    ),
    Item(
        "praise", "you really nailed it",
        "The speaker believes the attempt succeeded completely.",
        "The speaker believes the attempt failed completely.",
        "The client repeated your exact phrasing back to the board.",
        "They are signing on Monday because of that line.",
        "The client asked whether you had read the brief at all.",
        "We are going to have to start again.",
    ),
    Item(
        "praise", "look at you go",
        "The speaker is encouraging visible progress.",
        "The speaker is belittling negligible progress.",
        "You have cleared forty of the sixty boxes already.",
        "At this rate we finish before dinner.",
        "You have cleared one of the sixty boxes.",
        "At this rate we finish next year.",
    ),
    Item(
        "praise", "beautiful job on this",
        "The speaker admires the quality of the result.",
        "The speaker deplores the quality of the result.",
        "The paint edges are perfectly straight all the way round.",
        "I want you to do the other rooms too.",
        "The paint is on the windows and the carpet.",
        "I want you to do the whole thing again.",
    ),
    Item(
        "gratitude", "thanks for the help",
        "The speaker is grateful for assistance actually given.",
        "The speaker resents assistance that never actually arrived.",
        "You stayed until midnight moving those crates with me.",
        "I could not have finished it on my own.",
        "You watched me move those crates and said nothing.",
        "I had to finish the whole thing alone.",
    ),
    Item(
        "gratitude", "i appreciate that so much",
        "The speaker values what the listener has done.",
        "The speaker resents what the listener has done.",
        "I put a word in for you with the director.",
        "That recommendation is why I got the interview.",
        "I told the director you were not ready yet.",
        "That comment is why I lost the interview.",
    ),
    Item(
        "gratitude", "you've been a huge help",
        "The speaker acknowledges genuinely useful support.",
        "The speaker highlights conspicuously absent support.",
        "I sat with you through every one of those calls.",
        "I want you on the next project with me.",
        "I sat through every one of those calls alone.",
        "I will manage the next project without you.",
    ),
    Item(
        "gratitude", "thanks for letting me know",
        "The speaker welcomes information that arrived in time.",
        "The speaker resents information that arrived too late.",
        "I called you the moment the schedule changed.",
        "I still had time to move my flight.",
        "I mentioned the schedule change after your flight left.",
        "I had no time to move anything.",
    ),
    Item(
        "gratitude", "how thoughtful of you",
        "The speaker recognises a genuinely considerate act.",
        "The speaker condemns a plainly inconsiderate act.",
        "I remembered you cannot eat dairy and made something else.",
        "Nobody else at the table thought to ask.",
        "I forgot you cannot eat dairy and made everything with cream.",
        "Nobody at the table thought to ask me.",
    ),
    Item(
        "agreement", "sure that makes sense",
        "The speaker accepts the reasoning as sound.",
        "The speaker rejects the reasoning as absurd.",
        "We move the deadline back a week so testing fits.",
        "Let us write it into the schedule now.",
        "We keep the deadline and skip testing altogether.",
        "Let us see how that goes for everyone.",
    ),
    Item(
        "agreement", "you're completely right",
        "The speaker concedes the point without any reservation.",
        "The speaker disputes the point behind apparent agreement.",
        "The figures in column four were transposed. Check them yourself.",
        "I will correct them before the meeting.",
        "The figures are fine and everyone else is wrong.",
        "I will check them again regardless.",
    ),
    Item(
        "agreement", "yeah that sounds fine",
        "The speaker is comfortable with the proposed arrangement.",
        "The speaker objects strongly to the proposed arrangement.",
        "I take the early shift and you take the late one.",
        "That works better for both of us.",
        "I take the weekend off and you cover it.",
        "That works out very well for you.",
    ),
    Item(
        "agreement", "good point",
        "The speaker finds the objection genuinely worth considering.",
        "The speaker finds the objection entirely without merit.",
        "If we ship on Friday nobody is here for support.",
        "Let us move it to Monday morning instead.",
        "If we ship at all somebody might complain.",
        "Let us never release anything at all then.",
    ),
    Item(
        "agreement", "i totally agree with you",
        "The speaker shares the position being expressed.",
        "The speaker opposes the position being expressed.",
        "Nobody should have to work through their holiday.",
        "I will raise it with management this week.",
        "Nobody should have to answer email before noon.",
        "I will mention that to management too.",
    ),
    Item(
        "sympathy", "poor you",
        "The speaker feels real sympathy for the listener.",
        "The speaker feels no sympathy for the listener.",
        "I broke my wrist and cannot drive for six weeks.",
        "Tell me what you need and I will bring it.",
        "I have to fly business class instead of first.",
        "Tell me how you will possibly cope with that.",
    ),
    Item(
        "sympathy", "that must be so hard",
        "The speaker takes the listener's difficulty entirely seriously.",
        "The speaker treats the listener's difficulty as trivial.",
        "I have been caring for my mother alone since March.",
        "You should not be doing all that yourself.",
        "I have to choose between two very good offers.",
        "You should take a moment to recover.",
    ),
    Item(
        "sympathy", "you've really been through it",
        "The speaker acknowledges a genuinely difficult experience.",
        "The speaker dismisses a comparatively minor inconvenience.",
        "The flood took the house and both of the cars.",
        "Come and stay with us until it is sorted.",
        "The queue at the airport took twenty whole minutes.",
        "Come and sit down before you lose consciousness.",
    ),
    Item(
        "sympathy", "my heart breaks for you",
        "The speaker is moved by the listener's misfortune.",
        "The speaker is unmoved by the listener's complaint.",
        "They told me the transplant list is four years long.",
        "I will be here for every part of it.",
        "They gave me the room facing the garden instead.",
        "I will try to sleep tonight despite it.",
    ),
    Item(
        "sympathy", "what a difficult life you have",
        "The speaker sees the listener's circumstances as genuinely hard.",
        "The speaker sees the listener's circumstances as thoroughly comfortable.",
        "I work two jobs and still cannot cover the rent.",
        "Nobody should have to live like that.",
        "The pool cleaner comes on Tuesdays now instead of Fridays.",
        "Somehow you will find a way through.",
    ),
    Item(
        "enthusiasm", "i can't wait",
        "The speaker genuinely wants the event to happen.",
        "The speaker privately wants the event to disappear.",
        "The tickets came through for Saturday night.",
        "I have been hoping for this all year.",
        "The mandatory training runs all day Saturday.",
        "I have been dreading this all year.",
    ),
    Item(
        "enthusiasm", "this is going to be fun",
        "The speaker expects the experience to be enjoyable.",
        "The speaker expects the experience to be miserable.",
        "We have the whole weekend and the weather is perfect.",
        "Let us leave as early as we can.",
        "We have four hours of forms and no coffee.",
        "Let us get it over with quickly.",
    ),
    Item(
        "enthusiasm", "i'm so excited for this",
        "The speaker anticipates the occasion with real pleasure.",
        "The speaker anticipates the occasion with real reluctance.",
        "My sister arrives on Thursday for two weeks.",
        "I have not seen her since the wedding.",
        "My auditors arrive on Thursday for two weeks.",
        "I have not slept since they called.",
    ),
    Item(
        "enthusiasm", "what a treat",
        "The speaker considers the offering genuinely enjoyable.",
        "The speaker considers the offering thoroughly unwelcome.",
        "She made the lemon cake you liked last time.",
        "I will have a second slice later.",
        "She made the liver casserole again for everyone.",
        "I will have a very small portion.",
    ),
    Item(
        "enthusiasm", "just what i wanted",
        "The speaker received exactly the thing they hoped for.",
        "The speaker received precisely the thing they dreaded most.",
        "I found the edition you had been looking for.",
        "I have wanted this on my shelf for years.",
        "I signed you up for another committee this term.",
        "I have quite enough committees already.",
    ),
    Item(
        "reassurance", "no it's completely fine",
        "The speaker is genuinely untroubled by what happened.",
        "The speaker is deeply troubled by what happened.",
        "I know I borrowed your car without asking first.",
        "You can take it again whenever you need it.",
        "I know I returned your car with a dent.",
        "You can explain that to the insurer yourself.",
    ),
    Item(
        "reassurance", "don't worry about it at all",
        "The speaker is releasing the listener from any obligation.",
        "The speaker is holding the listener fully to account.",
        "I still owe you for the coffee yesterday.",
        "Get the next one whenever we are out.",
        "I still owe you three months of rent.",
        "Get it to me by Friday afternoon.",
    ),
    Item(
        "reassurance", "everything is under control",
        "The speaker reports that the situation is stable.",
        "The speaker reveals that the situation is collapsing.",
        "Both servers are back and the backlog has cleared.",
        "We can stand the team down now.",
        "Both servers are down and the phones have started.",
        "We should probably wake somebody up now.",
    ),
    Item(
        "reassurance", "we're doing great",
        "The speaker judges their progress to be good.",
        "The speaker judges their progress to be dire.",
        "We are two days ahead and under budget.",
        "Tell the client we will deliver early.",
        "We are two months behind and over budget.",
        "Tell the client something before they call.",
    ),
    Item(
        "reassurance", "nothing to worry about here",
        "The speaker sees no cause for concern whatsoever.",
        "The speaker sees ample cause for serious concern.",
        "The inspection came back clean on every point.",
        "We can open the doors on Monday.",
        "The inspection found cracks in two supporting walls.",
        "We should keep everybody out until Monday.",
    ),
    Item(
        "assessment", "that went well",
        "The speaker thinks the meeting was a success.",
        "The speaker thinks the meeting was a disaster.",
        "They agreed to everything and signed before lunch.",
        "I will start drafting the contract today.",
        "They walked out before we finished the first slide.",
        "I will start looking for other clients.",
    ),
    Item(
        "assessment", "this is perfect",
        "The speaker finds the result exactly right.",
        "The speaker finds the result completely unusable.",
        "The measurements match the space to the millimetre.",
        "We can install it this afternoon.",
        "The measurements are out by half a metre.",
        "We cannot install anything this afternoon.",
    ),
    Item(
        "assessment", "great timing",
        "The speaker finds the moment genuinely well chosen.",
        "The speaker finds the moment particularly badly chosen.",
        "You arrived just as the food came out.",
        "Sit down and help yourself to everything.",
        "You arrived just as the last guest left.",
        "Sit down and I will find something.",
    ),
    Item(
        "assessment", "that's exactly what we needed",
        "The speaker regards the development as genuinely helpful.",
        "The speaker regards the development as thoroughly unhelpful.",
        "The extra funding came through this morning.",
        "Now we can hire the second engineer.",
        "The extra audit was announced this morning.",
        "Now we can lose another two weeks.",
    ),
    Item(
        "assessment", "the plan is working",
        "The speaker observes the plan producing intended results.",
        "The speaker observes the plan producing opposite results.",
        "Signups have tripled since we changed the page.",
        "Let us keep going exactly as we are.",
        "Signups have halved since we changed the page.",
        "Let us change it back before tomorrow.",
    ),
)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text)


def validate(items: tuple[Item, ...]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()

    for index, item in enumerate(items, start=1):
        pair_id = f"sar_{index:03d}"

        if item.text in seen:
            problems.append(f"{pair_id}: duplicate text {item.text!r}")
        seen.add(item.text)

        # The two readings share one transcript, so the transcript must not
        # carry the answer.
        if "?" in item.text:
            problems.append(f"{pair_id}: question mark in target text")
        if re.search(r"\b[A-Z]{2,}\b", item.text):
            problems.append(f"{pair_id}: capitalised emphasis in target text")
        if not 2 <= len(words(item.text)) <= 8:
            problems.append(
                f"{pair_id}: target is {len(words(item.text))} words, want 2-8"
            )

        one, two = len(words(item.interpretation_1)), len(words(item.interpretation_2))
        if one != two:
            problems.append(
                f"{pair_id}: interpretations are {one} and {two} words, must match"
            )
        if item.interpretation_1 == item.interpretation_2:
            problems.append(f"{pair_id}: interpretations are identical")

        for label, field in (
            ("interpretation_1", item.interpretation_1),
            ("interpretation_2", item.interpretation_2),
        ):
            leaked = DELIVERY_WORDS.intersection(w.lower() for w in words(field))
            if leaked:
                problems.append(
                    f"{pair_id}: {label} names delivery ({', '.join(sorted(leaked))})"
                )

        for label, field in (
            ("context_before_1", item.context_before_1),
            ("context_after_1", item.context_after_1),
            ("context_before_2", item.context_before_2),
            ("context_after_2", item.context_after_2),
        ):
            if not field.strip():
                problems.append(f"{pair_id}: {label} is empty")
            # Contexts are utterances the actor hears or says, not descriptions
            # of the item. "The speaker means..." belongs in interpretations.
            elif field.lower().startswith(("the speaker", "this means", "here the")):
                problems.append(f"{pair_id}: {label} reads as a gloss, not an utterance")

    return problems


def rows(items: tuple[Item, ...]) -> list[dict[str, str]]:
    return [
        {
            "pair_id": f"sar_{index:03d}",
            "source": "authored",
            "ambiguity_type": "sarcasm",
            "text": item.text,
            "interpretation_1": item.interpretation_1,
            "context_before_1": item.context_before_1,
            "context_after_1": item.context_after_1,
            "interpretation_2": item.interpretation_2,
            "context_before_2": item.context_before_2,
            "context_after_2": item.context_after_2,
            "linguistic_phenomenon": PHENOMENON[item.frame],
        }
        for index, item in enumerate(items, start=1)
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs", type=Path)
    args = ap.parse_args()

    problems = validate(ITEMS)
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print(f"  {problem}")
        raise SystemExit(1)

    records = rows(ITEMS)
    args.outputs.mkdir(parents=True, exist_ok=True)
    path = args.outputs / "sarcasm_pool.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    frames: dict[str, int] = {}
    for item in ITEMS:
        frames[item.frame] = frames.get(item.frame, 0) + 1

    print(f"{len(records)} sarcasm items, all checks passed")
    for frame in sorted(frames):
        print(f"  {frame:12} {frames[frame]}")
    print(f"\nWrote {path}")
    print("Columns match trial-data.xlsx, so these append directly to the pool.")


if __name__ == "__main__":
    main()
