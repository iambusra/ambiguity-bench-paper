"""Gold-independent answer parsing, with an explicit scoring-policy revision."""
import re
import unicodedata


POLICY = 'strict-letter-or-exact-option-echo-v2'


def strict_answer(answer, task):
    """The original v3 format policy, retained for comparison."""
    if not isinstance(answer, str):
        return None
    if task == 'sarcasm':
        match = re.fullmatch(r'\s*([AB])[.!]?\s*', answer)
        return match[1] if match else None
    answer = answer.strip()
    return answer if answer in ('A', 'B') else None


def normalize_text(text):
    # Only Unicode composition and whitespace: no paraphrase/fuzzy matching.
    return ' '.join(unicodedata.normalize('NFC', text).split())


def parse_choice(answer, task, options=None):
    """Return (letter, method); echoed text must uniquely match its named option."""
    letter = strict_answer(answer, task)
    if letter:
        return letter, 'strict_letter'
    if not isinstance(answer, str) or options is None or len(options) != 2:
        return None, 'rejected'
    # The historical sarcasm prompt displays "A. Sarcastic"; interpretation
    # prompts display "A: ...". Keep exact, order-sensitive payload matching.
    separator = r'[:.]' if task == 'sarcasm' else ':'
    match = re.fullmatch(r'\s*([AB])\s*' + separator + r'\s*(.+?)\s*',
                         answer, flags=re.DOTALL)
    if not match:
        return None, 'rejected'
    choices = [normalize_text(option) for option in options]
    payload = normalize_text(match[2])
    index = ('A', 'B').index(match[1])
    if payload and choices[0] != choices[1] and payload == choices[index]:
        return match[1], 'exact_option_echo'
    return None, 'rejected'
