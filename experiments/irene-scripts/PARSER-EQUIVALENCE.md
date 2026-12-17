# Main interpretation parser equivalence

This audit compares the preserved parser sources, rather than inferring behavior
from their version names. It does **not** claim that raw model responses have
been retrieved or reparsed.

| Source | SHA-256 |
|---|---|
| `provenance/unified-runs/qwen-voxtral-full-v4/answer_parsing.py` (v1) | `6122fe291499c6b519e0beff58f4217bd940aced976734dcb5b6d2510b2d2126` |
| `provenance/unified-runs/qwen25-omni-full-v4/answer_parsing.py` (v1; identical bytes) | `6122fe291499c6b519e0beff58f4217bd940aced976734dcb5b6d2510b2d2126` |
| `irene-scripts/answer_parsing.py` (v2) | `3b456384baddb0b6a899568ef5350c1e6689a9a071d368864a50bc3a82d8166f` |

## Source-level argument

For `task='interpretation'`, the v1 and v2 parsers implement the same acceptance
language and return the same answer and parsing-method label:

1. `strict_answer` and `normalize_text` have identical function bodies. Bare
   uppercase A/B responses are accepted after stripping surrounding whitespace.
2. The input/type/option-count guards and their order are unchanged.
3. Version 1 uses the option-echo pattern
   `r'\s*([AB])\s*:\s*(.+?)\s*'`, with `re.DOTALL`.
4. Version 2 selects `separator = r'[:.]' if task == 'sarcasm' else ':'`.
   With `task='interpretation'`, substituting `':'` produces exactly the v1
   pattern and flags.
5. Subsequent Unicode NFC and whitespace normalization, exact matching against
   the named option, distinct-option check, and returned values are unchanged.

Thus parser v1/v2 does not create a main-interpretation scoring discrepancy for
these preserved sources. This is a property of the code for arbitrary supplied
responses/options, not an empirical claim based only on observed predictions.
The regression test verifies the source hashes and specialized function ASTs,
then exercises representative accepted, rejected, Unicode, and invalid inputs.

## Deliberate difference and limits

For the separate historical `task='sarcasm'`, v2 additionally accepts exact
period-labelled echoes such as `A. Sarcastic`. Version 1 accepts colon-labelled
echoes, but rejects that period-labelled echo. These historical results must
remain separate from the item-specific interpretation task.

The audit does not establish equivalence of other parser versions, model
generation settings, runtime status checks, or dataset partitions. Original
inference manifests, parser-policy names, hashes, receipts and predictions remain
unaltered. Derived reports may document the proved task-specific equivalence
while preserving their actual inference provenance.

Run the offline checks from `irene-scripts/`:

```sh
python3 -m unittest test_interpretation_parser_equivalence
```
