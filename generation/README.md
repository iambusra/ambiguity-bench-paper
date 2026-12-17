# Stimulus development tools

These are the actual historical corpus samplers, candidate miners, template authors and validators. Source corpora, candidate exports, workbooks and final study-item data are excluded. The final paper evaluates question–statement, focus, sarcasm and attachment. `sample_negation_scope.py` is an exploratory historical script, not a fifth category in the paper.

## What is reproducible here

`sample_iteration_1.py` samples stratified sentence candidates; `mine_spoken_candidates.py` searches spoken-register sources; `sample_syntactic_attachment.py` searches annotated attachment candidates. Their seeds, rules and source names are retained. `build_sarcasm_pool.py` contains the original authored candidate templates, and `author_qvs_items.py` turns appropriate candidates into question/statement options. These code templates are developmental inputs, not a copy of the released recording dataset. `validate_items.py` checks workbook items and lexical/option constraints. `item-pipeline.md` is an archived development note; its counts, prospective gates and claims are not the final study protocol.

```sh
python3 -m pip install -r generation/requirements.txt
python3 generation/mine_spoken_candidates.py --help
python3 generation/sample_iteration_1.py --help
python3 generation/sample_syntactic_attachment.py --corpora /external/licensed-corpora --output-dir /external/candidates
python3 generation/build_sarcasm_pool.py --help
python3 generation/author_qvs_items.py --help
python3 generation/validate_items.py /external/reviewed-items.xlsx
```

Run output-generating commands against external paths. Licensed corpora must be obtained separately; this repository does not redistribute COCA or other corpus text. The original corpus filenames expected by each sampler are listed in that script's `SOURCES` constants. The older negation sampler also now takes explicit external input/output directories.

## Final GPT-assisted materials

The paper describes GPT-5-assisted drafting and expert revision of paraphrases and contexts. No original GPT API generation runner, exact prompt archive, request receipts or complete revision history were located in the available development source. The deterministic tools here must not be described as exact regeneration of the final 280 reviewed items or as the complete GPT-5 process. Final reviewed materials will be supplied separately with the dataset. No historical generation calls or human decisions have been invented.

Newly written synthetic collection examples live in `../collection/production/fixtures/` and exercise the interface only. They are not paper stimuli. Original-source and packaged-file hashes are recorded in `../preparation/source_snapshot.json`.
