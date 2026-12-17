# Human perception and adjudication

This directory preserves the audited working-tree implementation, including changes that were not committed to the original repository: listener selection, randomized answer options, playback/attention checks, adaptive and balanced allocation, expert batches, researcher review, paired listening and alternative-reading audits. Original human responses, manifests, recordings and database exports are excluded.

## Local checks

```sh
cd collection/perception
npm ci
npm test
npm run check
python3 -m unittest discover -s test -p 'test_*.py'
```

The automated tests build synthetic manifests and use isolated embedded PostgreSQL (PGlite), mocked audio bytes and loopback HTTP servers. They neither contact HF nor collect human data. The canonical study-item integration test is explicitly skipped unless `AMBIGUITY_STUDY_ITEMS` points to an external reviewed item JSON. A passing synthetic test does not verify the released dataset.

## External data and startup

The original source's HF adapter accepts its historical `oruk/oruk-ambiguity-bench-v1` manifest schema, immutable revisions, checksums and quality/provenance fields. This is a historical source identifier, not the future paper release URL. The paper's HF release will be configured separately when its actual location and schema are finalized. Do not silently repoint provenance checks to an unrelated dataset.

Copy `.env.example` to a private file or export its settings, supplying a separate validation-results `DATABASE_URL`, read-only `HF_TOKEN`, `HF_MANIFEST_SHA256`, and pinned `HF_MANIFEST_REVISION`/`HF_MANIFEST_PATH` (or `HF_LOCAL_MANIFEST`). Run `npm start`. Keep `PREVIEW_ONLY=true` for diagnostic sessions. No external services or collection sessions were started during packaging. The 150-item adaptive defaults are historical runtime defaults, not a claim that every paper session had that size; the source also supports other rounds and `expert-200`.

Allocation and checks live in `validation-logic.mjs`, `balanced-allocation.mjs` and `expert-allocation.mjs`; participant UI lives in `public/`. Researcher tools bind to loopback and generate private access tokens. See each script's CLI usage for `researcher-review.mjs`, `paired-audit.mjs`, `alternative-audit.mjs`, and `scripts/prepare_*.mjs`. These tools consume external manifests and plans; none are bundled.

`export_validation_results.mjs MANIFEST OUTPUT` reads a configured results database, preserves individual ratings/provenance and writes a private output. It does not publish participant responses. `build_validation_manifest.py --help` documents the preparation inputs. Historical `--collection-repo` reconstruction needs the original collector Git checkout with deployed commits and read-only deployment-history access. This monorepo contains a source snapshot, not that private historical Git/data archive. Its provenance checks intentionally fail closed if evidence is missing.

RentAHuman IDs and completion-code prefixes are compatible with the final listening workflow; the app itself does not recruit, approve, contact or pay workers. Do not commit generated plans, raw ratings, manifests, participant IDs, audio, database dumps or access tokens. See `../../preparation/source_snapshot.json` for source hashes and edits.
