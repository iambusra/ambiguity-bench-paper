# Validation of the assembled companion repository

All checks here used the copied/adapted code, rather than relying only on tests
of the original repositories. No new model inference, live participant study,
dataset publication or deployment was performed.

| Check | Observed result |
|---|---|
| `make test-python`: maintained experiment suite | 216 tests completed successfully, 7 explicit optional/external-fixture skips |
| `make test-python`: saved-run analysis suite | 15 tests passed |
| `make test-python`: new compact scorer | 23 tests passed |
| Python source parsing for generation/collection/preparation | 31 files passed |
| JavaScript syntax checks for collection/preparation | 45 files passed |
| Production synthetic preview configuration | 1 test passed; real completion code absent |
| Perception pure logic/browser/source checks | 35 passed, 1 external-dataset integration check skipped |
| Perception Python provenance tests | 4 passed |
| Automated HF byte-preserving download checks | 3 passed |
| Candidate-generation smoke checks | Deterministic historical authoring and synthetic question generation passed |
| Six paper figure redraws | All six PDF files and three result-value CSVs byte-identical to the committed paper versions |
| Portable acoustic extraction using external source recordings | All four regenerated example curve CSVs match every stored field exactly; no audio copied into Git |
| Main inference, staging, analysis and compact scorer `--help` | Successful without data/model initialization |
| Compact exports of all five saved campaigns | 133,980 rows; four source archive hashes match the preserved catalog; output schema excludes dataset text and gold |
| Release-boundary scan | Passed; no forbidden files, credential-shaped literals or absolute private source paths found |
| Fresh snapshot exported from the Git index | Same 216 + 15 + 23 test results and clean release-boundary scan; all inventory sources included |

The complete perception Node suite retained 36 passing tests, 14 tests blocked
by sandbox loopback `listen EPERM`, and 1 external-dataset skip. The automated
preparation Python suite retained 34 passing tests and 1 HTTP test blocked by
the same socket restriction. These integration tests remain present; their
behavior was not weakened to conceal the environment limitation. Starting the
production preview likewise reached the no-database synthetic path but could
not bind a local server socket here.

Detailed component records are in `preparation/packaging_checks.json`,
`reproduction/VALIDATION.json`, and the experiment component's documentation.
GitHub Actions is configured for source/offline, perception, preparation and
figure checks, but has not run remotely from this environment.

Full dataset integration, browser microphone collection, live databases,
provider calls, new pilot qualification, deployment and the final HF release
schema are unverified. The adapted inference sources need their own live pilot
qualification before a full campaign; historical pilot proofs are preserved
as historical evidence. The revised paper still needs compilation with its
official style and bibliography for an exact page count.
