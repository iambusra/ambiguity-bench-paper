# Recording preparation, screening and provenance

`prepare_recordings.py` reads external historical DataPipe/OSF recordings and metadata, uses FFmpeg/FFprobe for a review copy, and writes review outputs. `build_hf_dataset.py` is the early actor-list/workbook AudioFolder builder. Both are historical utilities, not the complete final paper dataset release. Run `--help` for explicit paths; no recordings, actor list or workbook is bundled.

`automated/` contains the actual audio-integrity, byte/hash verification, review UI, sanitized metadata import, noise annotation and HF upload/exclusion code plus synthetic tests. Python optional packages are in `automated/requirements-audio.txt`; workbook building additionally needs `openpyxl`; FFmpeg/FFprobe and PostgreSQL client tools are required by the relevant preparation commands. Node dependencies are in `automated/package.json`.

```sh
python3 preparation/prepare_recordings.py --help
python3 preparation/build_hf_dataset.py --help
python3 -m unittest discover -s preparation/automated/test -p 'test_*.py'
# From preparation/automated after npm install:
node --test test/hf-download.test.mjs
```

Read-only tools include `scripts/audit-audio-integrity.mjs`, `audit_hf_snapshot.py`, `build_audio_review.py`, `review_audio.py`, `export_review_metadata.py`, and `prepare_hf_import.py`. These require external snapshots/manifests and never infer production success from a requested reading. The local listening UI is loopback-only. Keep output directories outside the repository, for example under `$AMBIGUITY_DATA_ROOT`.

## Historical mutation scripts and private approvals

`upload_hf_batch.py`, `publish_noise_annotations.py` and the dated exclusion scripts include deliberate HF write functionality. They were copied as source only and were not executed during packaging. Preserve their dry-run/default preview and immutable parent-revision guards when using them. They target the historical private HF repository, not the future paper release. Nothing here has uploaded, republished or altered the dataset.

Two historical exclusion scripts previously embedded private target identifiers. Those targets are now required external `--approval-policy` JSON inputs, which are not supplied. The code retains exact-count, revision, checksum and parent-commit checks. To replay with authorized private evidence:

- `apply_listening_exclusions_20260909.py`: policy keys are `source_revision`, `review_sha256`, and `approved` (exactly seven filename → reason mappings). Revision and review checksum must match the script's historical constants and the actual review file.
- `quarantine_unusable_20260909.py`: policy keys are `source_revision`, `speaker_id`, `session_count` (22), and `silent_count` (3). The script requires exactly those reviewed source counts and integrity checks.

Synthetic tests provide their own explicit fake policy targets. They test policy enforcement, not the correctness of historical participant-level decisions. Private target lists, participant IDs, manifests, database exports and logs remain external.

`source_snapshot.json` records origin URLs/commits, dirty-source status, source-relative paths, before/after hashes and intentional transformations for copied generation/collection/preparation code. This identifies preserved uncommitted working-tree code without distributing the original repositories' data-bearing Git histories. Building historical collection manifests requires the original collector history separately, as explained in `../collection/perception/README.md`.
