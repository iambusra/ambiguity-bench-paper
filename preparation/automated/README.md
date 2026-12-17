# Automated integrity and initial listening review

Historical screening/preparation source from the automated-validation tree. See `../README.md` for external inputs, optional dependencies, dry-run/write behavior, and private approval-policy requirements. This directory contains no recordings, manifests, review decisions or participant exports. The tests construct synthetic temporary inputs.

```sh
npm install
npm test
npm run check
```

The Python audit dependency versions in `requirements-audio.txt` are the original recorded snapshot versions. A full audio audit additionally requires FFmpeg/FFprobe and external originals. Existing source IDs and revision checks describe that historical private source; a future HF paper release must have an explicit compatible adapter rather than silently changing provenance.
