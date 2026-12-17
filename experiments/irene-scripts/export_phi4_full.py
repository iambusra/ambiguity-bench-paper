#!/usr/bin/env python3
"""Export existing Phi-4 full-run responses, provenance and logs, without audio."""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parent
results = root.parent/'unified-results/phi4-full-v4'
if not results.is_dir():
    raise SystemExit('Phi-4 full-run results directory does not exist yet.')
files = set(results.glob('*.json')) | set((results/'phi4').rglob('*.json'))
for pattern in ['*.log', '*.err']:
    files.update((results/'logs').glob(pattern))
output = root/'phi4-full-results.zip'
with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(results))
print(f'Created {output} ({output.stat().st_size:,} bytes)')
