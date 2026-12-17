#!/usr/bin/env python3
"""Export existing Omni full-run responses, provenance and logs, without audio."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
results=root.parent/'unified-results/qwen25-omni-full-v4'
if not results.is_dir():raise SystemExit('Omni full-run results directory does not exist yet.')
files=set(results.glob('*.json'))|set((results/'qwen2.5-omni').rglob('*.json'))
for pattern in ['*.log','*.err']:files.update((results/'logs').glob(pattern))
output=root/'qwen25-omni-full-results.zip'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):z.write(p,p.relative_to(results))
print(f'Created {output} ({output.stat().st_size:,} bytes)')
