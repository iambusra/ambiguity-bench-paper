#!/usr/bin/env python3
"""Package existing corrected-pilot JSONs/logs; no inference or audio access."""
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parent
results=root.parent/'unified-results'/'next-models-pilot-fix1-v4'
if not results.is_dir():raise SystemExit('Corrected pilot results directory does not exist yet.')
files=set(results.glob('*.json'))
for model in ['phi4','qwen2.5-omni']:files.update((results/model).rglob('*.json'))
for pattern in ['unified_*.log','unified_*.err','unified-submission-*.txt']:
    files.update((root/'logs').glob(pattern))
output=root/'next-model-pilot-fix-results.zip'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files):archive.write(path,path.relative_to(root.parent))
print(f'Created {output} ({output.stat().st_size:,} bytes)')
