#!/usr/bin/env python3
"""Export the existing Phi-4 retry JSONs and logs."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
results=root.parent/'unified-results/phi4-pilot-fix2-v4'
if not results.is_dir():raise SystemExit('Phi-4 retry results directory does not exist yet.')
files=set(results.glob('*.json'))|set((results/'phi4').rglob('*.json'))
for pattern in ['unified_*.log','unified_*.err','unified-submission-*.txt']:files.update((root/'logs').glob(pattern))
output=root/'phi4-pilot-fix2-results.zip'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):z.write(p,p.relative_to(root.parent))
print(f'Created {output} ({output.stat().st_size:,} bytes)')
