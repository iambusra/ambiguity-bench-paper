#!/usr/bin/env python3
"""Package the existing OpenAI pilot JSONs and logs without inference or audio."""
from pathlib import Path
import os
import tempfile
import zipfile

root = Path(__file__).resolve().parent
results = root.parent/'unified-results/gpt-audio15-pilot-audio-v5'
if not results.is_dir():
    raise SystemExit('OpenAI pilot results directory does not exist yet.')
output = root/'openai-audio-pilot-results.zip'
if output.exists():
    raise SystemExit('Archive already exists; retain it and inspect before creating another export.')
files = set(results.glob('*.json')) | set((results/'gpt-audio-1.5').glob('*.json'))
files.update((results/'gpt-audio-1.5/receipts').glob('*.json'))
files.update((results/'logs').glob('*.log'))
files.update((results/'logs').glob('*.err'))
log = results/'prepare.log'
if log.is_file():
    files.add(log)
fd, temporary_name = tempfile.mkstemp(prefix=output.name+'.', suffix='.partial', dir=root)
os.close(fd)
temporary = Path(temporary_name)
try:
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for index, path in enumerate(sorted(files), 1):
            archive.write(path, path.relative_to(results))
            if index % 25 == 0 or index == len(files):
                print(f'Packed {index}/{len(files)} files', flush=True)
    temporary.replace(output)
finally:
    temporary.unlink(missing_ok=True)
print('Created', output, flush=True)
