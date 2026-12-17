#!/usr/bin/env python3
"""Export saved Realtime pilot receipts, usage, logs and frozen source only."""
import json
import os
from pathlib import Path
import tempfile
import zipfile


def export(root):
    root = Path(root).resolve()
    results = root.parent/'unified-results/gpt-realtime21-pilot-v2'
    control = json.loads((results/'realtime-pilot-submission.json').read_text())
    frozen = Path(control['frozen_directory'])
    output = root/'realtime-pilot-v2-results.zip'
    if output.exists():
        raise ValueError('Export already exists; keep it before creating another archive')
    files = {str(p.relative_to(results)):p for p in results.rglob('*')
             if p.is_file() and p.suffix in ('.json','.log','.err')}
    import hashlib
    for name, checksum in control['source_sha256'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe frozen source path')
        p = frozen/name
        if hashlib.sha256(p.read_bytes()).hexdigest() != checksum:
            raise ValueError('Frozen source changed: '+name)
        files['frozen-source/'+name] = p
    fd, name = tempfile.mkstemp(prefix=output.name+'.',suffix='.partial',dir=root)
    os.close(fd)
    temporary = Path(name)
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for index,(member,path) in enumerate(sorted(files.items()),1):
                archive.write(path,member)
                if index % 25 == 0 or index == len(files):
                    print(f'Packed {index}/{len(files)} files',flush=True)
        # Do not replace an archive created by a concurrent exporter.
        os.link(temporary,output)
    finally:
        temporary.unlink(missing_ok=True)
    print('Created',output,flush=True)
    return output


if __name__ == '__main__':
    export(Path(__file__).resolve().parent)
