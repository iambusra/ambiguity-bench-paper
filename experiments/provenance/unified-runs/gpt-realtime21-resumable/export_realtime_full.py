#!/usr/bin/env python3
"""Export saved full-run results once per raw receipt, plus logs and source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile


def export(results, output):
    results,output=Path(results).resolve(),Path(output).resolve()
    if output.exists():raise ValueError('Archive exists; choose a different filename to retain it')
    control=json.loads((results/'full-run.json').read_text())
    model=control['models'][0];files={};raw_sources={}
    for number,p in enumerate(sorted(results.rglob('*')),1):
        if number%1000==0:print(f'Indexed {number:,} paths; {len(raw_sources):,} distinct receipts',flush=True)
        if not p.is_file() or p.suffix not in ('.json','.log','.err'):continue
        relative=p.relative_to(results)
        if 'receipts' in relative.parts:
            member=model+'/receipts/'+p.name
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            if member in raw_sources and raw_sources[member]['sha256']!=digest:
                raise ValueError('Copies of a raw receipt differ: '+p.name)
            raw_sources.setdefault(member,{'sha256':digest,'original_paths':[]})['original_paths'].append(str(relative))
            files.setdefault(member,p)
        else:files[str(relative)]=p
    frozen=Path(control['frozen_directory'])
    for name,digest in control['source_sha256'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe source path')
        path=frozen/relative
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Frozen source changed: '+name)
        files['frozen-source/'+name]=path
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=output.name+'.',suffix='.partial',dir=output.parent);os.close(fd)
    temporary=Path(name)
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for index,(member,path) in enumerate(sorted(files.items()),1):
                z.write(path,member)
                if index%500==0 or index==len(files):print(f'Packed {index:,}/{len(files):,} files',flush=True)
            z.writestr('export-receipt-index.json',json.dumps(raw_sources,indent=2)+'\n')
        os.link(temporary,output)
    finally:temporary.unlink(missing_ok=True)
    print('Created',output,flush=True)
    return output


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=root.parent/'unified-results/gpt-realtime21-full-v1')
    parser.add_argument('--output',type=Path,default=root/'realtime-full-results.zip')
    args=parser.parse_args();export(args.out,args.output)
