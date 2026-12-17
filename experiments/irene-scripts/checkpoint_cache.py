#!/usr/bin/env python3
"""Plan selected checkpoint storage offline; download one model only on request.

No Torch imports, package installations, audio access, cache deletion or fallback
to the home cache. Catalogs contain file metadata from immutable HF revisions.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from unified_bench import MODELS

ROOT=Path(__file__).resolve().parent
DEFAULT_CACHE=Path(os.environ.get('HF_HUB_CACHE', str(Path.home()/'.cache/huggingface/hub')))
GIB=1024**3


def catalog(name):
    value=json.loads((ROOT/'checkpoint-catalogs'/f'{name}.json').read_text())
    assert value['repo']==MODELS[name]['identity'] and value['revision']==MODELS[name]['revision']
    assert value['files'] and all(f['size']>0 for f in value['files'])
    for f in value['files']:
        p=Path(f['name'])
        assert not p.is_absolute() and '..' not in p.parts
    return value


def scratch_cache(path):
    path=path.expanduser().resolve()
    if path==Path.home() or Path.home() in path.parents or str(path).startswith('/sailhome/'):
        raise ValueError('Choose the scratch HF hub cache, outside your home directory.')
    return path


def matching(path,size):
    return path.is_file() and path.stat().st_size==size


def plan(name,cache,reserve):
    spec=catalog(name)
    repo=cache/('models--'+spec['repo'].replace('/','--'))
    states=[]
    for f in spec['files']:
        snapshot=repo/'snapshots'/spec['revision']/f['name']
        blob=repo/'blobs'/f['blob']
        ready=matching(snapshot,f['size'])
        cached=ready or matching(blob,f['size'])
        states.append(dict(f,ready=ready,cached=cached))
    existing=cache
    while not existing.exists(): existing=existing.parent
    free=shutil.disk_usage(existing).free
    missing=sum(f['size'] for f in states if not f['cached'])
    return dict(model=name,repo=spec['repo'],revision=spec['revision'],cache=str(cache),
                total_bytes=sum(f['size'] for f in states),additional_bytes=missing,
                available_bytes=free,reserve_bytes=reserve,
                enough_space=free>=missing+reserve,
                ready_for_inference=all(f['ready'] for f in states),files=states)


def download(name,cache,reserve):
    current=plan(name,cache,reserve)
    if current['ready_for_inference']:
        print(f'{name}: complete pinned checkpoint already cached; nothing to download.',flush=True)
        return current
    if not current['enough_space']:
        raise ValueError(f"{name}: need {current['additional_bytes']/GIB:.2f} GiB additional plus {reserve/GIB:.1f} GiB reserve; only {current['available_bytes']/GIB:.2f} GiB available. No download started.")
    # Set these before importing the Hub client. Downloads are serialized and
    # go directly into its reusable blob/snapshot cache; no local_dir copy.
    os.environ['HF_HUB_CACHE']=str(cache)
    os.environ['HF_HOME']=str(cache.parent)
    os.environ['HF_XET_CACHE']=str(cache.parent/'xet')
    os.environ['HF_HUB_DISABLE_XET']='1'
    from huggingface_hub import hf_hub_download
    for f in current['files']:
        if f['ready']: continue
        # Check again before each transfer; other jobs may consume space.
        again=plan(name,cache,reserve)
        if not again['enough_space']:
            raise ValueError('Available space changed; stopped before the next file. Existing cached files are preserved.')
        path=Path(hf_hub_download(current['repo'],f['name'],revision=current['revision'],cache_dir=str(cache)))
        if not matching(path,f['size']):
            raise ValueError('Downloaded file size differs from the frozen catalog: '+f['name'])
    final=plan(name,cache,reserve)
    if not final['ready_for_inference']: raise ValueError('Pinned snapshot is incomplete; existing files preserved.')
    print(f'{name}: pinned checkpoint ready.',flush=True)
    return final


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',required=True,choices=['qwen2.5-omni','phi4'])
    p.add_argument('--cache',type=Path,default=Path(os.environ.get('HF_HUB_CACHE',str(DEFAULT_CACHE))))
    p.add_argument('--reserve-gib',type=float,default=3)
    p.add_argument('--download',action='store_true',help='Explicitly download one selected model, after the space check')
    args=p.parse_args()
    if args.reserve_gib<1: p.error('Keep at least 1 GiB of reserve space')
    if len(set(args.models))!=len(args.models): p.error('Choose each model once')
    if args.download and len(args.models)!=1: p.error('Download one model at a time')
    cache=scratch_cache(args.cache);reserve=int(args.reserve_gib*GIB)
    results=[plan(n,cache,reserve) for n in args.models]
    for x in results:
        print(f"{x['model']}: total {x['total_bytes']/1e9:.2f} GB; additional {x['additional_bytes']/1e9:.2f} GB; free {x['available_bytes']/1e9:.2f} GB; complete={x['ready_for_inference']}; space_ok={x['enough_space']}",flush=True)
    if args.download: download(args.models[0],cache,reserve)
    else: print('Plan only: no network access, downloads, model imports or cache changes.',flush=True)


if __name__=='__main__':
    try: main()
    except (ValueError,OSError) as e:
        print(str(e),file=sys.stderr);raise SystemExit(1)
