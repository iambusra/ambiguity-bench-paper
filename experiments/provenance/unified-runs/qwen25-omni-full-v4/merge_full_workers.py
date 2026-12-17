#!/usr/bin/env python3
"""Validate disjoint worker receipts and assemble one globally scored model run."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import unified_bench as b
from run_full_worker import worker_root, owned_identities


def merge(output, name, count, cases):
    destination = output/name
    destination.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        global_lock = stack.enter_context((destination/'worker.lock').open('a'))
        fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roots = [worker_root(output, index)/name for index in range(count)]
        for root in roots:
            if (root/'worker.lock').exists():
                lock = stack.enter_context((root/'worker.lock').open('r'))
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        manifests = [b.read(root/'manifest.json') for root in roots if (root/'manifest.json').exists()]
        if not manifests:
            raise ValueError('No worker has a saved inference manifest')
        reference = manifests[0]
        if any(manifest != reference for manifest in manifests):
            raise ValueError('Worker model/software/generation manifests differ')
        manifest_path = destination/'manifest.json'
        if manifest_path.exists() and b.read(manifest_path) != reference:
            raise ValueError('Merged model manifest changed')
        expected_all = {b.digest(b.request_identity(case, reference)) for case in cases}
        receipts = destination/'receipts'; receipts.mkdir(exist_ok=True)
        if {path.stem for path in receipts.glob('*.json')} - expected_all:
            raise ValueError('Unexpected receipt in merged model directory')
        sources = {}
        # Validate every receipt before writing any merged result.
        for index, root in enumerate(roots):
            expected = owned_identities(cases, reference, index, count)
            for source in (root/'receipts').glob('*.json'):
                payload = source.read_bytes()
                receipt = json.loads(payload)
                if source.stem not in expected or receipt.get('request_identity') != expected[source.stem]:
                    raise ValueError('Worker receipt identity/ownership mismatch')
                if source.stem in sources:
                    raise ValueError('Duplicate request across workers')
                target = receipts/source.name
                if target.exists() and target.read_bytes() != payload:
                    raise ValueError('Merged receipt differs from immutable worker receipt')
                sources[source.stem] = (source, b.digest(payload), index)
        b.save(manifest_path, reference)
        for key, (source, _, _) in sources.items():
            target = receipts/(key+'.json')
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    fd, name_tmp = tempfile.mkstemp(dir=receipts, prefix=key+'.merge-')
                    os.close(fd)
                    temporary = Path(name_tmp)
                    try:
                        shutil.copy2(source, temporary)
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
        result = {'worker_count': count, 'expected_unique_requests': len(expected_all),
                  'saved_unique_requests': len(sources),
                  'source_receipts': {key: {'sha256': value[1], 'worker': value[2]} for key, value in sources.items()}}
        b.save(destination/'worker-merge.json', result)
        return result
