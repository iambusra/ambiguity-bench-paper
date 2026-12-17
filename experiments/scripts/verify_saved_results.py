#!/usr/bin/env python3
"""Reproduce the frozen core summary using saved responses only."""
import argparse
import os
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import socket
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, help='External references; or AMBIGUITY_DATA_ROOT')
    parser.add_argument('--archive-root', type=Path, required=True, help='Original response workspace with work/ and provenance/source-files.json')
    args=parser.parse_args()
    data=args.data_root or (Path(os.environ['AMBIGUITY_DATA_ROOT']) if os.environ.get('AMBIGUITY_DATA_ROOT') else None)
    if data is None:
        parser.error('Supply --data-root or AMBIGUITY_DATA_ROOT; corpus references are external.')
    archive=args.archive_root.expanduser().resolve()
    inventory=archive/'provenance/source-files.json'
    if not inventory.is_file():
        parser.error('Missing external original source inventory: '+str(inventory))
    source = load(inventory)
    verified = 0
    for row in source["files"]:
        if row["path"].startswith(("work/core-results-complete/", "work/cluster-pilot-results/")):
            path = archive / row["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise RuntimeError(f"Saved artifact changed: {row['path']}")
            verified += 1

    base = data / "legacy"
    core = load(base / "core.json")
    gold = load(base / "gold.json")
    if len(core) != 168 or set(core) != {r["id"] for r in gold if r["split"] == "primary"}:
        raise RuntimeError("Frozen core membership mismatch")

    spec = importlib.util.spec_from_file_location("saved_experiment", ROOT / "outputs/core-update/experiment.py")
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)

    with tempfile.TemporaryDirectory() as temp:
        isolated = Path(temp)
        shutil.copytree(base, isolated / "data")
        shutil.copy2(base / "core.json", isolated / "data/core.json")
        shutil.copytree(archive / "work/core-results-complete", isolated / "results")
        with patch.object(experiment, "ROOT", isolated), patch.object(
            socket, "create_connection", side_effect=RuntimeError("Offline verification forbids network access")
        ), patch.object(
            socket.socket, "connect", side_effect=RuntimeError("Offline verification forbids network access")
        ), contextlib.redirect_stdout(io.StringIO()):
            experiment.score(SimpleNamespace(scope="core"))
        actual = load(isolated / "results/summary-v2-core.json")

    expected = load(archive / "work/core-results-complete/summary-v2-core.json")
    if actual != expected:
        mismatches = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
        raise RuntimeError(f"Recomputed summary differs: {mismatches}")
    print(f"Verified {verified} saved result/fixture files against their source hashes.")
    print("Core summary matches exactly: 168 recordings, 84 pairs, four models.")
    print("No network requests or model inference performed.")


if __name__ == "__main__":
    main()
