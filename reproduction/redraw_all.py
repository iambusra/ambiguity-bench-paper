#!/usr/bin/env python3
"""Redraw all six paper figures from the bundled derived numeric inputs.

No audio, model weights, inference requests, or dataset download is needed.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
import subprocess
import sys


def main() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ambiguity-paper-mpl"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "ambiguity-paper-cache"))
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=here.parent / "build/figures")
    args = parser.parse_args()
    out = args.out.resolve()
    commands = [
        [sys.executable, str(here / "rebuild_intro_figures.py"), "--out", str(out)],
        [sys.executable, str(here / "rebuild_workflow_figure.py"), "--out", str(out)],
        [sys.executable, str(here / "rebuild_results_figures.py"), "--out", str(out / "perceived-contrast-v1")],
    ]
    for command in commands:
        subprocess.run(command, check=True)
    expected = [
        "statement-question.pdf", "violence.pdf", "system_workflow.pdf",
        "perceived-contrast-v1/contrast_perception.pdf",
        "perceived-contrast-v1/input_conds.pdf",
        "perceived-contrast-v1/transcript_delta.pdf",
    ]
    for name in expected:
        path = out / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing rendered figure: {name}")
    print(f"Rendered and checked all six figures in {out}")


if __name__ == "__main__":
    main()
