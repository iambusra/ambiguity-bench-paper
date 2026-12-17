#!/usr/bin/env python3
"""Check the source snapshot for accidental private inputs or credentials.

This local check makes no network calls and never opens recording files.
It supplements the explicit source allowlists; it is not a consent audit.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', 'node_modules', '__pycache__', '.venv', 'venv', '.pytest_cache'}
FORBIDDEN_SUFFIXES = {
    '.wav', '.mp3', '.m4a', '.flac', '.ogg', '.webm', '.mp4', '.parquet',
    '.arrow', '.xlsx', '.xls', '.sqlite', '.sqlite3', '.dump', '.zip', '.pem', '.key',
}
FORBIDDEN_DIRS = {'release-metadata', 'recordings', 'uploads', 'backups', 'corpora'}
TOKEN_PATTERNS = [
    re.compile(r'\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{30,}\b'),
    re.compile(r'\bhf_[A-Za-z0-9]{28,}\b'),
    re.compile(r'\bAKIA[A-Z0-9]{16}\b'),
    re.compile(r'\bsk-(?:proj-)?[A-Za-z0-9_-]{30,}\b'),
]


def inspect(root: Path) -> tuple[list[str], int]:
    problems: list[str] = []
    checked = 0
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(part in IGNORED for part in relative.parts):
            continue
        if path.is_symlink():
            problems.append(f'{relative}: symbolic link requires review')
            continue
        if not path.is_file():
            continue
        checked += 1
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f'{relative}: external input or private file type')
        if any(part in FORBIDDEN_DIRS for part in relative.parts):
            problems.append(f'{relative}: external dataset directory')
        if path.name.startswith('.env') and path.name != '.env.example':
            problems.append(f'{relative}: live environment file')
        if path.name == '.DS_Store':
            problems.append(f'{relative}: operating-system metadata')
        if path.stat().st_size > 8_000_000:
            problems.append(f'{relative}: unexpectedly large source artifact')
        try:
            content = path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        if any(pattern.search(content) for pattern in TOKEN_PATTERNS):
            problems.append(f'{relative}: credential-shaped literal (value omitted)')
        if relative.as_posix() != 'scripts/check_release.py' and (
            '/Users/' in content or '/home/agent/' in content
        ):
            problems.append(f'{relative}: absolute private source path')
    return problems, checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    problems, checked = inspect(args.root.resolve())
    report = {'files_checked': checked, 'problems': problems, 'passed': not problems}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f'Checked {checked} files; {len(problems)} release-boundary problems.')
        for problem in problems:
            print(problem)
    return int(bool(problems))


if __name__ == '__main__':
    raise SystemExit(main())
