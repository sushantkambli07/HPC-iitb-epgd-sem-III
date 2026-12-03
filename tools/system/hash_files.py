#!/usr/bin/env python3
"""SHA-256 of every file under a folder: one line "<sha256>  <relative/posix/path>" per file, sorted by path.

The output is the same on Windows and Linux, so two copies of a folder (for example data/raw on
Windows and in a Docker volume, or on two laptops) can be compared line by line. A summary
(files, bytes) goes to stderr, so it does not end up in a redirected list.

    python tools/system/hash_files.py data/raw > hashes.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

CHUNK = 1 << 20  # read 1 MB at a time: constant memory for large files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    root = args.folder
    if not root.is_dir():
        print(f"not a folder: {root}", file=sys.stderr)
        return 1
    files = sorted((p for p in root.rglob("*") if p.is_file()),
                   key=lambda p: p.relative_to(root).as_posix())
    total = 0
    for path in files:
        total += path.stat().st_size
        sys.stdout.write(f"{sha256(path)}  {path.relative_to(root).as_posix()}\n")
    print(f"{len(files):,} files, {total / 1e9:.2f} GB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
