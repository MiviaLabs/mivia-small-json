#!/usr/bin/env python3
"""Run the full pytest suite in serial, bounded file groups.

Each group gets a fresh interpreter so native model runtimes and allocator
arenas are released between groups. Every invocation still collects the full
suite, preserving the committed node-id inventory check.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "tests" / "test-inventory.txt"


def test_files() -> list[tuple[str, int]]:
    counts = Counter(
        line.split("::", 1)[0]
        for line in INVENTORY.read_text(encoding="utf-8").splitlines()
        if line
    )
    return sorted(counts.items())


def make_groups(files: list[tuple[str, int]], limit: int) -> list[list[str]]:
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for path, count in files:
        if current and size + count > limit:
            groups.append(current)
            current, size = [], 0
        current.append(path)
        size += count
    if current:
        groups.append(current)
    return groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", type=int, default=300,
                        help="approximate test count per process (default: 300)")
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER,
                        help="extra pytest options, after --")
    args = parser.parse_args(argv)
    if args.group_size < 1:
        parser.error("--group-size must be positive")
    if not INVENTORY.is_file():
        parser.error(f"missing test inventory: {INVENTORY}")

    all_files = [path for path, _ in test_files()]
    groups = make_groups(test_files(), args.group_size)
    extra = args.pytest_args
    if extra and extra[0] == "--":
        extra = extra[1:]

    for index, selected in enumerate(groups, 1):
        print(f"pytest group {index}/{len(groups)}: {len(selected)} files",
              flush=True)
        deselect = [f"--deselect={path}::" for path in all_files
                    if path not in selected]
        result = subprocess.run(
            [sys.executable, "-m", "pytest", *extra, *deselect],
            cwd=ROOT,
        )
        if result.returncode:
            print(f"pytest group {index} failed with exit {result.returncode}",
                  file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
