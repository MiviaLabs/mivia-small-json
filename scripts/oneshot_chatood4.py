#!/usr/bin/env python3
"""Score the round 4 chat-ood candidate against the current shipped router."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from oneshot_chatood import run  # noqa: E402


def main() -> int:
    return run(ROOT, 4)


if __name__ == "__main__":
    raise SystemExit(main())
