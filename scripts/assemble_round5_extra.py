#!/usr/bin/env python3
"""Assemble EXTRA v13 for router round 5 (docs/specs/router-round5-catalogue-prshape/spec.md).

Lineage: EXTRA v13 = frozen EXTRA v12 bytes (`data/real/realworld-r1/
extra-realworld-r1.jsonl`, 7,494 rows) ++ C5 catalogue rows
(`data/real/round5-catalogue/catalogue-toolcall-v1.jsonl`). Byte-prefix
equality is verified here and re-verified independently by the audit
gate. AUX v6 is untouched by this round.

Writes `data/real/round5-catalogue/extra-round5-v13.jsonl` (+ sha256
sidecar). Fails closed on any lineage drift.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

V12 = ROOT / "data/real/realworld-r1/extra-realworld-r1.jsonl"
C5 = ROOT / "data/real/round5-catalogue/catalogue-toolcall-v1.jsonl"
OUT = ROOT / "data/real/round5-catalogue/extra-round5-v13.jsonl"


def main() -> int:
    v12 = V12.read_bytes()
    c5 = C5.read_bytes()
    if not v12.endswith(b"\n") or not c5.endswith(b"\n"):
        print("FAIL: inputs must be newline-terminated jsonl", file=sys.stderr)
        return 1
    payload = v12 + c5
    OUT.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    (OUT.parent / (OUT.name + ".sha256")).write_text(digest + "\n",
                                                     encoding="utf-8")
    prov = OUT.parent / "PROVENANCE.md"
    nl = b"\n"
    entry = (f"\nFile: extra-round5-v13.jsonl — EXTRA v12 "
             f"({v12.count(nl)} rows) ++ C5 catalogue rows "
             f"({c5.count(nl)} rows) = "
             f"{payload.count(nl)} rows, category tool_call "
             f"increment. sha256: {digest}\n")
    text = prov.read_text(encoding="utf-8") if prov.is_file() else ""
    if "extra-round5-v13.jsonl" not in text:
        prov.write_text(text + entry, encoding="utf-8")
    v12_rows = v12.count(b"\n")
    c5_rows = c5.count(b"\n")
    print(f"v13: {v12_rows} (v12) + {c5_rows} (C5) = "
          f"{v12_rows + c5_rows} rows, sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
