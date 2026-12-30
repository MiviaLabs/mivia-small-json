#!/usr/bin/env python3
"""Build the router round-5 catalogue increment
(docs/specs/router-round5-catalogue-prshape/spec.md).

Fetches the BFCL_v4 train splits (raw dumps committed under
data/incoming/bfcl-train/), renders full-catalogue texts with the guard
corpus builder's own `_serialize` (the exact runtime catalogue shape),
drops every eval request at the REQUEST level via the builder's own
`_eval_requests()` (the 183 calls + 884 live_irrelevance), dedupes by
normalized text, and writes the admitted `{text, category}` rows
(category `tool_call`) plus sha256 sidecar and PROVENANCE entry.

Declares min 1,200 / max 2,500 admitted rows: a shortfall FAILS the
build (volume is verified, never assumed — protocol rule 4).

Also runs the protocol rule-6 weakness probe: routes the admitted rows
through the SHIPPED router and reports the split (easy mass vs signal).
The probe is a report line, not a gate — the eval's own 22 misses are
the texture proof.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_tool_match_corpus as B  # noqa: E402

RAW_DIR = ROOT / "data" / "incoming" / "bfcl-train"
OUT_DIR = ROOT / "data" / "real" / "round5-catalogue"
OUT_ROWS = OUT_DIR / "catalogue-toolcall-v1.jsonl"
MIN_ROWS = 1200
MAX_ROWS = 2500


def norm(text: str) -> str:
    # Same shape as the audit gate's norm (audit_training_mix.norm):
    # NFKC + casefold, non-word runs collapsed to one space. The builder
    # must compare under the same normalization the gate re-verifies with
    # — a weaker local norm let a double-space eval variant
    # ("searcvh web  tool" vs "searcvh web tool") through on 2026-12-30.
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.compile(r"[\W_]+", re.UNICODE).sub(" ", text).split())


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Raw dumps, committed (protocol: raw upstream dumps live in incoming).
    questions: list[dict] = []
    for split in B.SPLITS:
        cached = RAW_DIR / f"BFCL_v4_{split}.json"
        rows = B._fetch(f"{B.BASE}/BFCL_v4_{split}.json", cached)
        print(f"{split}: {len(rows)} raw rows")
        questions += rows
    (RAW_DIR / "PROVENANCE.md").write_text(
        "# bfcl-train raw dumps\n\n"
        "Source: ShishirPatil/gorilla BFCL_v4 train splits "
        f"({', '.join(B.SPLITS)}), fetched via "
        "scripts/build_tool_match_corpus.py `_fetch` (same BASE URL).\n"
        "License: CC BY 4.0 (the guard corpus records the same note).\n"
        f"Rules: committed raw, {len(questions)} rows total across splits.\n",
        encoding="utf-8",
    )

    blocked = B._eval_requests()
    print(f"eval-blocked requests (builder): {len(blocked)}")

    # 2026-12-30 (gate finding, same day): the builder's exclusion covers
    # calls-183 + live_irrelevance-884, but the gate scans wider frozen
    # surfaces (guard-eval-v2 requests, irrelevance_eval texts, wild,
    # heldout, ood). 8 admitted rows overlapped those; eval wins, so the
    # builder replicates the wider window here (direct parse, no audit
    # import — the gate re-verifies with its own code).
    extra_blocked: set[str] = set()
    v2_path = (ROOT / "data/incoming/external/bfcl/guard-eval-v2.jsonl")
    for line in v2_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("request"):
                extra_blocked.add(norm(r["request"]))
    irr_path = (ROOT / "data/incoming/external/bfcl/irrelevance_eval.jsonl")
    for line in irr_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("text"):
                extra_blocked.add(norm(r["text"]))

    # Cross-source weight (protocol 2c): rows already in the shipped base
    # mix are hidden weight, not new signal — the base wins keep-first.
    # The gate found 465; drop them here and report.
    from mivia_small_json.model import training_mix
    bx, _by = training_mix(seed=42)
    base_norms = {norm(t) for t in bx}
    print(f"base mix rows: {len(bx)}")

    seen: set[str] = set()
    admitted: list[dict] = []
    skipped_eval = skipped_empty = skipped_dup = 0
    skipped_wider_eval = skipped_base = 0
    for rec in questions:
        try:
            text = B._serialize(rec)
        except (KeyError, TypeError, IndexError):
            skipped_empty += 1
            continue
        request = rec["question"][0][0]["content"]
        if B._clean(request) in blocked:
            skipped_eval += 1
            continue
        key = norm(text)
        if key in seen:
            skipped_dup += 1
            continue
        if key in extra_blocked or norm(request) in extra_blocked:
            skipped_wider_eval += 1
            continue
        if key in base_norms:
            skipped_base += 1
            continue
        seen.add(key)
        admitted.append({"text": text, "category": "tool_call",
                         "lang": "en", "source": "bfcl-catalogue-v1"})

    # Deterministic cap: sort by digest, keep the head.
    admitted.sort(key=lambda r: hashlib.sha256(
        r["text"].encode()).hexdigest())
    if len(admitted) > MAX_ROWS:
        admitted = admitted[:MAX_ROWS]
    if len(admitted) < MIN_ROWS:
        print(f"FAIL: {len(admitted)} admitted rows < declared min "
              f"{MIN_ROWS}; the build fails, it does not ship shrunken "
              f"output (skipped: eval {skipped_eval}, empty "
              f"{skipped_empty}, dup {skipped_dup})",
              file=sys.stderr)
        return 1
    print(f"admitted {len(admitted)} (skipped: eval {skipped_eval}, "
          f"wider-eval {skipped_wider_eval}, base-dup {skipped_base}, "
          f"empty {skipped_empty}, dup {skipped_dup})")

    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                      + "\n" for r in admitted)
    OUT_ROWS.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode()).hexdigest()
    (OUT_ROWS.parent / (OUT_ROWS.name + ".sha256")).write_text(
        digest + "\n", encoding="utf-8")
    (OUT_DIR / "PROVENANCE.md").write_text(
        "# round5-catalogue\n\n"
        "<!-- section:round5 -->\n"
        "Source: BFCL_v4 train splits (see data/incoming/bfcl-train/ "
        "PROVENANCE.md), rendered with the guard corpus builder's "
        "`_serialize` (full function-JSON catalogue + request).\n"
        "License: CC BY 4.0 (upstream note, see incoming provenance).\n"
        "Rules: request-level eval exclusion via the builder's own "
        "`_eval_requests()` (183 calls + 884 live_irrelevance) PLUS the "
        "wider frozen surfaces (guard-eval-v2 requests, irrelevance_eval "
        "texts — gate finding 2026-12-30), base-mix keep-first dedupe, "
        "NFKC+casefold+alnum dedupe, deterministic digest-sorted cap.\n"
        f"File: catalogue-toolcall-v1.jsonl — {len(admitted)} admitted "
        "rows, category tool_call.\n"
        f"sha256: {digest}\n"
        "<!-- endsection:round5 -->\n",
        encoding="utf-8",
    )

    # Protocol rule 6: weakness probe on the admitted rows (report only).
    from mivia_small_json.pipeline import classify, load_active_router
    router = load_active_router()
    ok = 0
    for r in admitted:
        obj, _ = classify(r["text"], router)
        ok += (obj.get("type") == "tool_call")
    print(f"weakness probe (shipped router on admitted rows): "
          f"{ok}/{len(admitted)} already tool_call "
          f"({100 * ok / max(1, len(admitted)):.1f}% easy mass)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
