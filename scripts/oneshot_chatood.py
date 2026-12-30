"""Shared chat-ood scoring for the registered rounds in docs/specs/chat-ood."""

import json
import sys
from pathlib import Path

from _common import read_jsonl
from mivia_small_json import bootstrap, encoder, integrity, pipeline
from realworld_bars_table import (
    ACCEPT,
    FRESH_POOLED_FLOOR,
    FRESH_SLICES,
    IMPROVEMENT_BARS,
    NO_TOOL_OK,
    PINNED_FLOORS,
)


def pct(rows, router, extra_ok=NO_TOOL_OK) -> tuple[float, int, int]:
    ok = sum(pipeline.classify(row["text"], router=router)[0].get("type") in extra_ok
             for row in rows)
    return 100 * ok / len(rows), ok, len(rows)


def run(root: Path, number: int) -> int:
    stem = f"mm12-chatood{number}-s42"
    folder = root / "data/incoming/models" / stem
    model = folder / f"{stem}-int8.onnx"
    classes = folder / f"{stem}-classes.json"
    if not integrity.verified(classes):
        print("candidate class map failed verification", file=sys.stderr)
        return 2
    calls = read_jsonl(root / "data/incoming/external/bfcl/calls.jsonl")
    if len(calls) != 183:
        print(f"expected 183 BFCL calls, got {len(calls)}", file=sys.stderr)
        return 2

    bootstrap.register_all_schemas()
    cand = encoder.load_encoder(model, tokenizer_path=folder / f"{stem}-tokenizer.json",
                                classes=tuple(json.loads(classes.read_text())))
    if cand is None:
        print("candidate failed to load", file=sys.stderr)
        return 2
    shipped = encoder.load_encoder()
    if shipped is None:
        print("shipped encoder failed to load", file=sys.stderr)
        return 2

    hashes = {"candidate_sha256": integrity.sha256_file(model),
              "shipped_sha256": integrity.sha256_file(encoder.DEFAULT_MODEL)}
    out: dict = {**hashes, "bars": {}, "detail": {}}

    # pinned slices: floors (both routers) + improvement bars (candidate)
    for name in sorted(set(IMPROVEMENT_BARS) | set(PINNED_FLOORS)):
        rows = read_jsonl(root / f"data/wild/realworld/{name}.jsonl")
        c_pct, _, n = pct(rows, cand, ACCEPT[name])
        s_pct, _, _ = pct(rows, shipped, ACCEPT[name])
        out["detail"][name] = {"cand": round(c_pct, 1), "shipped": round(s_pct, 1),
                               "n": n}
        if name in PINNED_FLOORS:
            out["bars"][f"floor:{name}"] = c_pct >= PINNED_FLOORS[name]
        if name in IMPROVEMENT_BARS:
            target = IMPROVEMENT_BARS[name]
            out["bars"][f"improve:{name}>={target}"] = c_pct >= target

    # fresh real-world slices: pooled >= 62.4
    tot_ok = tot = 0
    for name in FRESH_SLICES:
        rows = read_jsonl(root / f"data/wild/realworld-v2/{name}.jsonl")
        p_pct, ok, n = pct(rows, cand)
        s_pct, _, _ = pct(rows, shipped)
        out["detail"][f"fresh:{name}"] = {"cand": round(p_pct, 1),
                                          "shipped": round(s_pct, 1), "n": n}
        tot_ok += ok
        tot += n
    pooled = 100 * tot_ok / tot
    out["detail"]["fresh:POOLED"] = round(pooled, 1)
    out["bars"][f"fresh_pooled>={FRESH_POOLED_FLOOR}"] = \
        pooled >= FRESH_POOLED_FLOOR

    # held-out argmax (candidate)
    held = read_jsonl(root / "data/heldout/test.jsonl")
    ok = sum(pipeline.classify(r["raw"], router=cand)[0].get("type") == r["schema"]
             for r in held)
    out["detail"]["heldout_cand"] = round(100 * ok / len(held), 2)
    out["bars"]["heldout>=99.5"] = out["detail"]["heldout_cand"] >= 99.5

    score, tc, n = pct(calls, cand, {"tool_call"})
    out["detail"]["bfcl_tool_call"] = f"{tc}/{n}"
    out["bars"]["bfcl>=82.0"] = score >= 82.0

    out["all_bars"] = all(out["bars"].values())
    out["failed"] = [k for k, v in out["bars"].items() if not v]
    report = root / f"reports/chatood{number}-oneshot.json"
    report.write_text(json.dumps(out, indent=1))
    print(json.dumps({**hashes, "bars": out["bars"], "failed": out["failed"],
                      "all": out["all_bars"], "detail": out["detail"]}, indent=1))
    return 0
