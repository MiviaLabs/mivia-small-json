#!/usr/bin/env python3
"""chat-ood arm: retrain the SHIPPED 11-class router with the expanded text aux (v4-chat).

Registered arm: docs/specs/chat-ood/spec.md. Starts from the shipped
mm12-text-s42 checkpoint (11 classes UNCHANGED) and retrains on the SAME
corpus with the expanded text aux corpus (ood-aux-train-v4-chat, eval-
disjointness-gated). Pre-registered bars live in the spec.

Recipe = the shipped mm12-text-s42 recipe exactly (mMiniLM-L12, 3
epochs, batch 32, lr 3e-5, 10% warmup, clip 1.0, max_len 512, bf16,
seed 42). Exports fp32 + int8 ONNX + tokenizer + classes + meta to a
gitignored staging dir with the int8/fp32 agreement gate. GPU only
(flock /tmp/mivia_gpu.lock). Candidate bytes never touch models/.

Round 1 config, frozen (audit A3): the recipe is shared in
scripts/retrain_router_round.py. This round ran BEFORE the audit-stamp
gate existed: no stamp requirement, EXTRA (tickets v9) unpinned, default
ORT sessions, no unknown-label pre-check — exactly the committed run.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from retrain_router_round import RoundConfig, run  # noqa: E402

CFG = RoundConfig(
    round_no=1,
    stem="mm12-chatood-s42",
    out_dir=ROOT / "data/incoming/models/mm12-chatood-s42",
    aux_path=ROOT / "data/real/ood-aux/ood-aux-train-v4-chat.jsonl",
    aux_sha="fe13d94ef08c096259c8f8a7dd758cbb005f7950929ab5a28830a9557bd1c70f",
    aux_rows=5436,
    extra_path=ROOT / "data/real/multilang-tickets/multilang-tickets-v9.jsonl",
    extra_sha=None,   # round 1 did NOT pin the extra corpus
    extra_rows=None,
    phase="chat-ood arm (docs/specs/chat-ood)",
)

if __name__ == "__main__":
    raise SystemExit(run(CFG))
