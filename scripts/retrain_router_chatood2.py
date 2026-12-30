#!/usr/bin/env python3
"""chat-ood round 2: retrain the SHIPPED 11-class router with the expanded text aux (v5-chat).

Registered arm: docs/specs/chat-ood/spec.md. Starts from the shipped
mm12-text-s42 checkpoint (11 classes UNCHANGED) and retrains on the SAME
corpus with the expanded text aux corpus (ood-aux-train-v5-chat, eval-
disjointness-gated). Pre-registered bars live in the spec.

Recipe = the shipped mm12-text-s42 recipe exactly (mMiniLM-L12, 3
epochs, batch 32, lr 3e-5, 10% warmup, clip 1.0, max_len 512, bf16,
seed 42). Exports fp32 + int8 ONNX + tokenizer + classes + meta to a
gitignored staging dir with the int8/fp32 agreement gate. GPU only
(flock /tmp/mivia_gpu.lock). Candidate bytes never touch models/.

Round 2 config, frozen (audit A3): the recipe is shared in
scripts/retrain_router_round.py. Delta vs round 1: the owner-directive
audit-stamp refusal gate at the top of main (2026-10-10) and the aux
upgrade v4 -> v5 (sha-pinned; the recorded aux "rows": 5436 was the
round's declaration, kept verbatim). EXTRA (tickets v9) still unpinned.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from retrain_router_round import RoundConfig, run  # noqa: E402

CFG = RoundConfig(
    round_no=2,
    stem="mm12-chatood2-s42",
    out_dir=ROOT / "data/incoming/models/mm12-chatood2-s42",
    aux_path=ROOT / "data/real/ood-aux/ood-aux-train-v5-chat.jsonl",
    aux_sha="5b9968c053cede26a60451580c7a16a549509276e04f09bc16b899e7a66cebed",
    aux_rows=5436,  # as recorded by the committed round-2 run
    extra_path=ROOT / "data/real/multilang-tickets/multilang-tickets-v9.jsonl",
    extra_sha=None,   # round 2 did NOT pin the extra corpus
    extra_rows=None,
    phase="chat-ood round 2 (docs/specs/chat-ood, audit-gated)",
    require_stamp_top=True,
)

if __name__ == "__main__":
    raise SystemExit(run(CFG))
