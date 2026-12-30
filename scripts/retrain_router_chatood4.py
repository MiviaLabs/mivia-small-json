#!/usr/bin/env python3
"""chat-ood ROUND 4: greeting-led register completion (docs/specs/chat-ood, ROUND 4).

Same base checkpoint (mm12-text-s42), same recipe/seed, AUX v5 UNCHANGED
(sha-pinned — the chat floors live there); the ONLY delta vs the promoted round-3
chatood3 run is the EXTRA corpus upgrade v10 -> v11: +500 greeting-led
informal tickets (de 150 / fr 150 / pl 200, half greeting-led), blind
double-adjudicated, agreement 1.0. Pre-registered bars: RECOVERY
(tickets-non-en >= 0.98, tickets-de >= 0.99, min_retention >= 0.98) +
HOLD (every round-3 bar, chatood3 promoted). One-shot: run once, record the
verdict either way. GPU only (flock /tmp/mivia_gpu.lock). Candidate
bytes never touch models/.

Round 4 config, frozen (audit A3): the recipe is shared in
scripts/retrain_router_round.py. Identical gates to round 3; only the
EXTRA corpus (v10 -> v11), stem, phase and declared rows differ.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from retrain_router_round import RoundConfig, run  # noqa: E402

CFG = RoundConfig(
    round_no=4,
    stem="mm12-chatood4-s42",
    out_dir=ROOT / "data/incoming/models/mm12-chatood4-s42",
    aux_path=ROOT / "data/real/ood-aux/ood-aux-train-v5-chat.jsonl",
    aux_sha="5b9968c053cede26a60451580c7a16a549509276e04f09bc16b899e7a66cebed",
    aux_rows=17173,
    extra_path=ROOT / "data/real/multilang-tickets/multilang-tickets-v11.jsonl",
    extra_sha="3f39693efdd67f90d9eb17683b881835127702b66a38a6d70166103c9310e30c",
    extra_rows=5666,
    phase="chat-ood round 4 (greeting-led register completion, audit-gated)",
    require_stamp_in_mix=True,
    check_unknown_labels=True,
    lean_ort_sessions=True,
)

if __name__ == "__main__":
    raise SystemExit(run(CFG))
