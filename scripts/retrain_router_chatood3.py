#!/usr/bin/env python3
"""chat-ood ROUND 3: ticket-retention recovery (docs/specs/chat-ood, ROUND 3).

Same base checkpoint (mm12-text-s42), same recipe/seed, AUX v5 UNCHANGED
(sha-pinned — the chat floors live there); the ONLY delta vs the promoted
chatood2 run is the EXTRA corpus upgrade v9 -> v10: real de tickets from
the non-eval CSV window + teacher-authored INFORMAL tickets (de/fr/es/pt,
blind double-adjudicated, agreement 1.0). Pre-registered bars: RECOVERY
(tickets-non-en >= 0.98, tickets-de >= 0.99, min_retention >= 0.98) +
HOLD (every promoted chatood2 floor). One-shot: run once, record the
verdict either way. GPU only (flock /tmp/mivia_gpu.lock). Candidate
bytes never touch models/.

Round 3 config, frozen (audit A3): the recipe is shared in
scripts/retrain_router_round.py. Deltas vs round 2: EXTRA v10 sha-pinned,
stamp + stamped-extra-sha coverage checked inside the mix build, lean ORT
sessions in the agreement gate, unknown-label pre-check.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from retrain_router_round import RoundConfig, run  # noqa: E402

CFG = RoundConfig(
    round_no=3,
    stem="mm12-chatood3-s42",
    out_dir=ROOT / "data/incoming/models/mm12-chatood3-s42",
    aux_path=ROOT / "data/real/ood-aux/ood-aux-train-v5-chat.jsonl",
    aux_sha="5b9968c053cede26a60451580c7a16a549509276e04f09bc16b899e7a66cebed",
    aux_rows=17173,
    extra_path=ROOT / "data/real/multilang-tickets/multilang-tickets-v10.jsonl",
    extra_sha="222f261beaf332192df425714657b1c582cd6e5285d6fa747a3faca005875f5c",
    extra_rows=5166,
    phase="chat-ood round 3 (ticket-retention recovery, audit-gated)",
    require_stamp_in_mix=True,
    check_unknown_labels=True,
    lean_ort_sessions=True,
)

if __name__ == "__main__":
    raise SystemExit(run(CFG))
