#!/usr/bin/env python3
"""zero-shot-select r3: fit the abstention calibration on the NEAR-DOMAIN
supply and decide the REGISTERED SHIP PATH (docs/specs/
zero-shot-select-r3/spec.md, switch registered BEFORE the GPU).

Path N (primary): the r2 registered decision path — dedicated no-match head
null score p = head(text, "{key}: {null-phrasing}"); p >= tau -> ABSTAIN;
else rank argmax over real candidates. Registered tau rule: ONE pooled tau
on train-split supply — smallest grid tau with pooled in-domain-fire <= 5%
AND pooled near-oos-fire >= 30%. NO feasible tau is the switch condition
(never a silent percentile fallback).

Path M (registered fallback): the decision-layer margin abstain — with
s(1) >= s(2) the two highest raw scores of the RANK head over the REAL
candidates, ABSTAIN iff s(1) - s(2) < tau_margin[k]. Per band
k in {4, 8, 16, 32, 77, 151}: tau_margin = smallest grid tau with
in-domain-low-margin <= 5% AND near-oos-low-margin >= 40%; no feasible tau
-> the in-domain 5th percentile (precision priority, flagged).

Fit supply (train-split ONLY; eval windows and data/heldout never read):
- in-domain rows: r1 listwise DEV-split positive rows (text, gold intent,
  dataset) — the untrained 10%;
- oos rows: r3 near-oos DEV-split texts (the untrained ~10% of the
  synthesized near-domain supply — the eval's register). The far
  telco/insurance supply's fire rate is RECORDED as disclosure, never fit.

Writes data/real/zero-shot-select-r3/abstain-calibration.json (+ sha256
sidecar) binding the chosen artifacts' sha256 and the burned alternative's
numbers.

r3 entry, frozen constants (audit A3): the recipe is shared in
scripts/calibrate_zsr_abstain_round.py; r4 differs in paths/arm only.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from calibrate_zsr_abstain_round import ZsrAbstainConfig, run  # noqa: E402

CFG = ZsrAbstainConfig(
    arm="zero-shot-select-r3",
    rank_path=ROOT / "models/select-rank-zsr3-int8.onnx",
    rank_tok_path=ROOT / "models/select-rank-zsr3-tokenizer.json",
    head_path=ROOT / "models/select-nomatch-zsr3-int8.onnx",
    head_tok_path=ROOT / "models/select-nomatch-zsr3-tokenizer.json",
    out_path=ROOT / "data/real/zero-shot-select-r3/abstain-calibration.json",
)

if __name__ == "__main__":
    raise SystemExit(run(CFG))
