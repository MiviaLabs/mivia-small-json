#!/usr/bin/env python3
# Copyright 2026 MiviaLabs LLC
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for scripts/ (audit 2026-12-22 A13 consolidation).

One copy of the helpers that were hand-copied across scripts/. Import
from a sibling script (the scripts dir must be on sys.path; running a
script directly already provides that, loaders via spec_from_file_location
need the explicit insert):

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _common import read_jsonl, norm_strong

``active_router_sha`` additionally needs the package import path set
(``sys.path.insert(0, str(ROOT / "src"))``); every bench script already
does that. Its package imports are lazy so the pure-text helpers work
without the package on the path.

Do NOT move data-output shaping here: builders' output sha256 is pinned
by tests, so only byte-identical semantics may be deduplicated.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_PUNCT = re.compile(r"[\W_]+", re.UNICODE)


def read_jsonl(path: Path | str) -> list[dict]:
    """The dominant scripts/ JSONL reader, exactly as hand-copied:

    strict UTF-8, ``str.splitlines()`` (also splits U+2028/U+2029),
    blank lines skipped, one JSON object per remaining line.
    """
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def norm_strong(text: str) -> str:
    """Strong normalization (the dedupe/dedupe-gate standard):

    NFKC -> casefold -> ``[\\W_]+`` runs collapse to single spaces ->
    strip. Byte-equivalent to the ``_PUNCT.sub(" ", ...).split()`` and
    ``_PUNCT.split(...).strip()`` spellings found across scripts/.
    """
    t = unicodedata.normalize("NFKC", text or "").casefold()
    return " ".join(_PUNCT.sub(" ", t).split())


def active_router_sha(router) -> str:
    """Name + sha256 of the artifact ``load_active_router()`` returned.

    Rule 10 (instruments name the bytes they scored): report headers
    print this next to the measured numbers. Reads the verified sidecar
    instead of re-hashing (the loader already refused a mismatch), so no
    118 MB second pass. ``router=None`` (rules-only fallback) is named,
    never silently attributed to an artifact.
    """
    if router is None:
        return "rules-only routing (no router artifact loaded)"
    from mivia_small_json import encoder, integrity
    from mivia_small_json.model import MODEL_PATH

    if isinstance(router, encoder.EncoderRouter):
        path = encoder.DEFAULT_MODEL  # <name>.sha256 sidecar convention
        sidecar = path.parent / (path.name + ".sha256")
    else:
        path = MODEL_PATH  # skops: <stem>.sha256 sidecar convention
        sidecar = path.parent / (path.stem + ".sha256")
    expected, problem = integrity.expected_digest(sidecar)
    if problem:
        return f"{path.name} (sha256 sidecar {problem}; NOT verified)"
    return f"{path.name} sha256 {expected}"
