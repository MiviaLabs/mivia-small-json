# Copyright 2026 MiviaLabs LLC
# SPDX-License-Identifier: Apache-2.0
"""Shared sha256 sidecar verification for model artifacts.

Every artifact loader (encoder, tool_match, pipeline, extract_learned)
verifies its artifact against a sha256 sidecar before loading. One helper
here so the streaming read and the hex validation cannot drift apart.
Sidecar conventions in use: ``<name>.sha256`` next to the artifact
(encoder, tool_match, extract_learned) and ``<stem>.sha256`` (the skops
router, as written by model.main()).
"""
from __future__ import annotations

import hashlib
import hmac
import sys
from pathlib import Path

_CHUNK = 65536  # streamed; artifacts run to ~144 MB under the 2 GB cap
_HEX = frozenset("0123456789abcdef")


def sha256_file(path: Path) -> str:
    """Streaming sha256 hexdigest (never holds a whole artifact in memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def expected_digest(sidecar: Path) -> tuple[str | None, str]:
    """(expected hex digest, problem) read from a sha256 sidecar.

    ``problem`` is "" when a valid 64-hex digest was read, ``"missing"``
    when the sidecar file does not exist, ``"malformed"`` otherwise.
    """
    if not sidecar.is_file():
        return None, "missing"
    parts = sidecar.read_text(encoding="utf-8").split()
    if not parts:
        # An empty sidecar is malformed, not an IndexError (review §11).
        return None, "malformed"
    expected = parts[0].lower()
    if len(expected) != 64 or not set(expected) <= _HEX:
        return None, "malformed"
    return expected, ""


def digests_match(actual: str, expected: str) -> bool:
    """Constant-time digest comparison."""
    return hmac.compare_digest(actual, expected)


def load_skops_verified(
    path: Path | str,
    sidecar: Path | str | None = None,
    name: str = "",
    warn=None,
) -> object | None:
    """Shared exists/sidecar/digest/load gate for skops artifacts.

    ``path`` is the artifact; ``sidecar`` is the sha256 sidecar the
    caller's own convention selects (``<name>.sha256``,
    ``<stem>.sha256``, or a caller-resolved name-then-stem fallback).
    The default is the ``<name>.sha256`` convention. ``name`` labels
    the artifact in the default warnings.

    Each refusal is reported to ``warn`` as ``(kind, *info)`` so the
    caller keeps its own wording byte-for-byte:

    - ``("missing", path)`` — the artifact file is absent.
    - ``("sidecar_missing", sidecar)`` — the sidecar file is absent.
    - ``("sidecar_problem", sidecar, problem)`` — ``expected_digest``
      refused the sidecar (``"missing"`` on a vanish between the
      existence check and the read, ``"malformed"`` otherwise).
    - ``("mismatch", path, sidecar, expected, digest)`` — hex digests differ.
    - ``("load_failed", exc)`` — hashing or the skops load raised.

    Returns the loaded object, or None on any refusal (never raises).
    A caller that stays silent on a kind (absent artifact simply
    disables an optional path) does so in its own callback.
    """
    path = Path(path)
    if sidecar is None:
        sidecar = path.parent / (path.name + ".sha256")
    else:
        sidecar = Path(sidecar)
    if warn is None:

        def warn(kind, *info):  # noqa: F811 (default warner)
            label = name or str(info[0])
            if kind == "missing":
                msg = f"{label} artifact missing: {info[0]}; refusing unverified load"
            elif kind == "sidecar_missing":
                msg = f"sha256 sidecar missing: {info[0]}; refusing unverified load"
            elif kind == "sidecar_problem":
                msg = f"sha256 sidecar problem: {info[0]} ({info[1]}); refusing unverified load"
            elif kind == "mismatch":
                _p, _s, expected, digest = info
                msg = (
                    f"sha256 mismatch for {_p.name} "
                    f"(sidecar {expected[:12]}..., actual {digest[:12]}...); "
                    "refusing unverified load"
                )
            elif kind == "load_failed":
                exc = info[0]
                msg = f"{label} load failed ({type(exc).__name__}: {exc})"
            else:
                msg = f"{label} refused ({kind})"
            print(f"[mivia-small-json] {msg}", file=sys.stderr)

    try:
        if not path.is_file():
            warn("missing", path)
            return None
        if not sidecar.is_file():
            warn("sidecar_missing", sidecar)
            return None
        expected, problem = expected_digest(sidecar)
        if problem:
            warn("sidecar_problem", sidecar, problem)
            return None
        digest = sha256_file(path)
        if not digests_match(digest, expected):
            warn("mismatch", path, sidecar, expected, digest)
            return None
        import skops.io as sio

        return sio.load(path, trusted=sio.get_untrusted_types(file=path))
    except Exception as exc:  # corrupt artifact, unreadable file, skops error
        warn("load_failed", exc)
        return None


def verified(path: Path, sidecar: Path | None = None) -> bool:
    """True when ``path`` exists and matches its sha256 sidecar.

    Default sidecar convention: ``<name>.sha256`` next to the artifact.
    """
    if not path.is_file():
        return False
    if sidecar is None:
        sidecar = path.parent / (path.name + ".sha256")
    expected, problem = expected_digest(sidecar)
    if problem:
        return False
    return digests_match(sha256_file(path), expected)
