"""Shared helpers for test modules.

Scripts are not a package, so tests load them with importlib from file.
``load_script`` is the single copy of that boilerplate; import it as
``from _helpers import load_script`` (pytest's rootless import mode puts
``tests/`` on ``sys.path`` while collecting).
"""

import importlib.util
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent

# Process-wide memo for the shipped ONNX encoder (audit B1):
# ``encoder.load_encoder`` hashes ~135 MB twice over and builds a new
# ``InferenceSession`` on EVERY call. The module-level skip probes and
# per-test loads used to repeat that dozens of times per suite run.
# ``None`` means "not probed yet"; the probed result (possibly None on a
# rules-only checkout) is cached in the second slot.
_SHIPPED_ENCODER_PROBED = False
_SHIPPED_ENCODER = None


def shipped_encoder():
    """The shipped ONNX encoder, loaded once per process (memoized).

    ``load_encoder`` itself is deliberately uncached in ``src/`` — its
    contract (sha verification, None on absence) is pinned by
    tests/test_encoder.py and tests/test_energy_meta.py, which keep
    reloading. Test modules that only need A router share this single
    load: collection-time skip probes and the session-scoped
    ``shipped_router`` fixture (tests/conftest.py) both call this, so a
    suite run builds at most one encoder session from the probe side.

    Returns None exactly like ``load_encoder`` when the artifact (or its
    sha sidecar) is absent — a rules-only checkout.
    """
    global _SHIPPED_ENCODER_PROBED, _SHIPPED_ENCODER
    if not _SHIPPED_ENCODER_PROBED:
        from mivia_small_json.encoder import load_encoder

        _SHIPPED_ENCODER = load_encoder()
        _SHIPPED_ENCODER_PROBED = True
    return _SHIPPED_ENCODER


def load_script(name, filename=None):
    """Load a ``scripts/`` script as a fresh module and return it.

    ``name`` is the module name handed to the import loader — use the
    script's stem so tracebacks and identity checks read naturally.
    ``filename`` overrides the file inside ``scripts/`` when the module
    name and file name differ (default: ``<name>.py``).
    """
    path = ROOT / "scripts" / (filename if filename is not None else f"{name}.py")
    # Scripts import their siblings by bare name (``from _common import``),
    # which resolves only with ``scripts/`` on ``sys.path``.
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
