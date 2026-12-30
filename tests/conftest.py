"""Suite-wide registration of the documented example schema.

``pull_request`` is registered through the public registry API exactly
like any project would, so every test — including the held-out gates —
exercises the four-schema world the committed corpus was generated in.

Every test also runs under a registry snapshot: registrations made
inside one test (or by ``load_active_router`` booting the shipped
world) are rolled back afterwards, so no test can change another's
schema world through global state.
"""

import pytest

from mivia_small_json import registry, synth

synth.register_example_schemas()


@pytest.fixture(autouse=True)
def _hermetic_registry():
    with registry.temporary_schemas():
        yield


@pytest.fixture(scope="session")
def shipped_router():
    """The shipped ONNX encoder, loaded once per session.

    Wraps ``_helpers.shipped_encoder`` (audit B1): the collection-time
    skip probes and every test that just needs A router share one load
    instead of re-hashing ~135 MB and rebuilding an ``InferenceSession``
    per test. Skips when the artifact is absent (rules-only checkout).

    This returns the same object ``pipeline.load_active_router()`` returns
    whenever the ONNX artifact is present — WITHOUT its schema boot.
    Running ``bootstrap.register_all_schemas()`` here would register the
    shipped world at session scope and leak it into every later test's
    registry baseline (the autouse hermetic registry snapshots at test
    start, not at session start). Callers that relied on the boot —
    ``load_active_router`` performed it inside each test — call it
    themselves so the per-test rollback semantics stay as they were.
    """
    from _helpers import shipped_encoder

    router = shipped_encoder()
    if router is None:
        pytest.skip("shipped ONNX encoder absent (rules-only checkout)")
    return router


@pytest.fixture
def corpus_world():
    """Enter the committed corpus world for this test (see bootstrap)."""
    from mivia_small_json import bootstrap

    with bootstrap.corpus_world():
        yield


@pytest.fixture
def empty_registry():
    """An empty custom registry, restored to the suite's state after.

    ``_reset`` drops the suite's suite-wide schemas (``pull_request`` /
    ``agent_step``) so a test that registers a schema and asserts on the
    exact candidate set starts from the empty world; the context manager
    puts the suite's schemas back on exit.
    """
    with registry.temporary_schemas():
        registry._reset()
        yield
