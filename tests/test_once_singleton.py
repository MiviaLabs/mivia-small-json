"""Audit A3: the shared _Once one-shot gate for process-singleton loaders.

One shared protocol test (8 threads hammer one _Once; the factory runs
exactly once) plus the reset contract the guard/select/span-fill suites
depend on: an external ``_LOADED = False`` reset forces a rebuild, and a
``(None, True)`` injection is served as-is without touching the builder.
Deterministic, CPU-only, no timing asserts.
"""

from __future__ import annotations

import threading

from mivia_small_json import span_fill
from mivia_small_json import tool_match


def test_once_runs_factory_exactly_once_under_threads():
    once = tool_match._Once(threading.Lock())
    state = {"loaded": False, "calls": 0}
    barrier = threading.Barrier(8)

    def build():
        state["calls"] += 1
        state["loaded"] = True

    def worker():
        barrier.wait()
        once.run(lambda: state["loaded"], build)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["calls"] == 1
    assert state["loaded"] is True


def test_once_honours_external_reset():
    once = tool_match._Once(threading.Lock())
    state = {"loaded": False, "calls": 0}

    def build():
        state["calls"] += 1
        state["loaded"] = True

    assert once.run(lambda: state["loaded"], build) is True
    assert once.run(lambda: state["loaded"], build) is False
    state["loaded"] = False  # the test-reset pattern
    assert once.run(lambda: state["loaded"], build) is True
    assert state["calls"] == 2


def test_spanfill_loader_serves_injected_state_and_rebuilds(monkeypatch):
    saved = (span_fill._SPANFILL_CLF, span_fill._SPANFILL_LOADED)
    try:
        # (None, True): negative-cached, builder must not run.
        def _boom():
            raise AssertionError("builder ran on a cached negative")

        monkeypatch.setattr(span_fill, "_load_encoder_extractor", _boom)
        span_fill._SPANFILL_CLF, span_fill._SPANFILL_LOADED = None, True
        assert span_fill.load_spanfill_extractor() is None

        # Reset to unloaded: the builder runs once and the flag lands last.
        sentinel = object()
        monkeypatch.setattr(
            span_fill, "_load_encoder_extractor", lambda: sentinel)
        span_fill._SPANFILL_CLF, span_fill._SPANFILL_LOADED = None, False
        assert span_fill.load_spanfill_extractor() is sentinel
        assert span_fill._SPANFILL_LOADED is True
        assert span_fill.load_spanfill_extractor() is sentinel
    finally:
        span_fill._SPANFILL_CLF, span_fill._SPANFILL_LOADED = saved
