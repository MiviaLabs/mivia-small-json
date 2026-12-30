# Copyright 2026 MiviaLabs LLC
# SPDX-License-Identifier: Apache-2.0
"""Refuse-path parity for the shared verified-load gate (audit A2).

``integrity.load_skops_verified`` now owns the exists/sidecar/digest/load
sequence; ``pipeline.load_router``, ``extract_learned._load_skops_verified``
and ``fewshot._load_verified`` keep only their sidecar convention
(stem / name-then-stem-fallback / name) and their warning wording.
Every refuse path must return None and never raise.
"""
import hashlib

from mivia_small_json import extract_learned, fewshot, integrity, pipeline

_GARBAGE = b"not-a-real-skops-artifact"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _silent(kind, *info):
    return None


def test_integrity_missing_artifact_returns_none(tmp_path):
    assert integrity.load_skops_verified(
        tmp_path / "absent.skops", warn=_silent) is None


def test_integrity_default_warner_never_raises(tmp_path, capsys):
    assert integrity.load_skops_verified(tmp_path / "absent.skops") is None
    assert "artifact missing" in capsys.readouterr().err


def test_pipeline_missing_artifact_warns_rules_only(tmp_path, capsys):
    assert pipeline.load_router(tmp_path / "router.skops") is None
    err = capsys.readouterr().err
    assert "model artifact missing" in err
    assert "rules-only routing" in err


def test_pipeline_stem_convention(tmp_path, capsys):
    # Only a <name>.sha256 sidecar exists: the stem convention still refuses
    # against the (absent) <stem>.sha256.
    artifact = tmp_path / "router.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "router.skops.sha256").write_text(_digest(_GARBAGE) + "\n")
    assert pipeline.load_router(artifact) is None
    err = capsys.readouterr().err
    assert "sha256 sidecar missing" in err
    assert "router.sha256" in err


def test_pipeline_malformed_sidecar(tmp_path, capsys):
    artifact = tmp_path / "router.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "router.sha256").write_text("not-hex\n")
    assert pipeline.load_router(artifact) is None
    assert "malformed sha256 sidecar" in capsys.readouterr().err


def test_pipeline_mismatch(tmp_path, capsys):
    artifact = tmp_path / "router.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "router.sha256").write_text("0" * 64 + "\n")
    assert pipeline.load_router(artifact) is None
    err = capsys.readouterr().err
    assert "sha256 mismatch" in err
    assert "rules-only routing" in err


def test_pipeline_corrupt_artifact_warns_and_returns_none(tmp_path, capsys):
    artifact = tmp_path / "router.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "router.sha256").write_text(_digest(_GARBAGE) + "\n")
    assert pipeline.load_router(artifact) is None
    assert "router load failed" in capsys.readouterr().err


def test_extract_missing_artifact_is_silent_none(tmp_path, capsys):
    assert extract_learned.load_level_extractor(
        tmp_path / "level_extractor.skops") is None
    assert capsys.readouterr().err == ""


def test_extract_name_sidecar_convention(tmp_path, capsys):
    # Only the <name>.sha256 sidecar exists and is malformed: the warning
    # must name it, proving the name-then-stem fallback resolved to it.
    artifact = tmp_path / "level_extractor.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "level_extractor.skops.sha256").write_text("not-hex\n")
    assert extract_learned.load_level_extractor(artifact) is None
    err = capsys.readouterr().err
    assert "malformed sha256 sidecar" in err
    assert "level_extractor.skops.sha256" in err


def test_extract_stem_fallback_convention(tmp_path, capsys):
    # Only the <stem>.sha256 sidecar exists and is malformed: the warning
    # must name the stem sidecar, proving the fallback.
    artifact = tmp_path / "level_extractor.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "level_extractor.sha256").write_text("not-hex\n")
    assert extract_learned.load_level_extractor(artifact) is None
    err = capsys.readouterr().err
    assert "malformed sha256 sidecar" in err
    assert "level_extractor.sha256" in err


def test_extract_mismatch_and_corrupt(tmp_path, capsys):
    artifact = tmp_path / "level_extractor.skops"
    artifact.write_bytes(_GARBAGE)
    (tmp_path / "level_extractor.skops.sha256").write_text("0" * 64 + "\n")
    assert extract_learned.load_level_extractor(artifact) is None
    assert "sha256 mismatch" in capsys.readouterr().err
    (tmp_path / "level_extractor.skops.sha256").write_text(
        _digest(_GARBAGE) + "\n")
    assert extract_learned.load_level_extractor(artifact) is None
    assert "level extractor load failed" in capsys.readouterr().err


def test_fewshot_absent_head_is_silent_none(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MIVIA_FEWSHOT_DIR", str(tmp_path))
    assert fewshot._load_verified("probe-schema") is None
    assert capsys.readouterr().err == ""


def test_fewshot_sidecar_problem_wording(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MIVIA_FEWSHOT_DIR", str(tmp_path))
    path, sidecar = fewshot._artifact_paths("probe-schema")
    path.write_bytes(_GARBAGE)
    sidecar.write_text("not-hex\n")
    assert fewshot._load_verified("probe-schema") is None
    err = capsys.readouterr().err
    assert "fewshot sidecar problem for probe-schema: malformed" in err


def test_fewshot_mismatch_and_corrupt(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MIVIA_FEWSHOT_DIR", str(tmp_path))
    path, sidecar = fewshot._artifact_paths("probe-schema")
    path.write_bytes(_GARBAGE)
    sidecar.write_text("0" * 64 + "\n")
    assert fewshot._load_verified("probe-schema") is None
    assert "fewshot artifact sha256 mismatch for probe-schema" in (
        capsys.readouterr().err)
    sidecar.write_text(_digest(_GARBAGE) + "\n")
    assert fewshot._load_verified("probe-schema") is None
    assert "fewshot load failed for probe-schema" in capsys.readouterr().err
