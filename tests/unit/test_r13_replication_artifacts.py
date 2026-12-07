"""Integrity tests for the R13.5.3.2b/c replication artifacts.

These tests skip cleanly when the replication artifacts are absent, so the
suite remains runnable on a fresh checkout.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"


def _family(name):
    d = BASE / f"{name}_replication"
    if not (d / "coordinate_manifest.json").exists():
        pytest.skip(f"{name} replication artifacts not present")
    return d


@pytest.mark.parametrize("family", ["burgers", "allen_cahn"])
def test_coordinate_hashes_are_disjoint(family):
    d = _family(family)
    m = json.loads((d / "coordinate_manifest.json").read_text())
    assert m["n_train"] > 0 and m["n_val"] > 0 and m["n_test"] > 0
    hashes = {m["train_hash"], m["val_hash"], m["test_hash"]}
    assert len(hashes) == 3


@pytest.mark.parametrize("family", ["burgers", "allen_cahn"])
def test_all_modes_present_for_three_inits(family):
    d = _family(family)
    for mode in ("standard_raw", "pde_off", "pde_norm"):
        for init in range(3):
            p = d / f"{mode}_init{init}.json"
            assert p.exists(), f"missing {p.name}"
            rec = json.loads(p.read_text())
            assert rec["source_path"] == "coupled"
            assert rec["validation"] is not None
            assert rec["test"] is not None


@pytest.mark.parametrize("family", ["burgers", "allen_cahn"])
def test_normalized_equivalence_reproduces_standard(family):
    d = _family(family)
    std = json.loads((d / "standard_raw_init0.json").read_text())["test"]
    eq = json.loads((d / "pde_norm_equivalent_init0.json").read_text())["test"]
    assert abs(std["field_error_vs_reference"] - eq["field_error_vs_reference"]) < 1e-5
    assert abs(std["pde_per_example_relative_mean"] -
               eq["pde_per_example_relative_mean"]) < 1e-5


def test_bc_ic_gradient_audit_present_and_classified():
    p = BASE / "burgers_replication" / "bc_ic_gradient_audit.json"
    if not p.exists():
        pytest.skip("gradient audit not present")
    rows = json.loads(p.read_text())
    comps = {r["component"] for r in rows}
    assert {"field", "pde", "bc", "ic"} <= comps
    for r in rows:
        assert r["classification"]
        assert r["grad_norm"] >= 0.0


@pytest.mark.parametrize("family", ["burgers", "allen_cahn"])
def test_replication_manifest_declares_matched_config(family):
    d = _family(family)
    p = d / "manifest.json"
    if not p.exists():
        pytest.skip("manifest not generated")
    m = json.loads(p.read_text())
    assert m["source_path"] == "coupled"
    assert m["lambda_pde"] == 0.01
    assert m["lambda_bc"] == 0.0 and m["lambda_ic"] == 0.0
    assert m["bc_ic_training_included"] is False
    assert len(m["alignment_init_seeds"]) == 3
    assert m["coordinates"]["train_hash"] != m["coordinates"]["val_hash"]
    assert m["coordinates"]["val_hash"] != m["coordinates"]["test_hash"]
