"""R14.0 preregistration and checkpoint-inventory integrity tests.

These are read-only: they assert the protocol is declared and the audited
inventory is internally consistent.  They do not train or optimize anything.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "runs" / "r14_replication" / "configs" / "r14_protocol.json"
INVENTORY = ROOT / "runs" / "r14_replication" / "audits" / "checkpoint_inventory.json"
RECON = ROOT / "docs" / "r13_burgers_result_reconciliation.md"
SHA = re.compile(r"^[0-9a-f]{64}$")


def _protocol():
    if not PROTOCOL.exists():
        pytest.skip("R14 protocol config not present")
    return json.loads(PROTOCOL.read_text())


def test_protocol_is_preregistered_and_scoped():
    p = _protocol()
    assert p["status"] == "preregistered"
    assert "no PINN training" in p["r14_0_scope"]
    assert p["statistics"]["alignment_inits_are_independent_replicates"] is False
    assert p["power"]["assume_163_checkpoints"] is False


def test_primary_methods_and_exclusions():
    p = _protocol()
    ids = {m["id"] for m in p["primary_methods"]}
    assert {"standard_raw", "pde_reweighted"} <= ids
    assert all(m["source_path"] == "coupled" for m in p["primary_methods"])
    assert p["secondary_ablation"]["id"] == "pde_off"
    excluded = " ".join(p["excluded_from_first_campaign"]).lower()
    assert "bc" in excluded and "ic" in excluded
    assert "combined" in excluded


def test_field_margin_is_fixed_and_justified():
    p = _protocol()
    m = p["field_fidelity_margin"]
    assert m["not_changed_after_test"] is True
    assert m["delta_u"] > 0 and m["delta_u_strict_sensitivity"] < m["delta_u"]
    assert m["gross_harm_guard"] > m["delta_u"]


def test_inventory_checkpoints_are_consistent():
    if not INVENTORY.exists():
        pytest.skip("checkpoint inventory not present")
    inv = json.loads(INVENTORY.read_text())
    assert len(inv) >= 13
    for r in inv:
        if r["classification"] == "missing":
            assert r["checkpoint_present"] is False
            continue
        assert r["checkpoint_present"] is True
        assert SHA.match(r["checkpoint_sha256"])
        assert r["parameter_count"] > 0
        q = r["quality"]
        assert q["field_error_scaled_mean"] >= 0
        assert q["pde_global_relative_l2"] >= 0


def test_missing_checks_are_reported():
    if not INVENTORY.exists():
        pytest.skip("checkpoint inventory not present")
    inv = json.loads(INVENTORY.read_text())
    missing = {(r["pde"], r["seed"]) for r in inv
               if r["classification"] == "missing"}
    assert ("allen_cahn", 11) in missing
    assert ("allen_cahn", 22) in missing


def test_reconciliation_declares_no_pooling():
    if not RECON.exists():
        pytest.skip("reconciliation doc not present")
    text = RECON.read_text().lower()
    assert "not pooled" in text
    assert "primary" in text
