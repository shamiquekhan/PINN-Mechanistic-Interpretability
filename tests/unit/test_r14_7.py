"""Tests for the R14.7 architecture/layer summary helpers (no training)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_r14_7 as a  # noqa: E402


def test_summ_medians_and_improving_count():
    rows = [
        {"delta_pde_rel": -0.10, "delta_field": 0.001, "delta_uxx_rel": -0.05},
        {"delta_pde_rel": -0.20, "delta_field": 0.002, "delta_uxx_rel": -0.10},
        {"delta_pde_rel": +0.05, "delta_field": 0.004, "delta_uxx_rel": +0.01},
    ]
    s = a._summ(rows)
    assert s["n"] == 3
    assert abs(s["median_delta_pde_rel"] - (-0.10)) < 1e-12
    assert s["n_pde_improving"] == 2
    assert abs(s["median_delta_field"] - 0.002) < 1e-12


def test_summ_empty():
    assert a._summ([]) is None
