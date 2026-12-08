"""Tests for the R14.4 generic family and cross-PDE analyses (no training)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_r14_family as fam  # noqa: E402
import analyze_r14_cross_pde as cross  # noqa: E402


def _rec(field=0.05, pde=1.0, uxx=0.1):
    return {"test": {
        "field_error_vs_reference": field,
        "pde_global_relative_l2": pde,
        "pde_per_example_relative_mean": 2.0,
        "derivative_relative_errors": {"u_xx": uxx},
        "agreement_with_direct": 0.05,
    }}


def _runs(pde_scale=0.85, field_shift=0.0):
    runs = {}
    for seed in fam.SEEDS:
        for k in range(3):
            runs[(seed, "standard_raw", k)] = _rec()
            runs[(seed, "pde_norm", k)] = _rec(
                field=0.05 + field_shift, pde=1.0 * pde_scale, uxx=0.09)
            runs[(seed, "pde_off", k)] = _rec()
    return runs


def test_family_summary_and_hypotheses():
    s = fam.summarize(fam.checkpoint_effects(_runs()))
    assert s["n_checkpoints"] == 5
    assert s["H1_physical_consistency"]["pass"] is True
    assert s["H2_field_non_inferiority"]["pass"] is True
    assert s["overall_success"] is True


def test_family_h2_fails_with_large_field_shift():
    s = fam.summarize(fam.checkpoint_effects(_runs(field_shift=0.01)))
    assert s["H1_physical_consistency"]["pass"] is True
    assert s["H2_field_non_inferiority"]["pass"] is False


def test_fixed_budget_detection():
    runs = _runs()
    assert fam.fixed_budget_available(runs) is False
    for r in runs.values():
        r["test_final_budget"] = r["test"]
    assert fam.fixed_budget_available(runs) is True


def test_required_n_and_sign_power():
    assert cross._required_n(-0.10, 0.05) >= 1
    assert cross._required_n(0.0, 0.05) is None
    assert 0 < cross._sign_power(5, 0.9) < 1
    assert cross._sign_power(6, 0.9) > cross._sign_power(5, 0.9)
