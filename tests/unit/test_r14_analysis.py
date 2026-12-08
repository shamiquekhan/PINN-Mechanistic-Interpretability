"""Tests for the R14.2 checkpoint-level analysis (no training)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_r14_burgers as an  # noqa: E402


def _rec(field=0.06, pde=0.5, uxx=0.25, agree=0.04, pde_ex=0.4):
    return {"test": {
        "field_error_vs_reference": field,
        "pde_global_relative_l2": pde,
        "pde_per_example_relative_mean": pde_ex,
        "derivative_relative_errors": {"u_xx": uxx},
        "agreement_with_direct": agree,
    }}


def _build(field_shift=0.001, pde_scale=0.8, uxx_scale=0.9):
    runs = {}
    for seed in an.SEEDS:
        for init in range(3):
            runs[(seed, "standard_raw", init)] = _rec()
            runs[(seed, "pde_norm", init)] = _rec(
                field=0.06 + field_shift, pde=0.5 * pde_scale,
                uxx=0.25 * uxx_scale)
            runs[(seed, "pde_off", init)] = _rec()
    return runs


def test_per_checkpoint_averages_over_inits():
    runs = _build()
    rows = an.checkpoint_effects(runs)
    assert len(rows) == 5
    assert rows[0]["n_inits"] == 3
    assert rows[0]["delta_pde_rel"] == pytest.approx(-0.2, abs=1e-9)


def test_h1_and_h2_pass_for_clear_improvement():
    s = an.summarize(an.checkpoint_effects(_build(field_shift=0.001)))
    assert s["H1_physical_consistency"]["pass"] is True
    assert s["H2_field_non_inferiority"]["pass"] is True
    assert s["overall_success"] is True
    assert s["delta_pde_rel"]["n_checkpoints_improving"] == 5


def test_h1_fails_when_pde_worsens():
    s = an.summarize(an.checkpoint_effects(_build(pde_scale=1.1)))
    assert s["H1_physical_consistency"]["pass"] is False
    assert s["overall_success"] is False


def test_h2_fails_when_field_degrades_beyond_margin():
    s = an.summarize(an.checkpoint_effects(_build(field_shift=0.01)))
    assert s["H2_field_non_inferiority"]["pass"] is False
    assert s["H1_physical_consistency"]["pass"] is True
    assert s["overall_success"] is False


def test_sign_test_five_of_five():
    st = an.sign_test([-0.1, -0.2, -0.3, -0.4, -0.5])
    assert st["better"] == 5 and st["worse"] == 0
    assert st["p_two_sided"] == pytest.approx(0.0625)


def test_incomplete_checkpoint_is_skipped():
    runs = _build()
    del runs[(an.SEEDS[0], "pde_norm", 1)]
    rows = an.checkpoint_effects(runs)
    assert len(rows) == 4
    assert an.SEEDS[0] not in {r["seed"] for r in rows}


def test_bootstrap_interval_ordering():
    ci = an.bootstrap_median([-0.2, -0.3, -0.1, -0.25, -0.15])
    assert ci["ci90_lower"] <= ci["point"] <= ci["ci90_upper"]


def test_leave_one_checkpoint_out_reports_each_seed():
    rows = an.checkpoint_effects(_build(field_shift=0.001))
    loo = an.leave_one_checkpoint_out(rows)
    assert len(loo) == len(an.SEEDS)
    assert {r["dropped_seed"] for r in loo} == set(an.SEEDS)


def test_init_median_is_robust_to_one_outlier_init():
    runs = _build(field_shift=0.001)
    # Make one init of one checkpoint a large field outlier.
    runs[(an.SEEDS[0], "pde_norm", 0)] = _rec(field=0.09, pde=0.25)
    mean_rows = an.checkpoint_effects(runs, agg=__import__("numpy").mean)
    med_rows = an.checkpoint_effects(runs, agg=__import__("numpy").median)
    mean_first = [r for r in mean_rows if r["seed"] == an.SEEDS[0]][0]["delta_field"]
    med_first = [r for r in med_rows if r["seed"] == an.SEEDS[0]][0]["delta_field"]
    assert mean_first > med_first
