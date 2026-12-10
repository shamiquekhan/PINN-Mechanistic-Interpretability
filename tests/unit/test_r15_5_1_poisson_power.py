"""Tests for the R15.5.1 Poisson power update (no training, no I/O)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.r15_5_1_poisson_power import (  # noqa: E402
    attrition_adjusted_n, h1_is_power_limit, init_averaging_gain,
    minimum_n_for_power, power_curve, required_n_detect, required_n_noninf,
    required_n_range, sd_confidence_interval, variance_components,
)


def _components(sb=0.005, sw=0.001, k=3):
    return {
        "sigma_b2": sb ** 2,
        "sigma_w2": sw ** 2,
        "n_inits_per_checkpoint": k,
        "between_checkpoint_sd": sb,
        "within_init_sd": sw,
        "n_checkpoints": 6,
    }


def test_variance_components_recovers_known_structure():
    # Between-checkpoint SD 0.005, within-init SD 0.001, 3 inits.
    rng = np.random.default_rng(0)
    checkpoint_means = rng.normal(0.0, 0.005, 400)
    per = [rng.normal(m, 0.001, 3) for m in checkpoint_means]
    vc = variance_components(per)
    assert abs(vc["between_checkpoint_sd"] - 0.005) < 0.001
    assert abs(vc["within_init_sd"] - 0.001) < 0.0005
    # checkpoint-mean SD must sit between the between-checkpoint SD and the
    # single-init SD.
    assert vc["between_checkpoint_sd"] <= vc["checkpoint_mean_sd"]
    assert vc["checkpoint_mean_sd"] <= vc["single_init_sd"]


def test_variance_components_rejects_single_init():
    try:
        variance_components([[0.1], [0.2]])
    except ValueError:
        return
    raise AssertionError("expected ValueError for one init per checkpoint")


def test_required_n_grows_as_margin_approaches_effect():
    sd = 0.0055
    loose = required_n_noninf(0.001, sd, 0.006)["required_n"]
    tight = required_n_noninf(0.001, sd, 0.003)["required_n"]
    assert tight > loose, "a tighter margin must require more checkpoints"


def test_required_n_infeasible_when_effect_exceeds_margin():
    out = required_n_noninf(0.004, 0.0055, 0.003)
    assert out["required_n"] is None
    assert out["feasible"] is False


def test_strict_margin_0015_is_infeasible_at_observed_effect():
    # Poisson's observed median field delta (0.001841) already exceeds the
    # stricter 0.0015 sensitivity margin, so no cohort size can pass it.
    out = required_n_noninf(0.0018414563, 0.0055073419, 0.0015)
    assert out["feasible"] is False
    assert out["required_n"] is None


def test_detect_vs_zero_reproduces_legacy_71():
    # The stored power_update_n6 value is the detect-vs-zero count.
    assert required_n_detect(0.0018414563, 0.0055073419) == 71


def test_power_curve_is_monotone_in_n_and_above_target_at_required_n():
    sd, mu, margin = 0.0055, 0.001, 0.003
    curve = power_curve(mu, sd, margins=[margin])[f"{margin:g}"]
    ns = sorted((int(k) for k in curve), key=int)
    powers = [curve[str(n)] for n in ns]
    assert all(b >= a - 1e-9 for a, b in zip(powers, powers[1:]))
    n_req = required_n_noninf(mu, sd, margin)["required_n"]
    # power_curve grid may not contain n_req; test the analytic minimum.
    assert minimum_n_for_power(mu, sd, margin) == n_req


def test_init_averaging_gain_is_small_when_between_variance_dominates():
    gain = init_averaging_gain(_components(sb=0.0055, sw=0.0015, k=3))
    # Between-checkpoint variance dominates: extra inits barely help.
    assert gain["between_checkpoint_variance_share"] > 0.9
    assert gain["relative_sd_reduction"] < 0.05


def test_attrition_adjustment_inflates_planned_n():
    out = attrition_adjusted_n(100, 0.8)
    assert out["planned_training_n"] == 125
    assert out["expected_attrition"] == 25


def test_attrition_rejects_invalid_rate():
    for bad in (0.0, -0.1, 1.5):
        try:
            attrition_adjusted_n(10, bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for rate={bad}")


def test_h1_wrong_side_is_not_resolvable_by_n():
    out = h1_is_power_limit(-0.0774, -0.10, sd=0.0487, n_checkpoints=6)
    assert out["on_correct_side"] is False
    # No key may promise that more n passes H1.
    assert "n_to_move_within_gate" not in out
    assert out["n_to_distinguish_from_threshold"] > 0


def test_h1_correct_side_is_resolvable():
    out = h1_is_power_limit(-0.15, -0.10, sd=0.0487, n_checkpoints=6)
    assert out["on_correct_side"] is True


def test_sd_confidence_interval_brackets_estimate():
    ci = sd_confidence_interval(0.0055, 6)
    assert ci["sd_lower"] < 0.0055 < ci["sd_upper"]
    assert ci["df"] == 5


def test_required_n_range_is_wide_and_ordered():
    rng = required_n_range(0.00184, 0.005507, 0.003, n_for_sd_ci=6)
    assert rng["sd_low_n"] < rng["point"] < rng["sd_high_n"]
    # With 6 checkpoints the SD is poorly determined, so the range must not be
    # reported as a single number.
    assert rng["sd_high_n"] / rng["sd_low_n"] > 3


def test_required_n_range_marks_infeasible_margin():
    rng = required_n_range(0.002, 0.0055, 0.0015, n_for_sd_ci=6)
    assert rng["point"] is None
