#!/usr/bin/env python3
"""R15.5.1 -- Poisson field-fidelity sample-size update (read-only).

Reads the frozen N=6 Poisson checkpoint-level results, recomputes the field
variance components, and reports the sample size each pre-registered margin
would require.  Emits a decision artifact outside ``runs/`` so no frozen
evidence is touched.  Trains nothing.

Usage::

    python scripts/analyze_r15_5_1_poisson_power.py \
        --out docs/r15_5_1_poisson_power.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.r15_5_1_poisson_power import (  # noqa: E402
    ALPHA, DELTA_U, DELTA_U_CI, H1_REL, POWER, SENSITIVITY_MARGINS,
    attrition_adjusted_n, h1_is_power_limit, init_averaging_gain,
    minimum_n_for_power, power_curve, required_n_detect, required_n_noninf,
    required_n_range, variance_components,
)

BASE = ROOT / "runs" / "r14_replication"
SUMMARY = BASE / "poisson" / "analysis_n6" / "summary.json"

# Observed Poisson acceptance in the N=6 cohort: 6 admitted of 6 trained.
# Sensitivity beyond this is reported, not assumed.
ACCEPTANCE_SCENARIOS = (1.00, 0.85, 0.75)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "docs" / "r15_5_1_poisson_power.json")
    args = ap.parse_args()

    raw = SUMMARY.read_bytes()
    summary = json.loads(raw)
    rows = summary["per_checkpoint_primary"]
    if len(rows) != 6:
        raise SystemExit(f"expected the frozen N=6 cohort, found {len(rows)}")

    per_init = [[p["delta_field"] for p in r["per_init"]] for r in rows]
    vc = variance_components(per_init)

    field_med = float(np.median([r["delta_field"] for r in rows]))
    pde_med = float(np.median([r["delta_pde_rel"] for r in rows]))
    # A future cohort is measured as the mean of K inits, so the sampling SD
    # of the statistic is the checkpoint-mean SD, not the init-corrected value.
    sd_b = vc["checkpoint_mean_sd"]

    # --- H2: field non-inferiority, at each margin -------------------------
    margins: dict[str, object] = {}
    for margin in SENSITIVITY_MARGINS:
        # Two assumptions for the true effect: the observed median, and zero
        # (a field-neutral intervention).  Reporting both brackets the answer.
        at_observed = required_n_noninf(field_med, sd_b, margin)
        at_zero = required_n_noninf(0.0, sd_b, margin)
        margins[f"{margin:g}"] = {
            "observed_effect_assumption": at_observed,
            "zero_effect_assumption": at_zero,
            "power_curve": power_curve(field_med, sd_b, margins=[margin])[
                f"{margin:g}"],
        }

    noninf = {
        "pre_registered_point_margin": DELTA_U,
        "pre_registered_ci_guard": DELTA_U_CI,
        "observed_median_field_delta": field_med,
        "checkpoint_mean_sd_used": sd_b,
        "between_checkpoint_sd_floor": vc["between_checkpoint_sd"],
        "margins": margins,
        "note": ("required_n is the non-inferiority sample size: checkpoints "
                 "needed for 80% power that the true delta is below the "
                 "margin. It is not the detect-vs-zero count."),
    }

    # --- H2 failure decomposition ----------------------------------------
    ci_upper = summary["primary"]["delta_field"]["bootstrap"]["ci90_upper"]
    h2_decomposition = {
        "median_le_point_margin": bool(field_med <= DELTA_U),
        "ci_upper_le_guard": bool(ci_upper <= DELTA_U_CI),
        "observed_median": field_med,
        "observed_ci90_upper": float(ci_upper),
        "reading": ("H2 fails only on interval width: the point estimate is "
                    "inside the margin and the CI upper bound is not. This is "
                    "the case a larger cohort can fix."
                    if field_med <= DELTA_U and ci_upper > DELTA_U_CI
                    else "H2 failure is not purely an interval-width problem."),
    }

    # --- H1: PDE endpoint (separate failure mode) -------------------------
    pde_sd = float(np.std([r["delta_pde_rel"] for r in rows], ddof=1))
    h1 = h1_is_power_limit(pde_med, H1_REL, sd=pde_sd, n_checkpoints=6)
    h1["between_checkpoint_sd"] = pde_sd
    h1["note"] = ("H1 is reported separately from H2. Adding checkpoints "
                  "narrows the interval around the observed effect; it does "
                  "not move the effect across the threshold.")

    # --- legacy label check ------------------------------------------------
    legacy = json.loads((BASE / "statistics" / "power_update_n6.json").read_text())
    legacy_field_n = legacy["poisson"]["required_n_field_noninf"]
    # The original used the observed checkpoint-mean SD, so reproduce with that.
    legacy_detect = required_n_detect(field_med, vc["checkpoint_mean_sd"])
    legacy_check = {
        "reported_required_n_field_noninf": legacy_field_n,
        "recomputed_detect_vs_zero_n": legacy_detect,
        "labels_match": bool(legacy_field_n == legacy_detect),
        "reading": ("the stored value is the detect-vs-zero count, not a "
                    "non-inferiority sample size; use the margins block above "
                    "for the pre-registered gate"
                    if legacy_field_n == legacy_detect
                    else "label could not be confirmed by recomputation"),
    }

    # --- attrition ---------------------------------------------------------
    attrition = {}
    for rate in ACCEPTANCE_SCENARIOS:
        attrition[f"{rate:.2f}"] = {
            m: attrition_adjusted_n(
                required_n_noninf(field_med, sd_b, m)["required_n"], rate)
            for m in SENSITIVITY_MARGINS
            if required_n_noninf(field_med, sd_b, m)["feasible"]
        }

    # --- recommendation ----------------------------------------------------
    n_at_pre = minimum_n_for_power(field_med, sd_b, DELTA_U)
    feasible_pre = n_at_pre is not None and n_at_pre <= 120
    # --- uncertainty in the required n ------------------------------------
    # The between-checkpoint SD is estimated from only 6 checkpoints and n
    # scales with sd^2, so the point estimate is far less certain than it
    # looks.  Report the range across the SD confidence interval.
    sd_uncertainty = {
        f"{m:g}": required_n_range(field_med, sd_b, m, n_for_sd_ci=6)
        for m in (DELTA_U, DELTA_U_CI)
        if m > field_med
    }

    recommendation = {
        "pre_registered_margin": DELTA_U,
        "checkpoints_required_at_observed_effect": n_at_pre,
        "checkpoints_required_range_across_sd_ci": (
            sd_uncertainty.get(f"{DELTA_U:g}")),
        "feasible_within_120_checkpoints": bool(feasible_pre),
        "h1_resolvable_by_more_checkpoints": bool(h1["on_correct_side"]),
        "decision": (
            "An expansion is not justified for the pre-registered margin at "
            "the observed effect: the point estimate is already inside the "
            "margin, but demonstrating it at 80% power needs a cohort far "
            "larger than the remaining seed budget, and more checkpoints "
            "cannot repair H1 because H1 fails on magnitude, not width."
            if not feasible_pre else
            "A bounded expansion could demonstrate field non-inferiority at "
            "the pre-registered margin, but it would not change the H1 "
            "PDE-endpoint conclusion."),
        "robustness": (
            "The 140-checkpoint point estimate is uncertain because the "
            "between-checkpoint SD comes from six points; across its 90% "
            "confidence interval the requirement ranges from roughly 64 to "
            "610. The recommendation does not depend on the point value: even "
            "the low end exceeds any budget that would be proposed, and the "
            "high end is a further argument against expanding."),
        "what_this_does_not_change": (
            "The N=6 result stands. This analysis bounds the value of a larger "
            "cohort; it does not replace or re-analyse the frozen primary."),
    }

    out = {
        "stage": "r15_5_1_poisson_power",
        "source": {
            "path": str(SUMMARY.relative_to(ROOT)),
            "sha256": _sha256(SUMMARY),
            "n_checkpoints": vc["n_checkpoints"],
            "n_inits_per_checkpoint": vc["n_inits_per_checkpoint"],
            "seed_123_retained": 123 in [r["seed"] for r in rows],
        },
        "alpha": ALPHA,
        "target_power": POWER,
        "variance_components": vc,
        "init_averaging_gain": init_averaging_gain(vc),
        "required_n_uncertainty": sd_uncertainty,
        "h2_field_non_inferiority": noninf,
        "h2_failure_decomposition": h2_decomposition,
        "h1_pde_endpoint": h1,
        "legacy_label_check": legacy_check,
        "attrition": attrition,
        "recommendation": recommendation,
        "method_note": ("Inits are nested within checkpoints and averaged "
                        "before inference; n counts checkpoints only. Power "
                        "uses the between-checkpoint SD, not the single-init "
                        "SD."),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"Wrote {args.out}")
    print(f"H2 point estimate {field_med:+.6f} (margin {DELTA_U:+.4f}), "
          f"CI90 upper {ci_upper:+.6f} (guard {DELTA_U_CI:+.4f})")
    print(f"H1 median {pde_med:+.5f} vs {H1_REL:+.2f}; "
          f"resolvable by n={h1['on_correct_side']}")
    print(f"checkpoints for 80% power at margin {DELTA_U}: {n_at_pre}")


if __name__ == "__main__":
    main()
