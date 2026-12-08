#!/usr/bin/env python3
"""Consolidate R14 family analyses and update the prospective power analysis.

Families are reported separately; they are never pooled as identical units.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT = BASE / "statistics"
FAMILIES = ("burgers", "poisson", "allen_cahn")
ALPHA = 0.05
POWER = 0.8


ANALYSIS = "analysis"


def _load(family):
    p = BASE / family / ANALYSIS / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def _sd(rows, key):
    return float(np.std([r[key] for r in rows], ddof=1))


def _required_n(effect, sd, alpha=ALPHA, power=POWER):
    if effect == 0 or sd == 0:
        return None
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(math.ceil((z * sd / abs(effect)) ** 2))


def _sign_power(n, p_true=0.9):
    """Power of a two-sided exact sign test against a true improvement rate."""
    # probability of landing in the rejection region (all-better) for small n
    # computed exactly for the conservative alpha<=0.05 region.
    def tail(k):
        return sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    # reject if all n improve (for n<=5 the exact two-sided p <= 0.0625);
    # for larger n use the normal approximation threshold.
    if n <= 5:
        return float(p_true ** n)
    z = norm.ppf(1 - 0.025)
    thresh = int(math.floor(n / 2 + z * math.sqrt(n) / 2))
    return float(sum(math.comb(n, i) * p_true ** i * (1 - p_true) ** (n - i)
                     for i in range(thresh, n + 1)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n6", action="store_true")
    args = ap.parse_args()
    global ANALYSIS
    ANALYSIS = "analysis_n6" if args.n6 else "analysis"
    suffix = "_n6" if args.n6 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    families = {}
    for fam in FAMILIES:
        d = _load(fam)
        if fam == "burgers" and ANALYSIS == "analysis":
            fbalt = BASE / "burgers_fixed_budget" / "burgers" / "analysis" / "summary.json"
            if fbalt.exists():
                alt = json.loads(fbalt.read_text())
                if d is not None and alt.get("fixed_budget", {}).get("available"):
                    d["fixed_budget"] = alt["fixed_budget"]
        if d is None or not d.get("primary"):
            families[fam] = {"available": False}
            continue
        s = d["primary"]
        rows = d["per_checkpoint_primary"]
        sd_pde = _sd(rows, "delta_pde_rel")
        sd_field = _sd(rows, "delta_field")
        med_pde = s["delta_pde_rel"]["median"]
        med_field = s["delta_field"]["median"]
        families[fam] = {
            "available": True,
            "n_checkpoints": s["n_checkpoints"],
            "delta_pde_rel": {
                "median": med_pde,
                "min": s["delta_pde_rel"]["min"],
                "max": s["delta_pde_rel"]["max"],
                "ci90": [s["delta_pde_rel"]["bootstrap"]["ci90_lower"],
                         s["delta_pde_rel"]["bootstrap"]["ci90_upper"]],
                "n_improving": s["delta_pde_rel"]["n_checkpoints_improving"],
                "sd_between_checkpoints": sd_pde,
                "sign_p": s["delta_pde_rel"]["sign_test"]["p_two_sided"],
            },
            "delta_field": {
                "median": med_field,
                "min": s["delta_field"]["min"],
                "max": s["delta_field"]["max"],
                "ci90": [s["delta_field"]["bootstrap"]["ci90_lower"],
                         s["delta_field"]["bootstrap"]["ci90_upper"]],
                "sd_between_checkpoints": sd_field,
            },
            "delta_uxx_rel_median": ((s.get("delta_uxx_rel") or {}).get("median")),
            "H1": s["H1_physical_consistency"]["pass"],
            "H2": s["H2_field_non_inferiority"]["pass"],
            "overall": s["overall_success"],
            "ablation_pde_off": {
                "median_delta_pde_rel": d["ablation_pde_off"]["delta_pde_rel"]["median"],
                "median_delta_field": d["ablation_pde_off"]["delta_field"]["median"],
                "n_improving": d["ablation_pde_off"]["delta_pde_rel"]["n_checkpoints_improving"],
            },
            "fixed_budget": (d.get("fixed_budget", {}) or {}).get("primary"),
            "distribution_secondary": d.get("distribution_secondary", []),
            "required_n_pde_observed": _required_n(med_pde, sd_pde),
            "required_n_pde_min_effect_10pct": _required_n(-0.10, sd_pde),
            "required_n_field_noninf": (
                _required_n(med_field, sd_field) if med_field > 0 else None),
        }

    # Exploratory family-by-method pattern (not a pooled estimate).
    def pattern(f):
        if not f.get("available"):
            return "unavailable"
        med = f["delta_pde_rel"]["median"]
        if f["H1"] and f["H2"]:
            return "positive within field margin"
        if med < 0 and not f["H2"]:
            return "trade-off (PDE improves, field non-inferiority fails)"
        if med < 0 and f["H2"]:
            return "small positive below 10% threshold (neutral)"
        return "neutral/negative"

    rec = {
        "stage": "r14_cross_pde",
        "families": families,
        "pattern_table": {f: pattern(families[f]) for f in FAMILIES},
        "pooled_across_families": False,
        "note": "Families are reported separately; no pooled average is computed.",
    }
    (OUT / f"cross_pde_summary{suffix}.json").write_text(json.dumps(rec, indent=2,
                                                                   default=float))
    (OUT / f"bootstrap_results{suffix}.json").write_text(json.dumps({
        f: {"delta_pde_rel": families[f].get("delta_pde_rel"),
            "delta_field": families[f].get("delta_field")}
        for f in FAMILIES}, indent=2, default=float))
    (OUT / f"power_update{suffix}.json").write_text(json.dumps({
        f: {"n_checkpoints": families[f].get("n_checkpoints"),
            "required_n_pde_observed": families[f].get("required_n_pde_observed"),
            "required_n_pde_min_effect_10pct": (
                families[f].get("required_n_pde_min_effect_10pct")),
            "required_n_field_noninf": families[f].get("required_n_field_noninf"),
            "sd_between_checkpoints_pde": (
                families[f].get("delta_pde_rel", {}).get("sd_between_checkpoints")),
            "sd_between_checkpoints_field": (
                families[f].get("delta_field", {}).get("sd_between_checkpoints")),
            "sign_power_n5": _sign_power(5)}
        for f in FAMILIES}, indent=2, default=float))

    for fam in FAMILIES:
        f = families[fam]
        if not f.get("available"):
            print(f"{fam}: unavailable")
            continue
        print(f"{fam}: n={f['n_checkpoints']} "
              f"dPDE={f['delta_pde_rel']['median']*100:+.2f}% "
              f"dField={f['delta_field']['median']:+.4f} "
              f"H1={f['H1']} H2={f['H2']} overall={f['overall']} "
              f"N_pde_obs~{f['required_n_pde_observed']} "
              f"N_pde_10pct~{f['required_n_pde_min_effect_10pct']}")
    print("pattern:", rec["pattern_table"])


if __name__ == "__main__":
    main()
