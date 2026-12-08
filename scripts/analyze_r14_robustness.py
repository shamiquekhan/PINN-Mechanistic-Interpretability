#!/usr/bin/env python3
"""R14.4 robustness summary: baseline-residual correlation, field-margin
sensitivity, initialization spread and numerical stability.

Read-only over committed R14 artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT = BASE / "statistics"
FAMILIES = ("burgers", "poisson", "allen_cahn")
MARGINS = (0.0015, 0.003, 0.006)


ANALYSIS = "analysis"


def _analysis(fam):
    p = BASE / fam / ANALYSIS / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n6", action="store_true")
    args = ap.parse_args()
    global ANALYSIS
    ANALYSIS = "analysis_n6" if args.n6 else "analysis"
    suffix = "_n6" if args.n6 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    margin = {}
    stability = {"families": {}, "all_finite": True}
    for fam in FAMILIES:
        a = _analysis(fam)
        if not a or not a.get("primary"):
            continue
        # Baseline residual per checkpoint (standard_raw, selected test).
        base_pde, deltas = [], []
        for r in a["per_checkpoint_primary"]:
            seed = r["seed"]
            std = json.loads((BASE / fam / f"seed{seed}" /
                              "standard_raw_init0.json").read_text())
            base_pde.append(std["test"]["pde_global_relative_l2"])
            deltas.append(r["delta_pde_rel"])
        rho, p = spearmanr(base_pde, deltas) if len(base_pde) >= 3 else (None, None)
        init_spread = []
        for r in a["per_checkpoint_primary"]:
            vals = [pi["delta_pde_rel"] for pi in r["per_init"]]
            init_spread.append(max(vals) - min(vals))
        rows.append({
            "family": fam,
            "baseline_pde_median": float(np.median(base_pde)),
            "delta_pde_median": float(np.median(deltas)),
            "spearman_baseline_vs_delta": None if rho is None else float(rho),
            "spearman_p": None if p is None else float(p),
            "init_spread_median": float(np.median(init_spread)),
            "init_spread_max": float(max(init_spread)),
        })
        s = a["primary"]
        margin[fam] = {
            "median_field": s["delta_field"]["median"],
            "ci_upper": s["delta_field"]["bootstrap"]["ci90_upper"],
            "pass_by_margin": {
                str(m): bool(s["delta_field"]["median"] <= m
                             and s["delta_field"]["bootstrap"]["ci90_upper"] <= m)
                for m in MARGINS},
        }
        # Numerical stability over every run.
        finite = True
        n = 0
        for pth in (BASE / fam).glob("seed*/*_init*.json"):
            d = json.loads(pth.read_text())
            n += 1
            for key in ("test", "test_final_budget"):
                if key in d:
                    vals = [d[key]["field_error_vs_reference"],
                            d[key]["pde_global_relative_l2"]]
                    vals += list(d[key]["derivative_relative_errors"].values())
                    if not all(np.isfinite(vals)):
                        finite = False
        stability["families"][fam] = {"n_runs": n, "all_finite": finite}
        stability["all_finite"] = stability["all_finite"] and finite
    rec = {
        "stage": "r14_4_robustness",
        "families": rows,
        "field_margin_sensitivity": margin,
        "numerical_stability": stability,
        "notes": [
            "Spearman correlation is exploratory (N=5 per family).",
            "Field-margin sensitivity uses the pre-registered median+CI rule.",
            "Init spread is max-min of the three alignment-level delta_PDE.",
        ],
    }
    (OUT / f"robustness{suffix}.json").write_text(json.dumps(rec, indent=2, default=float))
    print(json.dumps(rows, indent=2))
    print("margins", json.dumps(margin, indent=2))
    print("stability", stability["all_finite"])


if __name__ == "__main__":
    main()
