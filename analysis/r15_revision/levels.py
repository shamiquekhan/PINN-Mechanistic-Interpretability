#!/usr/bin/env python3
"""Absolute residual levels, effective dose and recovery fractions.

Evaluation only.  Reads the frozen R14 per-run JSON and the diagnostic
per-run records; writes ``levels.json`` and ``levels.csv``.
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "r14_replication"
DIAG = ROOT / "analysis" / "r15_revision" / "diagnostics" / "runs"
OUT = ROOT / "analysis" / "r15_revision"
FAMILIES = ("burgers", "poisson", "allen_cahn")
SEEDS = (7, 11, 22, 33, 42, 123)


def _median(xs):
    return float(statistics.median(xs))


def _mean(xs):
    return float(statistics.mean(xs))


def _checkpoint_values(family, mode, field):
    vals = []
    for seed in SEEDS:
        per_init = []
        for k in range(3):
            p = RUNS / family / f"seed{seed}" / f"{mode}_init{k}.json"
            d = json.loads(p.read_text())
            per_init.append(d["test"][field])
        vals.append(_mean(per_init))
    return vals


def _checkpoint_lambda(family):
    vals = []
    for seed in SEEDS:
        per_init = []
        for k in range(3):
            p = RUNS / family / f"seed{seed}" / f"pde_norm_init{k}.json"
            d = json.loads(p.read_text())
            per_init.append(d["effective_raw_lambda_pde"])
        vals.append(_mean(per_init))
    return vals


def _recovery(family, mode):
    arm, base, ratios = [], [], []
    for seed in SEEDS:
        a, n = [], []
        for k in range(3):
            p = DIAG / f"{family}_seed{seed}_{mode}_init{k}.json"
            d = json.loads(p.read_text())["frozen_test"]
            a.append(d["agreement"])
            n.append(d["no_intervention_agreement"])
        a, n = _mean(a), _mean(n)
        arm.append(a)
        base.append(n)
        ratios.append((n - a) / n)
    return {
        "arm_median": _median(arm),
        "baseline_median": _median(base),
        "ratio_of_medians": (_median(base) - _median(arm)) / _median(base),
        "median_of_ratios": _median(ratios),
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
        "per_checkpoint_ratios": ratios,
    }


def main():
    out = {}
    rows = []
    for family in FAMILIES:
        std_global = _checkpoint_values(family, "standard_raw", "pde_global_relative_l2")
        pde_global = _checkpoint_values(family, "pde_norm", "pde_global_relative_l2")
        std_pex = _checkpoint_values(family, "standard_raw", "pde_per_example_relative_mean")
        pde_pex = _checkpoint_values(family, "pde_norm", "pde_per_example_relative_mean")
        pex_delta = [p - s for s, p in zip(std_pex, pde_pex)]
        pex_delta_rel = [(p - s) / s for s, p in zip(std_pex, pde_pex)]
        lam = _checkpoint_lambda(family)
        std_rec = _recovery(family, "standard_raw")
        pde_rec = _recovery(family, "pde_norm")
        out[family] = {
            "standard_global": {
                "median": _median(std_global),
                "min": min(std_global),
                "max": max(std_global),
                "values": std_global,
            },
            "pde_global": {
                "median": _median(pde_global),
                "min": min(pde_global),
                "max": max(pde_global),
                "values": pde_global,
            },
            "global_delta_median": _median([p - s for s, p in zip(std_global, pde_global)]),
            "global_delta_min": min(p - s for s, p in zip(std_global, pde_global)),
            "global_delta_max": max(p - s for s, p in zip(std_global, pde_global)),
            "per_example_standard": {
                "median": _median(std_pex),
                "min": min(std_pex),
                "max": max(std_pex),
            },
            "per_example_delta_median": _median(pex_delta),
            "per_example_delta_min": min(pex_delta),
            "per_example_delta_max": max(pex_delta),
            "per_example_delta_rel_median": _median(pex_delta_rel),
            "per_example_better": sum(d < 0 for d in pex_delta),
            "per_example_worse": sum(d > 0 for d in pex_delta),
            "effective_raw_lambda": {
                "median": _median(lam),
                "min": min(lam),
                "max": max(lam),
                "ratio_to_std_min": min(lam) / 1e-3,
                "ratio_to_std_max": max(lam) / 1e-3,
            },
            "standard_recovery": std_rec,
            "pde_recovery": pde_rec,
        }
        rows.append({
            "family": family,
            "standard_global_median": _median(std_global),
            "standard_global_min": min(std_global),
            "standard_global_max": max(std_global),
            "pde_global_median": _median(pde_global),
            "pde_global_min": min(pde_global),
            "pde_global_max": max(pde_global),
            "global_delta_median": out[family]["global_delta_median"],
            "global_delta_min": out[family]["global_delta_min"],
            "global_delta_max": out[family]["global_delta_max"],
            "per_example_delta_median": out[family]["per_example_delta_median"],
            "per_example_delta_min": out[family]["per_example_delta_min"],
            "per_example_delta_max": out[family]["per_example_delta_max"],
            "per_example_better": out[family]["per_example_better"],
            "lambda_median": out[family]["effective_raw_lambda"]["median"],
            "lambda_min": out[family]["effective_raw_lambda"]["min"],
            "lambda_max": out[family]["effective_raw_lambda"]["max"],
            "lambda_ratio_min": out[family]["effective_raw_lambda"]["ratio_to_std_min"],
            "lambda_ratio_max": out[family]["effective_raw_lambda"]["ratio_to_std_max"],
            "standard_recovery_ratio_of_medians": std_rec["ratio_of_medians"],
            "standard_recovery_median_of_ratios": std_rec["median_of_ratios"],
            "standard_recovery_min": std_rec["ratio_min"],
            "standard_recovery_max": std_rec["ratio_max"],
            "pde_recovery_ratio_of_medians": pde_rec["ratio_of_medians"],
            "pde_recovery_median_of_ratios": pde_rec["median_of_ratios"],
        })
    (OUT / "levels.json").write_text(json.dumps(out, indent=2))
    with (OUT / "levels.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(out, indent=2)[:6000])


if __name__ == "__main__":
    main()
