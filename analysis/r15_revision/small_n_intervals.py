#!/usr/bin/env python3
"""Small-n interval audit for the R15 checkpoint-level endpoints.

At n=6 the percentile bootstrap is discrete: the bootstrap median can equal an
extreme checkpoint, and the 90% interval can move discontinuously when one
checkpoint is added or dropped.  This script enumerates the exact bootstrap
distribution (n^n resamples) and records:

* the exact 5th/95th percentiles of the bootstrap median;
* the probability that the bootstrap median equals the minimum or maximum;
* the coverage of the full-range and trimmed order-statistic intervals;
* the N=5 cohort obtained by dropping seed 33.

Evaluation only; no training and no changes under ``runs/``.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "analysis" / "r15_revision"


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def exact_bootstrap(xs):
    n = len(xs)
    vals = []
    for idx in itertools.product(range(n), repeat=n):
        vals.append(median([xs[i] for i in idx]))
    vals.sort()
    return {
        "n": n,
        "n_resamples": len(vals),
        "q05": vals[int(0.05 * (len(vals) - 1))],
        "q50": vals[len(vals) // 2],
        "q95": vals[int(0.95 * (len(vals) - 1))],
        "p_median_is_min": sum(v == min(xs) for v in vals) / len(vals),
        "p_median_is_max": sum(v == max(xs) for v in vals) / len(vals),
        "min": min(xs),
        "max": max(xs),
    }


def order_stat_coverage(n, r):
    """Coverage of [X_(r), X_(n-r+1)] for the population median."""
    # P(Bin(n, 1/2) <= r-1) is the lower-tail mass outside the interval.
    tail = sum(math.comb(n, k) for k in range(0, r)) / (2 ** n)
    return 1.0 - 2.0 * tail


def summarize(label, xs):
    eb = exact_bootstrap(xs)
    return {
        "label": label,
        "values": xs,
        "median": median(xs),
        "exact_bootstrap": eb,
        "full_range_coverage": order_stat_coverage(len(xs), 1),
        "trimmed_coverage": order_stat_coverage(len(xs), 2),
        "sign_better": sum(v < 0 for v in xs),
        "sign_worse": sum(v > 0 for v in xs),
    }


def main():
    endpoint = json.loads((AN / "endpoint_results.json").read_text())
    out = {"agreement": {}, "derivative_agreement": {}}
    rows = []
    for fam in ("burgers", "poisson", "allen_cahn"):
        per = endpoint["families"][fam]["n6"]["primary"]["per_checkpoint"]
        xs = [r["agreement_abs"] for r in per]
        drop33 = [r["agreement_abs"] for r in per if r["seed"] != 33]
        out["agreement"][fam] = {
            "n6": summarize(f"{fam}/n6", xs),
            "n5_drop33": summarize(f"{fam}/n5_drop33", drop33),
        }
        for key, s in (("n6", out["agreement"][fam]["n6"]),
                       ("n5_drop33", out["agreement"][fam]["n5_drop33"])):
            rows.append({
                "family": fam,
                "endpoint": "agreement",
                "cohort": key,
                "median": s["median"],
                "exact_q05": s["exact_bootstrap"]["q05"],
                "exact_q95": s["exact_bootstrap"]["q95"],
                "min": s["exact_bootstrap"]["min"],
                "max": s["exact_bootstrap"]["max"],
                "p_median_is_max": s["exact_bootstrap"]["p_median_is_max"],
                "full_range_coverage": s["full_range_coverage"],
                "sign_better": s["sign_better"],
            })

    with (AN / "per_checkpoint_derivative.csv").open() as fh:
        der = list(csv.DictReader(fh))
    xs = [float(r["delta_agreement_abs"]) for r in der]
    drop33 = [float(r["delta_agreement_abs"]) for r in der if int(r["seed"]) != 33]
    out["derivative_agreement"] = {
        "n6": summarize("derivative/n6", xs),
        "n5_drop33": summarize("derivative/n5_drop33", drop33),
    }
    for key, s in (("n6", out["derivative_agreement"]["n6"]),
                   ("n5_drop33", out["derivative_agreement"]["n5_drop33"])):
        rows.append({
            "family": "burgers_derivative",
            "endpoint": "agreement_abs",
            "cohort": key,
            "median": s["median"],
            "exact_q05": s["exact_bootstrap"]["q05"],
            "exact_q95": s["exact_bootstrap"]["q95"],
            "min": s["exact_bootstrap"]["min"],
            "max": s["exact_bootstrap"]["max"],
            "p_median_is_max": s["exact_bootstrap"]["p_median_is_max"],
            "full_range_coverage": s["full_range_coverage"],
            "sign_better": s["sign_better"],
        })

    (AN / "small_n_intervals.json").write_text(json.dumps(out, indent=2))
    with (AN / "small_n_intervals.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(out, indent=2)[:4000])


if __name__ == "__main__":
    main()
