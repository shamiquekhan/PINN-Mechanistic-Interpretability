#!/usr/bin/env python3
"""Render the R13 audit summary from committed JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity"


def fmt(x, d=3):
    try:
        if x is None or x != x:
            return "--"
        return f"{float(x):.{d}f}"
    except Exception:
        return "--"


def main():
    audits = sorted((RUNS / "autograd").glob("*.json"))
    dist = sorted((RUNS / "distribution").glob("*.json"))
    lines = ["# R13 physics-fidelity audit results", ""]
    lines.append("## R13.1 autograd gate")
    lines.append("")
    lines.append("| Run | Full-donor deriv max | No-swap deriv max | Synthetic max | FD pass | Gate |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for p in audits:
        d = json.loads(p.read_text())
        g = d["gate"]
        fmax = max(g["full_donor_derivatives"].values())
        nmax = max(g["no_swap_derivatives"].values())
        smax = max(g["synthetic"]["first_error"], g["synthetic"]["second_error"])
        lines.append("| " + " | ".join([
            p.stem.replace("_seed7", ""), fmt(fmax), fmt(nmax), fmt(smax),
            str(g["finite_difference_pass"]), str(g["pass"]),
        ]) + " |")
    lines.append("")
    lines.append("## R13.3 derivative fidelity (coupled source vs direct)")
    lines.append("")
    lines.append("| Run | Field | u_x | u_t | u_xx |")
    lines.append("| --- | --- | --- | --- | --- |")
    for p in audits:
        d = json.loads(p.read_text())
        dd = d["derivative_differences"]["das_coupled_vs_direct"]
        lines.append("| " + " | ".join([
            p.stem.replace("_seed7", ""), fmt(dd.get("u")),
            fmt(dd.get("u_x")), fmt(dd.get("u_t")), fmt(dd.get("u_xx")),
        ]) + " |")
    lines.append("")
    lines.append("## Residual (per-example normalized L2 mean)")
    lines.append("")
    lines.append("| Run | Direct | DAS coupled | DAS detached |")
    lines.append("| --- | --- | --- | --- |")
    for p in audits:
        d = json.loads(p.read_text())
        r = d["residual_terms"]
        lines.append("| " + " | ".join([
            p.stem.replace("_seed7", ""),
            fmt(r["direct"]["total_l2_relative_per_example_mean"]),
            fmt(r["das_coupled"]["total_l2_relative_per_example_mean"]),
            fmt(r["das_detached"]["total_l2_relative_per_example_mean"]),
        ]) + " |")
    lines.append("")
    lines.append("## R13.2 calibrated distribution")
    lines.append("")
    lines.append("| Run | Natural-natural Mahalanobis | DAS Mahalanobis | Excess | Natural-natural NN | DAS NN | Cond. source | Cond. target |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for p in dist:
        d = json.loads(p.read_text())
        lines.append("| " + " | ".join([
            p.stem.replace("_seed7", ""),
            fmt(d["natural_natural"]["mahalanobis_mean"]),
            fmt(d["das_natural"]["mahalanobis_mean"]),
            fmt(d["excess_mahalanobis"]),
            fmt(d["natural_natural"]["nearest_neighbour_mean"]),
            fmt(d["das_natural"]["nearest_neighbour_mean"]),
            fmt(d["conditional_distance_to_source_mean"]),
            fmt(d["conditional_distance_to_target_mean"]),
        ]) + " |")
    lines.append("")
    lines.append("All values are generated from `runs/r13_physics_fidelity/`; do not hand-edit.")
    (RUNS / "RESULTS.md").write_text("\n".join(lines))
    print(f"wrote {RUNS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
