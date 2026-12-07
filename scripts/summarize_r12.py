#!/usr/bin/env python3
"""Render the R12 fidelity summary from committed JSON artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r12_fidelity"


def fmt(x, d=3):
    try:
        if x is None or x != x:
            return "--"
        return f"{float(x):.{d}f}"
    except Exception:
        return "--"


def main():
    reports = sorted((RUNS / "reports").glob("*.json"))
    metrics = sorted((RUNS / "metrics").glob("*.json"))
    lines = ["# R12 fidelity results", ""]
    lines.append(f"Reports: {len(reports)}. Metrics: {len(metrics)}.")
    lines.append("")
    lines.append("## Direct-input counterfactual baseline")
    lines.append("")
    lines.append("| Run | E_direct | E_DAS | E_agreement | Direct residual | DAS residual |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for p in reports:
        d = json.loads(p.read_text())
        lines.append("| " + " | ".join([
            f"{d['pde']} {d['arch']} seed {d['seed']}",
            fmt(d["direct_vs_reference"]["mean"]),
            fmt(d["das_vs_reference"]["mean"]),
            fmt(d["das_vs_direct"]["mean"]),
            fmt(d["direct_vs_reference"].get("residual_mean")),
            fmt(d.get("das_residual_mean")),
        ]) + " |")
    lines.append("")
    lines.append("## Distribution audit")
    lines.append("")
    lines.append("| Run | Mahalanobis natural | Mahalanobis DAS | NN natural | NN DAS | DAS classifier AUC |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for p in metrics:
        if not p.name.startswith("distribution_"):
            continue
        d = json.loads(p.read_text())
        m = d["methods"]
        lines.append("| " + " | ".join([
            f"{d['pde']} {d['arch']}",
            fmt(m["natural"]["mahalanobis_mean"]),
            fmt(m["das"]["mahalanobis_mean"]),
            fmt(m["natural"]["nearest_neighbour_mean"]),
            fmt(m["das"]["nearest_neighbour_mean"]),
            fmt(d["classifier_natural_vs_das"]["roc_auc"]),
        ]) + " |")
    lines.append("")
    lines.append("## Intervention path")
    lines.append("")
    lines.append("| Run | alpha | Field error | Residual | Activation distance from target |")
    lines.append("| --- | --- | --- | --- | --- |")
    for p in metrics:
        if not p.name.startswith("path_"):
            continue
        d = json.loads(p.read_text())
        for row in d["path"]:
            lines.append("| " + " | ".join([
                f"{d['pde']} {d['arch']}",
                fmt(row["alpha"], 2),
                fmt(row["field_error_mean"]),
                fmt(row["residual_mean"]),
                fmt(row["activation_norm_change_from_target"]),
            ]) + " |")
    lines.append("")
    lines.append("All numbers are generated from `runs/r12_fidelity/`; do not hand-edit.")
    (RUNS / "RESULTS.md").write_text("\n".join(lines))
    print(f"wrote {RUNS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
