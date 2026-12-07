#!/usr/bin/env python3
"""Summarize the R13.5.2 distribution-DAS pilot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "distribution_das"


def main():
    rows = []
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text())
        if "mode" in d and "metrics" in d:
            rows.append(d)
    groups = {}
    for r in rows:
        key = (r["pde"], r["arch"], r["mode"], r["lambda_dist"])
        groups.setdefault(key, []).append(r)
    summary = {}
    for (pde, arch, mode, lam), rs in sorted(groups.items()):
        std = rs[0]["standard_reference"]
        vals = [r["metrics"] for r in rs]
        summary[f"{pde}_{arch}_{mode}_lambda{lam}"] = {
            "n_inits": len(rs),
            "standard": std,
            "method_median": {
                "field_error_vs_reference": float(np.median([v["field_error_vs_reference"] for v in vals])),
                "agreement_with_direct": float(np.median([v["agreement_with_direct"] for v in vals])),
                "pde_residual_per_example_mean": float(np.median([v["pde_residual_per_example_mean"] for v in vals])),
                "mahalanobis_mean": float(np.median([v["mahalanobis_mean"] for v in vals])),
                "conditional_distance_to_source": float(np.median([v["conditional_distance_to_source"] for v in vals])),
                "derivative_relative_errors": {
                    k: float(np.median([v["derivative_relative_errors"][k] for v in vals]))
                    for k in vals[0]["derivative_relative_errors"]
                },
            },
        }
    (RUNS / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# R13.5.2 distribution-DAS summary", ""]
    lines.append("| Cell | Mode | lambda | inits | Field | Agreement | u_xx | PDE residual | Mahalanobis | Cond. source |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, s in summary.items():
        stem, lam = key.rsplit("_lambda", 1)
        cell, mode = stem.rsplit("_", 1)
        m = s["method_median"]
        lines.append("| " + " | ".join([
            cell, mode, lam, str(s["n_inits"]),
            f"{m['field_error_vs_reference']:.4f}",
            f"{m['agreement_with_direct']:.4f}",
            f"{m['derivative_relative_errors'].get('u_xx', float('nan')):.4f}",
            f"{m['pde_residual_per_example_mean']:.4f}",
            f"{m['mahalanobis_mean']:.4f}",
            f"{m['conditional_distance_to_source']:.4f}",
        ]) + " |")
    # Standard reference rows (same evaluation for each cell).
    lines.append("")
    lines.append("## Standard reference")
    lines.append("")
    lines.append("| Cell | Field | Agreement | u_xx | PDE residual | Mahalanobis | Cond. source |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    seen = set()
    for (pde, arch, mode, lam), rs in sorted(groups.items()):
        stem = f"{pde}_{arch}"
        if stem in seen:
            continue
        seen.add(stem)
        st = rs[0]["standard_reference"]
        lines.append("| " + " | ".join([
            stem, f"{st['field_error_vs_reference']:.4f}",
            f"{st['agreement_with_direct']:.4f}",
            f"{st['derivative_relative_errors'].get('u_xx', float('nan')):.4f}",
            f"{st['pde_residual_per_example_mean']:.4f}",
            f"{st['mahalanobis_mean']:.4f}",
            f"{st['conditional_distance_to_source']:.4f}",
        ]) + " |")
    (RUNS / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RUNS / 'SUMMARY.md'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
