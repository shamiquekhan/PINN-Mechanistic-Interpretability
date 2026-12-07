#!/usr/bin/env python3
"""Summarize the R13.5.1 derivative-DAS pilot across initializations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "derivative_das"


def main():
    rows = []
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text())
        if "lambda_deriv" in d and "standard" in d and "derivative_das" in d:
            rows.append(d)
    groups = {}
    for r in rows:
        key = (r["pde"], r["arch"], r["lambda_deriv"])
        groups.setdefault(key, []).append(r)
    summary = {}
    for (pde, arch, lam), rs in sorted(groups.items()):
        std = rs[0]["standard"]
        dv = [r["derivative_das"] for r in rs]
        summary[f"{pde}_{arch}_lambda{lam}"] = {
            "n_inits": len(rs),
            "standard": std,
            "derivative_median": {
                "field_error_vs_reference": float(np.median([d["field_error_vs_reference"] for d in dv])),
                "agreement_with_direct": float(np.median([d["agreement_with_direct"] for d in dv])),
                "pde_residual_per_example_mean": float(np.median([d["pde_residual_per_example_mean"] for d in dv])),
                "derivative_relative_errors": {
                    k: float(np.median([d["derivative_relative_errors"][k] for d in dv]))
                    for k in dv[0]["derivative_relative_errors"]
                },
            },
            "derivative_all": dv,
        }
    (RUNS / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# R13.5.1 derivative-DAS summary", ""]
    lines.append("| Cell | lambda | inits | Method | Field | Agreement | u_x | u_t | u_xx | PDE residual |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, s in summary.items():
        pde_arch, lam = key.rsplit("_lambda", 1)
        st = s["standard"]
        dm = s["derivative_median"]
        lines.append("| " + " | ".join([
            pde_arch, lam, str(s["n_inits"]), "Standard",
            f"{st['field_error_vs_reference']:.4f}", f"{st['agreement_with_direct']:.4f}",
            f"{st['derivative_relative_errors'].get('u_x', float('nan')):.4f}",
            f"{st['derivative_relative_errors'].get('u_t', float('nan')):.4f}",
            f"{st['derivative_relative_errors'].get('u_xx', float('nan')):.4f}",
            f"{st['pde_residual_per_example_mean']:.4f}",
        ]) + " |")
        lines.append("| " + " | ".join([
            pde_arch, lam, str(s["n_inits"]), "Derivative (median)",
            f"{dm['field_error_vs_reference']:.4f}", f"{dm['agreement_with_direct']:.4f}",
            f"{dm['derivative_relative_errors'].get('u_x', float('nan')):.4f}",
            f"{dm['derivative_relative_errors'].get('u_t', float('nan')):.4f}",
            f"{dm['derivative_relative_errors'].get('u_xx', float('nan')):.4f}",
            f"{dm['pde_residual_per_example_mean']:.4f}",
        ]) + " |")
    (RUNS / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RUNS / 'SUMMARY.md'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
