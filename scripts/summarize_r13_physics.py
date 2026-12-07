#!/usr/bin/env python3
"""Summarize the R13.5.3.2 physics-aware DAS pilot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"


def main():
    rows = []
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("stage") == "r13_physics_das" and "metrics" in d:
            rows.append(d)
    groups = {}
    for r in rows:
        key = (r["pde"], r["arch"], r["mode"], r["source_path"],
               r["lambda_pde"], r["lambda_bc"], r["lambda_ic"])
        groups.setdefault(key, []).append(r)
    summary = {}
    for key, rs in sorted(groups.items()):
        mets = [r["metrics"] for r in rs]
        med = {
            "field_error_vs_reference": float(np.median([m["field_error_vs_reference"] for m in mets])),
            "agreement_with_direct": float(np.median([m["agreement_with_direct"] for m in mets])),
            "pde_per_example_relative_mean": float(np.median([m["pde_per_example_relative_mean"] for m in mets])),
            "pde_global_relative_l2": float(np.median([m["pde_global_relative_l2"] for m in mets])),
            "pde_raw_mean_sq": float(np.median([m["pde_raw_mean_sq"] for m in mets])),
            "bc_loss": float(np.median([m["bc_loss"] for m in mets])),
            "ic_loss": (None if mets[0]["ic_loss"] is None
                        else float(np.median([m["ic_loss"] for m in mets]))),
            "u_xx": float(np.median([m["derivative_relative_errors"].get("u_xx", float("nan"))
                                     for m in mets])),
        }
        summary["|".join(str(x) for x in key)] = {
            "n_inits": len(rs),
            "standard": rs[0]["standard_reference"],
            "metrics_median": med,
            "effective_raw_lambda_pde": rs[0].get("effective_raw_lambda_pde"),
            "all": [r["metrics"] for r in rs],
        }
    (RUNS / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# R13.5.3.2 physics-aware DAS summary", ""]
    lines.append("| PDE | Mode | source | lambda_P | lambda_BC | lambda_IC | inits | Field | Agreement | u_xx | PDE/ex | PDE/global | BC | IC |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, s in summary.items():
        pde, arch, mode, source, lp, lb, li = key.split("|")
        m = s["metrics_median"]
        lines.append("| " + " | ".join([
            pde.replace("parametric_", "").replace("_1d", ""),
            mode, source, lp, lb, li, str(s["n_inits"]),
            f"{m['field_error_vs_reference']:.4f}",
            f"{m['agreement_with_direct']:.4f}",
            f"{m['u_xx']:.4f}",
            f"{m['pde_per_example_relative_mean']:.4f}",
            f"{m['pde_global_relative_l2']:.4f}",
            f"{m['bc_loss']:.5f}",
            "--" if m["ic_loss"] is None else f"{m['ic_loss']:.5f}",
        ]) + " |")
    (RUNS / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {RUNS / 'SUMMARY.md'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
