#!/usr/bin/env python3
"""Summarize the R13.5.3.2c Allen-Cahn replication."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das" / "allen_cahn_replication"


def fmt(x, d=4):
    try:
        if x is None or x != x:
            return "--"
        return f"{float(x):.{d}f}"
    except Exception:
        return "--"


def main():
    recs = {}
    for p in RUNS.glob("*_init*.json"):
        if p.name.endswith("equivalent_init0.json"):
            continue
        d = json.loads(p.read_text())
        recs[(d["mode"], d["init"])] = d
    lines = ["# R13.5.3.2c Allen-Cahn replication", ""]
    lines.append("| Init | Mode | Field (val) | PDE/val | Field (test) | PDE/test | u_xx/test |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for (mode, init), d in sorted(recs.items()):
        v, t = d["validation"], d["test"]
        lines.append("| " + " | ".join([
            str(init), mode,
            fmt(v["field_error_vs_reference"]),
            fmt(v["pde_per_example_relative_mean"]),
            fmt(t["field_error_vs_reference"]),
            fmt(t["pde_per_example_relative_mean"]),
            fmt(t["derivative_relative_errors"].get("u_xx")),
        ]) + " |")
    lines.append("")
    # Paired per-init test differences.
    lines.append("## Paired test differences (standard - candidate)")
    lines.append("")
    lines.append("| Init | Field delta | PDE delta | u_xx delta |")
    lines.append("| --- | --- | --- | --- |")
    deltas = []
    for i in range(3):
        s = recs.get(("standard_raw", i))
        c = recs.get(("pde_norm", i))
        if not s or not c:
            continue
        ds = s["test"]; dc = c["test"]
        fd = ds["field_error_vs_reference"] - dc["field_error_vs_reference"]
        pd = ds["pde_per_example_relative_mean"] - dc["pde_per_example_relative_mean"]
        xd = (ds["derivative_relative_errors"].get("u_xx", float("nan")) -
              dc["derivative_relative_errors"].get("u_xx", float("nan")))
        deltas.append((fd, pd, xd))
        lines.append(f"| {i} | {fmt(fd)} | {fmt(pd)} | {fmt(xd)} |")
    if deltas:
        arr = np.asarray(deltas)
        lines += ["", "| Statistic | Field delta | PDE delta | u_xx delta |", "| --- | --- | --- | --- |"]
        for name, fn in (("median", np.nanmedian), ("min", np.nanmin), ("max", np.nanmax)):
            vals = fn(arr, axis=0)
            lines.append(f"| {name} | {fmt(vals[0])} | {fmt(vals[1])} | {fmt(vals[2])} |")
    lines.append("")
    lines.append("Positive delta means candidate has lower error (standard minus candidate).")
    (RUNS / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (RUNS / "summary.json").write_text(json.dumps({
        "runs": [d for d in recs.values()],
        "paired_deltas": deltas,
    }, indent=2, default=float))
    print(f"wrote {RUNS / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
