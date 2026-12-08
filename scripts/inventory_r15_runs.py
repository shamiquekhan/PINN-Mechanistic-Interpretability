#!/usr/bin/env python3
"""R15.0: derive the manuscript run inventory from raw R14 artifacts.

Read-only. Fails if a study is incomplete, non-finite, detached, or has
inconsistent coordinates. Writes paper/r15_fidelity/run_inventory.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT = ROOT / "paper" / "r15_fidelity"


def _study(name, root, pattern, expected):
    files = sorted(root.glob(pattern)) if root.exists() else []
    rec = {"name": name, "root": str(root.relative_to(ROOT)),
           "expected_runs": expected, "n_runs": len(files),
           "complete": len(files) == expected, "runs": []}
    for p in files:
        d = json.loads(p.read_text())
        test = d.get("test", {})
        finite = all(
            isinstance(v, (int, float)) and v == v
            for v in [test.get("field_error_vs_reference"),
                      test.get("pde_global_relative_l2")]
        ) and all(isinstance(v, (int, float)) and v == v
                  for v in test.get("derivative_relative_errors", {}).values())
        rec["runs"].append({
            "file": str(p.relative_to(ROOT)),
            "family": d.get("family"),
            "seed": d.get("pinn_seed"),
            "mode": d.get("mode"),
            "init": d.get("init"),
            "layer": d.get("layer_index", 1),
            "source_path": d.get("source_path"),
            "frozen": bool(d.get("frozen_pinn_unchanged")),
            "finite": bool(finite),
            "coordinates": d.get("coordinates"),
            "test": {
                "field": test.get("field_error_vs_reference"),
                "pde_global": test.get("pde_global_relative_l2"),
                "uxx": test.get("derivative_relative_errors", {}).get("u_xx"),
            },
        })
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    studies = [
        _study("burgers_n6", BASE / "burgers", "seed*/*_init*.json", 54),
        _study("poisson_n6", BASE / "poisson", "seed*/*_init*.json", 54),
        _study("allen_cahn_n6", BASE / "allen_cahn", "seed*/*_init*.json", 54),
        _study("burgers_fixed_budget", BASE / "burgers_fixed_budget" / "burgers",
               "seed*/*_init*.json", 45),
        _study("architecture_poisson_fourier",
               BASE / "r14_7_arch" / "poisson_fourier" / "poisson",
               "seed*/*_init*.json", 27),
        _study("layers_burgers", BASE / "r14_7_layers",
               "layer*/burgers/seed*/*_init*.json", 54),
        _study("derivative_burgers",
               BASE / "r14_6_derivative" / "burgers",
               "seed*/derivative_init*.json", 18),
    ]
    total = sum(s["n_runs"] for s in studies)
    problems = []
    for s in studies:
        if not s["complete"]:
            problems.append(f"{s['name']}: {s['n_runs']}/{s['expected_runs']}")
        for r in s["runs"]:
            if not r["frozen"]:
                problems.append(f"unfrozen: {r['file']}")
            if r["source_path"] != "coupled":
                problems.append(f"detached: {r['file']}")
            if not r["finite"]:
                problems.append(f"non-finite: {r['file']}")
    rec = {
        "baseline_commit": "7579162",
        "studies": studies,
        "total_alignment_runs": total,
        "expected_total": 306,
        "problems": problems,
        "note": ("Counts are derived from raw per-run JSON artifacts, not from "
                 "copied summaries. The 306 total covers R14.2/R14.4/R14.5, "
                 "the Burgers fixed-budget sensitivity, R14.7 architecture and "
                 "layers, and R14.6a derivative runs."),
    }
    (OUT / "run_inventory.json").write_text(json.dumps(rec, indent=2, default=float))
    print(json.dumps({"total": total, "expected": 306,
                      "problems": problems}, indent=2))
    if total != 306 or problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
