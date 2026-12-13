#!/usr/bin/env python3
"""Grounding gate for the R15.1 results/figures package."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "paper" / "r15_fidelity"
failures = 0


def fail(m):
    global failures
    failures += 1
    print(f"FAIL  {m}")


def main():
    inv = P / "run_inventory.json"
    if not inv.exists():
        fail("run_inventory.json missing")
    else:
        d = json.loads(inv.read_text())
        if d.get("total_alignment_runs") != 306 or d.get("problems"):
            fail("run inventory is not 306 clean runs")
    em = P / "evidence_matrix.csv"
    if not em.exists():
        fail("evidence_matrix.csv missing")
    else:
        rows = list(csv.DictReader(open(em)))
        if len(rows) < 20:
            fail(f"evidence matrix too small: {len(rows)}")
    for t in ("configurations", "metrics", "cross_pde_main",
              "cross_pde_agreement", "objective_ablation", "margin_sensitivity",
              "architecture_results", "layer_results", "derivative_results",
              "solver_validation", "controls"):
        p = P / "tables" / f"{t}.tex"
        if not p.exists() or p.stat().st_size < 50:
            fail(f"table missing/empty: {t}")
    for f in ("architecture_overview", "field_counterfactuals", "derivative_fidelity",
              "activation_distribution", "cross_pde_effects", "layer_sensitivity"):
        p = P / "figures" / f"{f}.pdf"
        if not p.exists() or p.stat().st_size < 1000:
            fail(f"figure missing/empty: {f}")
    for c in ("per_checkpoint_cross_pde", "per_checkpoint_derivative",
              "architecture_layers", "fixed_budget", "distribution",
              "checkpoint_quality"):
        p = P / "supplementary" / f"{c}.csv"
        if not p.exists() or p.stat().st_size < 50:
            fail(f"supplementary missing: {c}")
    if not (P / "main.pdf").exists():
        fail("main.pdf missing")
    for rel in ("publication/figure_to_data.csv", "publication/table_to_data.csv"):
        if not (ROOT / rel).exists():
            fail(f"{rel} missing")
    if failures:
        print(f"\n{failures} R15 grounding failure(s)")
        return 1
    print("OK  R15.1 figures, tables, supplementary and evidence matrix grounded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
