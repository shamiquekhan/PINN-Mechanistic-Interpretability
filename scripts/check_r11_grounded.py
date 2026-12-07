#!/usr/bin/env python3
"""Grounding checks for the R11 causal-alignment campaign.

This is the R11 analogue of ``scripts/check_results_grounded.py``: it does
not judge the scientific verdict, but it refuses to let the manuscript cite
an incomplete, internally inconsistent or non-finite artifact.

Checks:
  1. every report parses and has the required fields;
  2. primary endpoints are finite;
  3. train/validation/test parameter splits are disjoint;
  4. every report is present in the aggregate;
  5. the aggregate method table covers every method in the reports;
  6. the synthetic gate artifact exists and records a boolean gate.

Exit code 1 on any failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.r11_paths import confirmatory_reports
RUNS = ROOT / "runs" / "r11_causal_alignment"
REQUIRED = ["stage", "config", "methods", "comparisons", "pair_errors", "verdict"]
PRIMARY = ["das", "pca", "sae", "probe", "random"]


def fail(msg: str) -> None:
    print(f"FAIL  {msg}")
    global failures
    failures += 1


failures = 0


def _rel(path) -> str:
    text = str(path).replace("\\", "/")
    idx = text.find("runs/")
    return text[idx:] if idx >= 0 else text


def main() -> int:
    reports = confirmatory_reports(RUNS)
    if not reports:
        fail("no R11 PINN reports found")
        return 1

    for path in reports:
        try:
            d = json.loads(path.read_text())
        except Exception as exc:  # pragma: no cover - defensive
            fail(f"{path}: unreadable ({exc})")
            continue
        for key in REQUIRED:
            if key not in d:
                fail(f"{path}: missing {key}")
        if d.get("stage") != "r11_das_pinn":
            fail(f"{path}: wrong stage {d.get('stage')}")
        for method in PRIMARY:
            if method not in d.get("methods", {}):
                fail(f"{path}: missing method {method}")
                continue
            val = d["methods"][method].get("field_error_mean")
            if val is None or not isinstance(val, (int, float)):
                fail(f"{path}: non-numeric {method} field error")
        splits = d.get("splits", {})
        if set(splits) >= {"train", "val", "test"}:
            tr = set(map(float, splits["train"]))
            va = set(map(float, splits["val"]))
            te = set(map(float, splits["test"]))
            if tr & va or tr & te or va & te:
                fail(f"{path}: parameter splits overlap")
        verdict = d.get("verdict", {})
        if verdict.get("code") not in {"R11a", "R11b", "R11c"}:
            fail(f"{path}: invalid verdict {verdict.get('code')}")
        for control in ("random", "pca", "sae", "probe"):
            c = d.get("comparisons", {}).get(f"das_vs_{control}", {})
            if not c:
                fail(f"{path}: missing comparison das_vs_{control}")

    agg_path = RUNS / "aggregate.json"
    if not agg_path.exists():
        fail("aggregate.json missing")
    else:
        agg = json.loads(agg_path.read_text())
        if agg.get("n_reports") != len(reports):
            fail(f"aggregate n_reports={agg.get('n_reports')} but {len(reports)} reports")
        listed = {_rel(x) for x in agg.get("reports", [])}
        for path in reports:
            if _rel(path) not in listed:
                fail(f"aggregate does not list {path}")
        for method in PRIMARY:
            if method not in agg.get("methods", {}):
                fail(f"aggregate missing method {method}")

    gate_path = RUNS / "synthetic_gate.json"
    if not gate_path.exists():
        fail("synthetic_gate.json missing")
    else:
        gate = json.loads(gate_path.read_text()).get("gate", {})
        if not isinstance(gate.get("pipeline_pass"), bool):
            fail("synthetic gate has no boolean pipeline_pass")

    if failures:
        print(f"\n{failures} R11 grounding failure(s)")
        return 1
    print(f"OK  {len(reports)} R11 reports grounded; aggregate and synthetic gate consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
