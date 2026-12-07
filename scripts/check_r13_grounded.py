#!/usr/bin/env python3
"""Grounding checks for the R13 physics-fidelity audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r13_physics_fidelity"
failures = 0


def fail(msg):
    global failures
    failures += 1
    print(f"FAIL  {msg}")


def main():
    audits = sorted((RUNS / "autograd").glob("*.json"))
    dist = sorted((RUNS / "distribution").glob("*.json"))
    if len(audits) < 3:
        fail(f"expected 3 autograd audits, found {len(audits)}")
    if len(dist) < 3:
        fail(f"expected 3 distribution audits, found {len(dist)}")
    for p in audits:
        d = json.loads(p.read_text())
        g = d.get("gate", {})
        if not g.get("pass"):
            fail(f"{p}: gate not passed")
        for key in ("full_donor_values", "no_swap_values", "synthetic",
                    "finite_difference", "full_donor_derivatives",
                    "no_swap_derivatives"):
            if key not in g:
                fail(f"{p}: missing gate field {key}")
        if "residual_terms" not in d or "derivative_differences" not in d:
            fail(f"{p}: missing residual/derivative data")
    for p in dist:
        d = json.loads(p.read_text())
        for key in ("natural_natural", "das_natural", "excess_mahalanobis",
                    "conditional_distance_to_source_mean",
                    "conditional_distance_to_target_mean"):
            if key not in d:
                fail(f"{p}: missing {key}")
    recon = RUNS / "reconciliation" / "reconstruction.json"
    if not recon.exists():
        fail("reconciliation artifact missing")
    else:
        r = json.loads(recon.read_text())
        if not all(v.get("match") for v in r.get("historical_comparisons", {}).values()):
            fail("reconciliation historical comparisons do not all match")
    if not (RUNS / "manifests" / "environment.json").exists():
        fail("environment capture missing")
    if not (RUNS / "RESULTS.md").exists():
        fail("RESULTS.md missing; run scripts/summarize_r13.py")
    if failures:
        print(f"\n{failures} R13 grounding failure(s)")
        return 1
    print(f"OK  {len(audits)} R13 autograd audits and {len(dist)} distribution audits grounded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
