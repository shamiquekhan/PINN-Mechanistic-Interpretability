#!/usr/bin/env python3
"""Grounding checks for the R12 fidelity block."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r12_fidelity"
failures = 0


def fail(msg):
    global failures
    print(f"FAIL  {msg}")
    failures += 1


def main():
    reports = sorted((RUNS / "reports").glob("*.json"))
    metrics = sorted((RUNS / "metrics").glob("*.json"))
    if not reports:
        fail("no R12 direct-input reports")
    if not metrics:
        fail("no R12 distribution/path metrics")
    for p in reports:
        d = json.loads(p.read_text())
        for key in ("direct_vs_reference", "das_vs_reference", "das_vs_direct", "controls"):
            if key not in d:
                fail(f"{p}: missing {key}")
        for key in ("full_donor", "no_swap", "random", "shuffled_donor"):
            if key not in d.get("controls", {}):
                fail(f"{p}: missing control {key}")
        if not (0 <= d["direct_vs_reference"]["mean"] < 10):
            fail(f"{p}: implausible direct error")
    for p in metrics:
        d = json.loads(p.read_text())
        if p.name.startswith("distribution_"):
            for key in ("natural", "source", "das", "random"):
                if key not in d.get("methods", {}):
                    fail(f"{p}: missing distribution method {key}")
            if "classifier_natural_vs_das" not in d:
                fail(f"{p}: missing classifier")
        if p.name.startswith("path_"):
            if len(d.get("path", [])) < 5:
                fail(f"{p}: incomplete alpha path")
    summary = RUNS / "RESULTS.md"
    if not summary.exists():
        fail("RESULTS.md missing; run scripts/summarize_r12.py")
    if failures:
        print(f"\n{failures} R12 grounding failure(s)")
        return 1
    print(f"OK  {len(reports)} R12 reports and {len(metrics)} metric files grounded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
