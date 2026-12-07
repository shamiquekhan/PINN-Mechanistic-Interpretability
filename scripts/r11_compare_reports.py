#!/usr/bin/env python3
"""Compare a clean-room R11 report with the committed confirmatory report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: r11_compare_reports.py REFERENCE CANDIDATE OUT")
    ref = json.loads(Path(sys.argv[1]).read_text())
    cand = json.loads(Path(sys.argv[2]).read_text())
    rows = {}
    ok = True
    for method in ("das", "pca", "sae", "probe", "random"):
        a = ref["methods"][method]["field_error_mean"]
        b = cand["methods"][method]["field_error_mean"]
        rel = abs(a - b) / max(abs(a), 1e-12)
        passed = bool(rel < 0.25)
        ok = ok and passed
        rows[method] = {"reference": a, "cleanroom": b,
                        "relative_difference": rel, "within_25pct": passed}
    out = {
        "reference": str(sys.argv[1]),
        "candidate": str(sys.argv[2]),
        "reference_verdict": ref["verdict"]["code"],
        "cleanroom_verdict": cand["verdict"]["code"],
        "verdict_match": ref["verdict"]["code"] == cand["verdict"]["code"],
        "methods": rows,
        "pass": bool(ok),
    }
    Path(sys.argv[3]).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
