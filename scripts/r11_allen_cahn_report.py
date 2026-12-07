#!/usr/bin/env python3
"""Summarize the post-confirmatory Allen-Cahn extension."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r11_causal_alignment"


def main():
    reports = [json.loads(p.read_text()) for p in sorted((RUNS / "pinn").glob("allen_cahn_*/report.json"))]
    if not reports:
        raise SystemExit("no Allen-Cahn reports")
    methods = ["das", "pca", "sae", "probe", "random", "das_no_swap"]
    out = {
        "stage": "r11_allen_cahn_post_confirmatory",
        "n_reports": len(reports),
        "methods": {},
        "verdicts": {},
        "validation_error": {},
    }
    for m in methods:
        vals = [r["methods"][m]["field_error_mean"] for r in reports if m in r["methods"]]
        out["methods"][m] = {
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
    }
    for r in reports:
        out["verdicts"][r["config"]["seed"]] = r["verdict"]["code"]
        out["validation_error"][r["config"]["seed"]] = r["train_info"].get("best_val_error")
    (RUNS / "allen_cahn_report.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
