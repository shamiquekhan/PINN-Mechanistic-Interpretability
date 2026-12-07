#!/usr/bin/env python3
"""Compare confirmatory and tagged replication cells."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.r11_paths import confirmatory_reports, replication_reports
RUNS = ROOT / "runs" / "r11_causal_alignment"


def cell_name(d):
    c = d["config"]
    return f"{c['pde']}_{c['arch']}"


def summarize(reports):
    cells = {}
    for r in reports:
        cells.setdefault(cell_name(r), []).append(r)
    out = {}
    for c, rs in cells.items():
        out[c] = {
            "n_seeds": len(rs),
            "das": float(np.mean([r["methods"]["das"]["field_error_mean"] for r in rs])),
            "random": float(np.mean([r["methods"]["random"]["field_error_mean"] for r in rs])),
            "pca": float(np.mean([r["methods"]["pca"]["field_error_mean"] for r in rs])),
            "sae": float(np.mean([r["methods"]["sae"]["field_error_mean"] for r in rs])),
            "probe": float(np.mean([r["methods"]["probe"]["field_error_mean"] for r in rs])),
            "verdicts": {v: sum(1 for r in rs if r["verdict"]["code"] == v)
                         for v in ("R11a", "R11b", "R11c")},
        }
    return out


def main():
    confirm = [json.loads(p.read_text()) for p in confirmatory_reports(RUNS)]
    repl = [json.loads(p.read_text()) for p in replication_reports(RUNS)]
    out = {
        "stage": "r11_replication_report",
        "confirmatory": summarize(confirm),
        "replication": summarize(repl),
        "replication_reports": len(repl),
    }
    (RUNS / "replication_report.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
