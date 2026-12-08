#!/usr/bin/env python3
"""R14.7 analysis: architecture variant and intervention-layer sensitivity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r14_replication"
OUT = BASE / "statistics"
LAYER_SEEDS = (7, 33, 123)


def _load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def _median(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.median(vals)) if vals else None


def _summ(rows):
    if not rows:
        return None
    return {
        "n": len(rows),
        "median_delta_pde_rel": _median(rows, "delta_pde_rel"),
        "median_delta_field": _median(rows, "delta_field"),
        "median_delta_uxx_rel": _median(rows, "delta_uxx_rel"),
        "n_pde_improving": int(sum(r["delta_pde_rel"] < 0 for r in rows)),
    }


def main():
    arch = _load(BASE / "r14_7_arch" / "poisson_fourier" / "poisson" /
                 "analysis" / "summary.json")
    layers = {}
    for layer in (0, 1, 2):
        if layer == 1:
            p = BASE / "burgers" / "analysis_n6" / "summary.json"
            d = _load(p)
            rows = [r for r in (d or {}).get("per_checkpoint_primary", [])
                    if r["seed"] in LAYER_SEEDS]
        else:
            d = _load(BASE / "r14_7_layers" / f"layer{layer}" / "burgers" /
                      "analysis" / "summary.json")
            rows = (d or {}).get("per_checkpoint_primary", [])
        layers[layer] = {"rows": rows, "summary": _summ(rows)}

    rec = {
        "stage": "r14_7",
        "architecture": {
            "variant": "poisson_fourier",
            "rows": (arch or {}).get("per_checkpoint_primary", []),
            "summary": _summ((arch or {}).get("per_checkpoint_primary", [])),
            "primary_poisson_tanh": (arch or {}).get("primary"),
        },
        "layers_burgers_fourier": {
            str(l): {"rows": v["rows"], "summary": v["summary"]}
            for l, v in layers.items()},
        "note": ("Architecture/layer results are generalization checks; the "
                 "layer-1 primary is R14.2/R14.5. No layer is selected post hoc."),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r14_7_summary.json").write_text(json.dumps(rec, indent=2,
                                                       default=float))
    print(json.dumps({
        "architecture": rec["architecture"]["summary"],
        "layers": {l: v["summary"] for l, v in layers.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
