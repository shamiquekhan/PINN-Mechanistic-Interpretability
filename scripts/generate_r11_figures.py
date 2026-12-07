#!/usr/bin/env python3
"""Generate R11 figures from committed cell-table JSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "r11_causal_alignment"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "figures" / "generated").mkdir(parents=True, exist_ok=True)

METHODS = [("das", "DAS"), ("pca", "PCA"), ("sae", "SAE"),
           ("probe", "Probe"), ("random", "Random")]


def main() -> None:
    cells = json.loads((RUNS / "cell_table.json").read_text())
    names = sorted(cells)
    x = np.arange(len(names))
    width = 0.15
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    for i, (key, label) in enumerate(METHODS):
        vals = [cells[c]["methods"].get(key, {}).get("mean", np.nan) for c in names]
        ax.bar(x + (i - 2) * width, vals, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in names], fontsize=8)
    ax.set_ylabel("Counterfactual field error (lower is better)")
    ax.legend(ncol=5, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for path in (OUT / "r11_main.png", ROOT / "figures" / "generated" / "r11_main.png"):
        fig.savefig(path, dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    keys = ["das", "pca", "sae", "random"]
    labels = ["DAS", "PCA", "SAE", "Random"]
    vals = [np.nanmean([cells[c].get("residuals", {}).get(k, np.nan) for c in names])
            for k in keys]
    ax.bar(labels, vals)
    ax.set_ylabel("Counterfactual PDE residual (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for path in (OUT / "r11_physics.png", ROOT / "figures" / "generated" / "r11_physics.png"):
        fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote r11_main.png and r11_physics.png")


if __name__ == "__main__":
    main()
