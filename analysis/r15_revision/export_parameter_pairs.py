#!/usr/bin/env python3
"""Export the R15 parameter-pair construction from the frozen split rule.

Evaluation only: this script reads the same deterministic split used by
``experiments/r11_das_pinn.py`` and writes supplementary CSVs. It does not
train, load a PINN, or touch ``runs/``.
"""
from __future__ import annotations

import csv
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = (
    ROOT / "paper" / "r15_fidelity" / "supplementary",
    ROOT / "paper" / "r15_tai_submission" / "supplementary",
)
FAMILIES = {
    "burgers": (0.01, 0.05),
    "poisson": (0.5, 1.5),
    "allen_cahn": (0.03, 0.08),
}
N_VALUES = 17
N_COORDS = 8
TRAIN_IDX = [0, 1, 2, 4, 6, 8, 10, 11, 12]


def split_indices() -> tuple[list[int], list[int], list[int]]:
    remaining = [i for i in range(N_VALUES) if i not in TRAIN_IDX]
    return TRAIN_IDX, remaining[::2], remaining[1::2]


def main() -> None:
    train_idx, val_idx, test_idx = split_indices()
    values_rows = []
    pair_rows = []
    for family, (lo, hi) in FAMILIES.items():
        values = torch.linspace(lo, hi, N_VALUES, dtype=torch.float32).tolist()
        train_lo = min(values[i] for i in train_idx)
        train_hi = max(values[i] for i in train_idx)
        for i, value in enumerate(values):
            split = "train" if i in train_idx else ("val" if i in val_idx else "test")
            values_rows.append({
                "family": family,
                "index": i,
                "value": f"{value:.6f}",
                "split": split,
                "in_train_range": int(train_lo <= value <= train_hi),
            })
        pair_id = 0
        for i in test_idx:
            for j in test_idx:
                if i == j:
                    continue
                both = int(train_lo <= values[i] <= train_hi
                           and train_lo <= values[j] <= train_hi)
                pair_rows.append({
                    "family": family,
                    "pair_id": pair_id,
                    "base_index": i,
                    "base_value": f"{values[i]:.6f}",
                    "source_index": j,
                    "source_value": f"{values[j]:.6f}",
                    "both_in_train_range": both,
                    "n_coords": N_COORDS,
                })
                pair_id += 1
    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        with (out / "parameter_values.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(values_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values_rows)
        with (out / "parameter_pairs.csv").open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pair_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(pair_rows)
    print(f"wrote {len(values_rows)} values and {len(pair_rows)} ordered pairs")


if __name__ == "__main__":
    main()
