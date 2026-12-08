#!/usr/bin/env python3
"""Reconstruct and hash the coordinate draws used by the R13.5.3.2 Burgers pilot.

The pilot did not save its coordinate arrays or hashes.  Both draws are fully
deterministic from the documented seeds, so this script regenerates them and
records SHA-256 hashes for the reconciliation record.  It trains nothing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import hash_coords  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.parametric_pdes import make_parametric_pde  # noqa: E402

OUT = ROOT / "runs" / "r14_replication" / "audits"
DEVICE = torch.device("cpu")
DTYPE = torch.float32


def main() -> None:
    torch.manual_seed(7)
    pde = make_parametric_pde("burgers")
    splits = split_parameter_values(pde, n_values=17)
    seed = 7
    # R13.5.3.2 pilot defaults: n_train_pairs=256, n_train_coords=8,
    # n_test_coords=8; sample seed cfg.seed+11, enumerate seed cfg.seed+33.
    train = sample_counterfactuals(pde, splits["train"], 256, 8, DEVICE, DTYPE,
                                   seed=seed + 11)
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                     DEVICE, DTYPE, seed=seed + 33)
    rec = {
        "pde": "burgers",
        "seed": seed,
        "train": {
            "generator": "sample_counterfactuals(seed=18)",
            "coordinate_seed": seed + 11 + 991,
            "n_rows": int(train.coords.shape[0]),
            "coords_sha256": hash_coords(train.coords),
            "z_base_sha256": hash_coords(train.z_base),
        },
        "test": {
            "generator": "enumerate_counterfactuals(seed=40)",
            "coordinate_seed": seed + 33 + 17,
            "n_rows": int(test.coords.shape[0]),
            "coords_sha256": hash_coords(test.coords),
            "z_base_sha256": hash_coords(test.z_base),
        },
        "split_test_params": [float(v) for v in splits["test"].reshape(-1)],
        "note": ("Pilot coordinates are reproducible but were not saved and are "
                 "not reused by the matched replication. Pilot results remain "
                 "exploratory."),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r13_burgers_pilot_coordinates.json").write_text(
        json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
