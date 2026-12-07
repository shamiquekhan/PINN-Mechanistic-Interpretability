#!/usr/bin/env python3
"""Write a shared per-family manifest for the R13.5.3.2b/c/d replications.

The manifest records the frozen PINN checkpoint, optimizer and stopping
configuration, coordinate hashes, normalization scales and the list of run
artifacts so every metric file can be traced to one declared configuration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"
PINN = ROOT / "runs" / "r11_causal_alignment" / "pinn"

FAMILIES = {
    "burgers": ("burgers_fourier_seed7", "fourier"),
    "allen_cahn": ("allen_cahn_fourier_seed7", "fourier"),
    "poisson": ("poisson_tanh_seed7", "tanh"),
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    for family, (pinn_name, arch) in FAMILIES.items():
        d = BASE / f"{family}_replication"
        if not d.exists():
            continue
        manifest = json.loads((d / "coordinate_manifest.json").read_text())
        ckpt = PINN / pinn_name / "checkpoint.pt"
        rec = next(iter(sorted(d.glob("standard_raw_init0.json"))), None)
        scales = json.loads(rec.read_text()).get("scales") if rec else None
        run_ids = sorted(p.stem for p in d.glob("*_init*.json"))
        out = {
            "stage": "r13_5_3_2_matched_replication",
            "family": family,
            "pde": manifest["pde"],
            "arch": arch,
            "pinn_seed": manifest["seed"],
            "source_path": "coupled",
            "pinn_checkpoint": str(ckpt.relative_to(ROOT)),
            "pinn_checkpoint_sha256": _sha(ckpt) if ckpt.exists() else None,
            "optimizer": {"name": "Adam", "lr": 3e-3,
                          "scheduler": "CosineAnnealingLR", "clip_grad_norm": 1.0},
            "steps": 2000,
            "alignment_init_seeds": [7 + 101 * i for i in range(3)],
            "modes": ["standard_raw", "pde_off", "pde_norm"],
            "lambda_pde": 0.01,
            "lambda_bc": 0.0,
            "lambda_ic": 0.0,
            "scales": scales,
            "coordinates": {
                "train_hash": manifest["train_hash"],
                "val_hash": manifest["val_hash"],
                "test_hash": manifest["test_hash"],
                "n_train": manifest["n_train"],
                "n_val": manifest["n_val"],
                "n_test": manifest["n_test"],
            },
            "run_ids": run_ids,
            "baseline_commit": "9cb6c49",
            "bc_ic_training_included": False,
            "bc_ic_reason": "weak-gradient classification (see bc_ic_gradient_audit.json)",
        }
        (d / "manifest.json").write_text(json.dumps(out, indent=2))
        print(f"{family}: wrote manifest.json ({len(run_ids)} runs)")


if __name__ == "__main__":
    main()
