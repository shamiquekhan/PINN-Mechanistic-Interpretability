#!/usr/bin/env python3
"""Deterministic BC/IC re-evaluation of the R13.5.3.2b/c saved aligners.

The training and test PDE coordinates are deterministic and hashed.  Boundary
and initial-condition *evaluation* points are drawn from fixed domains; the
main runner used the global RNG for those draws, so this script recomputes
them with fixed generators and a declared seed.  Metrics other than ``bc_loss``
and ``ic_loss`` are unchanged by the generator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import make_coordinate_sets  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals,
)
from causal_alignment.das import DASAligner, capture_activation  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)
from experiments.r13_physics_das import _eval  # noqa: E402

BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"
BC_IC_SEED = 20261208


def main() -> None:
    for family in ("burgers", "allen_cahn", "poisson"):
        d = BASE / f"{family}_replication"
        if not (d / "coordinate_manifest.json").exists():
            continue
        arch = "tanh" if family == "poisson" else "fourier"
        cfg = R11Config(pde=family, arch=arch, seed=7,
                        das_steps=2000, das_inits=3)
        cfg = R11Config(**cfg.__dict__)
        pde = _build_pde(cfg)
        model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        coords = make_coordinate_sets(pde, 256 * 8, 64 * 8, 12 * 8,
                                      DEVICE, DTYPE, seed=cfg.seed + 600)
        test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                         DEVICE, DTYPE, seed=cfg.seed + 33,
                                         coords=coords["test"])
        h = capture_activation(model, test.z_base, cfg.layer_index)
        width = h.shape[1]
        out = {}
        for init in range(3):
            init_seed = cfg.seed + 101 * init
            for mode in ("standard_raw", "pde_off", "pde_norm"):
                pt = d / f"{mode}_init{init}.pt"
                if not pt.exists():
                    continue
                aligner = DASAligner(width, k=cfg.k, boundless=cfg.boundless,
                                     init_seed=init_seed).to(h.device, h.dtype)
                aligner.load_state_dict(torch.load(pt, map_location=DEVICE,
                                                   weights_only=True))
                metrics = _eval(model, pde, test, aligner, cfg, "coupled",
                                bc_ic_seed=BC_IC_SEED)
                out[f"{mode}_init{init}"] = {
                    "bc_loss": metrics["bc_loss"],
                    "bc_max_abs": metrics["bc_max_abs"],
                    "bc_mean_abs": metrics["bc_mean_abs"],
                    "ic_loss": metrics["ic_loss"],
                    "ic_max_abs": metrics["ic_max_abs"],
                    "ic_mean_abs": metrics["ic_mean_abs"],
                    "bc_ic_generator_seed": BC_IC_SEED,
                }
        (d / "bc_ic_deterministic.json").write_text(
            json.dumps(out, indent=2, default=float))
        print(f"{family}: wrote bc_ic_deterministic.json ({len(out)} runs)")


if __name__ == "__main__":
    main()
