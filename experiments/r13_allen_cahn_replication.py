"""R13.5.3.2c matched Allen-Cahn replication with disjoint coordinate sets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import make_coordinate_sets  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, capture_activation  # noqa: E402
from causal_alignment.physics_losses import compute_scales  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)
from experiments.r13_physics_das import (  # noqa: E402
    _eval, _load_standard, _train,
)

OUT = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das" / "allen_cahn_replication"


def main():
    cfg = R11Config(pde="allen_cahn", arch="fourier", seed=7,
                    das_steps=2000, das_inits=3)
    cfg = R11Config(**cfg.__dict__)
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    coords = make_coordinate_sets(pde, 256 * 8, 64 * 8, 12 * 8,
                                  DEVICE, DTYPE, seed=cfg.seed + 600)
    train = sample_counterfactuals(pde, splits["train"], 256, 8, DEVICE, DTYPE,
                                   seed=cfg.seed + 11, coords=coords["train"])
    val = sample_counterfactuals(pde, splits["val"], 64, 8, DEVICE, DTYPE,
                                 seed=cfg.seed + 22, coords=coords["val"])
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                     DEVICE, DTYPE, seed=cfg.seed + 33,
                                     coords=coords["test"])
    standard, h_train = _load_standard(model, train, cfg)
    scales = compute_scales(model, pde, train.param_src[:128])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coordinate_manifest.json").write_text(json.dumps({
        "train_hash": coords["train_hash"],
        "val_hash": coords["val_hash"],
        "test_hash": coords["test_hash"],
        "n_train": int(coords["train"].shape[0]),
        "n_val": int(coords["val"].shape[0]),
        "n_test": int(coords["test"].shape[0]),
        "pde": "allen_cahn", "arch": "fourier", "seed": 7,
    }, indent=2))
    runs = []
    for i in range(3):
        init_seed = cfg.seed + 101 * i
        for mode, lam in (("standard_raw", 0.0), ("pde_off", 0.0), ("pde_norm", 0.01)):
            aligner = _train(model, pde, train, cfg, mode, "coupled", scales,
                             lam, 0.0, 0.0, init_seed, 2000)
            torch.save(aligner.state_dict(), OUT / f"{mode}_init{i}.pt")
            vm = _eval(model, pde, val, aligner, cfg, "coupled")
            tm = _eval(model, pde, test, aligner, cfg, "coupled")
            rec = {
                "stage": "r13_allen_cahn_replication",
                "init": i, "init_seed": init_seed, "mode": mode,
                "lambda_pde": lam, "source_path": "coupled",
                "scales": scales.as_dict(),
                "validation": vm, "test": tm,
                "coordinate_manifest": "coordinate_manifest.json",
            }
            runs.append(rec)
            (OUT / f"{mode}_init{i}.json").write_text(json.dumps(rec, indent=2, default=float))
    # Exact normalized equivalence for init 0.
    lam_eq = 1e-3 * scales.pde
    aligner = _train(model, pde, train, cfg, "pde_norm", "coupled", scales,
                     lam_eq, 0.0, 0.0, cfg.seed, 2000)
    vm = _eval(model, pde, val, aligner, cfg, "coupled")
    tm = _eval(model, pde, test, aligner, cfg, "coupled")
    rec = {"stage": "r13_allen_cahn_replication", "init": 0, "init_seed": cfg.seed,
           "mode": "pde_norm_equivalent", "lambda_pde": lam_eq,
           "source_path": "coupled", "scales": scales.as_dict(),
           "validation": vm, "test": tm}
    (OUT / "pde_norm_equivalent_init0.json").write_text(json.dumps(rec, indent=2, default=float))
    print(json.dumps(runs, indent=2, default=float))


if __name__ == "__main__":
    main()
