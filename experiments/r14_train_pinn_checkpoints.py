"""R14.5: train additional PINN checkpoints with the frozen family recipes.

Uses the exact training configuration stored in the seed-7 checkpoint of the
requested family, writes into runs/r14_replication/{family}/checkpoints/ and
applies the R14 checkpoint-quality gate on device-independent coordinates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import (  # noqa: E402
    make_coordinate_sets_deterministic,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, split_parameter_values,
)
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from causal_alignment.parametric_pdes import make_parametric_pde  # noqa: E402
from causal_alignment.physics_losses import (  # noqa: E402
    boundary_data, condition_loss, initial_data,
)
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from causal_alignment.train_pinn import (  # noqa: E402
    PINNTrainConfig, train_parametric_pinn,
)
from experiments.r11_das_pinn import DEVICE, DTYPE  # noqa: E402

PINN = ROOT / "runs" / "r11_causal_alignment" / "pinn"
BASE = ROOT / "runs" / "r14_replication"
ARCH = {"burgers": "fourier", "poisson": "tanh", "allen_cahn": "fourier"}
GATES = {
    "burgers": {"field": 0.12, "pde": 0.40, "bc": 0.20, "ic": 0.25},
    "poisson": {"field": 0.10, "pde": 0.12, "bc": 0.30, "ic": None},
    "allen_cahn": {"field": 0.10, "pde": 0.20, "bc": 0.20, "ic": 0.20},
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def _quality(pde, model, splits, seed):
    coords = make_coordinate_sets_deterministic(pde, 256 * 8, 64 * 8, 12 * 8,
                                                DEVICE, DTYPE, seed=seed + 600)
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                     DEVICE, DTYPE, seed=seed + 33,
                                     coords=coords["test"])
    z = test.z_src.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        pred = model(z)
        deriv = field_derivatives(pred, z, pde.coord_dim)
        rstats = residual_statistics(
            residual_terms(pde, deriv, z, test.param_src), pred)
    field = scaled_field_error(pred.detach(), test.y_cf,
                               test.y_cf.pow(2).mean().sqrt()).mean()
    gen = torch.Generator(device=test.param_src.device).manual_seed(20261208)
    z_bc, y_bc = boundary_data(pde, test.param_src, generator=gen)
    with torch.no_grad():
        pbc = model(z_bc)
        bc = float(condition_loss(pbc, y_bc))
        bc_max = float((pbc - y_bc).abs().max())
    ic = initial_data(pde, test.param_src, generator=gen)
    ic_loss = ic_max = None
    if ic is not None:
        z_ic, y_ic = ic
        with torch.no_grad():
            pic = model(z_ic)
            ic_loss = float(condition_loss(pic, y_ic))
            ic_max = float((pic - y_ic).abs().max())
    return {
        "field_error_scaled_mean": float(field),
        "pde_global_relative_l2": rstats["total"]["global_relative_l2"],
        "pde_raw_mean_sq": rstats["total"]["raw_mean_sq"],
        "bc_loss": bc, "bc_max_abs": bc_max,
        "ic_loss": ic_loss, "ic_max_abs": ic_max,
        "coordinate_hashes": {"train": coords["train_hash"],
                              "val": coords["val_hash"],
                              "test": coords["test_hash"]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="allen_cahn",
                    choices=["burgers", "poisson", "allen_cahn"])
    ap.add_argument("--seeds", default="33")
    args = ap.parse_args()
    family = args.family
    arch = ARCH[family]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    recipe_ckpt = PINN / f"{family}_{arch}_seed7" / "checkpoint.pt"
    recipe = torch.load(recipe_ckpt, map_location="cpu",
                        weights_only=True)["config"]
    pde = make_parametric_pde(family)
    splits = split_parameter_values(pde, n_values=17)
    out_root = BASE / family / "checkpoints"
    out_root.mkdir(parents=True, exist_ok=True)
    gate = GATES[family]
    for seed in seeds:
        cfg = PINNTrainConfig(**recipe)
        out_dir = out_root / f"{family}_{arch}_seed{seed}"
        result = train_parametric_pinn(
            pde, cfg, seed, DEVICE, DTYPE,
            val_params=splits["val"].tolist(), out_dir=out_dir)
        ckpt = out_dir / "checkpoint.pt"
        quality = _quality(pde, result.model, splits, seed)
        gate_pass = (
            quality["field_error_scaled_mean"] <= gate["field"]
            and quality["pde_global_relative_l2"] <= gate["pde"]
            and quality["bc_max_abs"] <= gate["bc"]
            and (gate["ic"] is None or quality["ic_max_abs"] <= gate["ic"])
        )
        prov = {
            "stage": "r14_5_train_checkpoint",
            "family": family, "arch": arch, "seed": seed,
            "train_config": recipe,
            "train_config_sha256": _config_hash(recipe),
            "source_recipe": str(recipe_ckpt.relative_to(ROOT)),
            "checkpoint_sha256": _sha(ckpt),
            "best_val_error": result.best_val_error,
            "best_step": result.best_step,
            "wall_time_s": result.wall_time,
            "quality": quality,
            "quality_gate": gate,
            "gate_pass": bool(gate_pass),
            "splits_test": [float(v) for v in splits["test"].reshape(-1)],
        }
        (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2))
        print(f"{family} seed{seed}: gate_pass={gate_pass} "
              f"field={quality['field_error_scaled_mean']:.4f} "
              f"pde={quality['pde_global_relative_l2']:.4f}")


if __name__ == "__main__":
    main()
