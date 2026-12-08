"""R14.4b: train the missing Allen-Cahn PINN checkpoints (seeds 11, 22).

Uses the exact training configuration stored in the frozen Allen-Cahn seed-7
checkpoint.  Trains into runs/r14_replication/allen_cahn/checkpoints/ so the
frozen R11 tree is untouched.  Applies the R14 checkpoint-quality gate on
independent deterministic coordinates and records full provenance.
"""
from __future__ import annotations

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

BASE = ROOT / "runs" / "r14_replication"
CONFIG_DIR = BASE / "configs"
OUT = BASE / "allen_cahn" / "checkpoints"
SEEDS = (11, 22)
GATE = {"field_error_scaled_max": 0.10, "pde_global_max": 0.20,
        "bc_max_abs_max": 0.20, "ic_max_abs_max": 0.20}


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
    z_ic, y_ic = initial_data(pde, test.param_src, generator=gen)
    with torch.no_grad():
        pic = model(z_ic)
        ic = float(condition_loss(pic, y_ic))
        ic_max = float((pic - y_ic).abs().max())
    return {
        "field_error_scaled_mean": float(field),
        "pde_global_relative_l2": rstats["total"]["global_relative_l2"],
        "pde_raw_mean_sq": rstats["total"]["raw_mean_sq"],
        "bc_loss": bc, "bc_max_abs": bc_max,
        "ic_loss": ic, "ic_max_abs": ic_max,
        "coordinate_hashes": {"train": coords["train_hash"],
                              "val": coords["val_hash"],
                              "test": coords["test_hash"]},
    }


def main():
    pde = make_parametric_pde("allen_cahn")
    splits = split_parameter_values(pde, n_values=17)
    for seed in SEEDS:
        cfg_path = CONFIG_DIR / f"allen_cahn_fourier_seed{seed}_train_config.json"
        payload = json.loads(cfg_path.read_text())
        recipe = payload["train_config"]
        cfg = PINNTrainConfig(**recipe)
        out_dir = OUT / f"allen_cahn_fourier_seed{seed}"
        result = train_parametric_pinn(
            pde, cfg, seed, DEVICE, DTYPE,
            val_params=splits["val"].tolist(), out_dir=out_dir)
        ckpt = out_dir / "checkpoint.pt"
        model = result.model
        quality = _quality(pde, model, splits, seed)
        gate_pass = (
            quality["field_error_scaled_mean"] <= GATE["field_error_scaled_max"]
            and quality["pde_global_relative_l2"] <= GATE["pde_global_max"]
            and quality["bc_max_abs"] <= GATE["bc_max_abs_max"]
            and quality["ic_max_abs"] <= GATE["ic_max_abs_max"]
        )
        provenance = {
            "stage": "r14_4b_train_allen_cahn",
            "family": "allen_cahn", "arch": "fourier", "seed": seed,
            "train_config": recipe,
            "train_config_sha256": _config_hash(recipe),
            "source_recipe": payload["source_recipe"],
            "checkpoint_sha256": _sha(ckpt),
            "best_val_error": result.best_val_error,
            "best_step": result.best_step,
            "wall_time_s": result.wall_time,
            "quality": quality,
            "quality_gate": GATE,
            "gate_pass": bool(gate_pass),
            "splits_test": [float(v) for v in splits["test"].reshape(-1)],
        }
        (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
        print(f"allen_cahn seed{seed}: gate_pass={gate_pass} "
              f"field={quality['field_error_scaled_mean']:.4f} "
              f"pde={quality['pde_global_relative_l2']:.4f}")


if __name__ == "__main__":
    main()
