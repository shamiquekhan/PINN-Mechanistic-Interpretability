"""Matched random-alignment control for R13.5.1 derivative metrics.

A random orthogonal basis uses the same intervention operator and source
activation as DAS.  It is a chance control, not a trained method.  The
fixed-basis operator detaches the donor, so derivative values are reported as
a chance diagnostic, not as a coupled-source fidelity estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.baselines import FixedBasisIntervention  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals,
)
from causal_alignment.das import capture_activation  # noqa: E402
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from causal_alignment.orthogonal import random_orthogonal  # noqa: E402
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "derivative_das"


def run_one(pde_name, arch, seed=7, tag="audit"):
    report = json.loads((ROOT / "runs" / "r11_causal_alignment" / "pinn" /
                         f"{pde_name}_{arch}_seed{seed}_{tag}" / "report.json").read_text())
    cfg = R11Config(**report["config"])
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    train = sample_counterfactuals(pde, splits["train"], cfg.n_train_pairs,
                                   cfg.n_train_coords, DEVICE, DTYPE, seed=cfg.seed + 11)
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), cfg.n_test_coords,
                                     DEVICE, DTYPE, seed=cfg.seed + 33)
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    q = random_orthogonal(d, seed=cfg.seed + 301, device=DEVICE, dtype=DTYPE)
    zb = test.z_base.detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], test.param_src)
    with torch.enable_grad():
        h_s = capture_activation(model, zs, cfg.layer_index)
        direct = model(zs)
        hook = FixedBasisIntervention(q, h_train.mean(dim=0), cfg.k, h_s)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
        finally:
            handle.remove()
        dp = field_derivatives(pred, zb, pde.coord_dim)
        dd = field_derivatives(direct, zb, pde.coord_dim)
        terms = residual_terms(pde, dp, zb, test.param_src)
        stats = residual_statistics(terms, pred)
        deriv = {
            k: float(torch.linalg.vector_norm(dp[k] - dd[k], dim=1).mean() /
                     torch.linalg.vector_norm(dd[k], dim=1).mean().clamp(min=1e-12))
            for k in ("u", "u_x", "u_t", "u_xx") if k in dp and k in dd
        }
        y = test.y_cf
        return {
            "pde": pde.name, "arch": arch, "seed": seed,
            "field_error_vs_reference": float(
                scaled_field_error(pred, y, y.pow(2).mean().sqrt()).mean()),
            "derivative_relative_errors": deriv,
            "pde_residual_per_example_mean": stats["total"]["per_example_relative_mean"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"random_control_{args.pde}_{args.arch}_seed{args.seed}.json").write_text(
        json.dumps(out, indent=2, default=float)
    )
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
