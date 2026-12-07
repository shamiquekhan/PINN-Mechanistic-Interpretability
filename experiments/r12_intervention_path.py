"""R12.3: intervention-strength path for a DAS subspace.

Interpolate the exchanged subspace from alpha=0 (target) to alpha=1 (source):

    h(alpha) = Q^T[(I - alpha P_k) Q h_t + alpha P_k Q h_s].

At each alpha, compare the intervened field with the reference field at the
interpolated physical parameter, and measure the PDE residual and activation
distance.  The goal is to see whether the causal effect follows a physically
interpretable path rather than an abrupt off-manifold jump.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r12_fidelity"


def _load_aligners(model, train_set, cfg):
    h_train = capture_activation(model, train_set.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligners = []
    for i in range(cfg.das_inits):
        path = _out_dir(cfg) / "aligners" / f"init_{i}.pt"
        if not path.exists():
            continue
        a = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                       init_seed=cfg.seed + 101 * i).to(h_train.device, h_train.dtype)
        a.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        a.set_mean(h_train.mean(dim=0))
        aligners.append(a)
    return aligners, h_train


def _residual_norm(model, pde, z, param, hook, layer):
    z = z.detach().clone().requires_grad_(True)
    handle = model.acts[layer].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            u = model(z)
            r = pde.residual_from_output(u, z, param)
    finally:
        handle.remove()
    r = r.detach()
    return torch.linalg.vector_norm(r, dim=1) / torch.linalg.vector_norm(u.detach(), dim=1).clamp(min=1e-8)


def run_one(pde_name, arch, seed, tag="audit", alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    report_path = ROOT / "runs" / "r11_causal_alignment" / "pinn" / f"{pde_name}_{arch}_seed{seed}_{tag}" / "report.json"
    report = json.loads(report_path.read_text())
    cfg = R11Config(**report["config"])
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_set = sample_counterfactuals(
        pde, splits["train"], cfg.n_train_pairs, cfg.n_train_coords,
        DEVICE, DTYPE, seed=cfg.seed + 11,
    )
    test = enumerate_counterfactuals(
        pde, splits["test"].tolist(), cfg.n_test_coords,
        DEVICE, DTYPE, seed=cfg.seed + 33,
    )
    aligners, h_train = _load_aligners(model, train_set, cfg)
    order = np.argsort([r["field_error_mean"] for r in report["das_per_init"]])
    main_i = int(order[len(order) // 2])
    aligner = aligners[main_i]

    h_t = capture_activation(model, test.z_base, cfg.layer_index)
    h_s = capture_activation(model, test.z_src, cfg.layer_index)
    with torch.no_grad():
        u_target = model(test.z_base)
        u_direct = model(test.z_src)
    target_scale = u_target.pow(2).mean().sqrt()
    direct_scale = u_direct.pow(2).mean().sqrt()

    rows = []
    for alpha in alphas:
        hook = DASIntervention(aligner, h_s, hard=True, strength=alpha)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            with torch.no_grad():
                pred = model(test.z_base)
        finally:
            handle.remove()
        p_alpha = (1 - alpha) * test.param_base + alpha * test.param_src
        y_alpha = pde.counterfactual_field(test.coords, p_alpha)
        scale_alpha = y_alpha.pow(2).mean().sqrt()
        field = scaled_field_error(pred, y_alpha, scale_alpha)
        residual = _residual_norm(
            model, pde, test.z_base, p_alpha,
            DASIntervention(aligner, h_s, hard=True, strength=alpha),
            cfg.layer_index,
        )
        h_int = hook.last_hidden.detach()
        rows.append({
            "alpha": alpha,
            "field_error_mean": float(field.mean()),
            "field_error_ci": [float(field.mean() - 1.96 * field.std() / np.sqrt(field.numel())),
                               float(field.mean() + 1.96 * field.std() / np.sqrt(field.numel()))],
            "residual_mean": float(residual.mean()),
            "activation_norm_change_from_target": float(
                ((h_int - h_t).norm(dim=1) / h_t.norm(dim=1).clamp(min=1e-8)).mean()
            ),
            "activation_norm_change_from_source": float(
                ((h_int - h_s).norm(dim=1) / h_s.norm(dim=1).clamp(min=1e-8)).mean()
            ),
            "agreement_with_target": float(
                scaled_field_error(pred, u_target, target_scale).mean()
            ),
            "agreement_with_direct": float(
                scaled_field_error(pred, u_direct, direct_scale).mean()
            ),
        })
    return {
        "stage": "r12_intervention_path",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "main_das_init": main_i,
        "alphas": list(alphas),
        "path": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag)
    (RUNS / "metrics").mkdir(parents=True, exist_ok=True)
    path = RUNS / "metrics" / f"path_{args.pde}_{args.arch}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
