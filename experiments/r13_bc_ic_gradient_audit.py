"""R13.5.3.2b BC/IC gradient audit for Burgers.

Classifies boundary and initial-condition gradients at the three alignment
initializations.  A zero gradient is reported as a valid outcome, not forced.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.counterfactual_dataset import sample_counterfactuals, split_parameter_values  # noqa: E402
from causal_alignment.coordinate_sets import make_coordinate_sets  # noqa: E402
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from causal_alignment.losses import relative_field_loss  # noqa: E402
from causal_alignment.physics_losses import (  # noqa: E402
    boundary_data, condition_loss, initial_data, pde_raw_loss,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)

BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"


def _grads(loss, params):
    return torch.autograd.grad(loss, list(params), retain_graph=True, allow_unused=True)


def _norm(grads):
    total = None
    count = 0
    for g in grads:
        if g is not None:
            total = (g ** 2).sum() if total is None else total + (g ** 2).sum()
            count += int((g != 0).sum())
    return float(torch.sqrt(total)) if total is not None else 0.0, count


def _cos(a, b):
    if a is None or b is None:
        return None
    na = torch.sqrt(sum((g ** 2).sum() for g in a if g is not None))
    nb = torch.sqrt(sum((g ** 2).sum() for g in b if g is not None))
    dot = sum((ga * gb).sum() for ga, gb in zip(a, b) if ga is not None and gb is not None)
    return float(dot / (na * nb).clamp(min=1e-12))


def _losses(model, pde, aligner, zb, ps, y, cfg):
    zb = zb.detach().clone().requires_grad_(True)
    hook = DASIntervention(aligner, capture_activation(
        model, pde.make_input(zb[:, :pde.coord_dim], ps), cfg.layer_index,
        preserve_graph=True), hard=True, detach_source=False)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        pred = model(zb)
    finally:
        handle.remove()
    field = relative_field_loss(pred, y)
    pde_loss = pde_raw_loss(pde, pred, zb, ps)
    z_bc, y_bc = boundary_data(pde, ps)
    h_bc = capture_activation(model, z_bc, cfg.layer_index, preserve_graph=True)
    hook_bc = DASIntervention(aligner, h_bc, hard=True, detach_source=False)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook_bc)
    try:
        pred_bc = model(z_bc)
    finally:
        handle.remove()
    bc = condition_loss(pred_bc, y_bc)
    ic = initial_data(pde, ps)
    if ic is None:
        ic_loss = None
    else:
        z_ic, y_ic = ic
        h_ic = capture_activation(model, z_ic, cfg.layer_index, preserve_graph=True)
        hook_ic = DASIntervention(aligner, h_ic, hard=True, detach_source=False)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook_ic)
        try:
            pred_ic = model(z_ic)
        finally:
            handle.remove()
        ic_loss = condition_loss(pred_ic, y_ic)
    return {"field": field, "pde": pde_loss, "bc": bc, "ic": ic_loss}


def _classify(loss, norm, rel, cos_field):
    if float(loss) < 1e-8:
        return "hard_enforced"
    if norm < 1e-8:
        return "structurally_zero_or_disconnected"
    if rel < 0.01:
        return "weak_gradient"
    if cos_field is not None and cos_field < -0.5:
        return "conflicting_gradient"
    return "active_gradient"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="burgers")
    parser.add_argument("--arch", default="fourier")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--inits", type=int, default=3)
    args = parser.parse_args()
    cfg = R11Config(pde=args.pde, arch=args.arch, seed=args.seed)
    cfg = R11Config(**cfg.__dict__)
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    coords = make_coordinate_sets(pde, 256 * 8, 64 * 8, 12 * 8, DEVICE, DTYPE, seed=cfg.seed + 500)
    train = sample_counterfactuals(pde, splits["train"], 256, 8, DEVICE, DTYPE,
                                   seed=cfg.seed + 11, coords=coords["train"])
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    rows = []
    for i in range(args.inits):
        aligner = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                             init_seed=cfg.seed + 101 * i).to(h_train.device, h_train.dtype)
        aligner.set_mean(h_train.mean(dim=0))
        losses = _losses(model, pde, aligner, train.z_base, train.param_src, train.y_cf, cfg)
        grads = {k: _grads(v, aligner.parameters()) for k, v in losses.items() if v is not None}
        g_field, _ = _norm(grads["field"])
        for key in ("field", "pde", "bc", "ic"):
            if key not in grads:
                continue
            g, count = _norm(grads[key])
            rel = g / (g_field + 1e-12)
            cosf = _cos(grads[key], grads["field"])
            # Directional finite-difference check on a random unit direction.
            direction = [g if g is not None else torch.zeros_like(p)
                         for g, p in zip(grads[key], aligner.parameters())]
            dn = torch.sqrt(sum((x ** 2).sum() for x in direction)).clamp(min=1e-12)
            direction = [x / dn for x in direction]
            eps = 1e-4
            with torch.no_grad():
                for p, dir_part in zip(aligner.parameters(), direction):
                    p.add_(eps * dir_part)
            plus = _losses(model, pde, aligner, train.z_base, train.param_src, train.y_cf, cfg)[key]
            with torch.no_grad():
                for p, dir_part in zip(aligner.parameters(), direction):
                    p.add_(-2 * eps * dir_part)
            minus = _losses(model, pde, aligner, train.z_base, train.param_src, train.y_cf, cfg)[key]
            with torch.no_grad():
                for p, dir_part in zip(aligner.parameters(), direction):
                    p.add_(eps * dir_part)
            fd = float((plus - minus) / (2 * eps))
            dot = float(sum((g * dir_part).sum() for g, dir_part in zip(grads[key], direction) if g is not None))
            fd_err = abs(fd - dot) / max(abs(dot), abs(fd), 1e-8)
            rows.append({
                "init": i, "component": key,
                "loss": float(losses[key]),
                "grad_norm": g, "relative_to_field": rel,
                "cos_with_field": cosf,
                "nonzero_parameter_entries": count,
                "classification": _classify(losses[key], g, rel, cosf),
                "directional_fd": fd,
                "directional_autograd": dot,
                "directional_relative_error": fd_err,
            })
    out = BASE / f"{args.pde}_replication"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bc_ic_gradient_audit.json").write_text(json.dumps(rows, indent=2))
    with open(out / "bc_ic_gradient_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
