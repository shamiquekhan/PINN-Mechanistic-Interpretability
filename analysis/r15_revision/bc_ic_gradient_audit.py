#!/usr/bin/env python3
"""Corrected BC/IC gradient audit (evaluation only, no training).

The original R13.5.3.2b audit built both the base boundary pass and the donor
activation at the *source* parameter.  The interchange therefore swapped an
activation with itself and the BC/IC gradient to the aligner was zero by
construction.  This script re-evaluates the audit with the correct
construction:

* base boundary/initial points use ``param_base``;
* donor boundary/initial points use ``param_src`` at the same coordinates;
* the hook interchanges the donor activation into the base pass.

It also records the old (identity) construction for comparison.  The saved
aligners are read-only; nothing under ``runs/`` is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import make_coordinate_sets_deterministic  # noqa: E402
from causal_alignment.counterfactual_dataset import sample_counterfactuals  # noqa: E402
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from causal_alignment.losses import relative_field_loss  # noqa: E402
from causal_alignment.physics_losses import (  # noqa: E402
    boundary_data,
    condition_loss,
    initial_data,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE,
    DTYPE,
    R11Config,
    _build_or_load_pinn,
    _build_pde,
    _train_dir,
)

BASE = ROOT / "runs" / "r14_replication"
OUT = ROOT / "analysis" / "r15_revision" / "diagnostics"
FAMILIES = ("burgers", "poisson", "allen_cahn")
ARCH = {"burgers": "fourier", "poisson": "tanh", "allen_cahn": "fourier"}
SEEDS = (7, 11, 22, 33, 42, 123)
INITS = (0, 1, 2)
BC_IC_SEED = 20261208


def _grad_norm(loss, params):
    grads = torch.autograd.grad(
        loss, list(params), retain_graph=True, allow_unused=True
    )
    total = loss.new_tensor(0.0)
    for g in grads:
        if g is not None:
            total = total + (g ** 2).sum()
    return float(torch.sqrt(total))


def _classify(loss, norm, rel):
    if float(loss) < 1e-8:
        return "hard_enforced"
    if norm < 1e-8:
        return "structurally_zero_or_disconnected"
    if rel < 0.01:
        return "weak_gradient"
    return "active_gradient"


def _matched_boundary(pde, base_params, src_params):
    g_base = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED)
    g_src = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED)
    z_base, y = boundary_data(pde, base_params, generator=g_base)
    z_src, _ = boundary_data(pde, src_params, generator=g_src)
    return z_base, z_src, y


def _matched_initial(pde, base_params, src_params):
    if pde.name == "parametric_poisson_1d":
        return None
    g_base = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED + 1)
    g_src = torch.Generator(device=DEVICE).manual_seed(BC_IC_SEED + 1)
    z_base, y = initial_data(pde, base_params, generator=g_base)
    z_src, _ = initial_data(pde, src_params, generator=g_src)
    return z_base, z_src, y


def _condition_grads(model, pde, aligner, cfg, z_base, z_src, y):
    h_src = capture_activation(model, z_src, cfg.layer_index, preserve_graph=True)
    hook = DASIntervention(aligner, h_src, hard=True, detach_source=False)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        pred = model(z_base)
    finally:
        handle.remove()
    loss = condition_loss(pred, y)
    return loss, _grad_norm(loss, aligner.parameters())


def audit_seed(family, seed):
    cfg = R11Config(pde=family, arch=ARCH[family], seed=seed)
    cfg = R11Config(**cfg.__dict__)
    ckpt = _train_dir(cfg) / "checkpoint.pt"
    if not ckpt.exists():
        print(f"skip {family} seed{seed}: no saved PINN checkpoint")
        return []
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    coords = make_coordinate_sets_deterministic(
        pde, 256 * 8, 64 * 8, 12 * 8, DEVICE, DTYPE, seed=seed + 600
    )
    train = sample_counterfactuals(
        pde, splits["train"], 256, 8, DEVICE, DTYPE,
        seed=seed + 11, coords=coords["train"],
    )
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    width = h_train.shape[1]
    rows = []
    for init in INITS:
        path = BASE / family / f"seed{seed}" / f"standard_raw_init{init}.pt"
        if not path.exists():
            continue
        aligner = DASAligner(
            width, k=cfg.k, boundless=cfg.boundless, init_seed=seed + 101 * init
        ).to(h_train.device, h_train.dtype)
        aligner.set_mean(h_train.mean(dim=0))
        aligner.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))

        # Field branch, using the training construction.
        zb = train.z_base.detach().clone().requires_grad_(True)
        ps = train.param_src
        zs = pde.make_input(zb[:, :pde.coord_dim], ps)
        h_s = capture_activation(model, zs, cfg.layer_index, preserve_graph=True)
        hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
        finally:
            handle.remove()
        field_loss = relative_field_loss(pred, train.y_cf)
        field_grad = _grad_norm(field_loss, aligner.parameters())

        z_bc_base, z_bc_src, y_bc = _matched_boundary(
            pde, train.param_base, train.param_src
        )
        bc_loss, bc_grad = _condition_grads(
            model, pde, aligner, cfg, z_bc_base, z_bc_src, y_bc
        )

        ic_loss = ic_grad = None
        init_pair = _matched_initial(pde, train.param_base, train.param_src)
        if init_pair is not None:
            z_ic_base, z_ic_src, y_ic = init_pair
            ic_loss, ic_grad = _condition_grads(
                model, pde, aligner, cfg, z_ic_base, z_ic_src, y_ic
            )

        # Old construction: both passes at the source parameter.
        z_old_base, z_old_src, y_old = _matched_boundary(
            pde, train.param_src, train.param_src
        )
        old_loss, old_grad = _condition_grads(
            model, pde, aligner, cfg, z_old_base, z_old_src, y_old
        )

        row = {
            "family": family,
            "seed": seed,
            "init": init,
            "field_loss": float(field_loss),
            "field_grad": field_grad,
            "bc_loss": float(bc_loss),
            "bc_grad": bc_grad,
            "bc_ratio": bc_grad / max(field_grad, 1e-12),
            "bc_class": _classify(bc_loss, bc_grad, bc_grad / max(field_grad, 1e-12)),
            "old_bc_loss": float(old_loss),
            "old_bc_grad": old_grad,
            "old_bc_ratio": old_grad / max(field_grad, 1e-12),
            "ic_loss": None if ic_loss is None else float(ic_loss),
            "ic_grad": ic_grad,
            "ic_ratio": None if ic_grad is None else ic_grad / max(field_grad, 1e-12),
            "ic_class": None if ic_loss is None else _classify(
                ic_loss, ic_grad, ic_grad / max(field_grad, 1e-12)
            ),
        }
        rows.append(row)
        print(
            f"{family} seed{seed} init{init}: field {field_grad:.3e} "
            f"bc {bc_grad:.3e} ({row['bc_ratio']:.3f}x) "
            f"old {old_grad:.3e} "
            + (f"ic {ic_grad:.3e} ({row['ic_ratio']:.3f}x)" if ic_grad is not None else "")
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="*", default=list(FAMILIES))
    args = parser.parse_args()
    rows = []
    for family in args.families:
        for seed in SEEDS:
            rows.extend(audit_seed(family, seed))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bc_ic_gradient_corrected.json").write_text(json.dumps(rows, indent=2))
    fields = list(rows[0])
    with (OUT / "bc_ic_gradient_corrected.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
