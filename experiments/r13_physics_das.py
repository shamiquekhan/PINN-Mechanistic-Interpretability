"""R13.5.3.1 physics-aware DAS runner (implementation; no training executed).

Configurations
--------------
standard_raw : exact R11 objective, raw PDE coefficient 1e-3, detached source
pde_norm     : normalized/reweighted PDE, no BC/IC
pde_bc       : normalized PDE + BC
pde_ic       : normalized PDE + IC
physics      : normalized PDE + BC + IC
pde_off      : no PDE term (ablation)

The PDE term is always the single existing counterfactual residual.  Scale
normalization uses fixed direct-source statistics; it is never estimated on
the test set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals,
)
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from causal_alignment.losses import (  # noqa: E402
    counterfactual_latent_loss, relative_field_loss,
)
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from causal_alignment.physics_losses import (  # noqa: E402
    PhysicsScales, boundary_data, compute_scales, condition_loss,
    effective_raw_lambda, initial_data, pde_raw_loss, physics_loss,
    standard_loss,
)
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"


def _load_standard(model, train, cfg):
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligners = []
    for i in range(cfg.das_inits):
        p = _out_dir(cfg) / "aligners" / f"init_{i}.pt"
        if not p.exists():
            continue
        a = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                       init_seed=cfg.seed + 101 * i).to(h_train.device, h_train.dtype)
        a.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
        a.set_mean(h_train.mean(dim=0))
        aligners.append(a)
    return aligners, h_train


def _grad_norm(loss, parameters):
    grads = torch.autograd.grad(loss, list(parameters), retain_graph=True,
                                allow_unused=True)
    total = loss.new_tensor(0.0)
    for g in grads:
        if g is not None:
            total = total + (g ** 2).sum()
    return float(torch.sqrt(total))


def _source_h(model, z, cfg, preserve_graph):
    return capture_activation(model, z, cfg.layer_index,
                              preserve_graph=preserve_graph)


def _train(model, pde, train, cfg, mode, source_path, scales: PhysicsScales,
           lambda_pde, lambda_bc, lambda_ic, init_seed, steps,
           log_component_grads=False):
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligner = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                         init_seed=init_seed).to(h_train.device, h_train.dtype)
    aligner.set_mean(h_train.mean(dim=0))
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n = train.z_base.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(init_seed + 881)
    preserve = source_path == "coupled"
    for step in range(steps):
        idx = torch.randint(0, n, (min(cfg.das_batch, n),), generator=gen).to(train.z_base.device)
        zb = train.z_base[idx].detach().clone().requires_grad_(True)
        ps = train.param_src[idx]
        y = train.y_cf[idx]
        zs = pde.make_input(zb[:, :pde.coord_dim], ps)
        h_s = _source_h(model, zs, cfg, preserve)
        hook = DASIntervention(aligner, h_s, hard=True, detach_source=not preserve)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
            h_cf = hook.last_hidden
        finally:
            handle.remove()
        field = relative_field_loss(pred, y)
        pde_raw = pde_raw_loss(pde, pred, zb, ps)
        cl = counterfactual_latent_loss(h_cf, h_s.mean(dim=0, keepdim=True).detach())

        bc_raw = None
        ic_raw = None
        if mode in ("pde_bc", "physics", "bc_only"):
            z_bc, y_bc = boundary_data(pde, ps)
            h_bc = _source_h(model, z_bc, cfg, preserve)
            hook_bc = DASIntervention(aligner, h_bc, hard=True, detach_source=not preserve)
            handle = model.acts[cfg.layer_index].register_forward_hook(hook_bc)
            try:
                pred_bc = model(z_bc)
            finally:
                handle.remove()
            bc_raw = condition_loss(pred_bc, y_bc)
        if mode in ("pde_ic", "physics", "ic_only"):
            ic = initial_data(pde, ps)
            if ic is not None:
                z_ic, y_ic = ic
                h_ic = _source_h(model, z_ic, cfg, preserve)
                hook_ic = DASIntervention(aligner, h_ic, hard=True, detach_source=not preserve)
                handle = model.acts[cfg.layer_index].register_forward_hook(hook_ic)
                try:
                    pred_ic = model(z_ic)
                finally:
                    handle.remove()
                ic_raw = condition_loss(pred_ic, y_ic)

        if mode == "standard_raw":
            terms = standard_loss(field, pde_raw, cl, cfg.lambda_pde, cfg.epsilon_cl)
        elif mode == "pde_off":
            terms = physics_loss(field, pde_raw, scales.pde, None, None, None, None,
                                 cl, lambda_pde=0.0, lambda_bc=0.0, lambda_ic=0.0,
                                 epsilon_cl=cfg.epsilon_cl)
        else:
            lam_bc = lambda_bc if bc_raw is not None else 0.0
            lam_ic = lambda_ic if ic_raw is not None else 0.0
            terms = physics_loss(field, pde_raw, scales.pde, bc_raw, scales.bc,
                                 ic_raw, scales.ic, cl,
                                 lambda_pde=lambda_pde,
                                 lambda_bc=lam_bc, lambda_ic=lam_ic,
                                 epsilon_cl=cfg.epsilon_cl)
        loss = terms["total"]
        if log_component_grads and step % cfg.log_every == 0:
            terms["grad_norm_field"] = _grad_norm(terms["field"], aligner.parameters())
            pde_term = terms.get("pde_normalized", terms.get("pde_raw"))
            terms["grad_norm_pde"] = _grad_norm(pde_term, aligner.parameters())
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
    return aligner


def _eval(model, pde, test, aligner, cfg, source_path, bc_ic_seed=None):
    bc_gen = None
    if bc_ic_seed is not None:
        bc_gen = torch.Generator(device=test.param_src.device).manual_seed(bc_ic_seed)
    zb = test.z_base.detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], test.param_src)
    preserve = source_path == "coupled"
    h_s = _source_h(model, zs, cfg, preserve)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=not preserve)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            pred = model(zb)
    finally:
        handle.remove()
    with torch.enable_grad():
        direct = model(zs)
        dp = field_derivatives(pred, zb, pde.coord_dim)
        dd = field_derivatives(direct, zb, pde.coord_dim)
        rstats = residual_statistics(residual_terms(pde, dp, zb, test.param_src), pred)
    y = test.y_cf
    deriv = {
        k: float(torch.linalg.vector_norm(dp[k] - dd[k], dim=1).mean() /
                 torch.linalg.vector_norm(dd[k], dim=1).mean().clamp(min=1e-12))
        for k in ("u", "u_x", "u_t", "u_xx") if k in dp and k in dd
    }
    # BC/IC diagnostics under the source parameter.
    z_bc, y_bc = boundary_data(pde, test.param_src, generator=bc_gen)
    h_bc = _source_h(model, z_bc, cfg, preserve)
    hook_bc = DASIntervention(aligner, h_bc, hard=True, detach_source=not preserve)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook_bc)
    try:
        with torch.no_grad():
            pred_bc = model(z_bc)
            bc = condition_loss(pred_bc, y_bc)
            bc_max_abs = float((pred_bc - y_bc).abs().max())
            bc_mean_abs = float((pred_bc - y_bc).abs().mean())
    finally:
        handle.remove()
    ic = initial_data(pde, test.param_src, generator=bc_gen)
    ic_val = None
    ic_max_abs = None
    ic_mean_abs = None
    if ic is not None:
        z_ic, y_ic = ic
        h_ic = _source_h(model, z_ic, cfg, preserve)
        hook_ic = DASIntervention(aligner, h_ic, hard=True, detach_source=not preserve)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook_ic)
        try:
            with torch.no_grad():
                pred_ic = model(z_ic)
                ic_val = condition_loss(pred_ic, y_ic)
                ic_max_abs = float((pred_ic - y_ic).abs().max())
                ic_mean_abs = float((pred_ic - y_ic).abs().mean())
        finally:
            handle.remove()
    return {
        "field_error_vs_reference": float(scaled_field_error(pred, y, y.pow(2).mean().sqrt()).mean()),
        "agreement_with_direct": float(scaled_field_error(pred, direct, direct.pow(2).mean().sqrt()).mean()),
        "derivative_relative_errors": deriv,
        "pde_per_example_relative_mean": rstats["total"]["per_example_relative_mean"],
        "pde_global_relative_l2": rstats["total"]["global_relative_l2"],
        "pde_raw_mean_sq": rstats["total"]["raw_mean_sq"],
        "bc_loss": float(bc),
        "bc_max_abs": bc_max_abs,
        "bc_mean_abs": bc_mean_abs,
        "ic_loss": None if ic_val is None else float(ic_val),
        "ic_max_abs": ic_max_abs,
        "ic_mean_abs": ic_mean_abs,
    }


def run_one(pde_name, arch, seed=7, tag="audit", mode="physics",
            source_path="coupled", lambda_pde=0.0, lambda_bc=0.0,
            lambda_ic=0.0, init_seed=1200, steps=2000,
            log_component_grads=False):
    report = json.loads((ROOT / "runs" / "r11_causal_alignment" / "pinn" /
                         f"{pde_name}_{arch}_seed{seed}_{tag}" / "report.json").read_text())
    cfg = R11Config(**report["config"])
    pde = _build_pde(cfg)
    model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    train = sample_counterfactuals(pde, splits["train"], cfg.n_train_pairs,
                                   cfg.n_train_coords, DEVICE, DTYPE, seed=cfg.seed + 11)
    test = enumerate_counterfactuals(pde, splits["test"].tolist(), cfg.n_test_coords,
                                     DEVICE, DTYPE, seed=cfg.seed + 33)
    standard, h_train = _load_standard(model, train, cfg)
    order = sorted(range(len(standard)),
                   key=lambda i: report["das_per_init"][i]["field_error_mean"])
    std = standard[order[len(order) // 2]]
    scales = compute_scales(model, pde, train.param_src[:128])
    aligner = _train(model, pde, train, cfg, mode, source_path, scales,
                     lambda_pde, lambda_bc, lambda_ic, cfg.seed + init_seed,
                     steps, log_component_grads)
    after = model.state_dict()
    frozen_unchanged = all(torch.equal(before[k], after[k]) for k in before)
    return {
        "stage": "r13_physics_das",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "mode": mode,
        "source_path": source_path,
        "lambda_pde": lambda_pde,
        "lambda_bc": lambda_bc,
        "lambda_ic": lambda_ic,
        "init_seed": init_seed,
        "scales": scales.as_dict(),
        "effective_raw_lambda_pde": effective_raw_lambda(lambda_pde, scales.pde),
        "frozen_pinn_unchanged": frozen_unchanged,
        "metrics": _eval(model, pde, test, aligner, cfg, source_path),
        "standard_reference": _eval(model, pde, test, std, cfg, "detached"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    parser.add_argument("--mode", default="physics",
                        choices=["standard_raw", "pde_off", "pde_norm", "pde_bc",
                                 "pde_ic", "physics", "bc_only", "ic_only"])
    parser.add_argument("--source-path", default="coupled",
                        choices=["coupled", "detached"])
    parser.add_argument("--lambda-pde", type=float, default=0.0)
    parser.add_argument("--lambda-bc", type=float, default=0.0)
    parser.add_argument("--lambda-ic", type=float, default=0.0)
    parser.add_argument("--init-seed", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--log-component-grads", action="store_true")
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag, args.mode,
                  args.source_path, args.lambda_pde, args.lambda_bc,
                  args.lambda_ic, args.init_seed, args.steps,
                  args.log_component_grads)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / (f"{args.pde}_{args.arch}_seed{args.seed}_{args.mode}_"
                   f"{args.source_path}_lp{args.lambda_pde}_lb{args.lambda_bc}_"
                   f"li{args.lambda_ic}_init{args.init_seed}.json")
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
