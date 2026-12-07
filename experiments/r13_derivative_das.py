"""R13.5.1: derivative-aware DAS.

Standard DAS is preserved as a frozen baseline.  This method adds a
model-faithful derivative objective: the intervened field's derivatives must
match the direct source-parameter forward pass at the same coordinates.

Total objective:

    L = L_interchange + lambda_deriv * L_deriv

where L_interchange is the R11 field + PDE + CL objective and L_deriv is
normalized mean-squared agreement of u, u_x, u_t (where applicable) and u_xx
against the direct PINN counterfactual.  The source branch is coupled to the
same differentiable coordinate tensor; it is not detached.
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
from causal_alignment.losses import (  # noqa: E402
    counterfactual_latent_loss, normalized_residual_loss, relative_field_loss,
)
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from causal_alignment.residual_metrics import (  # noqa: E402
    field_derivatives, residual_statistics, residual_terms,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "derivative_das"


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


def _scales(model, pde, train, cfg, n=256):
    zb = train.z_base[:n].detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], train.param_src[:n])
    u = model(zs)
    d = field_derivatives(u, zb, pde.coord_dim)
    return {k: float((v ** 2).mean()) + 1e-8 for k, v in d.items() if k != "u"} | {
        "u": float((u ** 2).mean()) + 1e-8
    }


def _deriv_loss(pred, direct, zb, pde, scales, weights):
    dp = field_derivatives(pred, zb, pde.coord_dim)
    dd = field_derivatives(direct, zb, pde.coord_dim)
    terms = {}
    total = pred.new_tensor(0.0)
    for key, weight in weights.items():
        if key not in dp or key not in dd:
            continue
        val = ((dp[key] - dd[key]) ** 2).mean() / scales[key]
        terms[key] = float(val.detach())
        total = total + weight * val
    return total, terms


def _train(model, pde, train, cfg, scales, lambda_deriv, init_seed, steps=None):
    steps = steps or cfg.das_steps
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligner = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                         init_seed=init_seed).to(h_train.device, h_train.dtype)
    aligner.set_mean(h_train.mean(dim=0))
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n = train.z_base.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(init_seed + 551)
    weights = {"u": 1.0, "u_x": 1.0, "u_t": 1.0, "u_xx": 1.0}
    for step in range(steps):
        idx = torch.randint(0, n, (min(cfg.das_batch, n),), generator=gen).to(train.z_base.device)
        zb = train.z_base[idx].detach().clone().requires_grad_(True)
        ps = train.param_src[idx]
        y = train.y_cf[idx]
        zs = pde.make_input(zb[:, :pde.coord_dim], ps)
        with torch.enable_grad():
            _, inter = model(zs, return_intermediates=True)
            h_s = inter[cfg.layer_index]
            direct = model(zs)
            hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
            handle = model.acts[cfg.layer_index].register_forward_hook(hook)
            try:
                pred = model(zb)
                h_cf = hook.last_hidden
                res = pde.residual_from_output(pred, zb, ps)
            finally:
                handle.remove()
            field = relative_field_loss(pred, y)
            pde_loss = normalized_residual_loss(res, pred)
            cl = counterfactual_latent_loss(h_cf, h_s.mean(dim=0, keepdim=True))
            deriv, dterms = _deriv_loss(pred, direct, zb, pde, scales, weights)
        loss = field + cfg.lambda_pde * pde_loss + cfg.epsilon_cl * cl + lambda_deriv * deriv
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
    return aligner


def _evaluate(model, pde, test, aligner, cfg, h_train, standard=False):
    zb = test.z_base.detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], test.param_src)
    with torch.enable_grad():
        _, inter = model(zs, return_intermediates=True)
        h_s = inter[cfg.layer_index]
        direct = model(zs)
        hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
        finally:
            handle.remove()
        dp = field_derivatives(pred, zb, pde.coord_dim)
        dd = field_derivatives(direct, zb, pde.coord_dim)
        terms = residual_terms(pde, dp, zb, test.param_src)
        rstats = residual_statistics(terms, pred)
        y = test.y_cf
        scale = y.pow(2).mean().sqrt()
        dscale = direct.pow(2).mean().sqrt()
        deriv_errors = {}
        for key in ("u", "u_x", "u_t", "u_xx"):
            if key in dp and key in dd:
                deriv_errors[key] = float(
                    torch.linalg.vector_norm(dp[key] - dd[key], dim=1).mean() /
                    torch.linalg.vector_norm(dd[key], dim=1).mean().clamp(min=1e-12)
                )
    return {
        "field_error_vs_reference": float(scaled_field_error(pred, y, scale).mean()),
        "agreement_with_direct": float(scaled_field_error(pred, direct, dscale).mean()),
        "derivative_relative_errors": deriv_errors,
        "pde_residual_per_example_mean": rstats["total"]["per_example_relative_mean"],
        "pde_residual_global_l2": rstats["total"]["global_relative_l2"],
    }


def run_one(pde_name, arch, seed=7, tag="audit", lambda_deriv=1.0, steps=None, init_seed=1200):
    report_path = ROOT / "runs" / "r11_causal_alignment" / "pinn" / f"{pde_name}_{arch}_seed{seed}_{tag}" / "report.json"
    report = json.loads(report_path.read_text())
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
    standard, h_train = _load_standard(model, train, cfg)
    order = np.argsort([r["field_error_mean"] for r in report["das_per_init"]])
    std = standard[int(order[len(order) // 2])]
    scales = _scales(model, pde, train, cfg)
    deriv_aligner = _train(model, pde, train, cfg, scales, lambda_deriv,
                           init_seed=cfg.seed + init_seed, steps=steps)
    return {
        "stage": "r13_derivative_das",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "lambda_deriv": lambda_deriv,
        "init_seed": init_seed,
        "scales": scales,
        "standard": _evaluate(model, pde, test, std, cfg, h_train, True),
        "derivative_das": _evaluate(model, pde, test, deriv_aligner, cfg, h_train),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    parser.add_argument("--lambda-deriv", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--init-seed", type=int, default=1200)
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag, args.lambda_deriv, args.steps, args.init_seed)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{args.pde}_{args.arch}_seed{args.seed}_lambda{args.lambda_deriv}_init{args.init_seed}.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
