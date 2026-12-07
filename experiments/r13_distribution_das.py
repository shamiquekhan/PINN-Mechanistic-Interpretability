"""R13.5.2: distribution-aware DAS.

Two separately labelled methods:

* ``cl``  — a CL-inspired centroid regularizer.  This is NOT claimed to be an
  exact reproduction of the published Counterfactual Latent objective.
* ``mmd`` — a conditional RBF-MMD comparator.

Standard DAS remains frozen.  The base objective is the R11 field + PDE + CL
objective.  ``cl`` replaces the small base CL term with a stronger centroid
term; ``mmd`` keeps the base objective and adds conditional MMD.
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
    enumerate_counterfactuals, sample_counterfactuals,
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

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "distribution_das"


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


def _mmd_rbf(x, y):
    z = torch.cat([x, y], dim=0)
    d = torch.cdist(z, z)
    pos = d[d > 0]
    bw = torch.median(pos).clamp(min=1e-6) if pos.numel() else x.new_tensor(1.0)
    k = torch.exp(-d ** 2 / (2 * bw ** 2))
    n, m = x.shape[0], y.shape[0]
    kxx = k[:n, :n].mean()
    kyy = k[n:, n:].mean()
    kxy = k[:n, n:].mean()
    return kxx + kyy - 2 * kxy


def _conditional_mmd(h_cf, h_s, param_src, n_bins=4):
    p = param_src.reshape(-1)
    if p.numel() < 8:
        return _mmd_rbf(h_cf, h_s)
    qs = torch.quantile(p, torch.linspace(0, 1, n_bins + 1, device=p.device)[1:-1])
    bins = torch.bucketize(p, qs)
    vals = []
    for b in torch.unique(bins).tolist():
        mask = bins == b
        if int(mask.sum()) >= 4:
            vals.append(_mmd_rbf(h_cf[mask], h_s[mask]))
    return torch.stack(vals).mean() if vals else _mmd_rbf(h_cf, h_s)


def _train(model, pde, train, cfg, mode, lambda_dist, init_seed, steps):
    h_train = capture_activation(model, train.z_base, cfg.layer_index)
    d = h_train.shape[1]
    aligner = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                         init_seed=init_seed).to(h_train.device, h_train.dtype)
    aligner.set_mean(h_train.mean(dim=0))
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n = train.z_base.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(init_seed + 771)
    for step in range(steps):
        idx = torch.randint(0, n, (min(cfg.das_batch, n),), generator=gen).to(train.z_base.device)
        zb = train.z_base[idx].detach().clone().requires_grad_(True)
        ps = train.param_src[idx]
        y = train.y_cf[idx]
        zs = pde.make_input(zb[:, :pde.coord_dim], ps)
        h_s = capture_activation(model, zs, cfg.layer_index)
        hook = DASIntervention(aligner, h_s, hard=True, detach_source=True)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
            h_cf = hook.last_hidden
            res = pde.residual_from_output(pred, zb, ps)
        finally:
            handle.remove()
        field = relative_field_loss(pred, y)
        pde_loss = normalized_residual_loss(res, pred)
        cl_centroid = counterfactual_latent_loss(h_cf, h_s.mean(dim=0, keepdim=True))
        if mode == "standard":
            loss = field + cfg.lambda_pde * pde_loss + cfg.epsilon_cl * cl_centroid
        elif mode == "cl":
            loss = field + cfg.lambda_pde * pde_loss + lambda_dist * cl_centroid
        elif mode == "mmd":
            loss = (field + cfg.lambda_pde * pde_loss
                    + cfg.epsilon_cl * cl_centroid
                    + lambda_dist * _conditional_mmd(h_cf, h_s, ps))
        else:
            raise ValueError(mode)
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
    return aligner


def _eval(model, pde, test, aligner, cfg, h_train):
    zb = test.z_base.detach().clone().requires_grad_(True)
    zs = pde.make_input(zb[:, :pde.coord_dim], test.param_src)
    h_s = capture_activation(model, zs, cfg.layer_index)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            pred = model(zb)
    finally:
        handle.remove()
    h = hook.last_hidden.detach()
    with torch.enable_grad():
        direct = model(zs)
        dp = field_derivatives(pred, zb, pde.coord_dim)
        dd = field_derivatives(direct, zb, pde.coord_dim)
        terms = residual_terms(pde, dp, zb, test.param_src)
        rstats = residual_statistics(terms, pred)
    y = test.y_cf
    deriv = {
        k: float(torch.linalg.vector_norm(dp[k] - dd[k], dim=1).mean() /
                 torch.linalg.vector_norm(dd[k], dim=1).mean().clamp(min=1e-12))
        for k in ("u", "u_x", "u_t", "u_xx") if k in dp and k in dd
    }
    mean = h_train.mean(dim=0)
    x = (h - mean)
    cov = (h_train - mean).transpose(0, 1) @ (h_train - mean) / max(1, h_train.shape[0] - 1)
    d = h.shape[1]
    cov = 0.9 * cov + 0.1 * torch.trace(cov) / d * torch.eye(d, device=h.device, dtype=h.dtype)
    inv = torch.linalg.pinv(cov)
    mah = torch.sqrt(torch.einsum("ij,jk,ik->i", x, inv, x).clamp(min=0))
    # Conditional distance to natural source and target states.
    cond_s = torch.linalg.vector_norm(h - h_s, dim=1) / torch.linalg.vector_norm(h_s, dim=1).clamp(min=1e-8)
    return {
        "field_error_vs_reference": float(scaled_field_error(pred, y, y.pow(2).mean().sqrt()).mean()),
        "agreement_with_direct": float(scaled_field_error(pred, direct, direct.pow(2).mean().sqrt()).mean()),
        "derivative_relative_errors": deriv,
        "pde_residual_per_example_mean": rstats["total"]["per_example_relative_mean"],
        "mahalanobis_mean": float(mah.mean()),
        "conditional_distance_to_source": float(cond_s.mean()),
    }


def run_one(pde_name, arch, seed=7, tag="audit", mode="standard",
            lambda_dist=0.0, init_seed=1200, steps=2000):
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
    standard, h_train = _load_standard(model, train, cfg)
    order = np.argsort([r["field_error_mean"] for r in report["das_per_init"]])
    std = standard[int(order[len(order) // 2])]
    aligner = _train(model, pde, train, cfg, mode, lambda_dist,
                     cfg.seed + init_seed, steps) if mode != "standard" else std
    return {
        "stage": "r13_distribution_das",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "mode": mode,
        "lambda_dist": lambda_dist,
        "init_seed": init_seed,
        "metrics": _eval(model, pde, test, aligner, cfg, h_train),
        "standard_reference": _eval(model, pde, test, std, cfg, h_train),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    parser.add_argument("--mode", choices=["standard", "cl", "mmd"], default="cl")
    parser.add_argument("--lambda-dist", type=float, default=0.5)
    parser.add_argument("--init-seed", type=int, default=1200)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag, args.mode,
                  args.lambda_dist, args.init_seed, args.steps)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{args.pde}_{args.arch}_seed{args.seed}_{args.mode}_lambda{args.lambda_dist}_init{args.init_seed}.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
