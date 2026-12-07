"""R13.4 PILOT: distribution-regularized DAS.

Standard DAS optimizes the counterfactual field, a PDE residual and a
Counterfactual Latent term.  This script adds a Mahalanobis penalty on the
intervened activation, estimated from training-split natural activations, and
compares the resulting alignment with the frozen R11 standard alignment.

The comparison is deliberately within the same checkpoint, test pairs and
intervention operator.  Only the alignment objective differs.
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
from causal_alignment.das import (  # noqa: E402
    DASAligner, DASIntervention, capture_activation,
)
from causal_alignment.losses import (  # noqa: E402
    counterfactual_latent_loss, normalized_residual_loss, relative_field_loss,
)
from causal_alignment.metrics import scaled_field_error  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "cl_pilot"


def _stats(h: torch.Tensor):
    mean = h.mean(dim=0)
    x = h - mean
    cov = (x.transpose(0, 1) @ x) / max(1, h.shape[0] - 1)
    d = h.shape[1]
    cov = (1 - 0.1) * cov + 0.1 * torch.trace(cov) / d * torch.eye(d, device=h.device, dtype=h.dtype)
    inv = torch.linalg.pinv(cov)
    return mean, inv, cov


def _mahalanobis(x: torch.Tensor, mean: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    delta = x - mean
    return torch.sqrt(torch.einsum("ij,jk,ik->i", delta, inv, delta).clamp(min=0))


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


def _load_standard(cfg, model, train, layer):
    h_train = capture_activation(model, train.z_base, layer)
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


def _train_dist(model, pde, train, cfg, h_src, mean, inv, lambda_dist, init_seed):
    d = h_src.shape[1]
    aligner = DASAligner(d, k=cfg.k, boundless=cfg.boundless,
                         init_seed=init_seed).to(h_src.device, h_src.dtype)
    aligner.set_mean(mean)
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.das_steps)
    n = train.z_base.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(init_seed + 991)
    h_cl = h_src.mean(dim=0, keepdim=True)
    for step in range(cfg.das_steps):
        idx = torch.randint(0, n, (min(cfg.das_batch, n),), generator=gen).to(train.z_base.device)
        zb = train.z_base[idx].detach().clone().requires_grad_(True)
        ps = train.param_src[idx]
        y = train.y_cf[idx]
        hs = h_src[idx]
        hook = DASIntervention(aligner, hs, hard=True)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(zb)
            h_cf = hook.last_hidden
            res = pde.residual_from_output(pred, zb, ps)
        finally:
            handle.remove()
        field = relative_field_loss(pred, y)
        pde_loss = normalized_residual_loss(res, pred)
        cl = counterfactual_latent_loss(h_cf, h_cl)
        dist = (_mahalanobis(h_cf, mean, inv) ** 2).mean() / d
        loss = field + cfg.lambda_pde * pde_loss + cfg.epsilon_cl * cl + lambda_dist * dist
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
    return aligner


def _evaluate(model, pde, test, aligner, cfg):
    h_src = capture_activation(model, test.z_src, cfg.layer_index)
    hook = DASIntervention(aligner, h_src, hard=True)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            pred = model(test.z_base)
    finally:
        handle.remove()
    y = test.y_cf
    scale = y.pow(2).mean().sqrt()
    with torch.no_grad():
        direct = model(test.z_src)
    direct_scale = direct.pow(2).mean().sqrt()
    with torch.no_grad():
        h_cf = hook.last_hidden.detach()
    return {
        "field_error": float(scaled_field_error(pred, y, scale).mean()),
        "agreement_with_direct": float(scaled_field_error(pred, direct, direct_scale).mean()),
        "residual_mean": float(_residual_norm(
            model, pde, test.z_base, test.param_src,
            DASIntervention(aligner, h_src, hard=True), cfg.layer_index
        ).mean()),
        "h_cf": h_cf,
    }


def run_one(pde_name, arch, seed=7, tag="audit", lambda_dist=0.1):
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
    standard, h_train = _load_standard(cfg, model, train, cfg.layer_index)
    h_src_train = capture_activation(model, train.z_src, cfg.layer_index)
    mean, inv, cov = _stats(h_train)
    dist_aligner = _train_dist(model, pde, train, cfg, h_src_train, mean, inv,
                               lambda_dist, init_seed=cfg.seed + 700)
    std = _evaluate(model, pde, test, standard[0], cfg)
    dr = _evaluate(model, pde, test, dist_aligner, cfg)
    # Distribution metrics on the test set.
    h_t = capture_activation(model, test.z_base, cfg.layer_index)
    def dist_metrics(h):
        x = h.detach().cpu().numpy()
        mean_np = mean.detach().cpu().numpy()
        inv_np = inv.detach().cpu().numpy()
        delta = x - mean_np
        m = np.sqrt(np.einsum("ij,jk,ik->i", delta, inv_np, delta))
        ref = (h_train.detach().cpu().numpy() - mean_np) / (h_train.detach().cpu().numpy().std(axis=0) + 1e-8)
        xn = (x - mean_np) / (h_train.detach().cpu().numpy().std(axis=0) + 1e-8)
        nn = np.sqrt(((xn[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2).min(axis=1))
        return float(m.mean()), float(nn.mean())
    std_m, std_nn = dist_metrics(std["h_cf"])
    dr_m, dr_nn = dist_metrics(dr["h_cf"])
    return {
        "stage": "r12_dist_regularized",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "lambda_dist": lambda_dist,
        "standard": {"field_error": std["field_error"],
                     "agreement_with_direct": std["agreement_with_direct"],
                     "residual_mean": std["residual_mean"],
                     "mahalanobis": std_m, "nearest_neighbour": std_nn},
        "dist_regularized": {"field_error": dr["field_error"],
                             "agreement_with_direct": dr["agreement_with_direct"],
                             "residual_mean": dr["residual_mean"],
                             "mahalanobis": dr_m, "nearest_neighbour": dr_nn},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    parser.add_argument("--lambda-dist", type=float, default=0.1)
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag, args.lambda_dist)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{args.pde}_{args.arch}_seed{args.seed}_lambda{args.lambda_dist}.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
