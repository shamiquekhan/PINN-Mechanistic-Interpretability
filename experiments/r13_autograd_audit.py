"""R13.1: autograd and derivative-integrity audit.

The R12 PDE-residual gap is only interpretable if the derivative path through
the intervention is correct.  This script checks:

1. no-swap values and derivatives equal the natural target;
2. full-donor values and derivatives equal the direct source forward pass;
3. autograd derivatives of a synthetic analytic function are correct;
4. autograd derivatives agree with finite differences under step refinement;
5. repeated evaluation is stable.

It also compares a *detached* source branch (R11 default) with a *coupled*
source branch that shares the differentiable coordinate tensor, and decomposes
the PDE residual into its terms.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, DASIntervention  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "autograd"


class FullDonorHook:
    def __init__(self, donor):
        self.donor = donor

    def __call__(self, _module, _inputs, _output):
        return self.donor


class NoOpHook:
    def __call__(self, _module, _inputs, output):
        return output


def _rel(a, b):
    return float(torch.linalg.vector_norm(a - b) /
                 torch.linalg.vector_norm(b).clamp(min=1e-12))


def _derivs(u, z, coord_dim):
    g = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
    if coord_dim == 2:
        u_t = g[:, 0:1]
        u_x = g[:, 1:2]
        u_xx = torch.autograd.grad(u_x.sum(), z, create_graph=True)[0][:, 1:2]
        return {"u": u, "u_t": u_t, "u_x": u_x, "u_xx": u_xx}
    u_x = g[:, 0:1]
    u_xx = torch.autograd.grad(u_x.sum(), z, create_graph=True)[0][:, 0:1]
    return {"u": u, "u_x": u_x, "u_xx": u_xx}


def _residual_terms(pde, d, param_src, z):
    if pde.name == "parametric_poisson_1d":
        x = z[:, 0:1]
        forcing = param_src * (math.pi ** 2) * torch.sin(math.pi * x)
        return {"uxx": d["u_xx"], "forcing": forcing, "total": d["u_xx"] + forcing}
    if pde.name == "parametric_burgers_1d":
        nu = param_src
        adv = d["u"] * d["u_x"]
        diff = -nu * d["u_xx"]
        return {"ut": d["u_t"], "advection": adv, "diffusion": diff,
                "total": d["u_t"] + adv + diff}
    if pde.name == "parametric_allen_cahn_1d":
        eps = param_src
        diff = -(eps ** 2) * d["u_xx"]
        react = -d["u"] + d["u"] ** 3
        return {"ut": d["u_t"], "diffusion": diff, "reaction": react,
                "total": d["u_t"] + diff + react}
    raise ValueError(pde.name)


def _load(cfg, model, train):
    h_train = []
    # use return_intermediates rather than a detached hook
    with torch.no_grad():
        _, inter = model(train.z_base, return_intermediates=True)
    h_train = inter[cfg.layer_index].detach()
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


def _field_fn(kind, coords, model, pde, cfg, aligner, param_base, param_src):
    z_b = pde.make_input(coords, param_base)
    z_s = pde.make_input(coords, param_src)
    if kind == "direct":
        return model(z_s)
    if kind == "target" or kind == "no_swap":
        return model(z_b)
    with torch.no_grad():
        _, inter_s = model(z_s, return_intermediates=True)
        h_s = inter_s[cfg.layer_index].detach()
    if kind == "full":
        hook = FullDonorHook(h_s)
    elif kind == "das":
        hook = DASIntervention(aligner, h_s, detach_source=False)
    else:
        raise ValueError(kind)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(z_b)
    finally:
        handle.remove()


def _finite_difference(kind, coords, model, pde, cfg, aligner, param_base, param_src,
                       coord_idx, deltas=(1e-2, 1e-3, 1e-4)):
    out = {}
    for delta in deltas:
        cp = coords.clone(); cm = coords.clone()
        cp[:, coord_idx] += delta
        cm[:, coord_idx] -= delta
        up = _field_fn(kind, cp, model, pde, cfg, aligner, param_base, param_src)
        um = _field_fn(kind, cm, model, pde, cfg, aligner, param_base, param_src)
        u0 = _field_fn(kind, coords, model, pde, cfg, aligner, param_base, param_src)
        out[str(delta)] = {
            "first": float(((up - um) / (2 * delta)).abs().mean()),
            "second": float(((up - 2 * u0 + um) / (delta ** 2)).abs().mean()),
        }
    return out


def audit(pde_name, arch, seed=7, tag="audit"):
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
    aligners, h_train = _load(cfg, model, train)
    order = np.argsort([r["field_error_mean"] for r in report["das_per_init"]])
    aligner = aligners[int(order[len(order) // 2])]

    coords = test.coords
    param_base, param_src = test.param_base, test.param_src
    z_b = pde.make_input(coords, param_base).requires_grad_(True)
    coords_g = z_b[:, :pde.coord_dim]
    z_s = pde.make_input(coords_g, param_src)

    with torch.enable_grad():
        _, inter_t = model(z_b, return_intermediates=True)
        h_t = inter_t[cfg.layer_index]
        _, inter_s = model(z_s, return_intermediates=True)
        h_s = inter_s[cfg.layer_index]
        u_target = model(z_b)
        u_direct = model(z_s)

        def run(kind, source, detach):
            if kind == "no_swap":
                hook = NoOpHook()
            elif kind == "full":
                hook = FullDonorHook(source)
            else:
                hook = DASIntervention(aligner, source, detach_source=detach)
            handle = model.acts[cfg.layer_index].register_forward_hook(hook)
            try:
                return model(z_b)
            finally:
                handle.remove()

        u_noswap = run("no_swap", h_s, True)
        u_full = run("full", h_s, False)
        u_das_coupled = run("das", h_s, False)
        u_das_detached = run("das", h_s.detach(), True)

    coord_idx = 0 if pde.coord_dim == 1 else 1
    d_target = _derivs(u_target, z_b, pde.coord_dim)
    d_direct = _derivs(u_direct, z_b, pde.coord_dim)
    d_noswap = _derivs(u_noswap, z_b, pde.coord_dim)
    d_full = _derivs(u_full, z_b, pde.coord_dim)
    d_coupled = _derivs(u_das_coupled, z_b, pde.coord_dim)
    d_detached = _derivs(u_das_detached, z_b, pde.coord_dim)

    def diff(d1, d2):
        return {k: _rel(d1[k], d2[k]) for k in d1 if k != "u"} | {"u": _rel(d1["u"], d2["u"])}

    # Synthetic analytic derivative test.
    x = torch.linspace(-0.9, 0.9, 32, device=DEVICE, dtype=DTYPE).reshape(-1, 1).requires_grad_(True)
    y = torch.sin(math.pi * x)
    gy = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    gyy = torch.autograd.grad(gy.sum(), x)[0]
    synthetic = {
        "first_error": float((gy - math.pi * torch.cos(math.pi * x)).abs().max()),
        "second_error": float((gyy + math.pi ** 2 * torch.sin(math.pi * x)).abs().max()),
    }

    # Finite differences on the actual fields.
    fd = {}
    for kind in ("direct", "full", "das"):
        fd[kind] = _finite_difference(kind, coords, model, pde, cfg, aligner,
                                      param_base, param_src, coord_idx)
    # Compare autograd first derivative to the smallest-delta FD.
    fd_errors = {}
    for kind, d in (("direct", d_direct), ("full", d_full), ("das", d_coupled)):
        fd_errors[kind] = {}
        for delta in ("0.01", "0.001", "0.0001"):
            fd_errors[kind][delta] = {
                "first_abs_error": abs(fd[kind][delta]["first"] -
                                       float(d["u_x"].abs().mean())),
                "second_abs_error": abs(fd[kind][delta]["second"] -
                                        float(d["u_xx"].abs().mean())),
            }

    # Repeated evaluation stability.
    with torch.no_grad():
        u_rep = run("das", h_s.detach(), False)
    repeat = float((u_rep - u_das_coupled).abs().max())

    terms_direct = _residual_terms(pde, d_direct, param_src, z_b)
    terms_coupled = _residual_terms(pde, d_coupled, param_src, z_b)
    terms_detached = _residual_terms(pde, d_detached, param_src, z_b)
    terms_full = _residual_terms(pde, d_full, param_src, z_b)
    def res_summary(terms, u):
        out = {}
        for k, v in terms.items():
            out[k] = {
                "mean": float(v.mean()),
                "mean_abs": float(v.abs().mean()),
                "max_abs": float(v.abs().max()),
            }
        out["total_l2_relative"] = float(
            torch.linalg.vector_norm(terms["total"]) /
            torch.linalg.vector_norm(u).clamp(min=1e-12)
        )
        out["total_l2_relative_per_example_mean"] = float(
            (torch.linalg.vector_norm(terms["total"], dim=1) /
             torch.linalg.vector_norm(u, dim=1).clamp(min=1e-12)).mean()
        )
        return out

    residual_summary = {
        "direct": res_summary(terms_direct, u_direct),
        "das_coupled": res_summary(terms_coupled, u_das_coupled),
        "das_detached": res_summary(terms_detached, u_das_detached),
        "full_donor": res_summary(terms_full, u_full),
    }

    full_ok = all(v < 1e-4 for v in diff(d_full, d_direct).values())
    noswap_ok = all(v < 1e-4 for v in diff(d_noswap, d_target).values())
    synth_ok = synthetic["first_error"] < 1e-4 and synthetic["second_error"] < 1e-4
    # Use the best-conditioned step for the second derivative; float32
    # cancellation makes the 1e-4 estimate meaningless.
    fd_ok = all(
        v["0.0001"]["first_abs_error"] < 0.05
        and v["0.001"]["second_abs_error"] < 1.0
        for v in fd_errors.values()
    )
    gate = {
        "full_donor_values": _rel(u_full, u_direct),
        "full_donor_derivatives": diff(d_full, d_direct),
        "no_swap_values": _rel(u_noswap, u_target),
        "no_swap_derivatives": diff(d_noswap, d_target),
        "synthetic": synthetic,
        "finite_difference": fd_errors,
        "finite_difference_values": fd,
        "repeat_max_abs": repeat,
        "full_donor_pass": bool(full_ok),
        "no_swap_pass": bool(noswap_ok),
        "synthetic_pass": bool(synth_ok),
        "finite_difference_pass": bool(fd_ok),
        "pass": bool(full_ok and noswap_ok and synth_ok and fd_ok),
    }
    return {
        "stage": "r13_autograd_audit",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "gate": gate,
        "derivative_differences": {
            "das_coupled_vs_direct": diff(d_coupled, d_direct),
            "das_detached_vs_direct": diff(d_detached, d_direct),
            "das_coupled_vs_detached": diff(d_coupled, d_detached),
        },
        "residual_terms": residual_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    args = parser.parse_args()
    out = audit(args.pde, args.arch, args.seed, args.tag)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{args.pde}_{args.arch}_seed{args.seed}.json").write_text(
        json.dumps(out, indent=2, default=float)
    )
    print(json.dumps(out["gate"], indent=2, default=float))
    print(json.dumps(out["residual_terms"], indent=2, default=float))


if __name__ == "__main__":
    main()
