"""R13.2: calibrated activation-distribution audit.

R12 compared intervention activations with a global natural reference. R13
adds the missing natural-to-natural baseline and conditional comparisons:

* natural-to-natural: split held-out natural activations into two independent
  halves and measure the same distance metrics;
* intervention-to-natural: DAS activations against the natural reference;
* conditional: for each matched-coordinate pair, distance to the natural
  source activation and to the natural target activation.

A shift is meaningful only if it exceeds the natural-to-natural baseline.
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
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _out_dir,
    _train_dir,
)

RUNS = ROOT / "runs" / "r13_physics_fidelity" / "distribution"


def _mahalanobis(x, mean, inv):
    delta = x - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", delta, inv, delta))


def _nn(x, ref):
    d2 = ((x[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(d2.min(axis=1))


def _load(model, train, cfg):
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
    aligners, h_train = _load(model, train, cfg)
    order = np.argsort([r["field_error_mean"] for r in report["das_per_init"]])
    aligner = aligners[int(order[len(order) // 2])]

    h_t = capture_activation(model, test.z_base, cfg.layer_index)
    h_s = capture_activation(model, test.z_src, cfg.layer_index)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            _ = model(test.z_base)
    finally:
        handle.remove()
    h_das = hook.last_hidden.detach()

    ht = h_train.detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ht))
    half = len(ht) // 2
    a, b = ht[perm[:half]], ht[perm[half:]]
    mean = a.mean(axis=0)
    cov = np.cov(a.T)
    d = ht.shape[1]
    cov = 0.9 * cov + 0.1 * np.trace(cov) / d * np.eye(d)
    inv = np.linalg.pinv(cov)
    std = a.std(axis=0) + 1e-8
    ref = (a - mean) / std

    def metrics(x):
        x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        xn = (x - mean) / std
        return {
            "mahalanobis_mean": float(_mahalanobis(x, mean, inv).mean()),
            "nearest_neighbour_mean": float(_nn(xn, ref).mean()),
        }

    natural_natural = metrics(b)
    das_natural = metrics(h_das)
    # Conditional distances to natural source and target at the same coords.
    hs = h_s.detach().cpu().numpy()
    htst = h_t.detach().cpu().numpy()
    hd = h_das.detach().cpu().numpy()
    cond_source = np.linalg.norm(hd - hs, axis=1) / (np.linalg.norm(hs, axis=1) + 1e-8)
    cond_target = np.linalg.norm(hd - htst, axis=1) / (np.linalg.norm(htst, axis=1) + 1e-8)
    field_norm = np.linalg.norm(hd, axis=1) / (np.linalg.norm(htst, axis=1) + 1e-8)
    return {
        "stage": "r13_distribution_calibration",
        "pde": pde.name,
        "arch": arch,
        "seed": seed,
        "natural_natural": natural_natural,
        "das_natural": das_natural,
        "excess_mahalanobis": das_natural["mahalanobis_mean"] - natural_natural["mahalanobis_mean"],
        "excess_nearest_neighbour": das_natural["nearest_neighbour_mean"] - natural_natural["nearest_neighbour_mean"],
        "conditional_distance_to_source_mean": float(cond_source.mean()),
        "conditional_distance_to_target_mean": float(cond_target.mean()),
        "relative_norm_change_mean": float(field_norm.mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pde", default="poisson")
    parser.add_argument("--arch", default="tanh")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="audit")
    args = parser.parse_args()
    out = run_one(args.pde, args.arch, args.seed, args.tag)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{args.pde}_{args.arch}_seed{args.seed}.json").write_text(
        json.dumps(out, indent=2, default=float)
    )
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
