#!/usr/bin/env python3
"""Secondary activation-distribution endpoints for the R14.2 replications.

Read-only over saved aligners; not used for any selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import (  # noqa: E402
    make_coordinate_sets_deterministic,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals,
)
from causal_alignment.das import (  # noqa: E402
    DASAligner, DASIntervention, capture_activation,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)
from experiments.r14_replicate_alignment import _load_custom_pinn  # noqa: E402

BASE = ROOT / "runs" / "r14_replication"
ARCH = {"burgers": "fourier", "poisson": "tanh", "allen_cahn": "fourier"}
SEEDS = (7, 11, 22, 33, 42, 123)
MODES = ("standard_raw", "pde_norm", "pde_off")


def _mahalanobis(x, mean, inv):
    delta = x - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", delta, inv, delta))


def _nn(x, ref):
    d2 = ((x[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(d2.min(axis=1))


def main() -> None:
    for family in ("burgers", "poisson", "allen_cahn"):
        arch = ARCH[family]
        for seed in SEEDS:
            d = BASE / family / f"seed{seed}"
            if not d.exists():
                continue
            custom = BASE / family / "checkpoints" / f"{family}_{arch}_seed{seed}"
            if custom.exists():
                cfg, pde, model, splits, _ = _load_custom_pinn(
                    family, arch, seed, custom)
            else:
                cfg = R11Config(pde=family, arch=arch, seed=seed)
                pde = _build_pde(cfg)
                model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            coords = make_coordinate_sets_deterministic(
                pde, 256 * 8, 64 * 8, 12 * 8, DEVICE, DTYPE, seed=seed + 600)
            train = sample_counterfactuals(pde, splits["train"], 256, 8, DEVICE,
                                           DTYPE, seed=seed + 11,
                                           coords=coords["train"])
            test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                             DEVICE, DTYPE, seed=seed + 33,
                                             coords=coords["test"])
            h_train = capture_activation(model, train.z_base, cfg.layer_index)
            h_t = capture_activation(model, test.z_base, cfg.layer_index)
            h_s = capture_activation(model, test.z_src, cfg.layer_index)
            width = h_train.shape[1]
            ht = h_train.detach().cpu().numpy()
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(ht))
            half = len(ht) // 2
            a, b = ht[perm[:half]], ht[perm[half:]]
            mean = a.mean(axis=0)
            cov = np.cov(a.T)
            cov = 0.9 * cov + 0.1 * np.trace(cov) / width * np.eye(width)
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

            natural = metrics(b)
            hs = h_s.detach().cpu().numpy()
            htst = h_t.detach().cpu().numpy()
            out = {}
            for init in range(3):
                init_seed = seed + 101 * init
                for mode in MODES:
                    pt = d / f"{mode}_init{init}.pt"
                    if not pt.exists():
                        continue
                    aligner = DASAligner(width, k=cfg.k, boundless=cfg.boundless,
                                         init_seed=init_seed).to(h_train.device,
                                                                 h_train.dtype)
                    aligner.load_state_dict(torch.load(pt, map_location=DEVICE,
                                                       weights_only=True))
                    hook = DASIntervention(aligner, h_s, hard=True,
                                          detach_source=False)
                    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
                    try:
                        with torch.no_grad():
                            model(test.z_base)
                    finally:
                        handle.remove()
                    hd = hook.last_hidden.detach()
                    das = metrics(hd)
                    hdn = hd.cpu().numpy()
                    cond_source = np.linalg.norm(hdn - hs, axis=1) / (
                        np.linalg.norm(hs, axis=1) + 1e-8)
                    cond_target = np.linalg.norm(hdn - htst, axis=1) / (
                        np.linalg.norm(htst, axis=1) + 1e-8)
                    out[f"{mode}_init{init}"] = {
                        "natural_natural": natural,
                        "das_natural": das,
                        "excess_mahalanobis": (das["mahalanobis_mean"] -
                                               natural["mahalanobis_mean"]),
                        "excess_nearest_neighbour": (
                            das["nearest_neighbour_mean"] -
                            natural["nearest_neighbour_mean"]),
                        "conditional_distance_to_source_mean": float(cond_source.mean()),
                        "conditional_distance_to_target_mean": float(cond_target.mean()),
                    }
            (d / "distribution_secondary.json").write_text(
                json.dumps(out, indent=2, default=float))
            print(f"{family} seed{seed}: {len(out)} runs")


if __name__ == "__main__":
    main()
