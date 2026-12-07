#!/usr/bin/env python3
"""Activation-distribution secondary endpoints for the R13.5.3.2 replications.

Uses the same Mahalanobis / nearest-neighbour calibration as
``experiments/r13_distribution_calibration.py`` but evaluates every saved
replication aligner on the locked test split.  These are secondary endpoints;
they are not used for any selection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.coordinate_sets import make_coordinate_sets  # noqa: E402
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    enumerate_counterfactuals, sample_counterfactuals,
)
from causal_alignment.das import DASAligner, DASIntervention, capture_activation  # noqa: E402
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _build_or_load_pinn, _build_pde, _train_dir,
)

BASE = ROOT / "runs" / "r13_physics_fidelity" / "objectives" / "physics_das"
ARCH = {"burgers": "fourier", "allen_cahn": "fourier", "poisson": "tanh"}


def _mahalanobis(x, mean, inv):
    delta = x - mean
    return np.sqrt(np.einsum("ij,jk,ik->i", delta, inv, delta))


def _nn(x, ref):
    d2 = ((x[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
    return np.sqrt(d2.min(axis=1))


def main() -> None:
    for family, arch in ARCH.items():
        d = BASE / f"{family}_replication"
        if not (d / "coordinate_manifest.json").exists():
            continue
        cfg = R11Config(pde=family, arch=arch, seed=7,
                        das_steps=2000, das_inits=3)
        cfg = R11Config(**cfg.__dict__)
        pde = _build_pde(cfg)
        model, splits, _ = _build_or_load_pinn(cfg, pde, _train_dir(cfg))
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        coords = make_coordinate_sets(pde, 256 * 8, 64 * 8, 12 * 8,
                                      DEVICE, DTYPE, seed=cfg.seed + 600)
        train = sample_counterfactuals(pde, splits["train"], 256, 8, DEVICE,
                                       DTYPE, seed=cfg.seed + 11,
                                       coords=coords["train"])
        test = enumerate_counterfactuals(pde, splits["test"].tolist(), 8,
                                         DEVICE, DTYPE, seed=cfg.seed + 33,
                                         coords=coords["test"])
        h_train = capture_activation(model, train.z_base, cfg.layer_index)
        h_t = capture_activation(model, test.z_base, cfg.layer_index)
        h_s = capture_activation(model, test.z_src, cfg.layer_index)
        width = h_train.shape[1]

        ht = h_train.detach().cpu().numpy()
        rng = np.random.default_rng(cfg.seed)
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

        natural_natural = metrics(b)
        hs = h_s.detach().cpu().numpy()
        htst = h_t.detach().cpu().numpy()
        out = {}
        for init in range(3):
            init_seed = cfg.seed + 101 * init
            for mode in ("standard_raw", "pde_off", "pde_norm"):
                pt = d / f"{mode}_init{init}.pt"
                if not pt.exists():
                    continue
                aligner = DASAligner(width, k=cfg.k, boundless=cfg.boundless,
                                     init_seed=init_seed).to(h_train.device,
                                                             h_train.dtype)
                aligner.load_state_dict(torch.load(pt, map_location=DEVICE,
                                                   weights_only=True))
                hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
                handle = model.acts[cfg.layer_index].register_forward_hook(hook)
                try:
                    with torch.no_grad():
                        model(test.z_base)
                finally:
                    handle.remove()
                h_das = hook.last_hidden.detach()
                das_natural = metrics(h_das)
                hd = h_das.cpu().numpy()
                cond_source = np.linalg.norm(hd - hs, axis=1) / (
                    np.linalg.norm(hs, axis=1) + 1e-8)
                cond_target = np.linalg.norm(hd - htst, axis=1) / (
                    np.linalg.norm(htst, axis=1) + 1e-8)
                out[f"{mode}_init{init}"] = {
                    "natural_natural": natural_natural,
                    "das_natural": das_natural,
                    "excess_mahalanobis": (das_natural["mahalanobis_mean"] -
                                           natural_natural["mahalanobis_mean"]),
                    "excess_nearest_neighbour": (
                        das_natural["nearest_neighbour_mean"] -
                        natural_natural["nearest_neighbour_mean"]),
                    "conditional_distance_to_source_mean": float(cond_source.mean()),
                    "conditional_distance_to_target_mean": float(cond_target.mean()),
                }
        (d / "distribution_secondary.json").write_text(
            json.dumps(out, indent=2, default=float))
        print(f"{family}: wrote distribution_secondary.json ({len(out)} runs)")


if __name__ == "__main__":
    main()
