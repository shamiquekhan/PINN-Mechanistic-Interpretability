#!/usr/bin/env python3
"""Post-hoc reconstruction diagnostics for the R11 activation banks.

The causal comparison asks whether reconstruction quality predicts causal
recovery.  This script measures the reconstruction side on the *same*
parametric-family activations used by R11, without retraining the PINNs.

For each report:
  * reload the frozen checkpoint;
  * rebuild the training-split activation bank;
  * fit PCA (k=1) and a TopK SAE on that bank;
  * report relative reconstruction error and the probe R^2 for the parameter.

Writes runs/r11_causal_alignment/reconstruction_diagnostics.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from causal_alignment.baselines import (  # noqa: E402
    fit_pca_full, fit_probe_direction, train_sae,
)
from causal_alignment.counterfactual_dataset import (  # noqa: E402
    sample_counterfactuals, split_parameter_values,
)
from causal_alignment.das import capture_activation  # noqa: E402
from causal_alignment.parametric_pdes import make_parametric_pde  # noqa: E402
from causal_alignment.train_pinn import (  # noqa: E402
    PINNTrainConfig, build_model,
)
from experiments.r11_das_pinn import (  # noqa: E402
    DEVICE, DTYPE, R11Config, _train_dir,
)
from scripts.r11_paths import confirmatory_reports  # noqa: E402

RUNS = ROOT / "runs" / "r11_causal_alignment"


def main() -> None:
    reports = confirmatory_reports(RUNS)
    out = {}
    for path in reports:
        report = json.loads(path.read_text())
        cfg = R11Config(**report["config"])
        pde = make_parametric_pde(cfg.pde)
        train_cfg = PINNTrainConfig(
            fourier_embed=(cfg.arch == "fourier"),
            fourier_n_freq=cfg.fourier_n_freq,
            fourier_scale=cfg.fourier_scale,
        )
        model = build_model(pde, train_cfg, cfg.seed, DEVICE, DTYPE)
        ckpt = torch.load(_train_dir(cfg) / "checkpoint.pt", map_location=DEVICE,
                          weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        splits = split_parameter_values(pde, n_values=17)
        ds = sample_counterfactuals(
            pde, splits["train"], cfg.n_train_pairs, cfg.n_train_coords,
            DEVICE, DTYPE, seed=cfg.seed + 11,
        )
        h = capture_activation(model, ds.z_base, cfg.layer_index)
        params = ds.param_base
        k = cfg.k

        q, mean = fit_pca_full(h)
        z = (h - mean) @ q
        rec = z[:, :k] @ q[:, :k].T + mean
        pca_rel = float(torch.linalg.vector_norm(h - rec) /
                        torch.linalg.vector_norm(h - h.mean(dim=0)).clamp(min=1e-8))

        sae = train_sae(h, seed=cfg.seed, steps=cfg.sae_steps)
        with torch.no_grad():
            _z, ah = sae(h)
        sae_rel = float(torch.linalg.vector_norm(h - ah) /
                        torch.linalg.vector_norm(h - h.mean(dim=0)).clamp(min=1e-8))

        # The intervention uses a unit-normalised probe direction; the
        # diagnostic R^2 needs the unnormalised ridge solution and intercept.
        x = h - h.mean(dim=0)
        y = params.reshape(-1)
        yc = y - y.mean()
        gram = x.transpose(0, 1) @ x + 1.0 * torch.eye(
            x.shape[1], device=x.device, dtype=x.dtype
        )
        w_raw = torch.linalg.solve(gram, x.transpose(0, 1) @ yc)
        pred = y.mean() + (x @ w_raw.reshape(-1, 1)).reshape(-1)
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        probe_r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

        key = path.parent.name
        out[key] = {
            "pca_reconstruction_rel": pca_rel,
            "sae_reconstruction_rel": sae_rel,
            "probe_r2": probe_r2,
            "k": k,
            "n_activation_samples": int(h.shape[0]),
        }
        print(f"{key}: PCA {pca_rel:.4f}  SAE {sae_rel:.4f}  probe R2 {probe_r2:.4f}")
    (RUNS / "reconstruction_diagnostics.json").write_text(
        json.dumps(out, indent=2, default=float)
    )


if __name__ == "__main__":
    main()
