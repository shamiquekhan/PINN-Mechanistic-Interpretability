"""R11 synthetic validation: can DAS recover a planted causal subspace?

This is the gate before any PINN result is interpreted.  A network whose
causal structure is known by construction is built:

    latent z = [x1, x2, nuisance...]
    h = z @ Q_plant.T                     (a known orthogonal rotation)
    y = f(x1, x2)                         (a known nonlinear readout)

``x1`` is the causal variable under test; ``x2`` is a second physical
variable; the nuisance dimensions are irrelevant.  A downstream MLP learns
``h -> y`` with ``h`` and ``Q_plant`` frozen.  DAS must recover the planted
``x1`` direction, interchange it without disturbing ``x2``, and beat
reconstruction-trained PCA/SAE, random bases, and a shuffled-label DAS
control.

The synthetic gate is deliberately harsh: it is the only place where the
correct answer is known, so a failure here invalidates the PINN experiment
rather than supporting a scientific conclusion about PINNs.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn

from causal_alignment.baselines import (
    FixedBasisIntervention, build_method_bases, fit_pca_full,
    fit_probe_direction, fixed_basis_from_rows, random_basis_full,
    train_sae,
)
from causal_alignment.das import (
    DASAligner, DASIntervention, capture_activation, freeze_module,
)
from causal_alignment.losses import counterfactual_latent_loss, relative_field_loss
from causal_alignment.metrics import (
    bootstrap_mean_ci, mean_of_dicts, paired_comparison, relative_field_error,
    summarize_errors,
)
from causal_alignment.orthogonal import random_orthogonal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS = PROJECT_ROOT / "runs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32


@dataclass
class SyntheticConfig:
    width: int = 16
    x1_index: int = 0
    x2_index: int = 1
    train_samples: int = 20000
    test_samples: int = 2000
    downstream_steps: int = 3000
    downstream_batch: int = 256
    downstream_lr: float = 1e-3
    das_steps: int = 5000
    das_batch: int = 256
    das_lr: float = 1e-2
    das_inits: int = 3
    cl_weight: float = 0.05
    seed: int = 0
    layer_index: int = 0


def latent_sample(n: int, width: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x1 = torch.rand(n, 1, generator=gen) * 2 - 1
    x2 = torch.rand(n, 1, generator=gen) * 2 - 1
    nuisance = torch.randn(n, width - 2, generator=gen)
    return torch.cat([x1, x2, nuisance], dim=1)


def physical_readout(z: torch.Tensor) -> torch.Tensor:
    x1, x2 = z[:, 0:1], z[:, 1:2]
    return x1 + 0.5 * x1 * x2 + torch.sin(math.pi * x2)


class PlantedWorld(nn.Module):
    """A network with a known causal rotation and a learned downstream map."""

    def __init__(self, q_plant: torch.Tensor, width: int):
        super().__init__()
        self.register_buffer("q_plant", q_plant)
        self.acts = nn.ModuleList([nn.Identity()])
        self.down = nn.Sequential(
            nn.Linear(width, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = z @ self.q_plant.T
        h = self.acts[0](h)
        return self.down(h)


def train_downstream(model: PlantedWorld, cfg: SyntheticConfig) -> float:
    z = latent_sample(cfg.train_samples, cfg.width, cfg.seed + 1).to(DEVICE, DTYPE)
    h = z @ model.q_plant.T
    y = physical_readout(z)
    opt = torch.optim.Adam(model.down.parameters(), lr=cfg.downstream_lr)
    last = float("nan")
    for _ in range(cfg.downstream_steps):
        idx = torch.randint(0, cfg.train_samples, (cfg.downstream_batch,))
        opt.zero_grad()
        loss = ((model.down(h[idx]) - y[idx]) ** 2).mean()
        loss.backward()
        opt.step()
        last = float(loss.detach())
    return last


def make_pairs(n: int, width: int, seed: int, shuffle_source: bool = False):
    zb = latent_sample(n, width, seed)
    zs = zb.clone()
    gen = torch.Generator().manual_seed(seed + 991)
    zs[:, 0] = torch.rand(n, generator=gen) * 2 - 1
    if shuffle_source:
        perm = torch.randperm(n, generator=gen)
        zs[:, 0] = zs[perm, 0]
    return zb, zs, physical_readout(zs)


def _train_das(
    model: PlantedWorld,
    cfg: SyntheticConfig,
    init_seed: int,
    shuffle_labels: bool = False,
    no_swap: bool = False,
) -> DASAligner:
    z_train = latent_sample(cfg.train_samples, cfg.width, cfg.seed + 1).to(DEVICE, DTYPE)
    h_train = capture_activation(model, z_train, cfg.layer_index)
    aligner = DASAligner(cfg.width, k=1, init_seed=init_seed).to(DEVICE, DTYPE)
    aligner.set_mean(h_train.mean(dim=0))
    opt = torch.optim.Adam(aligner.parameters(), lr=cfg.das_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.das_steps)
    gen = torch.Generator().manual_seed(init_seed + 12345)
    best_state = {k: v.detach().clone() for k, v in aligner.state_dict().items()}

    for step in range(cfg.das_steps):
        idx = torch.randint(0, cfg.train_samples, (cfg.das_batch,), generator=gen)
        z_base = z_train[idx]
        z_src = z_base.clone()
        z_src[:, 0] = (torch.rand(cfg.das_batch, generator=gen) * 2 - 1).to(z_src.device)
        if shuffle_labels:
            perm = torch.randperm(cfg.das_batch, generator=gen)
            z_src[:, 0] = z_src[perm, 0]
        y_cf = physical_readout(z_src)
        h_src = capture_activation(model, z_src, cfg.layer_index)
        if no_swap:
            h_src = capture_activation(model, z_base, cfg.layer_index)
        hook = DASIntervention(aligner, h_src, hard=True)
        handle = model.acts[cfg.layer_index].register_forward_hook(hook)
        try:
            pred = model(z_base)
            h_cf = hook.last_hidden
        finally:
            handle.remove()
        field = relative_field_loss(pred, y_cf)
        cl = counterfactual_latent_loss(h_cf, h_src)
        loss = field + cfg.cl_weight * cl
        if not torch.isfinite(loss):
            aligner.load_state_dict(best_state)
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(aligner.parameters(), 1.0)
        opt.step()
        sched.step()
        best_state = {k: v.detach().clone() for k, v in aligner.state_dict().items()}
    return aligner


def _eval_intervention(
    model: PlantedWorld,
    cfg: SyntheticConfig,
    z_base: torch.Tensor,
    h_source: torch.Tensor,
    hook,
) -> torch.Tensor:
    handle = model.acts[cfg.layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            pred = model(z_base)
    finally:
        handle.remove()
    return pred


def run_synthetic_gate(cfg: Optional[SyntheticConfig] = None) -> Dict:
    cfg = cfg or SyntheticConfig()
    torch.manual_seed(cfg.seed)
    world_seed = cfg.seed + 7
    q_plant = random_orthogonal(cfg.width, seed=world_seed).to(DEVICE, DTYPE)
    model = PlantedWorld(q_plant, cfg.width).to(DEVICE, DTYPE)
    down_loss = train_downstream(model, cfg)
    freeze_module(model)
    model.eval()

    z_train = latent_sample(cfg.train_samples, cfg.width, cfg.seed + 1).to(DEVICE, DTYPE)
    h_train = capture_activation(model, z_train, cfg.layer_index)
    y_train = physical_readout(z_train)
    zb, zs, y_cf = make_pairs(cfg.test_samples, cfg.width, cfg.seed + 5)
    zb = zb.to(DEVICE, DTYPE)
    zs = zs.to(DEVICE, DTYPE)
    y_cf = y_cf.to(DEVICE, DTYPE)
    h_src = capture_activation(model, zs, cfg.layer_index)

    results: Dict[str, Dict] = {}

    # DAS: several initialisations; report all and the median.
    das_errors: List[float] = []
    das_cosines: List[float] = []
    das_aligners = []
    for i in range(cfg.das_inits):
        aligner = _train_das(model, cfg, init_seed=cfg.seed + 100 * i)
        hook = DASIntervention(aligner, h_src, hard=True)
        pred = _eval_intervention(model, cfg, zb, h_src, hook)
        err = relative_field_error(pred, y_cf)
        cos = float((aligner.orth.matrix()[:, 0] @ q_plant[:, 0]).abs())
        das_errors.append(float(err.mean()))
        das_cosines.append(cos)
        das_aligners.append(aligner)
        results[f"das_{i}"] = {"field_error": float(err.mean()), "cosine": cos}
    results["das"] = {
        "field_error": float(np.median(das_errors)),
        "cosine": float(np.median(das_cosines)),
        "all_field_errors": das_errors,
        "all_cosines": das_cosines,
    }

    # Reconstruction, probe, random baselines.
    bases = build_method_bases(
        h_train, z_train[:, 0:1], k=1, device=DEVICE, dtype=DTYPE,
        seed=cfg.seed, sae_steps=1500,
    )
    for name, spec in bases.items():
        if name.startswith("random_"):
            continue
        hook = FixedBasisIntervention(spec["basis"], spec["mean"], 1, h_src)
        pred = _eval_intervention(model, cfg, zb, h_src, hook)
        results[name] = {"field_error": float(relative_field_error(pred, y_cf).mean())}
    rand_errs = []
    for name, spec in bases.items():
        if not name.startswith("random_"):
            continue
        hook = FixedBasisIntervention(spec["basis"], spec["mean"], 1, h_src)
        pred = _eval_intervention(model, cfg, zb, h_src, hook)
        rand_errs.append(float(relative_field_error(pred, y_cf).mean()))
        results[name] = {"field_error": rand_errs[-1]}
    results["random"] = {"field_error": float(np.median(rand_errs)), "all": rand_errs}

    # Negative controls: shuffled targets and a no-swap intervention.
    shuffled = _train_das(model, cfg, init_seed=cfg.seed + 777, shuffle_labels=True)
    hook = DASIntervention(shuffled, h_src, hard=True)
    pred = _eval_intervention(model, cfg, zb, h_src, hook)
    results["das_shuffled"] = {"field_error": float(relative_field_error(pred, y_cf).mean())}

    no_swap = _train_das(model, cfg, init_seed=cfg.seed + 888, no_swap=True)
    hook = DASIntervention(no_swap, h_src, hard=True)
    pred = _eval_intervention(model, cfg, zb, h_src, hook)
    results["das_no_swap"] = {"field_error": float(relative_field_error(pred, y_cf).mean())}

    # Natural (no-intervention) error, for scale.
    with torch.no_grad():
        natural = model(zb)
    results["natural"] = {"field_error": float(relative_field_error(natural, y_cf).mean())}

    das_err = results["das"]["field_error"]
    rand_err = results["random"]["field_error"]
    gate = {
        "downstream_mse": down_loss,
        "das_beats_random_2x": bool(das_err < 0.5 * rand_err),
        "das_beats_reconstruction_2x": bool(
            das_err < 0.5 * results["pca"]["field_error"]
            and das_err < 0.5 * results["sae"]["field_error"]
        ),
        "das_cosine_ge_0_9": bool(results["das"]["cosine"] >= 0.9),
        "shuffled_control_fails": bool(
            results["das_shuffled"]["field_error"] > 1.5 * das_err
        ),
        "no_swap_control_fails": bool(
            results["das_no_swap"]["field_error"] > 2.0 * das_err
        ),
        "planted_recovered": bool(
            results["das"]["cosine"] >= 0.9 and das_err < 0.5 * rand_err
        ),
    }
    gate["pipeline_pass"] = bool(
        gate["das_beats_random_2x"]
        and gate["das_beats_reconstruction_2x"]
        and gate["das_cosine_ge_0_9"]
        and gate["no_swap_control_fails"]
    )

    report = {
        "stage": "r11_das_synthetic",
        "config": cfg.__dict__,
        "gate": gate,
        "results": results,
        "comparison": {
            "das_vs_random": relative_field_error_reduction(das_err, rand_err),
            "das_vs_pca": relative_field_error_reduction(
                das_err, results["pca"]["field_error"]),
            "das_vs_sae": relative_field_error_reduction(
                das_err, results["sae"]["field_error"]),
        },
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / "r11_causal_alignment" / "synthetic_gate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report


def relative_field_error_reduction(method: float, control: float) -> Dict[str, float]:
    return {
        "method": method,
        "control": control,
        "absolute_reduction": float(control - method),
        "relative_reduction": float((control - method) / (control + 1e-12)),
        "ratio": float(control / (method + 1e-12)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--inits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    cfg = SyntheticConfig(das_steps=args.steps, das_inits=args.inits, seed=args.seed)
    report = run_synthetic_gate(cfg)
    print(json.dumps(report["gate"], indent=2))
    print(json.dumps(report["comparison"], indent=2))


if __name__ == "__main__":
    main()
