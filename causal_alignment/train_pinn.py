"""Small, self-contained parametric PINN trainer for R11.

The main repository trainer is configuration-driven and PDE-instance
driven.  R11 needs a *family* trainer whose collocation batches carry a
physical parameter column, so this module provides a deliberately small
loop rather than changing the frozen campaign trainer.  The architecture
and optimisation conventions match the rest of the repository (Xavier MLP,
Adam, PDE residual + boundary/initial-condition loss).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from causal_alignment.parametric_model import ParametricMLP
from causal_alignment.parametric_pdes import ParametricPDE
from pinn.model import MLP


@dataclass
class PINNTrainConfig:
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64, 64])
    activation: str = "tanh"
    fourier_embed: bool = False
    fourier_n_freq: int = 16
    fourier_scale: float = 1.0
    steps: int = 4000
    batch_size: int = 256
    lr: float = 1e-3
    lambda_bc: float = 1.0
    grad_clip: float = 10.0
    log_every: int = 200
    val_every: int = 500
    val_points: int = 400
    early_stop_patience: int = 4


@dataclass
class PINNTrainResult:
    model: MLP
    best_val_error: float
    history: List[Dict]
    best_step: int
    wall_time: float


def build_model(
    pde: ParametricPDE,
    cfg: PINNTrainConfig,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> MLP:
    return ParametricMLP(
        coord_dim=pde.coord_dim,
        output_dim=1,
        hidden_layers=list(cfg.hidden_layers),
        activation=cfg.activation,
        fourier_embed=cfg.fourier_embed,
        fourier_n_freq=cfg.fourier_n_freq,
        fourier_scale=cfg.fourier_scale,
        fourier_seed=seed,
    ).to(device=device, dtype=dtype)


def family_validation_error(
    model: MLP,
    pde: ParametricPDE,
    params: Sequence[float],
    n_points: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 1234,
) -> float:
    vals = []
    model.eval()
    with torch.no_grad():
        for i, p in enumerate(params):
            z = pde.validation_samples(
                n_points, device, dtype, param=float(p), seed=seed + i
            )
            pred = model(z)
            ref = pde.exact(z)
            vals.append(
                float(torch.linalg.vector_norm(pred - ref) /
                      torch.linalg.vector_norm(ref).clamp(min=1e-12))
            )
    model.train()
    return float(np.mean(vals))


def train_parametric_pinn(
    pde: ParametricPDE,
    cfg: PINNTrainConfig,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    val_params: Sequence[float],
    out_dir: Optional[Path] = None,
) -> PINNTrainResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_model(pde, cfg, seed, device, dtype)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.steps))
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_err = float("inf")
    best_step = 0
    history: List[Dict] = []
    t_start = time.perf_counter()
    stale = 0

    model.train()
    for step in range(cfg.steps):
        z = pde.sample_interior(cfg.batch_size, device, dtype)
        r = pde.residual(model, z)
        loss_pde = (r ** 2).mean()
        bc = pde.boundary_residual(model)
        loss_bc = (bc ** 2).mean()
        loss = loss_pde + cfg.lambda_bc * loss_bc

        opt.zero_grad()
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            history.append({
                "step": step,
                "loss": float(loss.detach()),
                "loss_pde": float(loss_pde.detach()),
                "loss_bc": float(loss_bc.detach()),
                "lr": float(sched.get_last_lr()[0]),
            })

        if step > 0 and (step % cfg.val_every == 0 or step == cfg.steps - 1):
            val_err = family_validation_error(
                model, pde, val_params, cfg.val_points, device, dtype
            )
            history[-1]["val_rel_l2"] = val_err
            if val_err < best_err * (1.0 - 1e-4):
                best_err = val_err
                best_step = step
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "metrics.json").write_text(json.dumps({
                    "seed": seed,
                    "best_val_error": best_err,
                    "best_step": best_step,
                    "history": history,
                }, indent=2))
            if stale >= cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    wall = time.perf_counter() - t_start
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "seed": seed,
            "pde": pde.name,
            "best_val_error": best_err,
            "best_step": best_step,
            "config": cfg.__dict__,
        }, out_dir / "checkpoint.pt")
        (out_dir / "metrics.json").write_text(json.dumps({
            "seed": seed,
            "best_val_error": best_err,
            "best_step": best_step,
            "wall_time": wall,
            "history": history,
        }, indent=2))
    return PINNTrainResult(model, best_err, history, best_step, wall)
