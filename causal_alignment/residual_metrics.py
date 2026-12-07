"""Canonical residual and derivative metrics for R13 reconciliation.

This module is the single evaluator used by the R13.5.0 reconciliation.  It
keeps raw residuals and normalization terms separate so residual values from
different experiments cannot be compared unless they use the same alignment,
source-target pairs, coordinates, operator and aggregation.

Definitions
-----------
For residual vector r and field u:

    raw_mean_sq  = mean(r^2)
    raw_rms      = sqrt(mean(r^2))
    raw_mean_abs = mean(|r|)
    raw_max_abs  = max(|r|)
    l2_numerator = sum(r^2)
    l2_denominator = sum(u^2)
    global_relative_l2 = ||r|| / ||u||
    per_example_relative_mean = mean_i(||r_i|| / ||u_i||)

The per-example mean is the R12/R13 headline convention; the global ratio is
reported separately.
"""
from __future__ import annotations

import math
from typing import Dict

import torch


def field_derivatives(u: torch.Tensor, z: torch.Tensor, coord_dim: int) -> Dict[str, torch.Tensor]:
    """First and second coordinate derivatives of u with respect to z."""
    g = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
    if coord_dim == 2:
        u_t = g[:, 0:1]
        u_x = g[:, 1:2]
        u_xx = torch.autograd.grad(u_x.sum(), z, create_graph=True)[0][:, 1:2]
        return {"u": u, "u_t": u_t, "u_x": u_x, "u_xx": u_xx}
    u_x = g[:, 0:1]
    u_xx = torch.autograd.grad(u_x.sum(), z, create_graph=True)[0][:, 0:1]
    return {"u": u, "u_x": u_x, "u_xx": u_xx}


def residual_terms(pde, d: Dict[str, torch.Tensor], z: torch.Tensor,
                   param_src: torch.Tensor) -> Dict[str, torch.Tensor]:
    """PDE residual components under the source counterfactual operator."""
    if pde.name == "parametric_poisson_1d":
        x = z[:, 0:1]
        forcing = param_src * (math.pi ** 2) * torch.sin(math.pi * x)
        return {"uxx": d["u_xx"], "forcing": forcing, "total": d["u_xx"] + forcing}
    if pde.name == "parametric_burgers_1d":
        adv = d["u"] * d["u_x"]
        diff = -param_src * d["u_xx"]
        return {"ut": d["u_t"], "advection": adv, "diffusion": diff,
                "total": d["u_t"] + adv + diff}
    if pde.name == "parametric_allen_cahn_1d":
        diff = -(param_src ** 2) * d["u_xx"]
        react = -d["u"] + d["u"] ** 3
        return {"ut": d["u_t"], "diffusion": diff, "reaction": react,
                "total": d["u_t"] + diff + react}
    raise ValueError(pde.name)


def residual_statistics(terms: Dict[str, torch.Tensor], u: torch.Tensor) -> Dict:
    """Raw and normalized residual statistics for every term."""
    out: Dict = {}
    for key, value in terms.items():
        out[key] = {
            "mean": float(value.mean()),
            "raw_mean_sq": float((value ** 2).mean()),
            "mean_abs": float(value.abs().mean()),
            "rms": float(torch.sqrt((value ** 2).mean())),
            "max_abs": float(value.abs().max()),
            "n_elements": int(value.numel()),
        }
    total = terms["total"]
    out["total"]["l2_numerator"] = float((total ** 2).sum())
    out["total"]["l2_denominator"] = float((u ** 2).sum())
    out["total"]["global_relative_l2"] = float(
        torch.linalg.vector_norm(total) / torch.linalg.vector_norm(u).clamp(min=1e-12)
    )
    out["total"]["per_example_relative_mean"] = float(
        (torch.linalg.vector_norm(total, dim=1) /
         torch.linalg.vector_norm(u, dim=1).clamp(min=1e-12)).mean()
    )
    return out
