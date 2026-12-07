"""R13.5.3 physics-loss components.

The R11 objective already contains one counterfactual PDE term on the
intervened field.  These helpers expose that term plus BC/IC terms and fixed
normalization scales; they do not add a second PDE term.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from causal_alignment.residual_metrics import (
    field_derivatives, residual_terms,
)


def pde_raw_loss(pde, u: torch.Tensor, z: torch.Tensor,
                 param_src: torch.Tensor) -> torch.Tensor:
    """Mean-squared counterfactual PDE residual (source operator)."""
    d = field_derivatives(u, z, pde.coord_dim)
    terms = residual_terms(pde, d, z, param_src)
    return (terms["total"] ** 2).mean()


def boundary_data(pde, param_src: torch.Tensor, n: int = 64,
                  generator: Optional[torch.Generator] = None
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Source-parameter boundary points and zero-Dirichlet targets.

    ``generator`` makes the boundary-time draw reproducible; when ``None`` the
    global RNG is used (legacy behaviour).
    """
    device, dtype = param_src.device, param_src.dtype
    p = param_src.reshape(-1, 1)
    n = min(n, p.shape[0])
    p = p[:n]
    if pde.name == "parametric_poisson_1d":
        x = torch.cat([
            torch.full((n, 1), pde.left, device=device, dtype=dtype),
            torch.full((n, 1), pde.right, device=device, dtype=dtype),
        ])
        z = pde.make_input(x, torch.cat([p, p], dim=0))
        return z, torch.zeros_like(z[:, :1])
    if pde.name in ("parametric_burgers_1d", "parametric_allen_cahn_1d"):
        t = torch.rand(n, 1, device=device, dtype=dtype,
                       generator=generator) * (pde.tT - pde.t0) + pde.t0
        xl = torch.full((n, 1), pde.left, device=device, dtype=dtype)
        xr = torch.full((n, 1), pde.right, device=device, dtype=dtype)
        zl = torch.cat([t, xl, p], dim=1)
        zr = torch.cat([t, xr, p], dim=1)
        return torch.cat([zl, zr], dim=0), torch.zeros((2 * n, 1), device=device, dtype=dtype)
    raise ValueError(pde.name)


def initial_data(pde, param_src: torch.Tensor, n: int = 64,
                 generator: Optional[torch.Generator] = None
                 ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Source-parameter initial points and target IC, or None for Poisson.

    ``generator`` makes the initial-space draw reproducible; when ``None`` the
    global RNG is used (legacy behaviour).
    """
    if pde.name == "parametric_poisson_1d":
        return None
    device, dtype = param_src.device, param_src.dtype
    p = param_src.reshape(-1, 1)[:n]
    n = p.shape[0]
    x = torch.rand(n, 1, device=device, dtype=dtype,
                   generator=generator) * (pde.right - pde.left) + pde.left
    t = torch.full((n, 1), pde.t0, device=device, dtype=dtype)
    z = torch.cat([t, x, p], dim=1)
    if pde.name == "parametric_burgers_1d":
        target = -torch.sin(math.pi * x)
    elif pde.name == "parametric_allen_cahn_1d":
        target = torch.sin(math.pi * x)
    else:
        raise ValueError(pde.name)
    return z, target


def condition_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean()


@dataclass
class PhysicsScales:
    pde: float
    bc: float
    ic: Optional[float]

    def as_dict(self) -> Dict[str, Optional[float]]:
        return {"pde": self.pde, "bc": self.bc, "ic": self.ic}


def compute_scales(model, pde, param_src: torch.Tensor, n: int = 128,
                   seed: int = 1234) -> PhysicsScales:
    """Fixed scales from direct source-parameter fields only."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    g = torch.Generator(device=device).manual_seed(seed)
    z0 = pde.sample_interior(n, device, dtype, seed=seed)
    p = param_src.reshape(-1, 1)[:n]
    z = pde.make_input(z0[:, :pde.coord_dim], p)
    with torch.no_grad():
        u = model(z)
    # Use the direct-source field mean square as the shared scale.  This is
    # the same denominator as the R11 normalized_residual_loss; normalizing
    # by the residual itself would make the scale near zero and amplify every
    # normalized PDE coefficient.
    field_scale = max(float((u ** 2).mean()), 1e-12)
    ic = initial_data(pde, param_src, n=min(n, 64))
    return PhysicsScales(
        pde=field_scale,
        bc=field_scale,
        ic=None if ic is None else field_scale,
    )


def effective_raw_lambda(lambda_normalized: float, scale: float) -> float:
    """Raw coefficient equivalent to a normalized coefficient.

    normalized = raw / scale, so
    lambda_normalized * normalized = (lambda_normalized / scale) * raw.
    """
    return float(lambda_normalized / max(scale, 1e-12))


def normalized_lambda_for_raw(lambda_raw: float, scale: float) -> float:
    """Normalized coefficient that reproduces a raw coefficient."""
    return float(lambda_raw * scale)


def standard_loss(field: torch.Tensor, pde_raw: torch.Tensor,
                  cl: torch.Tensor, lambda_pde: float = 1e-3,
                  epsilon_cl: float = 0.05) -> Dict[str, torch.Tensor]:
    """Exact R11 objective decomposition (one PDE term only)."""
    return {
        "field": field,
        "pde_raw": pde_raw,
        "pde_weighted": lambda_pde * pde_raw,
        "cl": epsilon_cl * cl,
        "total": field + lambda_pde * pde_raw + epsilon_cl * cl,
    }


def physics_loss(field: torch.Tensor, pde_raw: torch.Tensor,
                 pde_scale: float, bc_raw: Optional[torch.Tensor],
                 bc_scale: Optional[float], ic_raw: Optional[torch.Tensor],
                 ic_scale: Optional[float], cl: torch.Tensor,
                 lambda_pde: float = 0.0, lambda_bc: float = 0.0,
                 lambda_ic: float = 0.0, epsilon_cl: float = 0.05
                 ) -> Dict[str, torch.Tensor]:
    """Normalized physics objective with one PDE term, plus BC/IC."""
    terms: Dict[str, torch.Tensor] = {
        "field": field,
        "pde_raw": pde_raw,
        "pde_normalized": pde_raw / pde_scale,
        "cl": epsilon_cl * cl,
    }
    total = field + lambda_pde * (pde_raw / pde_scale) + epsilon_cl * cl
    if bc_raw is not None and bc_scale is not None:
        terms["bc_raw"] = bc_raw
        terms["bc_normalized"] = bc_raw / bc_scale
        total = total + lambda_bc * (bc_raw / bc_scale)
    if ic_raw is not None and ic_scale is not None:
        terms["ic_raw"] = ic_raw
        terms["ic_normalized"] = ic_raw / ic_scale
        total = total + lambda_ic * (ic_raw / ic_scale)
    terms["total"] = total
    return terms
