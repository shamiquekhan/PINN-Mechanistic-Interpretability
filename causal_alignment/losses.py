"""Losses for continuous-physics Distributed Alignment Search."""
from __future__ import annotations

import torch


def relative_field_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalised field error (the primary DAS behavioural objective)."""
    num = ((pred - target) ** 2).mean()
    den = (target ** 2).mean().clamp(min=eps)
    return num / den


def normalized_residual_loss(residual: torch.Tensor, field: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Dimensionless PDE-residual penalty.

    Raw residuals have PDE-dependent units, so they cannot be added to a
    field loss without a scale.  Dividing the mean squared residual by the
    mean squared field makes the term comparable across PDE families while
    still penalising off-manifold intervened states whose derivatives blow
    up.
    """
    num = (residual ** 2).mean()
    den = (field ** 2).mean().clamp(min=eps)
    return num / den


def counterfactual_latent_loss(
    h_cf: torch.Tensor,
    h_cl: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Counterfactual Latent regulariser (Grant 2025; arXiv:2511.04638).

    ``h_cl`` is the centroid of natural activations that share the
    counterfactual variable value.  The loss keeps the intervened state on
    the natural activation manifold and penalises direction reversal.  This
    matters more for PINNs than for classifiers: an off-manifold state is
    differentiated through the remaining layers, so the PDE residual can
    diverge even when the output field happens to look acceptable.
    """
    d2 = ((h_cf - h_cl) ** 2).sum(dim=-1).mean()
    cos = torch.nn.functional.cosine_similarity(h_cf, h_cl, dim=-1).mean()
    return 0.5 * d2 - 0.5 * cos


def das_objective(
    pred_field: torch.Tensor,
    target_field: torch.Tensor,
    residual: torch.Tensor,
    field_for_scale: torch.Tensor,
    h_cf: torch.Tensor,
    h_cl: torch.Tensor,
    lambda_pde: float = 1e-3,
    epsilon_cl: float = 0.05,
) -> tuple[torch.Tensor, dict]:
    """Total DAS objective with separately reported components."""
    field = relative_field_loss(pred_field, target_field)
    pde = normalized_residual_loss(residual, field_for_scale)
    cl = counterfactual_latent_loss(h_cf, h_cl)
    total = field + lambda_pde * pde + epsilon_cl * cl
    return total, {
        "field": float(field.detach()),
        "pde": float(pde.detach()),
        "cl": float(cl.detach()),
        "total": float(total.detach()),
    }
