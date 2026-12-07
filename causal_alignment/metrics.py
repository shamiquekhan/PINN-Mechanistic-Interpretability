"""Metrics and paired statistical tests for R11.

The primary endpoint is held-out counterfactual field error.  The primary
comparison is DAS versus a matched random orthogonal basis, evaluated on
exactly the same frozen network, layer, source-target pairs and test
examples.  Secondary endpoints are the PDE residual, boundary/initial-
condition error, and subspace stability across alignment seeds.
"""
from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import torch


def relative_field_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-example relative error, shape (n,)."""
    num = ((pred - target) ** 2).reshape(pred.shape[0], -1).sum(dim=1)
    den = (target ** 2).reshape(target.shape[0], -1).sum(dim=1).clamp(min=eps)
    return torch.sqrt(num / den)


def scaled_field_error(
    pred: torch.Tensor,
    target: torch.Tensor,
    scale: float | torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-example field error normalised by a global field scale.

    Pointwise relative error is ill-conditioned where the reference field is
    near zero (e.g. Poisson solutions at the Dirichlet boundary).  The
    primary R11 endpoint therefore divides each example's L2 error by the
    RMS of the whole held-out target field, which is stable and still
    comparable across methods.  The pointwise-relative version is retained
    as a secondary diagnostic.
    """
    if scale is None:
        scale_t = target.pow(2).mean().sqrt()
    elif isinstance(scale, torch.Tensor):
        scale_t = scale
    else:
        scale_t = torch.tensor(float(scale), device=target.device, dtype=target.dtype)
    num = torch.linalg.vector_norm(pred - target, dim=1)
    return num / (scale_t + eps)


def residual_magnitude(
    pde,
    model,
    coords: torch.Tensor,
    z_base: torch.Tensor,
    param_src: torch.Tensor,
    hook=None,
    layer_index: int = 1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-example PDE residual under the counterfactual operator.

    The hook (if supplied) is installed while the field is evaluated, so the
    residual is computed on the *intervened* field.  Derivatives are taken
    with respect to the base coordinates, not the parameter column.
    """
    z = z_base.detach().clone().requires_grad_(True)
    handle = None
    if hook is not None:
        handle = model.acts[layer_index].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            u = model(z)
            r = pde.residual_from_output(u, z, param_src)
    finally:
        if handle is not None:
            handle.remove()
    r = r.detach()
    denom = torch.linalg.vector_norm(u.detach(), dim=1).clamp(min=eps)
    return torch.linalg.vector_norm(r, dim=1) / denom


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> Dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan"),
                "n": 0}
    rng = np.random.default_rng(seed)
    means = np.array([
        arr[rng.integers(0, arr.size, arr.size)].mean() for _ in range(n_boot)
    ])
    return {
        "mean": float(arr.mean()),
        "ci_lower": float(np.quantile(means, alpha / 2)),
        "ci_upper": float(np.quantile(means, 1 - alpha / 2)),
        "n": int(arr.size),
    }


def paired_sign_flip_pvalue(
    diffs: Sequence[float],
    n_perm: int = 5000,
    seed: int = 0,
) -> float:
    """Two-sided sign-flip randomisation p-value for a paired mean.

    Under the null, the signs of paired differences are exchangeable.  This
    is the calibrated alternative to the overly conservative max-control
    sign test documented in ``docs/preregistration_statistical_audit``.
    """
    arr = np.asarray([d for d in diffs if np.isfinite(d)], dtype=float)
    if arr.size == 0:
        return float("nan")
    obs = abs(arr.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, arr.size))
    perm = np.abs((signs * arr).mean(axis=1))
    return float((np.sum(perm >= obs) + 1) / (n_perm + 1))


def paired_comparison(
    method_errors: Sequence[float],
    control_errors: Sequence[float],
    seed: int = 0,
) -> Dict[str, float]:
    """Paired advantage of ``method`` over ``control`` (positive = better)."""
    a = np.asarray(method_errors, dtype=float)
    b = np.asarray(control_errors, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ: {a.shape} vs {b.shape}")
    diffs = b - a  # positive means the method has lower error
    ci = bootstrap_mean_ci(diffs, seed=seed)
    return {
        "mean_advantage": ci["mean"],
        "ci_lower": ci["ci_lower"],
        "ci_upper": ci["ci_upper"],
        "p_sign_flip": paired_sign_flip_pvalue(diffs, seed=seed),
        "n_pairs": int(diffs.size),
        "frac_positive": float(np.mean(diffs > 0)) if diffs.size else float("nan"),
    }


def aggregate_by_pair(
    errors: torch.Tensor,
    pair_id: torch.Tensor,
) -> np.ndarray:
    """Average per-example errors within each counterfactual pair."""
    out = []
    for pid in torch.unique(pair_id).tolist():
        mask = pair_id == pid
        if mask.any():
            out.append(float(errors[mask].mean()))
    return np.asarray(out, dtype=float)


def summarize_errors(
    errors: torch.Tensor,
    pair_id: torch.Tensor,
    seed: int = 0,
) -> Dict[str, float]:
    per_pair = aggregate_by_pair(errors, pair_id)
    ci = bootstrap_mean_ci(per_pair, seed=seed)
    return {
        "mean": ci["mean"],
        "ci_lower": ci["ci_lower"],
        "ci_upper": ci["ci_upper"],
        "n_pairs": ci["n"],
        "n_examples": int(errors.numel()),
    }


def normalized_advantage(method_error: float, control_error: float, eps: float = 1e-12) -> float:
    """Relative error reduction versus a control (positive = method better)."""
    return float((control_error - method_error) / (control_error + eps))


def mean_of_dicts(dicts: Iterable[Dict[str, float]]) -> Dict[str, float]:
    rows = [d for d in dicts if d]
    if not rows:
        return {}
    keys = set.intersection(*(set(r) for r in rows)) if len(rows) > 1 else set(rows[0])
    return {k: float(np.nanmean([r[k] for r in rows])) for k in sorted(keys)}
