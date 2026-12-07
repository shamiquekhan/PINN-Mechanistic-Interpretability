"""Tests for the canonical R13 residual evaluator."""
import math
import torch

from causal_alignment.residual_metrics import (
    field_derivatives, residual_statistics, residual_terms,
)
from causal_alignment.parametric_pdes import ParametricPoisson1D, ParametricBurgers1D

DEVICE = torch.device("cpu")
DTYPE = torch.float32


def test_residual_statistics_raw_and_normalized_relationships():
    u = torch.tensor([[1.0], [2.0]])
    r = torch.tensor([[0.5], [-0.5]])
    stats = residual_statistics({"total": r}, u)
    t = stats["total"]
    assert abs(t["raw_mean_sq"] - (r ** 2).mean().item()) < 1e-6
    assert abs(t["mean"] - r.mean().item()) < 1e-6
    assert abs(t["rms"] - (r ** 2).mean().sqrt().item()) < 1e-6
    assert abs(t["l2_numerator"] - 0.5) < 1e-6
    assert abs(t["l2_denominator"] - 5.0) < 1e-6
    assert abs(t["global_relative_l2"] - (0.5 ** 0.5 / 5 ** 0.5)) < 1e-6


def test_poisson_exact_field_has_zero_residual():
    pde = ParametricPoisson1D(0.5, 1.5)
    x = torch.linspace(-1, 1, 17).reshape(-1, 1)
    a = torch.full_like(x, 1.2)
    z = pde.make_input(x, a).requires_grad_(True)
    u = pde.exact(z)
    d = field_derivatives(u, z, pde.coord_dim)
    terms = residual_terms(pde, d, z, a)
    stats = residual_statistics(terms, u)
    assert stats["total"]["max_abs"] < 1e-5


def test_burgers_components_exist():
    pde = ParametricBurgers1D(0.01, 0.05, n_spectral=32, n_timesteps=10)
    z = pde.sample_interior(8, DEVICE, DTYPE, seed=0).requires_grad_(True)
    u = pde.exact(z)
    d = field_derivatives(u, z, pde.coord_dim)
    terms = residual_terms(pde, d, z, pde.physical_param(z[:, 2:3]))
    assert set(terms) == {"ut", "advection", "diffusion", "total"}
    stats = residual_statistics(terms, u)
    assert "per_example_relative_mean" in stats["total"]
