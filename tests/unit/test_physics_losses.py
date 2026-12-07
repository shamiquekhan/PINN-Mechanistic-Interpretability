"""Tests for R13.5.3 physics-loss components."""
import math
import torch

from causal_alignment.parametric_pdes import (
    ParametricAllenCahn1D, ParametricBurgers1D, ParametricPoisson1D,
)
from causal_alignment.physics_losses import (
    boundary_data, compute_scales, condition_loss, effective_raw_lambda,
    initial_data, normalized_lambda_for_raw, pde_raw_loss, physics_loss,
    standard_loss,
)

DEVICE = torch.device("cpu")
DTYPE = torch.float32


def test_poisson_exact_residual_is_near_zero():
    pde = ParametricPoisson1D(0.5, 1.5)
    x = torch.linspace(-1, 1, 17).reshape(-1, 1)
    p = torch.full_like(x, 1.2)
    z = pde.make_input(x, p).requires_grad_(True)
    u = pde.exact(z)
    assert float(pde_raw_loss(pde, u, z, p)) < 1e-6


def test_boundary_and_initial_data_contracts():
    pde = ParametricBurgers1D(0.01, 0.05, n_spectral=32, n_timesteps=10)
    p = torch.full((16, 1), 0.03)
    z_bc, y_bc = boundary_data(pde, p)
    assert z_bc.shape[0] == 32 and y_bc.shape[0] == 32
    assert torch.allclose(y_bc, torch.zeros_like(y_bc))
    z_ic, y_ic = initial_data(pde, p)
    assert z_ic.shape[0] == 16
    assert torch.allclose(y_ic, -torch.sin(math.pi * z_ic[:, 1:2]), atol=1e-5)
    assert initial_data(ParametricPoisson1D(0.5, 1.5), p) is None


def test_condition_loss_zero_for_identical():
    x = torch.randn(8, 1)
    assert float(condition_loss(x, x)) == 0.0


def test_standard_loss_has_one_pde_term():
    field = torch.tensor(1.0)
    pde = torch.tensor(2.0)
    cl = torch.tensor(3.0)
    terms = standard_loss(field, pde, cl, lambda_pde=1e-3, epsilon_cl=0.05)
    assert set(terms) >= {"field", "pde_raw", "pde_weighted", "cl", "total"}
    assert torch.allclose(terms["total"], field + 1e-3 * pde + 0.05 * cl)


def test_physics_loss_normalization_and_bc_ic():
    field = torch.tensor(1.0)
    pde = torch.tensor(2.0)
    bc = torch.tensor(4.0)
    ic = torch.tensor(8.0)
    cl = torch.tensor(3.0)
    terms = physics_loss(field, pde, 2.0, bc, 4.0, ic, 8.0, cl,
                         lambda_pde=0.5, lambda_bc=0.25, lambda_ic=0.125)
    assert "pde_normalized" in terms and "bc_normalized" in terms
    assert torch.allclose(terms["pde_normalized"], torch.tensor(1.0))
    assert torch.allclose(terms["total"],
                          field + 0.5 * 1.0 + 0.25 * 1.0 + 0.125 * 1.0 + 0.05 * cl)


def test_lambda_conversion_round_trip():
    scale = 4.0
    norm = normalized_lambda_for_raw(1e-3, scale)
    assert abs(effective_raw_lambda(norm, scale) - 1e-3) < 1e-12


def test_compute_scales_positive_for_three_families():
    for pde in (ParametricPoisson1D(0.5, 1.5),
                ParametricBurgers1D(0.01, 0.05, n_spectral=32, n_timesteps=10),
                ParametricAllenCahn1D(0.03, 0.08, n_cheb=32, n_timesteps=10)):
        from pinn.model import MLP
        model = MLP(pde.input_dim, 1, [8], activation="tanh")
        p = torch.full((8, 1), pde.param_center)
        scales = compute_scales(model, pde, p, n=8)
        assert scales.pde > 0 and scales.bc > 0
        if pde.name == "parametric_poisson_1d":
            assert scales.ic is None
        else:
            assert scales.ic is not None and scales.ic > 0
