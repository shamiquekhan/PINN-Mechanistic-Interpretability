"""Tests for the R13.5.1 derivative objective."""
import math
import torch

from causal_alignment.parametric_pdes import ParametricPoisson1D
from experiments.r13_derivative_das import _deriv_loss


def _setup():
    pde = ParametricPoisson1D(0.5, 1.5)
    x = torch.linspace(-0.8, 0.8, 16).reshape(-1, 1)
    a = torch.full_like(x, 1.1)
    z = pde.make_input(x, a).requires_grad_(True)
    u = pde.exact(z)
    return pde, z, u


def test_derivative_loss_is_zero_for_identical_fields():
    pde, z, u = _setup()
    scales = {"u": float((u ** 2).mean()) + 1e-8,
              "u_x": 1.0, "u_xx": 1.0}
    loss, terms = _deriv_loss(u, u, z, pde, scales, {"u": 1.0, "u_x": 1.0, "u_xx": 1.0})
    assert float(loss) < 1e-8
    assert all(v < 1e-8 for v in terms.values())


def test_derivative_loss_has_gradient():
    pde, z, u = _setup()
    amp = torch.tensor([0.1], requires_grad=True)
    pred = u + amp * torch.sin(2 * math.pi * z[:, 0:1])
    scales = {"u": 1.0, "u_x": 1.0, "u_xx": 1.0}
    loss, _ = _deriv_loss(pred, u, z, pde, scales, {"u": 1.0, "u_x": 1.0, "u_xx": 1.0})
    loss.backward()
    assert amp.grad is not None
    assert torch.isfinite(amp.grad).all()
    assert amp.grad.abs().sum() > 0
