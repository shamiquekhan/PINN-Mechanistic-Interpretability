"""Unit tests for the R11 causal-alignment machinery.

These tests are the engineering gate for the synthetic benchmark: an
incorrect alignment operator, a leaky split, or an autograd-broken
intervention must fail here before any PINN result is interpreted.
"""
from __future__ import annotations

import math

import torch

from causal_alignment.counterfactual_dataset import (
    assert_disjoint_splits, enumerate_counterfactuals, split_parameter_values,
)
from causal_alignment.das import DASAligner, DASIntervention, capture_activation
from causal_alignment.orthogonal import (
    complete_orthonormal_basis, random_orthogonal, subspace_distance,
)
from causal_alignment.parametric_pdes import (
    ParametricBurgers1D, ParametricPoisson1D,
)
from causal_alignment.baselines import FixedBasisIntervention
from pinn.model import MLP

DEVICE = torch.device("cpu")
DTYPE = torch.float32


def _pinn(input_dim=2, width=16, depth=2):
    torch.manual_seed(0)
    return MLP(input_dim, 1, [width] * depth, activation="tanh").to(DEVICE, DTYPE)


# ---------------------------------------------------------------------------
# Orthogonality and intervention invariants
# ---------------------------------------------------------------------------

def test_qr_alignment_is_orthogonal():
    aligner = DASAligner(width=16, k=4, init_seed=3)
    q = aligner.orth.matrix()
    eye = torch.eye(16)
    assert torch.allclose(q.T @ q, eye, atol=1e-5)
    assert aligner.orthogonality_error() < 1e-5


def test_zero_interchange_is_identity():
    aligner = DASAligner(width=16, k=3, init_seed=1)
    h = torch.randn(8, 16)
    h_out, _z, _m = aligner.mix(h, h, hard=True)
    assert torch.allclose(h_out, h, atol=1e-5)


def test_interchange_replaces_exactly_k_coordinates():
    aligner = DASAligner(width=16, k=3, init_seed=2)
    hb = torch.randn(8, 16)
    hs = torch.randn(8, 16)
    h_out, z, _m = aligner.mix(hb, hs, hard=True)
    q = aligner.orth.matrix()
    z_b = hb @ q
    z_s = hs @ q
    assert torch.allclose(z[:, :3], z_s[:, :3], atol=1e-5)
    assert torch.allclose(z[:, 3:], z_b[:, 3:], atol=1e-5)


def test_full_basis_completion_preserves_selected_span():
    torch.manual_seed(0)
    selected = torch.randn(3, 12)
    q = complete_orthonormal_basis(selected, 12, seed=7)
    assert q.shape == (12, 12)
    assert torch.allclose(q.T @ q, torch.eye(12), atol=1e-5)
    # The leading three columns must span the selected rows.
    p_sel = selected.T @ torch.linalg.pinv(selected.T)
    p_q = q[:, :3] @ q[:, :3].T
    assert torch.allclose(p_sel @ p_q, p_q, atol=1e-4)
    assert subspace_distance(p_sel, p_q, 3) < 1e-4


def test_random_orthogonal_is_seeded_and_orthogonal():
    a = random_orthogonal(10, seed=5)
    b = random_orthogonal(10, seed=5)
    assert torch.allclose(a, b)
    assert torch.allclose(a.T @ a, torch.eye(10), atol=1e-5)


# ---------------------------------------------------------------------------
# Parametric PDEs and splits
# ---------------------------------------------------------------------------

def test_parametric_poisson_exact_satisfies_residual():
    pde = ParametricPoisson1D(0.5, 1.5)
    x = torch.linspace(-1, 1, 17).reshape(-1, 1)
    a = torch.full_like(x, 1.2)
    z = pde.make_input(x, a).requires_grad_(True)
    u = pde.exact(z)
    r = pde.residual_from_output(u, z, a)
    assert r.abs().max() < 1e-5


def test_parametric_poisson_counterfactual_target():
    pde = ParametricPoisson1D(0.5, 1.5)
    coords = torch.tensor([[0.0], [0.5]], dtype=DTYPE)
    a = torch.tensor([[1.25], [0.75]])
    target = pde.counterfactual_field(coords, a)
    expected = a * torch.sin(math.pi * coords)
    assert torch.allclose(target, expected, atol=1e-6)


def test_burgers_reference_is_finite_and_shaped():
    pde = ParametricBurgers1D(0.01, 0.05, n_spectral=64, n_timesteps=20)
    coords = torch.tensor([[0.0, 0.0], [0.5, 0.1], [1.0, -0.5]])
    nu = torch.tensor([[0.01], [0.03], [0.05]])
    u = pde.counterfactual_field(coords, nu)
    assert u.shape == (3, 1)
    assert torch.isfinite(u).all()
    # The initial condition at t=0 is -sin(pi x).
    assert abs(float(u[0, 0]) - 0.0) < 1e-5


def test_parameter_splits_are_disjoint():
    pde = ParametricPoisson1D(0.5, 1.5)
    splits = split_parameter_values(pde, n_values=13)
    assert_disjoint_splits(splits)
    assert splits["train"].numel() >= 5
    assert splits["val"].numel() >= 2
    assert splits["test"].numel() >= 2


def test_counterfactual_pairs_change_parameter_only():
    pde = ParametricPoisson1D(0.5, 1.5)
    params = torch.tensor([0.6, 0.9, 1.2])
    ds = enumerate_counterfactuals(pde, params.tolist(), n_coords_per_pair=7,
                                  device=DEVICE, dtype=DTYPE)
    assert ds.z_base.shape[0] == ds.z_src.shape[0] == ds.y_cf.shape[0]
    assert ds.z_base.shape[1] == pde.input_dim
    assert (ds.param_base != ds.param_src).all()
    assert torch.allclose(ds.z_base[:, 0], ds.z_src[:, 0])


# ---------------------------------------------------------------------------
# Autograd and hooks
# ---------------------------------------------------------------------------

def test_das_hook_preserves_pde_autograd():
    pde = ParametricPoisson1D(0.5, 1.5)
    model = _pinn(input_dim=2)
    z = pde.sample_interior(32, DEVICE, DTYPE, seed=0)
    z_src = pde.sample_interior(32, DEVICE, DTYPE, seed=99)
    source = capture_activation(model, z_src, layer_index=1)
    hook = DASIntervention(DASAligner(16, k=2), source, hard=True)
    handle = model.acts[1].register_forward_hook(hook)
    try:
        z = z.detach().clone().requires_grad_(True)
        u = model(z)
        r = pde.residual_from_output(u, z)
    finally:
        handle.remove()
    assert r.shape == (32, 1)
    assert torch.isfinite(r).all()
    # The intervened hidden state differs from the natural one.
    assert not torch.allclose(hook.last_hidden, source, atol=1e-6)


def test_fixed_basis_hook_shapes_and_gradients():
    model = _pinn(input_dim=2)
    z = torch.randn(16, 2)
    source = capture_activation(model, z, layer_index=1)
    q = random_orthogonal(16, seed=2)
    hook = FixedBasisIntervention(q, torch.zeros(16), 3, source)
    handle = model.acts[1].register_forward_hook(hook)
    try:
        out = model(z)
    finally:
        handle.remove()
    assert out.shape == (16, 1)
    assert hook.last_hidden.shape == (16, 16)


def test_scaled_field_error_is_finite_at_field_zeros():
    from causal_alignment.metrics import scaled_field_error
    target = torch.zeros(4, 1)
    pred = torch.tensor([[0.0], [1e-6], [0.1], [1.0]])
    err = scaled_field_error(pred, target, scale=1.0)
    assert torch.isfinite(err).all()
    assert err[0] == 0.0


def test_holm_adjust_is_monotone_and_conservative():
    from experiments.r11_das_pinn import holm_adjust
    raw = {"a": 0.001, "b": 0.04, "c": 0.03, "d": 0.2}
    adj = holm_adjust(raw)
    assert adj["a"] <= adj["b"] <= adj["c"] <= adj["d"]
    assert adj["a"] >= raw["a"]


def test_seventeen_value_split_has_four_test_instances():
    pde = ParametricPoisson1D(0.5, 1.5)
    splits = split_parameter_values(pde, n_values=17)
    assert_disjoint_splits(splits)
    assert splits["test"].numel() == 4
    assert splits["val"].numel() == 4


def test_allen_cahn_reference_initial_condition():
    from causal_alignment.parametric_pdes import ParametricAllenCahn1D
    pde = ParametricAllenCahn1D(0.03, 0.08, n_cheb=64, n_timesteps=20)
    coords = torch.tensor([[0.0, 0.0]])
    eps = torch.tensor([[0.05]])
    u = pde.counterfactual_field(coords, eps)
    expected = torch.sin(math.pi * coords[:, 1:2])
    assert torch.allclose(u, expected, atol=1e-5)


def test_allen_cahn_residual_is_finite():
    from causal_alignment.parametric_pdes import ParametricAllenCahn1D
    pde = ParametricAllenCahn1D(0.03, 0.08, n_cheb=64, n_timesteps=20)
    model = _pinn(input_dim=3)
    z = pde.sample_interior(16, DEVICE, DTYPE, seed=0)
    r = pde.residual(model, z)
    assert r.shape == (16, 1)
    assert torch.isfinite(r).all()


def test_intervention_strength_endpoints():
    aligner = DASAligner(width=16, k=3, init_seed=4)
    hb = torch.randn(8, 16)
    hs = torch.randn(8, 16)
    out0, _z0, _m0 = aligner.mix(hb, hs, hard=True, strength=0.0)
    out1, _z1, _m1 = aligner.mix(hb, hs, hard=True, strength=1.0)
    assert torch.allclose(out0, hb, atol=1e-5)
    # At strength 1 the selected coordinates equal the source's.
    q = aligner.orth.matrix()
    z1 = out1 @ q
    zs = hs @ q
    assert torch.allclose(z1[:, :3], zs[:, :3], atol=1e-5)


def test_detach_source_changes_gradient_but_not_values():
    aligner = DASAligner(width=8, k=2, init_seed=5)
    hb = torch.randn(4, 8, requires_grad=True)
    hs = hb * 0.5
    out_det, _, _ = aligner.mix(hb, hs, hard=True, detach_source=True)
    out_coup, _, _ = aligner.mix(hb, hs, hard=True, detach_source=False)
    assert torch.allclose(out_det, out_coup, atol=1e-6)
    g_det = torch.autograd.grad(out_det.sum(), hb, retain_graph=True)[0]
    g_coup = torch.autograd.grad(out_coup.sum(), hb)[0]
    assert not torch.allclose(g_det, g_coup, atol=1e-7)
