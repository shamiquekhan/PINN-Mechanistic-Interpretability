"""Graph and gradient-flow tests for R13.5.3 physics-aware DAS."""
import torch

from causal_alignment.das import DASAligner, DASIntervention, capture_activation
from causal_alignment.parametric_pdes import ParametricPoisson1D
from causal_alignment.physics_losses import pde_raw_loss
from pinn.model import MLP

DEVICE = torch.device("cpu")
DTYPE = torch.float32


def _setup():
    torch.manual_seed(0)
    pde = ParametricPoisson1D(0.5, 1.5)
    model = MLP(2, 1, [8, 8], activation="tanh").to(DEVICE, DTYPE)
    for p in model.parameters():
        p.requires_grad_(False)
    return pde, model


def test_capture_activation_default_is_detached():
    _, model = _setup()
    x = torch.randn(4, 2)
    h = capture_activation(model, x, 1)
    assert h.requires_grad is False


def test_capture_activation_preserve_graph_reaches_input():
    _, model = _setup()
    x = torch.randn(4, 2, requires_grad=True)
    h = capture_activation(model, x, 1, preserve_graph=True)
    assert h.requires_grad is True
    h.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_pde_loss_reaches_alignment_parameters():
    pde, model = _setup()
    x = torch.rand(8, 1)
    p = torch.full((8, 1), 1.1)
    z = pde.make_input(x, p).requires_grad_(True)
    aligner = DASAligner(8, k=1, init_seed=0)
    h_s = capture_activation(model, z, 1, preserve_graph=True)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
    handle = model.acts[1].register_forward_hook(hook)
    try:
        u = model(z)
    finally:
        handle.remove()
    loss = pde_raw_loss(pde, u, z, p)
    loss.backward()
    assert aligner.orth.raw.grad is not None
    assert torch.isfinite(aligner.orth.raw.grad).all()
    assert aligner.orth.raw.grad.abs().sum() > 0


def test_alignment_step_does_not_change_source_weights():
    pde, model = _setup()
    x = torch.rand(8, 1)
    p = torch.full((8, 1), 1.1)
    z = pde.make_input(x, p).requires_grad_(True)
    aligner = DASAligner(8, k=1, init_seed=0)
    opt = torch.optim.Adam(aligner.parameters(), lr=1e-2)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    h_s = capture_activation(model, z, 1, preserve_graph=True)
    hook = DASIntervention(aligner, h_s, hard=True, detach_source=False)
    handle = model.acts[1].register_forward_hook(hook)
    try:
        u = model(z)
    finally:
        handle.remove()
    loss = pde_raw_loss(pde, u, z, p)
    opt.zero_grad()
    loss.backward()
    opt.step()
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_boundary_loss_reaches_alignment_parameters():
    pde, model = _setup()
    p = torch.full((8, 1), 1.1)
    z_bc, y_bc = __import__("causal_alignment.physics_losses", fromlist=["boundary_data"]).boundary_data(pde, p)
    aligner = DASAligner(8, k=1, init_seed=0)
    h_bc = capture_activation(model, z_bc, 1, preserve_graph=True)
    hook = DASIntervention(aligner, h_bc, hard=True, detach_source=False)
    handle = model.acts[1].register_forward_hook(hook)
    try:
        pred = model(z_bc)
    finally:
        handle.remove()
    loss = ((pred - y_bc) ** 2).mean()
    loss.backward()
    assert aligner.orth.raw.grad is not None
    assert torch.isfinite(aligner.orth.raw.grad).all()


def test_initial_condition_loss_reaches_alignment_parameters():
    from causal_alignment.parametric_pdes import ParametricBurgers1D
    from causal_alignment.physics_losses import initial_data
    pde = ParametricBurgers1D(0.01, 0.05, n_spectral=16, n_timesteps=5)
    model = MLP(3, 1, [8, 8], activation="tanh")
    for q in model.parameters():
        q.requires_grad_(False)
    p = torch.full((8, 1), 0.03)
    z_ic, y_ic = initial_data(pde, p)
    aligner = DASAligner(8, k=1, init_seed=0)
    h_ic = capture_activation(model, z_ic, 1, preserve_graph=True)
    hook = DASIntervention(aligner, h_ic, hard=True, detach_source=False)
    handle = model.acts[1].register_forward_hook(hook)
    try:
        pred = model(z_ic)
    finally:
        handle.remove()
    loss = ((pred - y_ic) ** 2).mean()
    loss.backward()
    assert aligner.orth.raw.grad is not None
    assert torch.isfinite(aligner.orth.raw.grad).all()
