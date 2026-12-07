"""Parametric PDE families used by the R11 causal-alignment experiment.

Why a parametric family?
------------------------
A checkpoint trained on one fixed PDE instance cannot support a valid
counterfactual that changes a physical parameter it never saw.  The R11
design therefore trains a *parameter-conditioned* PINN on a family of
solutions, freezes it, and asks whether the parameter is represented in a
causally interchangeable subspace.

Two families are implemented:

* ``ParametricPoisson1D`` -- ``-u_xx = a * pi^2 * sin(pi x)`` on
  ``[-1, 1]`` with zero Dirichlet data.  The exact solution is
  ``u(x; a) = a * sin(pi x)``.  The high-level variable is the forcing
  amplitude ``a``.
* ``ParametricBurgers1D`` -- viscous Burgers
  ``u_t + u u_x = nu u_xx`` on ``[-1, 1] x [0, 1]`` with
  ``u(0, x) = -sin(pi x)`` and zero Dirichlet data.  The high-level
  variable is the viscosity ``nu``; reference solutions are computed by
  the same integrating-factor pseudo-spectral solver used elsewhere in the
  repository, generalised over ``nu``.

Every PDE returns model inputs as ``[coordinates..., normalised_parameter]``.
The parameter column is mapped to a physical value internally, so the
network never needs to know the physical units.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

Array = torch.Tensor


# ---------------------------------------------------------------------------
# Reference family: viscous Burgers over viscosity
# ---------------------------------------------------------------------------

class BurgersReferenceFamily:
    """Cached Chebyshev-collocation Burgers solutions on a viscosity grid.

    The earlier repository solver treated the domain as periodic while the
    PINN enforced zero Dirichlet data at ``x = +/-1``.  That mismatch is
    tolerable for the original convergence benchmark but not for a
    counterfactual study, where the reference field is the target.  This
    solver enforces the same Dirichlet boundary conditions as the PINN:
    an IMEX Crank-Nicolson step treats diffusion implicitly and advection
    explicitly on a Chebyshev grid.
    """

    def __init__(
        self,
        viscosity_values: Sequence[float],
        left: float = -1.0,
        right: float = 1.0,
        t0: float = 0.0,
        tT: float = 1.0,
        n_cheb: int = 128,
        n_timesteps: int = 200,
        dt: float = 1e-3,
    ):
        self.viscosity_values = torch.tensor(list(viscosity_values), dtype=torch.float32)
        self.left, self.right = left, right
        self.t0, self.tT = t0, tT
        self.n_cheb = n_cheb
        self.n_timesteps = n_timesteps
        self.dt = dt
        self.t = torch.linspace(t0, tT, n_timesteps + 1)
        solutions, x = [], None
        for nu in self.viscosity_values:
            x, u = self._solve(float(nu))
            solutions.append(u)
        self.x = torch.tensor(x, dtype=torch.float32)
        self.U = torch.tensor(np.stack(solutions, axis=0), dtype=torch.float32)

    @staticmethod
    def _cheb(n: int):
        if n == 0:
            return np.array([[0.0]]), np.array([1.0])
        x = np.cos(np.pi * np.arange(n + 1) / n)
        c = np.ones(n + 1)
        c[0] = 2.0
        c[-1] = 2.0
        c = c * ((-1.0) ** np.arange(n + 1))
        X = np.tile(x, (n + 1, 1)).T
        dX = X - X.T
        D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))
        D = D - np.diag(D.sum(axis=1))
        return D, x

    def _solve(self, nu: float):
        from scipy.linalg import lu_factor, lu_solve

        n = self.n_cheb
        D, x = self._cheb(n)
        order = np.argsort(x)
        x = x[order]
        D = D[order][:, order]
        D2 = D @ D
        u = -np.sin(np.pi * x)
        u[0] = u[-1] = 0.0
        A = np.eye(n + 1) - 0.5 * self.dt * nu * D2
        B = np.eye(n + 1) + 0.5 * self.dt * nu * D2
        A[0, :] = 0.0
        A[0, 0] = 1.0
        A[-1, :] = 0.0
        A[-1, -1] = 1.0
        B[0, :] = 0.0
        B[-1, :] = 0.0
        lu = lu_factor(A)

        nsteps = int(round((self.tT - self.t0) / self.dt))
        save_every = max(1, nsteps // self.n_timesteps)
        U = [u.copy()]
        for step in range(1, nsteps + 1):
            adv = -u * (D @ u)
            rhs = B @ u + self.dt * adv
            rhs[0] = 0.0
            rhs[-1] = 0.0
            u = lu_solve(lu, rhs)
            if step % save_every == 0 and len(U) < self.n_timesteps + 1:
                U.append(u.copy())
        # Guarantee exactly (n_timesteps + 1) snapshots.
        while len(U) < self.n_timesteps + 1:
            U.append(u.copy())
        return x, np.stack(U[: self.n_timesteps + 1], axis=0)

    def _field_at(self, t: Array, x: Array, idx: Array, u: Array) -> Array:
        """Bilinear interpolation of the cached solution at param index idx."""
        P, T, N = u.shape
        ti = (t - self.t0) / (self.tT - self.t0) * (T - 1)
        ti = ti.clamp(0.0, T - 1.001)
        i0 = ti.floor().long()
        fi = ti - i0.to(ti.dtype)
        xg = self.x.to(x.device, x.dtype)
        xq = x.clamp(float(xg[0]), float(xg[-1]))
        j = torch.searchsorted(xg, xq, right=True).clamp(1, N - 1)
        j0 = j - 1
        x0, x1 = xg[j0], xg[j]
        fj = (xq - x0) / (x1 - x0).clamp(min=1e-12)
        flat = u.reshape(-1)
        base = idx * (T * N) + i0 * N + j0
        u00 = flat[base]
        u01 = flat[base + 1]
        u10 = flat[base + N]
        u11 = flat[base + N + 1]
        return (u00 * (1 - fi) * (1 - fj) + u01 * (1 - fi) * fj +
                u10 * fi * (1 - fj) + u11 * fi * fj)

    def field(self, t: Array, x: Array, nu: Array) -> Array:
        """Interpolate in (t, x) and linearly in viscosity."""
        t = t.reshape(-1)
        x = x.reshape(-1)
        nu = nu.reshape(-1)
        vals = self.viscosity_values.to(nu.device, nu.dtype)
        u = self.U.to(nu.device, nu.dtype)
        if vals.numel() == 1:
            idx = torch.zeros_like(nu, dtype=torch.long)
            return self._field_at(t, x, idx, u).reshape(-1, 1)
        hi = torch.searchsorted(vals, nu)
        hi = hi.clamp(1, vals.numel() - 1)
        lo = hi - 1
        w = (nu - vals[lo]) / (vals[hi] - vals[lo]).clamp(min=1e-12)
        u0 = self._field_at(t, x, lo, u)
        u1 = self._field_at(t, x, hi, u)
        return ((1 - w) * u0 + w * u1).reshape(-1, 1)


# ---------------------------------------------------------------------------
# Base parametric PDE
# ---------------------------------------------------------------------------

class ParametricPDE:
    """Interface shared by the parametric families."""

    name = "parametric_pde"
    input_dim = 2
    coord_dim = 1
    param_name = "parameter"
    param_min = 0.0
    param_max = 1.0

    def __init__(self, param_min: float, param_max: float):
        self.param_min = float(param_min)
        self.param_max = float(param_max)
        self.param_center = 0.5 * (self.param_min + self.param_max)
        self.param_half = 0.5 * (self.param_max - self.param_min)
        if self.param_half <= 0:
            raise ValueError("param_max must exceed param_min")

    def physical_param(self, s: Array) -> Array:
        """Map normalised s in [-1, 1] to the physical parameter."""
        return self.param_center + self.param_half * s

    def normalised_param(self, p: Array) -> Array:
        return (p - self.param_center) / self.param_half

    def make_input(self, coords: Array, param: Array) -> Array:
        """Build model input ``[coords..., s]`` from physical parameter values."""
        if param.ndim == 1:
            param = param.reshape(-1, 1)
        s = self.normalised_param(param)
        return torch.cat([coords, s], dim=1)

    def sample_interior(
        self,
        n: int,
        device: torch.device,
        dtype: torch.dtype,
        seed: Optional[int] = None,
        spatial_bias: Optional[float] = None,
    ) -> Array:
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        coords = self._sample_coords(n, device, dtype, gen, spatial_bias)
        s = torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * 2.0 - 1.0
        return torch.cat([coords, s], dim=1)

    def _sample_coords(self, n, device, dtype, gen, spatial_bias=None) -> Array:
        raise NotImplementedError

    def residual_from_output(
        self,
        u: Array,
        z: Array,
        param_s: Optional[Array] = None,
    ) -> Array:
        """PDE operator applied to an already-computed output ``u(z)``."""
        raise NotImplementedError

    def exact(self, z: Array) -> Array:
        """Reference solution at the (coordinate, parameter) rows of z."""
        raise NotImplementedError

    def counterfactual_field(self, coords: Array, param_s: Array) -> Array:
        """Reference field at coords under the counterfactual parameter."""
        raise NotImplementedError

    def boundary_residual(self, model: nn.Module) -> Array:
        raise NotImplementedError

    def validation_samples(
        self, n: int, device: torch.device, dtype: torch.dtype,
        param: Optional[float] = None, seed: int = 1234,
    ) -> Array:
        raise NotImplementedError

    # -- shared autograd helpers ----------------------------------------

    @staticmethod
    def _grad(u: Array, z: Array, create_graph: bool = True) -> Array:
        return torch.autograd.grad(
            u, z, torch.ones_like(u), create_graph=create_graph
        )[0]

    def relative_error(
        self, model: nn.Module, n: int, device, dtype, param: Optional[float] = None,
        seed: int = 1234,
    ) -> float:
        z = self.validation_samples(n, device, dtype, param=param, seed=seed)
        with torch.no_grad():
            pred = model(z)
            ref = self.exact(z)
        return float(torch.linalg.vector_norm(pred - ref) /
                     torch.linalg.vector_norm(ref).clamp(min=1e-12))


# ---------------------------------------------------------------------------
# Parametric Poisson: -u_xx = a pi^2 sin(pi x)
# ---------------------------------------------------------------------------

class ParametricPoisson1D(ParametricPDE):
    name = "parametric_poisson_1d"
    input_dim = 2
    coord_dim = 1
    param_name = "amplitude"

    def __init__(self, amplitude_min: float = 0.5, amplitude_max: float = 1.5,
                 left: float = -1.0, right: float = 1.0):
        super().__init__(amplitude_min, amplitude_max)
        self.left, self.right = left, right

    def _sample_coords(self, n, device, dtype, gen, spatial_bias=None):
        return torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * \
            (self.right - self.left) + self.left

    def _forcing(self, x: Array, a: Array) -> Array:
        return a * (math.pi ** 2) * torch.sin(math.pi * x)

    def residual_from_output(self, u, z, param_s=None):
        g = self._grad(u, z)
        ux = g[:, 0:1]
        uxx = self._grad(ux, z)[:, 0:1]
        x = z[:, 0:1]
        a = self.physical_param(z[:, 1:2]) if param_s is None else param_s.reshape(-1, 1)
        return uxx + self._forcing(x, a)

    def residual(self, model: nn.Module, z: Array) -> Array:
        z = z.requires_grad_(True)
        return self.residual_from_output(model(z), z)

    def exact(self, z: Array) -> Array:
        x = z[:, 0:1]
        a = self.physical_param(z[:, 1:2])
        return a * torch.sin(math.pi * x)

    def counterfactual_field(self, coords: Array, param_s: Array) -> Array:
        return param_s.reshape(-1, 1) * torch.sin(math.pi * coords[:, 0:1])

    def boundary_residual(self, model: nn.Module) -> Array:
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        nb = 64
        gen = torch.Generator(device=device).manual_seed(17)
        s = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * 2 - 1
        s = torch.cat([s, s], dim=0)
        x = torch.cat([
            torch.full((nb, 1), self.left, device=device, dtype=dtype),
            torch.full((nb, 1), self.right, device=device, dtype=dtype),
        ], dim=0)
        z = torch.cat([x, s], dim=1)
        return model(z) ** 2

    def validation_samples(self, n, device, dtype, param=None, seed=1234):
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * \
            (self.right - self.left) + self.left
        if param is None:
            p = torch.full((n, 1), self.param_center, device=device, dtype=dtype)
        else:
            p = torch.full((n, 1), float(param), device=device, dtype=dtype)
        return self.make_input(x, p)


# ---------------------------------------------------------------------------
# Parametric Burgers: viscosity family
# ---------------------------------------------------------------------------

class ParametricBurgers1D(ParametricPDE):
    name = "parametric_burgers_1d"
    input_dim = 3
    coord_dim = 2
    param_name = "viscosity"

    def __init__(
        self,
        viscosity_min: float = 0.01,
        viscosity_max: float = 0.05,
        left: float = -1.0,
        right: float = 1.0,
        t0: float = 0.0,
        tT: float = 1.0,
        n_spectral: int = 256,
        n_timesteps: int = 200,
    ):
        super().__init__(viscosity_min, viscosity_max)
        self.left, self.right, self.t0, self.tT = left, right, t0, tT
        n_grid = 17
        nus = np.linspace(viscosity_min, viscosity_max, n_grid)
        self.reference = BurgersReferenceFamily(
            nus, left=left, right=right, t0=t0, tT=tT,
            n_cheb=min(128, n_spectral), n_timesteps=n_timesteps,
        )

    def _sample_coords(self, n, device, dtype, gen, spatial_bias=None):
        t = torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * \
            (self.tT - self.t0) + self.t0
        x = torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * \
            (self.right - self.left) + self.left
        return torch.cat([t, x], dim=1)

    def residual_from_output(self, u, z, param_s=None):
        g = self._grad(u, z)
        u_t = g[:, 0:1]
        u_x = g[:, 1:2]
        u_xx = self._grad(u_x, z)[:, 1:2]
        nu = self.physical_param(z[:, 2:3]) if param_s is None else param_s.reshape(-1, 1)
        return u_t + u * u_x - nu * u_xx

    def residual(self, model: nn.Module, z: Array) -> Array:
        z = z.requires_grad_(True)
        return self.residual_from_output(model(z), z)

    def exact(self, z: Array) -> Array:
        t = z[:, 0]
        x = z[:, 1]
        nu = self.physical_param(z[:, 2:3]).reshape(-1)
        return self.reference.field(t, x, nu).to(z.device, z.dtype)

    def counterfactual_field(self, coords: Array, param_s: Array) -> Array:
        t = coords[:, 0]
        x = coords[:, 1]
        return self.reference.field(t, x, param_s.reshape(-1)).to(coords.device, coords.dtype)

    def boundary_residual(self, model: nn.Module) -> Array:
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        gen = torch.Generator(device=device).manual_seed(23)
        nb = 64
        s = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * 2 - 1
        # Spatial Dirichlet at x = +/-1.
        t = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * \
            (self.tT - self.t0) + self.t0
        z_left = torch.cat([
            t, torch.full_like(t, self.left), s
        ], dim=1)
        z_right = torch.cat([
            t, torch.full_like(t, self.right), s
        ], dim=1)
        # Initial condition at t = 0, u0 = -sin(pi x).
        x = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * \
            (self.right - self.left) + self.left
        z_ic = torch.cat([
            torch.full_like(x, self.t0), x, s
        ], dim=1)
        u_ic = model(z_ic)
        target = -torch.sin(math.pi * x)
        return torch.cat([
            (model(z_left) ** 2).reshape(-1),
            (model(z_right) ** 2).reshape(-1),
            ((u_ic - target) ** 2).reshape(-1),
        ])

    def validation_samples(self, n, device, dtype, param=None, seed=1234):
        gen = torch.Generator(device=device).manual_seed(seed)
        n_side = max(2, int(math.ceil(math.sqrt(n))))
        t = torch.linspace(self.t0, self.tT, n_side, device=device, dtype=dtype)
        x = torch.linspace(self.left, self.right, n_side, device=device, dtype=dtype)
        gt, gx = torch.meshgrid(t, x, indexing="ij")
        coords = torch.stack([gt.flatten(), gx.flatten()], dim=1)
        p = self.param_center if param is None else float(param)
        param_t = torch.full((coords.shape[0], 1), p, device=device, dtype=dtype)
        return self.make_input(coords, param_t)


# ---------------------------------------------------------------------------
# Parametric Allen-Cahn: epsilon family
# ---------------------------------------------------------------------------

class AllenCahnReferenceFamily:
    """Cached Chebyshev-collocation Allen-Cahn solutions over epsilon.

    ``u_t = eps^2 u_xx + u - u^3`` on ``[-1, 1]`` with zero Dirichlet data
    and ``u(0, x) = sin(pi x)``.  Diffusion is implicit (Crank-Nicolson) and
    the reaction is explicit, matching the Dirichlet operator enforced by
    the PINN.  The older repository Allen-Cahn solver used periodic data;
    R11 needs the reference and the network to solve the same boundary-value
    problem.
    """

    def __init__(
        self,
        epsilon_values: Sequence[float],
        left: float = -1.0,
        right: float = 1.0,
        t0: float = 0.0,
        tT: float = 1.0,
        n_cheb: int = 96,
        n_timesteps: int = 200,
        dt: float = 1e-3,
    ):
        self.epsilon_values = torch.tensor(list(epsilon_values), dtype=torch.float32)
        self.left, self.right = left, right
        self.t0, self.tT = t0, tT
        self.n_cheb = n_cheb
        self.n_timesteps = n_timesteps
        self.dt = dt
        self.t = torch.linspace(t0, tT, n_timesteps + 1)
        solutions, x = [], None
        for eps in self.epsilon_values:
            x, u = self._solve(float(eps))
            solutions.append(u)
        self.x = torch.tensor(x, dtype=torch.float32)
        self.U = torch.tensor(np.stack(solutions, axis=0), dtype=torch.float32)

    @staticmethod
    def _cheb(n: int):
        if n == 0:
            return np.array([[0.0]]), np.array([1.0])
        x = np.cos(np.pi * np.arange(n + 1) / n)
        c = np.ones(n + 1)
        c[0] = 2.0
        c[-1] = 2.0
        c = c * ((-1.0) ** np.arange(n + 1))
        X = np.tile(x, (n + 1, 1)).T
        dX = X - X.T
        D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))
        D = D - np.diag(D.sum(axis=1))
        return D, x

    def _solve(self, eps: float):
        from scipy.linalg import lu_factor, lu_solve

        n = self.n_cheb
        D, x = self._cheb(n)
        order = np.argsort(x)
        x = x[order]
        D = D[order][:, order]
        D2 = D @ D
        u = np.sin(np.pi * x)
        u[0] = u[-1] = 0.0
        lam = eps ** 2
        A = np.eye(n + 1) - 0.5 * self.dt * lam * D2
        B = np.eye(n + 1) + 0.5 * self.dt * lam * D2
        A[0, :] = 0.0
        A[0, 0] = 1.0
        A[-1, :] = 0.0
        A[-1, -1] = 1.0
        B[0, :] = 0.0
        B[-1, :] = 0.0
        lu = lu_factor(A)

        nsteps = int(round((self.tT - self.t0) / self.dt))
        save_every = max(1, nsteps // self.n_timesteps)
        U = [u.copy()]
        for step in range(1, nsteps + 1):
            reaction = u - u ** 3
            rhs = B @ u + self.dt * reaction
            rhs[0] = 0.0
            rhs[-1] = 0.0
            u = lu_solve(lu, rhs)
            if step % save_every == 0 and len(U) < self.n_timesteps + 1:
                U.append(u.copy())
        while len(U) < self.n_timesteps + 1:
            U.append(u.copy())
        return x, np.stack(U[: self.n_timesteps + 1], axis=0)

    def _field_at(self, t: Array, x: Array, idx: Array, u: Array) -> Array:
        P, T, N = u.shape
        ti = (t - self.t0) / (self.tT - self.t0) * (T - 1)
        ti = ti.clamp(0.0, T - 1.001)
        i0 = ti.floor().long()
        fi = ti - i0.to(ti.dtype)
        xg = self.x.to(x.device, x.dtype)
        xq = x.clamp(float(xg[0]), float(xg[-1]))
        j = torch.searchsorted(xg, xq, right=True).clamp(1, N - 1)
        j0 = j - 1
        x0, x1 = xg[j0], xg[j]
        fj = (xq - x0) / (x1 - x0).clamp(min=1e-12)
        flat = u.reshape(-1)
        base = idx * (T * N) + i0 * N + j0
        u00 = flat[base]
        u01 = flat[base + 1]
        u10 = flat[base + N]
        u11 = flat[base + N + 1]
        return (u00 * (1 - fi) * (1 - fj) + u01 * (1 - fi) * fj +
                u10 * fi * (1 - fj) + u11 * fi * fj)

    def field(self, t: Array, x: Array, eps: Array) -> Array:
        t = t.reshape(-1)
        x = x.reshape(-1)
        eps = eps.reshape(-1)
        vals = self.epsilon_values.to(eps.device, eps.dtype)
        u = self.U.to(eps.device, eps.dtype)
        if vals.numel() == 1:
            idx = torch.zeros_like(eps, dtype=torch.long)
            return self._field_at(t, x, idx, u).reshape(-1, 1)
        hi = torch.searchsorted(vals, eps)
        hi = hi.clamp(1, vals.numel() - 1)
        lo = hi - 1
        w = (eps - vals[lo]) / (vals[hi] - vals[lo]).clamp(min=1e-12)
        u0 = self._field_at(t, x, lo, u)
        u1 = self._field_at(t, x, hi, u)
        return ((1 - w) * u0 + w * u1).reshape(-1, 1)


class ParametricAllenCahn1D(ParametricPDE):
    name = "parametric_allen_cahn_1d"
    input_dim = 3
    coord_dim = 2
    param_name = "epsilon"

    def __init__(
        self,
        epsilon_min: float = 0.03,
        epsilon_max: float = 0.08,
        left: float = -1.0,
        right: float = 1.0,
        t0: float = 0.0,
        tT: float = 1.0,
        n_cheb: int = 96,
        n_timesteps: int = 200,
    ):
        super().__init__(epsilon_min, epsilon_max)
        self.left, self.right, self.t0, self.tT = left, right, t0, tT
        n_grid = 17
        eps = np.linspace(epsilon_min, epsilon_max, n_grid)
        self.reference = AllenCahnReferenceFamily(
            eps, left=left, right=right, t0=t0, tT=tT,
            n_cheb=n_cheb, n_timesteps=n_timesteps,
        )

    def _sample_coords(self, n, device, dtype, gen, spatial_bias=None):
        t = torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * \
            (self.tT - self.t0) + self.t0
        x = torch.rand(n, 1, device=device, dtype=dtype, generator=gen) * \
            (self.right - self.left) + self.left
        return torch.cat([t, x], dim=1)

    def residual_from_output(self, u, z, param_s=None):
        g = self._grad(u, z)
        u_t = g[:, 0:1]
        u_x = g[:, 1:2]
        u_xx = self._grad(u_x, z)[:, 1:2]
        eps = self.physical_param(z[:, 2:3]) if param_s is None else param_s.reshape(-1, 1)
        return u_t - eps ** 2 * u_xx - u + u ** 3

    def residual(self, model: nn.Module, z: Array) -> Array:
        z = z.requires_grad_(True)
        return self.residual_from_output(model(z), z)

    def exact(self, z: Array) -> Array:
        t = z[:, 0]
        x = z[:, 1]
        eps = self.physical_param(z[:, 2:3]).reshape(-1)
        return self.reference.field(t, x, eps).to(z.device, z.dtype)

    def counterfactual_field(self, coords: Array, param_s: Array) -> Array:
        return self.reference.field(
            coords[:, 0], coords[:, 1], param_s.reshape(-1)
        ).to(coords.device, coords.dtype)

    def boundary_residual(self, model: nn.Module) -> Array:
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        gen = torch.Generator(device=device).manual_seed(31)
        nb = 64
        s = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * 2 - 1
        t = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * \
            (self.tT - self.t0) + self.t0
        z_left = torch.cat([t, torch.full_like(t, self.left), s], dim=1)
        z_right = torch.cat([t, torch.full_like(t, self.right), s], dim=1)
        x = torch.rand(nb, 1, device=device, dtype=dtype, generator=gen) * \
            (self.right - self.left) + self.left
        z_ic = torch.cat([torch.full_like(x, self.t0), x, s], dim=1)
        target = torch.sin(math.pi * x)
        return torch.cat([
            (model(z_left) ** 2).reshape(-1),
            (model(z_right) ** 2).reshape(-1),
            ((model(z_ic) - target) ** 2).reshape(-1),
        ])

    def validation_samples(self, n, device, dtype, param=None, seed=1234):
        gen = torch.Generator(device=device).manual_seed(seed)
        n_side = max(2, int(math.ceil(math.sqrt(n))))
        t = torch.linspace(self.t0, self.tT, n_side, device=device, dtype=dtype)
        x = torch.linspace(self.left, self.right, n_side, device=device, dtype=dtype)
        gt, gx = torch.meshgrid(t, x, indexing="ij")
        coords = torch.stack([gt.flatten(), gx.flatten()], dim=1)
        p = self.param_center if param is None else float(param)
        param_t = torch.full((coords.shape[0], 1), p, device=device, dtype=dtype)
        return self.make_input(coords, param_t)


def make_parametric_pde(name: str, **kwargs) -> ParametricPDE:
    if name in ("poisson", "parametric_poisson_1d"):
        return ParametricPoisson1D(**kwargs)
    if name in ("burgers", "parametric_burgers_1d"):
        return ParametricBurgers1D(**kwargs)
    if name in ("allen_cahn", "parametric_allen_cahn_1d"):
        return ParametricAllenCahn1D(**kwargs)
    raise ValueError(f"unknown parametric PDE: {name}")
