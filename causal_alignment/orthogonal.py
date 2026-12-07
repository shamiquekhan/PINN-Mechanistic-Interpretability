"""Orthogonal alignment parameterisations for Distributed Alignment Search.

Convention
----------
Activations are row vectors: ``h`` has shape ``(..., d)``.  An orthogonal
matrix ``Q`` with shape ``(d, d)`` maps activations into the aligned frame::

    z = h @ Q
    h = z @ Q.T

Rows of ``Q`` are the aligned coordinate directions *in the original
activation frame*: coordinate ``j`` is the projection of ``h`` onto
``Q[:, j]``.  Selecting the first ``k`` coordinates therefore selects the
column span of ``Q[:, :k]``.

``torch.linalg.qr`` is used rather than an unconstrained matrix plus a
soft orthogonality penalty, so ``Q.T @ Q == I`` holds to numerical precision
throughout training rather than approximately at convergence.
"""
from __future__ import annotations

import torch
from torch import nn


def _sign_corrected_qr(raw: torch.Tensor) -> torch.Tensor:
    """QR with a deterministic sign convention (positive diagonal in R)."""
    q, r = torch.linalg.qr(raw)
    diag = torch.diagonal(r)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return q * signs.unsqueeze(0)


class OrthogonalAlignment(nn.Module):
    """A learnable orthogonal matrix ``Q`` parameterised through a
    skew-symmetric generator.

    ``Q = expm(A - A.T)`` is exactly orthogonal for any real ``A`` and has
    stable gradients even when the generator is far from zero.  An earlier
    QR parameterisation was numerically fragile at the learning rates used
    for alignment training: the QR backward pass can produce NaNs when the
    raw matrix becomes ill-conditioned.  The matrix exponential is more
    expensive (O(d^3)) but the alignment is trained once on a frozen network,
    so stability is the right trade.

    Parameters
    ----------
    width:
        Activation width ``d``.
    init_seed:
        Seed used for the small symmetry-breaking perturbation.
    init_scale:
        Standard deviation of the generator perturbation.
    """

    def __init__(self, width: int, init_seed: int = 0, init_scale: float = 1e-2):
        super().__init__()
        self.width = width
        gen = torch.Generator().manual_seed(init_seed)
        noise = torch.randn(width, width, generator=gen) * init_scale
        self.raw = nn.Parameter(noise)

    def matrix(self) -> torch.Tensor:
        """Return the current orthogonal matrix ``Q`` (d, d)."""
        skew = self.raw - self.raw.transpose(-1, -2)
        return torch.linalg.matrix_exp(skew)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.matrix()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.matrix().transpose(-1, -2)

    def basis(self, k: int) -> torch.Tensor:
        """Return the selected ``k`` coordinate directions, shape (d, k)."""
        return self.matrix()[:, :k]

    def projection(self, k: int) -> torch.Tensor:
        """Projection matrix onto the selected subspace, shape (d, d)."""
        b = self.basis(k)
        return b @ b.transpose(-1, -2)

    def orthogonality_error(self) -> torch.Tensor:
        q = self.matrix()
        eye = torch.eye(q.shape[0], device=q.device, dtype=q.dtype)
        return torch.linalg.matrix_norm(q.transpose(-1, -2) @ q - eye, ord="fro")


def random_orthogonal(width: int, seed: int = 0, device=None, dtype=None) -> torch.Tensor:
    """A random orthogonal matrix drawn by QR of a Gaussian matrix."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn(width, width, generator=gen)
    if device is not None or dtype is not None:
        raw = raw.to(device=device, dtype=dtype)
    return _sign_corrected_qr(raw)


def complete_orthonormal_basis(
    selected: torch.Tensor,
    width: int,
    seed: int = 0,
) -> torch.Tensor:
    """Complete ``selected`` rows into a full orthonormal basis.

    ``selected`` has shape ``(k, d)`` and need not be orthonormal.  The
    returned matrix ``Q`` has shape ``(d, d)`` with ``Q.T @ Q = I`` and
    ``span(Q[:, :k]) == span(selected.T)``.  This lets fixed-basis baselines
    (PCA, SAE, probe, random) use exactly the same full-rotation
    intervention operator as DAS, so the comparison differs in the learned
    basis rather than in information available to the reconstruction.
    """
    if selected.ndim != 2 or selected.shape[1] != width:
        raise ValueError(f"selected must be (k, {width}), got {tuple(selected.shape)}")
    k = selected.shape[0]
    if k > width:
        raise ValueError("k cannot exceed width")
    # Orthonormalise the selected rows first (QR of the transpose).
    q_sel, _ = torch.linalg.qr(selected.transpose(0, 1))  # (d, k)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    filler = torch.randn(width, width - k, generator=gen).to(
        device=selected.device, dtype=selected.dtype
    )
    stack = torch.cat([q_sel, filler], dim=1)  # (d, d)
    q_full, _ = torch.linalg.qr(stack)
    # Ensure the leading k columns still span the selected subspace; QR of
    # [q_sel | filler] preserves that span exactly.
    return q_full


def projection_matrix(basis_columns: torch.Tensor) -> torch.Tensor:
    """Projection onto ``span(basis_columns)`` for (d, k) columns."""
    return basis_columns @ basis_columns.transpose(-1, -2)


def subspace_distance(p1: torch.Tensor, p2: torch.Tensor, k: int) -> float:
    """Normalised Frobenius distance between two k-dimensional projections.

    ``||P1 - P2||_F / sqrt(2k)`` is in [0, 1] for orthogonal projections of
    rank k.  It compares subspaces, not individual basis vectors, which is
    the correct invariance for an alignment whose basis is not unique.
    """
    return float(torch.linalg.matrix_norm(p1 - p2, ord="fro") / (2.0 * k) ** 0.5)


def principal_angle_cosines(p1: torch.Tensor, p2: torch.Tensor, k: int) -> torch.Tensor:
    """Cosines of the principal angles between two rank-k projections."""
    # Eigenvalues of P1 P2 restricted to the shared space are cos^2(theta).
    m = p1 @ p2
    evals = torch.linalg.eigvalsh((m + m.transpose(-1, -2)) / 2.0)
    evals = torch.clamp(evals[-k:], min=0.0, max=1.0)
    return torch.sqrt(evals)


def activation_mean(h: torch.Tensor) -> torch.Tensor:
    """Mean activation vector, shape (d,)."""
    return h.mean(dim=0)


def centering_direction(mean: torch.Tensor) -> torch.Tensor:
    """A unit vector in the direction of the activation mean (diagnostic)."""
    return mean / mean.norm().clamp(min=1e-8)


def subspace_overlap_with_vector(q: torch.Tensor, v: torch.Tensor, k: int) -> float:
    """Fraction of unit vector ``v`` captured by the first k columns of Q."""
    b = q[:, :k]
    coeff = b.transpose(0, 1) @ v
    return float((coeff ** 2).sum())
