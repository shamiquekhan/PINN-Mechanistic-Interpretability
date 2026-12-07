"""Distributed Alignment Search (DAS) for continuous scientific networks.

The module implements the interchange operator from Geiger et al. (2021,
2022), with two additions needed for PINNs:

1. A full orthogonal rotation ``Q`` is learned, not a supplied PCA/SAE
   basis.  The first ``k`` aligned coordinates form the candidate causal
   subspace; the remaining coordinates are a causally irrelevant residual.
2. An optional Boundless-DAS soft mask (``m`` in [0, 1]^d) lets the
   effective subspace size be learned by gradient descent.  A temperature
   schedule anneals the soft mask toward a hard top-k selection.

The intervention is inserted with a forward hook at a chosen hidden
activation.  The source activation is always detached: gradients flow into
``Q`` and the base coordinates, never into the frozen donor network pass.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn

from causal_alignment.orthogonal import OrthogonalAlignment


class DASAligner(nn.Module):
    """Learnable orthogonal distributed alignment.

    Parameters
    ----------
    width:
        Hidden activation width ``d``.
    k:
        Candidate causal-subspace dimension for fixed-k DAS.
    boundless:
        If True, learn a soft mask over all ``d`` coordinates and use
        ``k`` only as the evaluation top-k.
    init_seed:
        Seed for the orthogonal initialisation.
    """

    def __init__(
        self,
        width: int,
        k: int = 1,
        boundless: bool = False,
        init_seed: int = 0,
    ):
        super().__init__()
        if k < 1 or k > width:
            raise ValueError(f"k must be in [1, {width}], got {k}")
        self.width = width
        self.k = k
        self.boundless = boundless
        self.orth = OrthogonalAlignment(width, init_seed=init_seed)
        if boundless:
            self.mask_logits = nn.Parameter(torch.zeros(width))
        else:
            self.register_parameter("mask_logits", None)
        self.register_buffer("mean", torch.zeros(width))

    def set_mean(self, mean: torch.Tensor) -> None:
        with torch.no_grad():
            self.mean.copy_(mean.detach().reshape(-1))

    # ------------------------------------------------------------------
    # Mask / basis
    # ------------------------------------------------------------------

    def soft_mask(self, temperature: float = 1.0) -> torch.Tensor:
        if not self.boundless:
            m = torch.zeros(self.width, device=self.mean.device, dtype=self.mean.dtype)
            m[: self.k] = 1.0
            return m
        return torch.sigmoid(self.mask_logits / max(float(temperature), 1e-6))

    def hard_mask(self) -> torch.Tensor:
        """Top-k hard mask used for evaluation and subspace diagnostics."""
        if not self.boundless:
            m = torch.zeros(self.width, device=self.mean.device, dtype=self.mean.dtype)
            m[: self.k] = 1.0
            return m
        idx = torch.topk(self.soft_mask(1.0), self.k).indices
        m = torch.zeros(self.width, device=self.mean.device, dtype=self.mean.dtype)
        m[idx] = 1.0
        return m

    def effective_dim(self) -> float:
        return float(self.soft_mask(1.0).sum())

    def basis(self, hard: bool = True) -> torch.Tensor:
        """Selected coordinate directions in the activation frame, (d, k)."""
        q = self.orth.matrix()
        if not self.boundless:
            return q[:, : self.k]
        if hard:
            idx = torch.topk(self.soft_mask(1.0), self.k).indices
        else:
            idx = torch.arange(self.k, device=q.device)
        return q[:, idx]

    def projection(self, hard: bool = True) -> torch.Tensor:
        b = self.basis(hard=hard)
        return b @ b.transpose(-1, -2)

    # ------------------------------------------------------------------
    # Interchange operator
    # ------------------------------------------------------------------

    def mix(
        self,
        h_base: torch.Tensor,
        h_src: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False,
        strength: float = 1.0,
        detach_source: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Interchange aligned coordinates from ``h_src`` into ``h_base``.

        Returns ``(h_intervened, z_intervened, mask)``.  ``h_src`` is
        detached so donor-path gradients cannot leak into alignment training.
        """
        q = self.orth.matrix()
        z_base = (h_base - self.mean) @ q
        z_src = (h_src - self.mean) @ q
        if detach_source:
            z_src = z_src.detach()
        m = self.hard_mask() if hard else self.soft_mask(temperature)
        m = m * float(strength)
        z = (1.0 - m) * z_base + m * z_src
        h = z @ q.transpose(-1, -2) + self.mean
        return h, z, m

    def forward(
        self,
        h_base: torch.Tensor,
        h_src: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False,
        strength: float = 1.0,
        detach_source: bool = True,
    ) -> torch.Tensor:
        return self.mix(h_base, h_src, temperature=temperature, hard=hard, strength=strength, detach_source=detach_source)[0]

    def orthogonality_error(self) -> float:
        return float(self.orth.orthogonality_error())


class DASIntervention:
    """Forward-hook callable implementing a DAS interchange.

    The same object can be registered once and used across a batch; set
    ``source_activation`` before each forward pass.  ``last_hidden`` stores
    the intervened hidden state for the Counterfactual Latent loss.
    """

    def __init__(
        self,
        aligner: DASAligner,
        source_activation: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False,
        strength: float = 1.0,
        detach_source: bool = True,
    ):
        self.aligner = aligner
        self.source_activation = source_activation
        self.temperature = temperature
        self.hard = hard
        self.strength = strength
        self.detach_source = detach_source
        self.last_hidden: Optional[torch.Tensor] = None

    def __call__(self, _module, _inputs, output: torch.Tensor) -> torch.Tensor:
        h, _z, _m = self.aligner.mix(
            output, self.source_activation,
            temperature=self.temperature, hard=self.hard,
            strength=self.strength, detach_source=self.detach_source,
        )
        self.last_hidden = h
        return h


@contextmanager
def installed_hook(model: nn.Module, layer_index: int, hook: Callable):
    """Register a forward hook on ``model.acts[layer_index]`` for a block."""
    handle = model.acts[layer_index].register_forward_hook(hook)
    try:
        yield hook
    finally:
        handle.remove()


def capture_activation(
    model: nn.Module,
    x: torch.Tensor,
    layer_index: int,
    detach: bool = True,
    preserve_graph: Optional[bool] = None,
) -> torch.Tensor:
    """Capture the post-activation hidden state at ``layer_index``.

    ``preserve_graph=True`` is an explicit opt-in for derivative/PDE work;
    the default remains detached so frozen experiments are unchanged.
    """
    if preserve_graph is not None:
        detach = not preserve_graph
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_module, _inputs, output):
        captured["a"] = output.detach() if detach else output

    handle = model.acts[layer_index].register_forward_hook(_hook)
    try:
        model(x)
    finally:
        handle.remove()
    if "a" not in captured:
        raise RuntimeError("activation hook did not fire")
    return captured["a"]


def capture_activation_with_grad(
    model: nn.Module,
    x: torch.Tensor,
    layer_index: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Capture an activation while keeping the graph (used for CL targets)."""
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_module, _inputs, output):
        captured["a"] = output

    handle = model.acts[layer_index].register_forward_hook(_hook)
    try:
        y = model(x)
    finally:
        handle.remove()
    return y, captured["a"]


def freeze_module(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
