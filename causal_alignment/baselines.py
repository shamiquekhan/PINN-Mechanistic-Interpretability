"""Matched reconstruction and supervision baselines for R11.

Every baseline is converted to the *same* full-rotation interchange
operator used by DAS, so the intervention mechanics are identical and the
only difference is how the leading ``k`` directions were obtained:

===============  =====================================================
method           leading subspace
===============  =====================================================
pca              top-k principal components of training activations
sae              top-k SAE decoder directions, ranked by |corr| with the
                 physical parameter on the *training* split only
random           random orthonormal directions (multiple seeds)
probe            ridge-regression direction for the physical parameter
das              learned under the counterfactual interchange objective
===============  =====================================================

SAE and PCA are reconstruction-trained.  The probe is a supervised
diagnostic, not evidence of causal organisation.  The random basis is the
matched chance control.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from causal_alignment.orthogonal import (
    complete_orthonormal_basis, random_orthogonal,
)
from sae.model import SparseAutoencoder


# ---------------------------------------------------------------------------
# Basis constructors
# ---------------------------------------------------------------------------

def fit_pca_full(acts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (Q, mean) with Q (d, d) and columns in descending variance."""
    mean = acts.mean(dim=0)
    x = acts - mean
    # Economy SVD is enough; pad if fewer samples than dimensions.
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    d = acts.shape[1]
    q = vh.transpose(0, 1)
    if q.shape[1] < d:
        pad = torch.randn(d, d - q.shape[1], device=acts.device, dtype=acts.dtype)
        q = torch.linalg.qr(torch.cat([q, pad], dim=1))[0]
    return q, mean


def train_sae(
    acts: torch.Tensor,
    seed: int = 0,
    expansion: int = 4,
    topk: int = 8,
    steps: int = 1500,
    batch_size: int = 256,
    lr: float = 1e-2,
) -> SparseAutoencoder:
    torch.manual_seed(seed)
    device = acts.device
    sae = SparseAutoencoder(
        input_dim=acts.shape[1], latent_expansion=expansion,
        activation_mode="topk", topk=topk, decoder_normalize=True,
    ).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = acts.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen).to(device)
        opt.zero_grad()
        loss, _ = sae.loss(acts[idx])
        loss.backward()
        opt.step()
        if sae.decoder_normalize:
            sae._normalise_decoder()
    sae.eval()
    return sae


def select_sae_basis(
    sae: SparseAutoencoder,
    acts: torch.Tensor,
    params: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pick the SAE features most correlated with the parameter.

    The selection uses only training activations and training parameter
    values; the counterfactual test labels are never touched.  This gives
    the unsupervised dictionary a fair, supervised read-out without turning
    it into a causal method.
    """
    with torch.no_grad():
        z, _ = sae(acts)
    y = params.reshape(-1).float()
    y = (y - y.mean()) / y.std().clamp(min=1e-8)
    zc = z - z.mean(dim=0)
    zs = zc.std(dim=0).clamp(min=1e-8)
    corr = (zc * y.reshape(-1, 1)).mean(dim=0) / zs
    idx = torch.topk(corr.abs(), k).indices
    # W_d.weight has shape (d, latent); columns are decoder directions.
    selected = sae.W_d.weight.detach().transpose(0, 1)[idx]  # (k, d)
    return selected, idx


def fit_probe_direction(
    acts: torch.Tensor,
    params: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Ridge-regression direction for the physical parameter, (1, d)."""
    x = acts - acts.mean(dim=0)
    y = params.reshape(-1).float()
    y = y - y.mean()
    d = x.shape[1]
    gram = x.transpose(0, 1) @ x + alpha * torch.eye(d, device=x.device, dtype=x.dtype)
    rhs = x.transpose(0, 1) @ y
    w = torch.linalg.solve(gram, rhs)
    return (w / w.norm().clamp(min=1e-8)).reshape(1, d)


def random_basis_full(width: int, seed: int, device, dtype) -> torch.Tensor:
    return random_orthogonal(width, seed=seed, device=device, dtype=dtype)


def fixed_basis_from_rows(
    selected: torch.Tensor,
    width: int,
    seed: int,
) -> torch.Tensor:
    return complete_orthonormal_basis(selected, width, seed=seed)


# ---------------------------------------------------------------------------
# Fixed-basis intervention (same operator as DAS)
# ---------------------------------------------------------------------------

@dataclass
class FixedBasisIntervention:
    """Forward-hook interchange on a supplied full orthogonal basis."""

    basis: torch.Tensor  # (d, d), leading k columns are the candidate subspace
    mean: torch.Tensor
    k: int
    source_activation: torch.Tensor
    last_hidden: Optional[torch.Tensor] = None

    def __call__(self, _module, _inputs, output: torch.Tensor) -> torch.Tensor:
        q = self.basis
        z_b = (output - self.mean) @ q
        z_s = (self.source_activation - self.mean).detach() @ q
        z = z_b.clone()
        z[:, : self.k] = z_s[:, : self.k]
        h = z @ q.transpose(0, 1) + self.mean
        self.last_hidden = h
        return h


def evaluate_basis_intervention(
    model: nn.Module,
    layer_index: int,
    basis: torch.Tensor,
    mean: torch.Tensor,
    k: int,
    z_base: torch.Tensor,
    source_activation: torch.Tensor,
) -> torch.Tensor:
    hook = FixedBasisIntervention(basis, mean, k, source_activation)
    handle = model.acts[layer_index].register_forward_hook(hook)
    try:
        with torch.no_grad():
            return model(z_base), hook.last_hidden
    finally:
        handle.remove()


def build_method_bases(
    train_acts: torch.Tensor,
    train_params: torch.Tensor,
    k: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
    sae_steps: int = 1500,
    random_seeds: Optional[list[int]] = None,
) -> Dict[str, Dict]:
    """Construct every non-DAS method on the same training activations."""
    width = train_acts.shape[1]
    out: Dict[str, Dict] = {}

    pca_q, pca_mean = fit_pca_full(train_acts)
    out["pca"] = {"basis": pca_q, "mean": pca_mean}

    sae = train_sae(train_acts, seed=seed, steps=sae_steps)
    sae_rows, sae_idx = select_sae_basis(sae, train_acts, train_params, k)
    sae_q = fixed_basis_from_rows(sae_rows, width, seed=seed + 11)
    out["sae"] = {
        "basis": sae_q, "mean": train_acts.mean(dim=0),
        "selected_features": sae_idx.tolist(),
    }

    probe_rows = fit_probe_direction(train_acts, train_params)
    probe_q = fixed_basis_from_rows(probe_rows, width, seed=seed + 13)
    out["probe"] = {"basis": probe_q, "mean": train_acts.mean(dim=0)}

    random_seeds = random_seeds or [seed + 101 + 7 * i for i in range(3)]
    for i, rs in enumerate(random_seeds):
        out[f"random_{i}"] = {
            "basis": random_basis_full(width, rs, device, dtype),
            "mean": train_acts.mean(dim=0),
        }
    out["random"] = out["random_0"]
    return out
