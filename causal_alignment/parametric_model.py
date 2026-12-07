"""Parametric MLP with coordinate-only Fourier features.

The repository's ``MLP`` applies its Fourier embedding to every input
column.  For a parameter-conditioned PINN the last column is a physical
parameter, not a spatial coordinate; embedding it at the same frequency
scale mixes parameter and coordinate bases and makes the family much harder
to fit.  This module keeps the same ``layers`` / ``acts`` hook interface but
embeds only the leading coordinate columns.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import nn

from pinn.model import FourierEmbedding, _ACTIVATIONS


class ParametricMLP(nn.Module):
    def __init__(
        self,
        coord_dim: int,
        output_dim: int,
        hidden_layers: List[int],
        activation: str = "tanh",
        init: str = "xavier",
        fourier_embed: bool = False,
        fourier_n_freq: int = 16,
        fourier_scale: float = 1.0,
        fourier_seed: int = 0,
    ):
        super().__init__()
        self.coord_dim = coord_dim
        self.fourier_embed_module: Optional[FourierEmbedding] = None
        if fourier_embed:
            self.fourier_embed_module = FourierEmbedding(
                coord_dim, fourier_n_freq, fourier_scale, fourier_seed
            )
            effective = self.fourier_embed_module.output_dim + 1
        else:
            effective = coord_dim + 1

        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation}")
        dims = [effective] + list(hidden_layers) + [output_dim]
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        ])
        self.acts = nn.ModuleList([
            _ACTIVATIONS[activation]() for _ in range(len(hidden_layers))
        ])
        self.n_hidden = len(hidden_layers)
        self._apply_init(init, activation)

    def _apply_init(self, scheme: str, activation: str):
        nonlinearity = "tanh" if activation in ("tanh", "sin") else "relu"
        for layer in self.layers:
            if scheme == "xavier":
                nn.init.xavier_uniform_(layer.weight)
            elif scheme == "kaiming":
                nn.init.kaiming_uniform_(layer.weight, nonlinearity=nonlinearity)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, return_intermediates: bool = False):
        coords = x[:, : self.coord_dim]
        param = x[:, self.coord_dim:]
        if self.fourier_embed_module is not None:
            h = torch.cat([self.fourier_embed_module(coords), param], dim=-1)
        else:
            h = x
        intermediates = []
        for i, layer in enumerate(self.layers[:-1]):
            h = layer(h)
            h = self.acts[i](h)
            if return_intermediates:
                intermediates.append(h)
        out = self.layers[-1](h)
        if return_intermediates:
            return out, intermediates
        return out
