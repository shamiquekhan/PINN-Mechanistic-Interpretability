"""Counterfactual dataset construction with instance-level splits.

The unit of replication is a *parameter instance*, not a spatial grid point.
Training, validation and test parameters are disjoint, and counterfactual
pairs are formed only from parameters inside the relevant split.  Spatial
coordinates are repeated measurements within an instance; they are never
split randomly across train/test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from causal_alignment.parametric_pdes import ParametricPDE


@dataclass
class CounterfactualSet:
    z_base: torch.Tensor
    z_src: torch.Tensor
    coords: torch.Tensor
    param_base: torch.Tensor
    param_src: torch.Tensor
    y_cf: torch.Tensor
    pair_id: torch.Tensor

    def __len__(self) -> int:
        return self.z_base.shape[0]

    def to(self, device: torch.device, dtype: torch.dtype) -> "CounterfactualSet":
        return CounterfactualSet(
            z_base=self.z_base.to(device, dtype),
            z_src=self.z_src.to(device, dtype),
            coords=self.coords.to(device, dtype),
            param_base=self.param_base.to(device, dtype),
            param_src=self.param_src.to(device, dtype),
            y_cf=self.y_cf.to(device, dtype),
            pair_id=self.pair_id.to(device),
        )

    def index(self, idx: torch.Tensor) -> "CounterfactualSet":
        return CounterfactualSet(
            z_base=self.z_base[idx], z_src=self.z_src[idx],
            coords=self.coords[idx], param_base=self.param_base[idx],
            param_src=self.param_src[idx], y_cf=self.y_cf[idx],
            pair_id=self.pair_id[idx],
        )


def parameter_grid(
    pde: ParametricPDE,
    n: int = 13,
    include_endpoints: bool = True,
) -> torch.Tensor:
    """Physical parameter values spanning the trained family."""
    return torch.linspace(
        pde.param_min, pde.param_max, n,
        dtype=torch.float32,
    )


def split_parameter_values(
    pde: ParametricPDE,
    n_values: int = 13,
) -> Dict[str, torch.Tensor]:
    """Disjoint train/validation/test parameter instances.

    The split is deterministic and interleaved so every split covers the
    full physical range rather than one end of it.
    """
    vals = parameter_grid(pde, n_values)
    if n_values < 9:
        raise ValueError("need at least 9 parameter values for a 3-way split")
    # Indices chosen to cover the range in every split.
    train_idx = [0, 1, 2, 4, 6, 8, 10, 11, 12][: max(5, n_values - 4)]
    remaining = [i for i in range(n_values) if i not in train_idx]
    val_idx = remaining[::2]
    test_idx = remaining[1::2]
    return {
        "train": vals[train_idx],
        "val": vals[val_idx],
        "test": vals[test_idx],
        "all": vals,
        "train_indices": torch.tensor(train_idx, dtype=torch.long),
        "val_indices": torch.tensor(val_idx, dtype=torch.long),
        "test_indices": torch.tensor(test_idx, dtype=torch.long),
    }


def _sample_coords(
    pde: ParametricPDE,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    return pde._sample_coords(n, device, dtype, gen)


def sample_counterfactuals(
    pde: ParametricPDE,
    params: torch.Tensor,
    n_pairs: int,
    n_coords: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
    same_coords: bool = True,
    source_params: Optional[torch.Tensor] = None,
    coords: Optional[torch.Tensor] = None,
) -> CounterfactualSet:
    """Sample counterfactual pairs from a parameter split.

    Each pair uses the *same coordinates* under two parameter values, so the
    only difference between base and source is the physical parameter.  The
    target is the independent reference field under the source parameter.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    params = params.to(dtype=torch.float32)
    if params.numel() < 2:
        raise ValueError("need at least two parameter values")
    base = params[torch.randint(0, params.numel(), (n_pairs,), generator=gen)]
    if source_params is None:
        src = params[torch.randint(0, params.numel(), (n_pairs,), generator=gen)]
        # Re-draw collisions so every pair actually changes the parameter.
        same = torch.isclose(base, src)
        for i in torch.nonzero(same).reshape(-1).tolist():
            choices = params[~torch.isclose(params, base[i])]
            src[i] = choices[torch.randint(0, choices.numel(), (1,), generator=gen)]
    else:
        src = source_params.to(dtype=torch.float32)

    # Every pair gets its own coordinates; base and source within a pair
    # share them so the parameter is the only changed variable.  Repeating
    # one small coordinate draw across all pairs would let the alignment
    # memorise a handful of spatial locations.
    if coords is None:
        coords = _sample_coords(pde, n_pairs * n_coords, device, dtype, seed + 991)
    if coords.shape[0] != n_pairs * n_coords:
        raise ValueError(f"coords must have {n_pairs * n_coords} rows, got {coords.shape[0]}")

    param_base = base.repeat_interleave(n_coords).reshape(-1, 1).to(device, dtype)
    param_src = src.repeat_interleave(n_coords).reshape(-1, 1).to(device, dtype)
    z_base = pde.make_input(coords, param_base)
    z_src = pde.make_input(coords, param_src)
    y_cf = pde.counterfactual_field(coords, param_src)
    pair_id = torch.arange(n_pairs, device=device).repeat_interleave(n_coords)
    return CounterfactualSet(
        z_base=z_base, z_src=z_src, coords=coords,
        param_base=param_base, param_src=param_src,
        y_cf=y_cf, pair_id=pair_id,
    )


def enumerate_counterfactuals(
    pde: ParametricPDE,
    params: Sequence[float],
    n_coords_per_pair: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
    coords: Optional[torch.Tensor] = None,
) -> CounterfactualSet:
    """All ordered parameter pairs, each with a fixed coordinate draw.

    Used for the held-out test set.  Enumerating all pairs avoids the
    accidental under-sampling of extreme parameter contrasts that random
    pair sampling can produce.
    """
    params = torch.tensor(list(params), dtype=torch.float32)
    pairs = [(i, j) for i in range(len(params)) for j in range(len(params)) if i != j]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if coords is None:
        coords_all = _sample_coords(pde, len(pairs) * n_coords_per_pair, device, dtype, seed + 17)
    else:
        coords_all = coords
    if coords_all.shape[0] != len(pairs) * n_coords_per_pair:
        raise ValueError(f"coords must have {len(pairs) * n_coords_per_pair} rows")
    base = torch.stack([params[i] for i, _ in pairs]).repeat_interleave(n_coords_per_pair)
    src = torch.stack([params[j] for _, j in pairs]).repeat_interleave(n_coords_per_pair)
    param_base = base.reshape(-1, 1).to(device, dtype)
    param_src = src.reshape(-1, 1).to(device, dtype)
    z_base = pde.make_input(coords_all, param_base)
    z_src = pde.make_input(coords_all, param_src)
    y_cf = pde.counterfactual_field(coords_all, param_src)
    pair_id = torch.arange(len(pairs), device=device).repeat_interleave(n_coords_per_pair)
    return CounterfactualSet(
        z_base=z_base, z_src=z_src, coords=coords_all,
        param_base=param_base, param_src=param_src,
        y_cf=y_cf, pair_id=pair_id,
    )


def assert_disjoint_splits(splits: Dict[str, torch.Tensor]) -> None:
    tr = set(float(x) for x in splits["train"].reshape(-1))
    va = set(float(x) for x in splits["val"].reshape(-1))
    te = set(float(x) for x in splits["test"].reshape(-1))
    if tr & va or tr & te or va & te:
        raise AssertionError(
            f"parameter splits overlap: train={tr} val={va} test={te}"
        )
