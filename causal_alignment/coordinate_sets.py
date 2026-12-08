"""Disjoint deterministic coordinate sets with hashes."""
from __future__ import annotations

import hashlib
from typing import Dict

import torch

from causal_alignment.parametric_pdes import ParametricPDE


def hash_coords(coords: torch.Tensor) -> str:
    arr = coords.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def make_coordinate_sets(
    pde: ParametricPDE,
    n_train: int,
    n_val: int,
    n_test: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Sample three disjoint coordinate draws.

    Continuous samples are compared after rounding to 6 decimals; a collision
    triggers a fresh draw.  The sets are independent by construction and are
    not reused across roles.
    """
    def draw(n, s):
        return pde._sample_coords(
            n, device, dtype, torch.Generator(device=device).manual_seed(s)
        )

    train = draw(n_train, seed + 101)
    seen = {tuple(row) for row in torch.round(train.cpu() * 1e6).long().tolist()}
    val = draw(n_val, seed + 202)
    test = draw(n_test, seed + 303)
    for name, arr, s in (("val", val, seed + 202), ("test", test, seed + 303)):
        rows = [tuple(r) for r in torch.round(arr.cpu() * 1e6).long().tolist()]
        if any(r in seen for r in rows):
            arr = draw(arr.shape[0], s + 9000)
            rows = [tuple(r) for r in torch.round(arr.cpu() * 1e6).long().tolist()]
        seen.update(rows)
        if name == "val":
            val = arr
        else:
            test = arr
    return {
        "train": train,
        "val": val,
        "test": test,
        "train_hash": hash_coords(train),
        "val_hash": hash_coords(val),
        "test_hash": hash_coords(test),
    }


def make_coordinate_sets_deterministic(
    pde: ParametricPDE,
    n_train: int,
    n_val: int,
    n_test: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> Dict[str, object]:
    """Device-independent coordinate sets.

    Draws on CPU (so the hash does not depend on whether the compute device is
    CPU or CUDA) and moves the returned tensors to ``device``.  The hashes are
    computed from the CPU draws and are therefore stable across hardware.
    """
    cpu = make_coordinate_sets(pde, n_train, n_val, n_test,
                               torch.device("cpu"), dtype, seed)
    out = {}
    for k, v in cpu.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out
