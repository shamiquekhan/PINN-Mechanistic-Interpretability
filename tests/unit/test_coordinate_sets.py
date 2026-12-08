"""Tests for disjoint coordinate sets used by the Burgers replication."""
import torch

from causal_alignment.coordinate_sets import make_coordinate_sets
from causal_alignment.counterfactual_dataset import sample_counterfactuals
from causal_alignment.parametric_pdes import ParametricPoisson1D

DEVICE = torch.device("cpu")
DTYPE = torch.float32


def test_coordinate_sets_have_distinct_hashes_and_sizes():
    pde = ParametricPoisson1D(0.5, 1.5)
    s = make_coordinate_sets(pde, 32, 16, 8, DEVICE, DTYPE, seed=3)
    assert s["train"].shape == (32, 1)
    assert s["val"].shape == (16, 1)
    assert s["test"].shape == (8, 1)
    assert len({s["train_hash"], s["val_hash"], s["test_hash"]}) == 3


def test_counterfactual_set_uses_supplied_coordinates():
    pde = ParametricPoisson1D(0.5, 1.5)
    coords = torch.linspace(-0.8, 0.8, 20).reshape(-1, 1)
    params = torch.tensor([0.6, 0.9, 1.2])
    ds = sample_counterfactuals(pde, params, n_pairs=4, n_coords=5,
                                device=DEVICE, dtype=DTYPE, coords=coords)
    assert torch.allclose(ds.coords, coords)
    assert ds.z_base.shape[0] == 20


def test_deterministic_wrapper_is_device_independent():
    pde = ParametricPoisson1D(0.5, 1.5)
    from causal_alignment.coordinate_sets import make_coordinate_sets_deterministic
    cpu = make_coordinate_sets_deterministic(pde, 16, 8, 4, torch.device("cpu"),
                                             DTYPE, seed=11)
    assert cpu["train"].device.type == "cpu"
    if torch.cuda.is_available():
        gpu = make_coordinate_sets_deterministic(pde, 16, 8, 4,
                                                 torch.device("cuda"), DTYPE,
                                                 seed=11)
        assert gpu["train_hash"] == cpu["train_hash"]
        assert gpu["test_hash"] == cpu["test_hash"]
        assert gpu["train"].device.type == "cuda"
